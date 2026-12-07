"""SMGrNN edge-volatility relay mitosis + Autoplastic stability gating + stalled pruning (#45, #46)."""

from __future__ import annotations

from collections import deque

import numpy as np

from temper.config import StructuralConfig
from temper.plasticity.cascade import BennaFusiCascade
from temper.substrate.graph import GraphTopology, NodeRole, has_io_paths


class VolatilityStructuralPlasticity:
    """Online local structural plasticity driven by edge update-sign oscillation and stability gating.

    Implements:
      - Autoplastic global drive-variance stability gate (#45)
      - SMGrNN edge-local rolling update mean (mu) and normalized std (sigma_tilde) (#46)
      - Function-preserving parallel relay mitosis: pre -> h_new -> post while retaining pre -> post,
        permitted across sensory, hidden, AND motor boundaries
      - Interleaved weak/stalled edge pruning + orphan apoptosis strictly preserving I/O reachability
      - Optional random exploratory edge toggle to ablate targeted mitosis vs random growth
    """

    def __init__(self, max_nodes: int, config: StructuralConfig) -> None:
        config.validate()
        self.n = int(max_nodes)
        self.cfg = config
        self.ring = np.zeros((config.window, self.n, self.n), dtype=np.float32)
        self.edge_age = np.zeros((self.n, self.n), dtype=np.int32)
        self.cursor = 0
        self.filled = 0
        self.step_idx = 0
        self.drive_history: deque[float] = deque(maxlen=config.window)
        self.events: list[dict[str, object]] = []
        self.counts = {"mitosis": 0, "prune_edge": 0, "apoptosis": 0, "explore_edge": 0}

    def reset(self) -> None:
        self.ring.fill(0.0)
        self.edge_age.fill(0)
        self.cursor = 0
        self.filled = 0
        self.step_idx = 0
        self.drive_history.clear()
        self.events.clear()
        self.counts = {"mitosis": 0, "prune_edge": 0, "apoptosis": 0, "explore_edge": 0}

    def observe_step(
        self,
        topology: GraphTopology,
        cascade: BennaFusiCascade,
        delta_w: np.ndarray,
        drive_val: float,
        rng: np.random.Generator,
    ) -> list[dict[str, object]]:
        """Record latest update, check stability gate, and apply mitosis or interleaved pruning."""
        self.ring[self.cursor] = delta_w.astype(np.float32, copy=False)
        self.cursor = (self.cursor + 1) % self.cfg.window
        self.filled = min(self.filled + 1, self.cfg.window)
        self.step_idx += 1
        self.drive_history.append(float(drive_val))
        self.edge_age = np.where(topology.adjacency, self.edge_age + 1, 0)

        if not self.cfg.enabled or self.filled < self.cfg.window:
            return []

        # Autoplastic stability gate (#45): block structural churn during chaotic transients
        if float(np.var(self.drive_history)) > self.cfg.stability_max_var:
            return []

        step_events: list[dict[str, object]] = []
        if self.step_idx % self.cfg.prune_interval == 0:
            step_events.extend(self._prune_and_apoptose(topology, cascade, rng))
        else:
            step_events.extend(self._grow(topology, cascade, rng))
        self.events.extend(step_events)
        return step_events

    def _edge_stats(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        buf = self.ring[: self.filled].astype(np.float64)
        mu = np.mean(buf, axis=0)
        sigma = np.std(buf, axis=0)
        sigma_tilde = sigma / (np.abs(mu) + 1e-8)
        return mu, sigma, sigma_tilde

    def _grow(
        self,
        topology: GraphTopology,
        cascade: BennaFusiCascade,
        rng: np.random.Generator,
    ) -> list[dict[str, object]]:
        events: list[dict[str, object]] = []
        if float(np.mean(self.drive_history)) < self.cfg.min_drive:
            return events
        mu, sigma, sigma_tilde = self._edge_stats()
        adj = topology.adjacency
        roles = topology.roles

        # Find edges straddling 0 with high normalized variance (#46 Eq. 4)
        lam = self.cfg.lambda_ci
        straddles_zero = (mu - lam * sigma <= 0.0) & (0.0 <= mu + lam * sigma)
        high_vol = (sigma_tilde ** 2) > self.cfg.var_threshold
        active_churn = sigma > 1e-5
        candidates = adj & straddles_zero & high_vol & active_churn

        if not self.cfg.allow_io_edges:
            hid = (roles == NodeRole.ASSOCIATION) | (roles == NodeRole.SCHEMA)
            candidates &= np.outer(hid, hid)

        cand_posts, cand_pres = np.nonzero(candidates)
        dormant = np.flatnonzero((~topology.active_nodes) & (roles == NodeRole.ASSOCIATION))

        if cand_posts.size > 0 and dormant.size > 0:
            # Rank by volatility and insert up to max_edits_per_step function-preserving relays
            scores = sigma_tilde[cand_posts, cand_pres]
            order = np.argsort(-scores)
            used_pres: set[int] = set()
            edits = 0
            for idx in order:
                if edits >= self.cfg.max_edits_per_step or dormant.size == 0:
                    break
                post = int(cand_posts[idx])
                pre = int(cand_pres[idx])
                if pre in used_pres:
                    continue
                used_pres.add(pre)
                h_new = int(dormant[0])
                dormant = dormant[1:]

                # Activate h_new and insert pre -> h_new -> post while RETAINING pre -> post
                topology.active_nodes[h_new] = True
                topology.adjacency[h_new, pre] = True
                topology.adjacency[post, h_new] = True
                if self.cfg.allow_io_edges:
                    for m_idx in topology.motor_idx:
                        topology.adjacency[int(m_idx), h_new] = True

                topology.enforce_structural_constraints()

                if topology.adjacency[h_new, pre] and topology.adjacency[post, h_new]:
                    cascade.U[h_new, :, :] = 0.0
                    cascade.U[:, h_new, :] = 0.0
                    # Mirror presynaptic feature with zero-initialized outgoing weights (function-preserving birth)
                    cascade.U[h_new, pre, 0] = 1.4
                    self.edge_age[h_new, :] = 0
                    self.edge_age[:, h_new] = 0
                    # Clear rolling history for involved node to avoid double-triggering
                    self.ring[:, h_new, :] = 0.0
                    self.ring[:, :, h_new] = 0.0
                    self.counts["mitosis"] += 1
                    ev = {"step": self.step_idx, "type": "mitosis", "pre": pre, "relay": h_new, "post": post}
                    events.append(ev)
                    edits += 1
                else:
                    topology.active_nodes[h_new] = False
                    topology.enforce_structural_constraints()

        # Optional random exploratory synaptogenesis (ablation control vs criterion-driven mitosis)
        if self.cfg.exploratory_prob > 0.0 and rng.random() < self.cfg.exploratory_prob:
            active_idx = np.flatnonzero(topology.active_nodes)
            for _ in range(10):
                pre = int(rng.choice(active_idx))
                post = int(rng.choice(active_idx))
                if pre == post or topology.adjacency[post, pre]:
                    continue
                if roles[post] == NodeRole.SENSORY or roles[pre] == NodeRole.MOTOR:
                    continue
                if not self.cfg.allow_io_edges and (roles[pre] == NodeRole.SENSORY or roles[post] == NodeRole.MOTOR):
                    continue
                topology.adjacency[post, pre] = True
                cascade.U[post, pre, :] = 0.0
                cascade.U[post, pre, 0] = float(rng.uniform(-self.cfg.relay_init_scale, self.cfg.relay_init_scale))
                self.counts["explore_edge"] += 1
                events.append({"step": self.step_idx, "type": "explore_edge", "pre": pre, "post": post})
                break

        return events

    def _prune_and_apoptose(
        self,
        topology: GraphTopology,
        cascade: BennaFusiCascade,
        rng: np.random.Generator,
    ) -> list[dict[str, object]]:
        events: list[dict[str, object]] = []
        if self.cfg.prune_fraction <= 0.0:
            return events
        mu, _, _ = self._edge_stats()
        w0 = np.abs(cascade.efficacy)
        stalled = (
            topology.adjacency
            & (self.edge_age >= self.cfg.window)
            & (w0 <= self.cfg.tau_weight)
            & (np.abs(mu) <= self.cfg.tau_mean_delta)
        )
        posts, pres = np.nonzero(stalled)
        if posts.size > 0 and self.cfg.prune_fraction > 0.0:
            n_try = max(1, int(np.floor(self.cfg.prune_fraction * posts.size)))
            pick = rng.permutation(posts.size)[:n_try]
            s_idx = topology.sensory_idx
            m_idx = topology.motor_idx
            for idx in pick:
                post, pre = int(posts[idx]), int(pres[idx])
                topology.adjacency[post, pre] = False
                if has_io_paths(topology.adjacency, topology.active_nodes, s_idx, m_idx):
                    cascade.U[post, pre, :] = 0.0
                    self.ring[:, post, pre] = 0.0
                    self.edge_age[post, pre] = 0
                    self.counts["prune_edge"] += 1
                    events.append({"step": self.step_idx, "type": "prune_edge", "pre": pre, "post": post})
                else:
                    # Restore edge if pruning would sever any motor path
                    topology.adjacency[post, pre] = True

        # Orphan apoptosis for association nodes with zero in-degree or zero out-degree
        assoc = np.flatnonzero(topology.active_nodes & (topology.roles == NodeRole.ASSOCIATION))
        in_deg = np.sum(topology.adjacency, axis=1)
        out_deg = np.sum(topology.adjacency, axis=0)
        for node in assoc:
            ni = int(node)
            if in_deg[ni] == 0 or out_deg[ni] == 0:
                topology.active_nodes[ni] = False
                topology.adjacency[ni, :] = False
                topology.adjacency[:, ni] = False
                cascade.U[ni, :, :] = 0.0
                cascade.U[:, ni, :] = 0.0
                self.counts["apoptosis"] += 1
                events.append({"step": self.step_idx, "type": "apoptosis", "node": ni})
        topology.enforce_structural_constraints()
        return events
