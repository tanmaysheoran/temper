"""Size-invariant Neural Developmental Program (NDP) with wiring-cost modularity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from temper.config import DevelopmentConfig
from temper.substrate.graph import GraphTopology, NodeRole


@dataclass
class NDPGenome:
    """Compact developmental MLP weights whose dimension is independent of target node count N."""

    w_mp1: np.ndarray  # (hid, in_mp)
    b_mp1: np.ndarray  # (hid,)
    w_mp2: np.ndarray  # (embed_dim, hid)
    b_mp2: np.ndarray  # (embed_dim,)
    w_edge1: np.ndarray  # (hid, 2*embed_dim + 3)
    b_edge1: np.ndarray  # (hid,)
    w_edge2: np.ndarray  # (1, hid)
    b_edge2: np.ndarray  # (1,)
    w_motif1: np.ndarray  # (hid, 2*embed_dim)
    b_motif1: np.ndarray  # (hid,)
    w_motif2: np.ndarray  # (6, hid)  -> (pi, eta_scale, a, b, c, d)
    b_motif2: np.ndarray  # (6,)

    @classmethod
    def vector_dim(cls, cfg: DevelopmentConfig) -> int:
        e, h = cfg.embed_dim, cfg.hidden_dim
        in_mp = e + 2 + 5  # embed + 2D coords + 5 one-hot role
        in_edge = 2 * e + 3  # e_i, e_j, dist_ij, dx, dy
        in_motif = 2 * e
        return (
            h * in_mp + h + e * h + e
            + h * in_edge + h + h + 1
            + h * in_motif + h + 6 * h + 6
        )

    @classmethod
    def from_vector(cls, vec: np.ndarray, cfg: DevelopmentConfig) -> "NDPGenome":
        arr = np.asarray(vec, dtype=np.float64)
        expected = cls.vector_dim(cfg)
        if arr.size != expected:
            raise ValueError(f"Expected {expected} NDP parameters, got {arr.size}")
        e, h = cfg.embed_dim, cfg.hidden_dim
        in_mp = e + 7
        in_edge = 2 * e + 3
        in_motif = 2 * e
        idx = 0

        def take(shape: tuple[int, ...]) -> np.ndarray:
            nonlocal idx
            n = int(np.prod(shape))
            out = arr[idx : idx + n].reshape(shape)
            idx += n
            return out

        return cls(
            w_mp1=take((h, in_mp)),
            b_mp1=take((h,)),
            w_mp2=take((e, h)),
            b_mp2=take((e,)),
            w_edge1=take((h, in_edge)),
            b_edge1=take((h,)),
            w_edge2=take((1, h)),
            b_edge2=take((1,)),
            w_motif1=take((h, in_motif)),
            b_motif1=take((h,)),
            w_motif2=take((6, h)),
            b_motif2=take((6,)),
        )


class NeuralDevelopmentalProgram:
    """Self-assembles sparse regular topologies & spatially structured plasticity motifs."""

    def __init__(self, cfg: DevelopmentConfig, genome: NDPGenome) -> None:
        cfg.validate()
        self.cfg = cfg
        self.genome = genome

    def develop(
        self,
        base_topology: GraphTopology,
        rng: np.random.Generator,
    ) -> tuple[GraphTopology, dict[str, np.ndarray]]:
        """Run `mp_steps` local embedding updates and grow sparse modular adjacency + motifs."""
        topo = base_topology.copy()
        n = topo.max_nodes
        e = self.cfg.embed_dim
        g = self.genome

        # Role one-hot features (N, 5)
        role_oh = np.zeros((n, 5), dtype=np.float64)
        role_oh[np.arange(n), topo.roles] = 1.0
        h_node = np.zeros((n, e), dtype=np.float64)
        h_node[:, :2] = topo.coords - 0.5

        # Pairwise spatial geometry features
        diff = topo.coords[:, None, :] - topo.coords[None, :, :]
        dists = np.linalg.norm(diff, axis=-1, keepdims=True)  # (N, N, 1)
        geom = np.concatenate([dists, diff], axis=-1)  # (N, N, 3)

        # Iterative local message passing over spatial proximity kernel
        proximity = np.exp(-3.0 * dists[..., 0]) * np.outer(topo.active_nodes, topo.active_nodes)
        row_sum = np.maximum(np.sum(proximity, axis=1, keepdims=True), 1e-8)
        kernel = proximity / row_sum

        for _ in range(self.cfg.mp_steps):
            agg = kernel @ h_node
            mp_in = np.concatenate([agg, topo.coords, role_oh], axis=-1)  # (N, e+7)
            z1 = np.tanh(mp_in @ g.w_mp1.T + g.b_mp1[None, :])
            h_node = np.tanh(h_node + z1 @ g.w_mp2.T + g.b_mp2[None, :])

        # Edge genesis MLP over all active node pairs (N, N, 2e + 3)
        hi = np.broadcast_to(h_node[:, None, :], (n, n, e))
        hj = np.broadcast_to(h_node[None, :, :], (n, n, e))
        edge_in = np.concatenate([hi, hj, geom], axis=-1)
        ez1 = np.tanh(edge_in @ g.w_edge1.T + g.b_edge1[None, None, :])
        logits = (ez1 @ g.w_edge2.T + g.b_edge2[None, None, :])[..., 0]
        # Explicit spatial wiring-cost bias (#10*): discourage long-range wires unless strongly warranted
        logits = logits - self.cfg.wiring_cost_weight * 10.0 * dists[..., 0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))

        topo.adjacency = probs > self.cfg.edge_threshold
        topo.enforce_structural_constraints()
        topo.ensure_io_paths(rng)

        # Per-synapse plasticity motif readout (Pi, eta_scale, A, B, C, D)
        motif_in = np.concatenate([hi, hj], axis=-1)
        mz1 = np.tanh(motif_in @ g.w_motif1.T + g.b_motif1[None, None, :])
        motifs = np.tanh(mz1 @ g.w_motif2.T + g.b_motif2[None, None, :])
        return topo, {
            "pi": motifs[..., 0] * 1.5,
            "eta_scale": 0.5 * (1.0 + motifs[..., 1]),
            "abcd": motifs[..., 2:6] * 2.0,
            "node_embeddings": h_node,
        }
