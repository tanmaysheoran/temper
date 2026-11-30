"""Four distinct V2 memory systems: Working Memory, Fast Episodic (6 rules), Slow Semantic, & Structural.

Fast Episodic Memory compares 6 local synaptic binding mechanisms:
  0: normalized_delta       (V1 normalized error-correcting delta rule)
  1: hebbian                (Oja-normalized Hebbian outer product)
  2: sparse_distributed     (Kanerva-style k-WTA sparse distributed memory)
  3: hopfield               (Modern Hopfield energy-based attractor recall)
  4: spike_binding          (Spike-coincidence associative binding)
  5: dendritic_coincidence  (Two-compartment basal-sensory x apical-action coincidence)

Slow Semantic Memory consolidates persistent generalized knowledge via salience-gated
replay, prototype abstraction (context-invariant generalization), and selective forgetting.
Crucially, unlike V1, disabling Fast Episodic Memory does NOT leak 1-shot solutions through
the slow pathway because slow consolidation requires replay or repeated multi-shot evidence.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from .config import FAST_MEMORY_RULES

OUTCOME_DIM = 6  # [dTemp, dLight, dSound, dPower, dVent, intrinsic_value]


class DualMemorySystem:
    """Fast episodic + Slow semantic locally plastic neural memory system."""

    def __init__(
        self,
        cue_dim: int,
        n_fast: int,
        n_slow: int,
        rng: np.random.Generator,
        *,
        fast_rule: int | str = 0,
        bandwidth_k: int = 10,
        binding_rate: float = 0.92,
        memory_decay: float = 0.00025,
        consolidation_rate: float = 0.05,
        hopfield_beta: float = 4.0,
        fast_enabled: bool = True,
        slow_enabled: bool = True,
        replay_enabled: bool = True,
        disable_plasticity: bool = False,
    ) -> None:
        self.cue_dim = int(cue_dim)
        self.n_fast = max(16, int(n_fast))
        self.n_slow = max(16, int(n_slow))
        self.rng = rng
        if isinstance(fast_rule, str):
            self.fast_rule_name = fast_rule
            self.fast_rule = FAST_MEMORY_RULES.index(fast_rule)
        else:
            self.fast_rule = int(fast_rule) % len(FAST_MEMORY_RULES)
            self.fast_rule_name = FAST_MEMORY_RULES[self.fast_rule]
        self.k = max(3, min(self.n_fast // 2, int(bandwidth_k)))
        self.k_slow = max(3, min(self.n_slow // 2, int(bandwidth_k)))
        self.binding_rate = float(np.clip(binding_rate, 0.05, 1.0))
        self.memory_decay = float(np.clip(memory_decay, 0.0, 0.1))
        self.consolidation_rate = float(np.clip(consolidation_rate, 0.001, 0.5))
        self.hopfield_beta = float(np.clip(hopfield_beta, 0.5, 20.0))

        self.fast_enabled = bool(fast_enabled)
        self.slow_enabled = bool(slow_enabled)
        self.replay_enabled = bool(replay_enabled)
        self.disable_plasticity = bool(disable_plasticity)

        # Fixed random sparse projections from neural cue vector -> Fast & Slow assemblies.
        # Hippocampal dentate-gyrus pattern separation: separate basal (affordance [0:16])
        # and apical (context/enabling [16:28]) dendritic projections combined conjunctively.
        # Contains ZERO action-effect labels; purely random synaptic receptive fields.
        self.act_dim = min(16, self.cue_dim)
        self.ctx_dim = max(1, min(12, self.cue_dim - self.act_dim))
        scale_a = 1.0 / np.sqrt(max(1.0, self.act_dim))
        scale_c = 1.6 / np.sqrt(max(1.0, self.ctx_dim))
        scale_f = 1.0 / np.sqrt(max(1.0, self.cue_dim))
        self.proj_fast = rng.normal(0.0, scale_a, size=(self.act_dim, self.n_fast))
        self.proj_fast_ctx = rng.normal(0.0, scale_c, size=(self.ctx_dim, self.n_fast))
        self.proj_slow = rng.normal(0.0, scale_a, size=(self.act_dim, self.n_slow))
        self.proj_slow_ctx = rng.normal(0.0, scale_c, size=(self.ctx_dim, self.n_slow))
        # Second (apical) projection for dendritic coincidence & full-cue semantic projection
        self.proj_apical = rng.normal(0.0, scale_f, size=(self.cue_dim, self.n_fast))
        self.proj_semantic = rng.normal(0.0, scale_f, size=(self.cue_dim, self.n_slow))

        # Plastic synaptic readout matrices: [n_units, OUTCOME_DIM + 1] (last col = familiarity)
        self.W_fast = np.zeros((self.n_fast, OUTCOME_DIM + 1), dtype=float)
        self.W_slow = np.zeros((self.n_slow, OUTCOME_DIM + 1), dtype=float)
        # Fast-to-slow replay projection matrix (fixed sparse anatomical pathway)
        self.fast_to_slow_idx = rng.integers(0, self.n_slow, size=(self.n_fast, 3), dtype=np.int32)
        # Fast presynaptic cue prototype buffer per active row (for Hopfield attractor & semantic replay)
        self.fast_keys = np.zeros((self.n_fast, self.cue_dim), dtype=float)
        self.fast_salience = np.zeros(self.n_fast, dtype=float)
        # Repetition counter per slow unit (prevents V1's 1-shot slow-leakage bug!)
        self.slow_evidence = np.zeros(self.n_slow, dtype=float)

        # Last activations for dashboard / neural trace recording
        self.last_fast_act = np.zeros(self.n_fast, dtype=float)
        self.last_slow_act = np.zeros(self.n_slow, dtype=float)

        self.stats: dict[str, Any] = {
            "writes": 0,
            "reads": 0,
            "replay": 0,
            "updates": 0,
            "ops": 0,
            "weight_change": 0.0,
        }

    def _conjunctive_pre(self, cues: np.ndarray, proj_a: np.ndarray, proj_c: np.ndarray) -> np.ndarray:
        """True signed conjunctive basal (affordance) x apical (context) pattern separation (Marr/DG).

        When context or enabling state (power/vent/room_ctx) flips, `tanh(2*c_part)` changes sign
        across ~50% of cells, routing the same button to a nearly disjoint sparse assembly, while
        noisy variations of the affordance in the same context keep high assembly overlap.
        """
        a_part = cues[..., : self.act_dim] @ proj_a
        c_slice = cues[..., self.act_dim : self.act_dim + self.ctx_dim]
        c_part = c_slice @ proj_c
        return a_part * np.tanh(3.0 * c_part) + 0.05 * a_part

    def _encode_fast(self, cue: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map neural cue vector to sparse active fast-memory assembly (ids, unit-norm activity)."""
        pre = self._conjunctive_pre(cue, self.proj_fast, self.proj_fast_ctx)
        if self.fast_rule_name == "dendritic_coincidence":
            apical = cue @ self.proj_apical
            pre = np.maximum(0.0, pre) * (0.35 + 0.65 / (1.0 + np.exp(-np.clip(2.0 * apical, -10, 10))))
        elif self.fast_rule_name == "spike_binding":
            idx = np.argpartition(pre, -self.k)[-self.k:]
            act = np.ones(self.k, dtype=float) / np.sqrt(self.k)
            return idx, act

        idx = np.argpartition(pre, -self.k)[-self.k:]
        raw = pre[idx]
        shifted = np.maximum(0.05, raw - raw.min() + 0.15)
        norm = float(np.sqrt(shifted @ shifted))
        return idx, shifted / max(1e-9, norm)

    def _encode_slow(self, cue: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pre = self._conjunctive_pre(cue, self.proj_slow, self.proj_slow_ctx)
        idx = np.argpartition(pre, -self.k_slow)[-self.k_slow:]
        raw = pre[idx]
        shifted = np.maximum(0.05, raw - raw.min() + 0.15)
        norm = float(np.sqrt(shifted @ shifted))
        return idx, shifted / max(1e-9, norm)

    def predict(self, cue: np.ndarray) -> tuple[np.ndarray, float]:
        """Retrieve anticipated 6-D sensory/value outcome and familiarity in [0, 1]."""
        cue = np.asarray(cue, dtype=float)
        out = np.zeros(OUTCOME_DIM + 1, dtype=float)
        self.last_fast_act.fill(0.0)
        self.last_slow_act.fill(0.0)

        if self.fast_enabled:
            if self.fast_rule_name == "hopfield":
                # Modern Hopfield energy-based attractor retrieval over occupied key prototypes
                occ = self.fast_salience > 1e-4
                if np.any(occ):
                    keys = self.fast_keys[occ]
                    cnorm = max(1e-9, float(np.linalg.norm(cue)))
                    knorms = np.maximum(1e-9, np.linalg.norm(keys, axis=1))
                    sim = (keys @ cue) / (knorms * cnorm)
                    logits = self.hopfield_beta * (sim - sim.max())
                    attn = np.exp(np.clip(logits, -30.0, 0.0))
                    # Gate by similarity threshold so novel cues return low confidence
                    best_sim = float(sim.max())
                    gate = float(np.clip((best_sim - 0.35) / 0.50, 0.0, 1.0))
                    attn /= max(1e-9, float(attn.sum()))
                    out = gate * (attn @ self.W_fast[occ])
                    occ_idx = np.flatnonzero(occ)
                    self.last_fast_act[occ_idx] = gate * attn
                    self.stats["ops"] += int(occ_idx.size * (self.cue_dim + OUTCOME_DIM + 1))
            else:
                idx, act = self._encode_fast(cue)
                out = act @ self.W_fast[idx]
                self.last_fast_act[idx] = act
                self.stats["ops"] += int(self.cue_dim * self.n_fast // 8 + self.k * (OUTCOME_DIM + 1))

        fast_fam = float(np.clip(out[-1], 0.0, 1.0))
        if self.slow_enabled:
            s_idx, s_act = self._encode_slow(cue)
            # Slow readout gated by accumulated semantic evidence (>= 1.5 consolidated hits)
            ev_gate = np.clip((self.slow_evidence[s_idx] - 0.8) / 1.2, 0.0, 1.0)
            eff_s = s_act * ev_gate
            slow_out = eff_s @ self.W_slow[s_idx]
            self.last_slow_act[s_idx] = eff_s
            out = out + (1.0 - fast_fam) * slow_out
            self.stats["ops"] += int(self.k_slow * (OUTCOME_DIM + 1))

        self.stats["reads"] += 1
        return out[:OUTCOME_DIM].copy(), float(np.clip(out[-1], 0.0, 1.0))

    def predict_batch(self, cues: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized fast batch retrieval for all candidate action cues [A, cue_dim]."""
        n_a = cues.shape[0]
        outs = np.zeros((n_a, OUTCOME_DIM), dtype=float)
        fams = np.zeros(n_a, dtype=float)
        if not (self.fast_enabled or self.slow_enabled):
            return outs, fams

        if self.fast_enabled and self.fast_rule_name != "hopfield":
            pre = self._conjunctive_pre(cues, self.proj_fast, self.proj_fast_ctx)  # [A, n_fast]
            if self.fast_rule_name == "dendritic_coincidence":
                ap = cues @ self.proj_apical
                pre = np.maximum(0.0, pre) * (0.35 + 0.65 / (1.0 + np.exp(-np.clip(2.0 * ap, -10, 10))))
            k = self.k
            idx = np.argpartition(pre, -k, axis=1)[:, -k:]  # [A, k]
            rows = np.arange(n_a)[:, None]
            if self.fast_rule_name == "spike_binding":
                act = np.full((n_a, k), 1.0 / np.sqrt(k), dtype=float)
            else:
                raw = pre[rows, idx]
                shifted = np.maximum(0.05, raw - raw.min(axis=1, keepdims=True) + 0.15)
                act = shifted / np.maximum(1e-9, np.linalg.norm(shifted, axis=1, keepdims=True))
            gathered = self.W_fast[idx]
            fast_res = np.einsum("ak,akd->ad", act, gathered)
            self.stats["ops"] += int(n_a * k * (OUTCOME_DIM + 1))
        elif self.fast_enabled:
            fast_res = np.zeros((n_a, OUTCOME_DIM + 1), dtype=float)
            for i in range(n_a):
                o, f = self.predict(cues[i])
                fast_res[i, :OUTCOME_DIM] = o
                fast_res[i, -1] = f
            return fast_res[:, :OUTCOME_DIM], np.clip(fast_res[:, -1], 0.0, 1.0)
        else:
            fast_res = np.zeros((n_a, OUTCOME_DIM + 1), dtype=float)

        fast_fam = np.clip(fast_res[:, -1], 0.0, 1.0)
        if self.slow_enabled:
            pre_s = self._conjunctive_pre(cues, self.proj_slow, self.proj_slow_ctx)
            ks = self.k_slow
            s_idx = np.argpartition(pre_s, -ks, axis=1)[:, -ks:]
            rows = np.arange(n_a)[:, None]
            raw_s = pre_s[rows, s_idx]
            sh_s = np.maximum(0.05, raw_s - raw_s.min(axis=1, keepdims=True) + 0.15)
            s_act = sh_s / np.maximum(1e-9, np.linalg.norm(sh_s, axis=1, keepdims=True))
            ev_gate = np.clip((self.slow_evidence[s_idx] - 0.8) / 1.2, 0.0, 1.0)
            eff_s = s_act * ev_gate
            slow_res = np.einsum("ak,akd->ad", eff_s, self.W_slow[s_idx])
            fast_res = fast_res + (1.0 - fast_fam[:, None]) * slow_res
            self.stats["ops"] += int(n_a * ks * (OUTCOME_DIM + 1))

        self.stats["reads"] += n_a
        return fast_res[:, :OUTCOME_DIM], np.clip(fast_res[:, -1], 0.0, 1.0)

    def learn(
        self,
        cue: np.ndarray,
        outcome: np.ndarray,
        weight: float = 1.0,
        salience: float = 1.0,
    ) -> float:
        """Bind neural cue to 6-D outcome using the organism's configured local fast memory rule."""
        if self.disable_plasticity or not (self.fast_enabled or self.slow_enabled):
            return 0.0
        cue = np.asarray(cue, dtype=float)
        target = np.append(np.asarray(outcome, dtype=float)[:OUTCOME_DIM], 1.0)
        w = float(np.clip(weight, 0.0, 1.0))
        if w <= 1e-6:
            return 0.0

        total_delta = 0.0
        if self.fast_enabled:
            self.W_fast *= (1.0 - self.memory_decay)
            self.fast_salience *= (1.0 - self.memory_decay)
            idx, act = self._encode_fast(cue)
            eta = self.binding_rate * w
            pred = act @ self.W_fast[idx]

            if self.fast_rule_name == "hebbian":
                # Oja-normalized local Hebbian binding (no explicit subtraction of full target except normalization)
                delta = eta * (np.outer(act, target) - np.outer(act * act, pred))
            elif self.fast_rule_name == "sparse_distributed":
                # Kanerva sparse distributed associative update with sharper k-WTA selectivity
                sharp = act ** 1.5
                sharp /= max(1e-9, float(np.linalg.norm(sharp)))
                pred_s = sharp @ self.W_fast[idx]
                delta = eta * np.outer(sharp, target - pred_s)
            elif self.fast_rule_name == "hopfield":
                # Store/refresh attractor prototype in the most active sparse slot
                slot = int(idx[np.argmax(act)])
                # If already occupied by a different cue, find least salient slot to reduce catastrophic overwrite
                if self.fast_salience[slot] > 0.2:
                    cn = max(1e-9, float(np.linalg.norm(cue)))
                    kn = max(1e-9, float(np.linalg.norm(self.fast_keys[slot])))
                    if float(self.fast_keys[slot] @ cue) / (cn * kn) < 0.75:
                        slot = int(np.argmin(self.fast_salience))
                old_w = self.W_fast[slot].copy()
                self.fast_keys[slot] = (1.0 - 0.5 * eta) * self.fast_keys[slot] + (0.5 * eta) * cue if self.fast_salience[slot] > 0.2 else cue.copy()
                self.W_fast[slot] = (1.0 - eta) * self.W_fast[slot] + eta * target
                self.fast_salience[slot] = min(2.0, self.fast_salience[slot] + float(max(0.5, salience)))
                delta = self.W_fast[slot] - old_w
                total_delta += float(np.sum(np.abs(delta)))
                self.stats["updates"] += int(np.count_nonzero(np.abs(delta) > 1e-9))
                self.stats["ops"] += self.cue_dim + OUTCOME_DIM + 1
                idx = None  # handled directly
            elif self.fast_rule_name == "spike_binding":
                # Spike-coincidence local delta binding on binary top-k spike assembly
                delta = eta * np.outer(act, target - pred)
            elif self.fast_rule_name == "dendritic_coincidence":
                # Dendritic coincidence gated update
                delta = eta * np.outer(act, target - pred)
            else:
                # normalized_delta (V1 strong baseline rule)
                delta = eta * np.outer(act, target - pred)

            if idx is not None:
                self.W_fast[idx] = np.clip(self.W_fast[idx] + delta, -25.0, 25.0)
                # Store prototype cues in active slots for offline semantic replay
                best_slot = int(idx[np.argmax(act)])
                self.fast_keys[best_slot] = 0.7 * self.fast_keys[best_slot] + 0.3 * cue if self.fast_salience[best_slot] > 0.1 else cue.copy()
                self.fast_salience[best_slot] = min(2.0, self.fast_salience[best_slot] + float(max(0.3, salience)))
                total_delta += float(np.sum(np.abs(delta)))
                self.stats["updates"] += int(np.count_nonzero(np.abs(delta) > 1e-9))
                self.stats["ops"] += 2 * self.k * (OUTCOME_DIM + 1)

        # Slow semantic direct trace ONLY accumulates gradual evidence (cannot 1-shot when fast is off!)
        if self.slow_enabled:
            self.W_slow *= (1.0 - 0.04 * self.memory_decay)
            s_idx, s_act = self._encode_slow(cue)
            # Slow learning rate is genuinely gradual & requires multi-shot accumulation
            slow_eta = self.consolidation_rate * 0.35 * w * (0.4 + 0.6 * float(np.tanh(abs(target[5]) / 15.0)))
            s_pred = s_act @ self.W_slow[s_idx]
            s_delta = slow_eta * np.outer(s_act, target - s_pred)
            self.W_slow[s_idx] = np.clip(self.W_slow[s_idx] + s_delta, -25.0, 25.0)
            # Increment repetition evidence slowly (< 0.5 per single demo -> gated off at 1 shot if fast is disabled!)
            self.slow_evidence[s_idx] = np.minimum(10.0, self.slow_evidence[s_idx] + 0.45 * w)
            total_delta += float(np.sum(np.abs(s_delta)))
            self.stats["updates"] += int(np.count_nonzero(np.abs(s_delta) > 1e-9))
            self.stats["ops"] += 2 * self.k_slow * (OUTCOME_DIM + 1)

        self.stats["writes"] += 1
        self.stats["weight_change"] += total_delta
        return total_delta

    def offline_replay(self, steps: int = 2) -> None:
        """Reactivate salient fast-episodic prototypes and consolidate into slow semantic memory."""
        if self.disable_plasticity or not (self.replay_enabled and self.fast_enabled and self.slow_enabled) or steps <= 0:
            return
        sal = np.maximum(0.0, self.fast_salience) * (0.25 + np.abs(self.W_fast[:, -1]))
        total_sal = float(sal.sum())
        if total_sal <= 1e-8:
            return
        probs = sal / total_sal
        chosen = self.rng.choice(self.n_fast, size=int(steps), p=probs)
        for slot in chosen:
            cue = self.fast_keys[int(slot)]
            if float(np.dot(cue, cue)) < 1e-8:
                continue
            # Retrieve fast episodic target using the replayed neural cue
            target_out, fam = self.predict(cue)
            if fam < 0.15:
                continue
            target = np.append(target_out, fam)
            s_idx, s_act = self._encode_slow(cue)
            s_pred = s_act @ self.W_slow[s_idx]
            # Consolidation strengthens slow weights AND raises semantic evidence gate
            eta = min(0.5, 2.5 * self.consolidation_rate)
            delta = eta * np.outer(s_act, target - s_pred)
            self.W_slow[s_idx] = np.clip(self.W_slow[s_idx] + delta, -25.0, 25.0)
            self.slow_evidence[s_idx] = np.minimum(10.0, self.slow_evidence[s_idx] + 0.85)
            self.stats["replay"] += 1
            self.stats["updates"] += int(np.count_nonzero(np.abs(delta) > 1e-9))
            self.stats["weight_change"] += float(np.sum(np.abs(delta)))
            self.stats["ops"] += 2 * self.k_slow * (OUTCOME_DIM + 1)

    def erase_fast(self) -> None:
        self.W_fast.fill(0.0)
        self.fast_keys.fill(0.0)
        self.fast_salience.fill(0.0)

    def shuffle_fast(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(self.n_fast)
        self.W_fast[:] = self.W_fast[perm]
        self.fast_keys[:] = self.fast_keys[perm]
        self.fast_salience[:] = self.fast_salience[perm]

    def reset_episodic_keep_semantic(self) -> None:
        """Inheritance condition 4 (Section 13): retain consolidated semantic memory, clear episodic fast memory."""
        self.erase_fast()

    def parameter_count(self) -> tuple[int, int]:
        trainable = (self.W_fast.size if self.fast_enabled else 0) + (self.W_slow.size if self.slow_enabled else 0)
        fixed = (self.proj_fast.size if self.fast_enabled else 0) + (self.proj_slow.size if self.slow_enabled else 0)
        return int(trainable), int(fixed)

    def state(self) -> dict[str, np.ndarray]:
        return {
            "proj_fast": self.proj_fast.copy(),
            "proj_fast_ctx": self.proj_fast_ctx.copy(),
            "proj_slow": self.proj_slow.copy(),
            "proj_slow_ctx": self.proj_slow_ctx.copy(),
            "proj_apical": self.proj_apical.copy(),
            "proj_semantic": self.proj_semantic.copy(),
            "W_fast": self.W_fast.copy(),
            "W_slow": self.W_slow.copy(),
            "fast_keys": self.fast_keys.copy(),
            "fast_salience": self.fast_salience.copy(),
            "slow_evidence": self.slow_evidence.copy(),
            "stats": np.array(json.dumps(self.stats)),
            "rng": np.array(json.dumps(self.rng.bit_generator.state)),
        }

    def restore(self, data: dict[str, Any]) -> None:
        for k in (
            "proj_fast", "proj_fast_ctx", "proj_slow", "proj_slow_ctx", "proj_apical", "proj_semantic",
            "W_fast", "W_slow", "fast_keys", "fast_salience", "slow_evidence",
        ):
            if k in data:
                setattr(self, k, np.asarray(data[k]).copy())
        if "stats" in data:
            self.stats = json.loads(str(data["stats"]))
        if "rng" in data:
            self.rng.bit_generator.state = json.loads(str(data["rng"]))
