"""All 18 NeuroGenesis V2 baselines for fair cold-start and extended-learning comparison (Section 16)."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..baselines import make_agent as make_v1_agent
from ..model import DEFAULT_GENOME as V1_DEFAULT_GENOME
from .config import DEFAULT_GENOME_V2, sanitize_genome_v2
from .memory import OUTCOME_DIM
from .organism import CONTEXT_DIM, CUE_DIM, FEAT_DIM, NeuralOrganismV2, _default_action_features


ALL_V2_BASELINES = (
    "random",
    "oracle",
    "v1_evolved",
    "v1_unevolved",
    "dictionary_mem",
    "knn_mem",
    "vector_sim_mem",
    "linear_assoc_mem",
    "hopfield_mem",
    "tabular_rl",
    "online_grad_ann",
    "recurrent_ann",
    "mem_augmented_ann",
    "pure_snn",
    "snn_stdp",
    "snn_rstdp",
    "snn_fast_mem",
    "v2_neural_native",
)


def _extract_obs(obs: Any, n_actions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(obs, dict):
        s = np.asarray(obs["state"], dtype=float)
        if s.size == 4:
            s = np.append(s, 1.0)
        ctx = np.asarray(obs.get("context", np.zeros(CONTEXT_DIM)), dtype=float)[:CONTEXT_DIM]
        af = obs.get("action_features")
        af = _default_action_features(n_actions) if af is None else np.asarray(af, dtype=float)
        return s[:5].copy(), ctx.copy(), af.copy()
    arr = np.asarray(obs, dtype=float).ravel()
    if arr.size == 4:
        arr = np.append(arr, 1.0)
    return arr[:5].copy(), np.zeros(CONTEXT_DIM, dtype=float), _default_action_features(n_actions)


class V1Adapter:
    """Adapter running immutable V1 Hybrid agents on V2 structured observations."""

    def __init__(self, model_name: str, genome: dict[str, Any], seed: int, n_actions: int = 5) -> None:
        self.name = model_name
        self.n_actions = int(n_actions)
        self.inner = make_v1_agent(model_name, genome, seed, n=n_actions)
        self.last_event: dict[str, Any] = {}

    def reset_episode(self) -> None:
        self.inner.reset_episode()

    def choose(self, obs: Any) -> int:
        s5, _, _ = _extract_obs(obs, self.n_actions)
        a = int(self.inner.choose(s5[:4].copy()))
        self.last_event = dict(getattr(self.inner, "last_event", {}))
        return a

    def observe(self, before: Any, action: int, after: Any, reward: float) -> None:
        b5, _, _ = _extract_obs(before, self.n_actions)
        a5, _, _ = _extract_obs(after, self.n_actions)
        self.inner.observe(b5[:4].copy(), int(action), a5[:4].copy(), float(reward))
        self.last_event = dict(getattr(self.inner, "last_event", {}))

    def predict(self, obs: Any, action: int) -> tuple[np.ndarray, float]:
        s5, _, _ = _extract_obs(obs, self.n_actions)
        v, conf = self.inner.predict(s5[:4].copy(), int(action))
        out = np.zeros(OUTCOME_DIM, dtype=float)
        out[:4] = v[:4]
        out[5] = v[4]
        return out, float(conf)

    def observe_instruction(self, obs: Any, action: int, grounded: np.ndarray) -> None:
        s5, _, _ = _extract_obs(obs, self.n_actions)
        g5 = np.array([grounded[0], grounded[1], grounded[2], grounded[3], grounded[5] if len(grounded) > 5 else 0.0])
        self.inner.instruction(s5[:4].copy(), int(action), g5)

    def resource_stats(self) -> dict[str, Any]:
        c = self.inner.circuit
        m = self.inner.memory
        return {
            "total_units": int(c.n + m.capacity),
            "spiking_neurons": int(c.n),
            "continuous_units": 0,
            "memory_units": int(m.capacity),
            "trainable_parameters": int(len(c.pre) + m.fast_weights.size + m.slow_weights.size + self.inner.q.size),
            "spikes": int(c.stats.get("spikes", 0)),
            "ops": int(c.stats.get("ops", 0) + m.stats.get("ops", 0)),
            "updates": int(c.stats.get("updates", 0) + m.stats.get("updates", 0)),
            "rewires": int(c.stats.get("rewires", 0)),
        }


class ClassicalBaseline:
    """Random, Privileged Oracle, Associative Memory baselines (Dict/kNN/VectorSim/Linear/Hopfield),
    and Gradient/RL baselines (Tabular Q, Online MLP ANN, Recurrent Elman ANN, Memory-Augmented ANN).
    """

    def __init__(self, name: str, seed: int, n_actions: int = 5, mapping: np.ndarray | None = None) -> None:
        self.name = name
        self.seed = int(seed)
        self.n_actions = int(n_actions)
        self.rng = np.random.default_rng(self.seed)
        self.oracle_map = np.asarray(mapping, dtype=int) if mapping is not None else np.arange(max(4, n_actions - 1))
        self.last_event: dict[str, Any] = {}
        self.stats = {"ops": 0, "updates": 0, "spikes": 0, "weight_change": 0.0, "rewires": 0}

        # Associative memory stores
        self.dict_mem: dict[tuple, np.ndarray] = {}
        self.vec_keys: list[np.ndarray] = []
        self.vec_vals: list[np.ndarray] = []
        self.W_lin = np.zeros((CUE_DIM, OUTCOME_DIM + 1), dtype=float)

        # RL / Gradient ANN parameters
        self.q_table = np.zeros((9, 3, 2 ** min(5, n_actions - 1), n_actions), dtype=float) if name == "tabular_rl" else np.empty(0)
        d_in = 6 + n_actions
        h_dim = 24
        self.W1 = self.rng.normal(0.0, 0.16, size=(d_in, h_dim)) if name in ("online_grad_ann", "recurrent_ann", "mem_augmented_ann") else np.empty((0, 0))
        self.Wh = self.rng.normal(0.0, 0.12, size=(h_dim, h_dim)) if name == "recurrent_ann" else np.empty((0, 0))
        self.W2 = self.rng.normal(0.0, 0.12, size=(h_dim + 1, n_actions)) if name in ("online_grad_ann", "recurrent_ann", "mem_augmented_ann") else np.empty((0, 0))
        # Differentiable key-value slots for mem_augmented_ann
        self.mem_K = self.rng.normal(0.0, 0.1, size=(16, d_in)) if name == "mem_augmented_ann" else np.empty((0, 0))
        self.mem_V = np.zeros((16, n_actions), dtype=float) if name == "mem_augmented_ann" else np.empty((0, 0))
        self.mem_ptr = 0
        self.reset_episode()

    def reset_episode(self) -> None:
        self.parity = np.zeros(self.n_actions, dtype=float)
        self.slope = 0.0
        self.integral = 0.0
        self.hidden = np.zeros(24, dtype=float)
        self.pending_queue: list[tuple[int, np.ndarray, float, float, int]] = []

    def _cue(self, s5: np.ndarray, ctx: np.ndarray, af: np.ndarray, a: int) -> np.ndarray:
        cue = np.zeros(CUE_DIM, dtype=float)
        cue[:FEAT_DIM] = 1.35 * af[a]
        cue[16:24] = 1.15 * ctx
        cue[24] = 1.25 * (2.0 * s5[3] - 1.0)
        cue[25] = 1.25 * (2.0 * s5[4] - 1.0)
        cue[28] = 0.15 * float(np.tanh((s5[0] - 24.0) / 14.0))
        cue[30] = 0.5
        return cue

    def predict(self, obs: Any, action: int) -> tuple[np.ndarray, float]:
        s5, ctx, af = _extract_obs(obs, self.n_actions)
        a = int(action)
        cue = self._cue(s5, ctx, af, a)

        if self.name == "dictionary_mem":
            key = (a, int(s5[3] >= 0.5), int(s5[4] >= 0.5), tuple(np.round(ctx[:4], 1)))
            self.stats["ops"] += 1
            if key in self.dict_mem:
                return self.dict_mem[key].copy(), 1.0
            return np.zeros(OUTCOME_DIM), 0.0

        if self.name in ("knn_mem", "vector_sim_mem", "hopfield_mem"):
            if not self.vec_keys:
                return np.zeros(OUTCOME_DIM), 0.0
            K = np.stack(self.vec_keys)
            V = np.stack(self.vec_vals)
            cn = max(1e-9, float(np.linalg.norm(cue)))
            kn = np.maximum(1e-9, np.linalg.norm(K, axis=1))
            sims = (K @ cue) / (kn * cn)
            self.stats["ops"] += K.size + V.size
            if self.name == "knn_mem":
                top = np.argsort(sims)[-3:]
                w = np.maximum(0.0, sims[top] - 0.45)
                if w.sum() <= 1e-6:
                    return np.zeros(OUTCOME_DIM), 0.0
                return (w[:, None] * V[top]).sum(axis=0) / w.sum(), float(np.clip((sims[top[-1]] - 0.45) / 0.45, 0.0, 1.0))
            if self.name == "vector_sim_mem":
                # RBF/cosine kernel similarity memory
                w = np.exp(-3.5 * (1.0 - np.clip(sims, -1.0, 1.0)))
                best = float(sims.max())
                gate = float(np.clip((best - 0.40) / 0.45, 0.0, 1.0))
                return gate * ((w[:, None] * V).sum(axis=0) / max(1e-9, w.sum())), gate
            # hopfield_mem: modern Hopfield softmax retrieval
            logits = 6.0 * (sims - sims.max())
            attn = np.exp(np.clip(logits, -30.0, 0.0))
            attn /= max(1e-9, attn.sum())
            gate = float(np.clip((float(sims.max()) - 0.38) / 0.48, 0.0, 1.0))
            return gate * (attn @ V), gate

        if self.name == "linear_assoc_mem":
            cn = max(1e-9, float(np.linalg.norm(cue)))
            u = cue / cn
            out = u @ self.W_lin
            self.stats["ops"] += self.W_lin.size
            return out[:OUTCOME_DIM].copy(), float(np.clip(out[-1], 0.0, 1.0))

        return np.zeros(OUTCOME_DIM), 0.0

    def _learn_assoc(self, s5: np.ndarray, ctx: np.ndarray, af: np.ndarray, a: int, outcome: np.ndarray, weight: float = 1.0) -> None:
        cue = self._cue(s5, ctx, af, a)
        if self.name == "dictionary_mem":
            key = (a, int(s5[3] >= 0.5), int(s5[4] >= 0.5), tuple(np.round(ctx[:4], 1)))
            old = self.dict_mem.get(key, np.zeros(OUTCOME_DIM))
            self.dict_mem[key] = (1.0 - weight) * old + weight * outcome[:OUTCOME_DIM]
            self.stats["updates"] += OUTCOME_DIM
        elif self.name in ("knn_mem", "vector_sim_mem", "hopfield_mem"):
            self.vec_keys.append(cue.copy())
            self.vec_vals.append(outcome[:OUTCOME_DIM].copy())
            if len(self.vec_keys) > 512:
                self.vec_keys.pop(0)
                self.vec_vals.pop(0)
            self.stats["updates"] += CUE_DIM + OUTCOME_DIM
        elif self.name == "linear_assoc_mem":
            u = cue / max(1e-9, float(np.linalg.norm(cue)))
            target = np.append(outcome[:OUTCOME_DIM], 1.0)
            delta = (0.85 * weight) * np.outer(u, target - u @ self.W_lin)
            self.W_lin = np.clip(self.W_lin + delta, -20.0, 20.0)
            self.stats["updates"] += self.W_lin.size
            self.stats["ops"] += 2 * self.W_lin.size

    def _rl_features(self, s5: np.ndarray) -> np.ndarray:
        return np.r_[np.clip((s5[0] - 24.0) / 16.0, -3.0, 3.0), np.tanh(self.slope), s5[1:5], self.parity[: self.n_actions]]

    def _q_forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.name == "recurrent_ann":
            h = np.tanh(x @ self.W1 + self.hidden @ self.Wh)
            self.stats["ops"] += self.W1.size + self.Wh.size + self.W2.size
            h_b = np.r_[h, 1.0]
            return h, h_b @ self.W2
        h = np.tanh(x @ self.W1)
        h_b = np.r_[h, 1.0]
        q = h_b @ self.W2
        self.stats["ops"] += self.W1.size + self.W2.size
        if self.name == "mem_augmented_ann":
            xn = max(1e-9, float(np.linalg.norm(x)))
            kn = np.maximum(1e-9, np.linalg.norm(self.mem_K, axis=1))
            sim = (self.mem_K @ x) / (kn * xn)
            w = np.exp(np.clip(4.0 * (sim - sim.max()), -20.0, 0.0))
            w /= max(1e-9, w.sum())
            q = q + 0.5 * (w @ self.mem_V)
            self.stats["ops"] += self.mem_K.size + self.mem_V.size
        return h, q

    def choose(self, obs: Any) -> int:
        s5, ctx, af = _extract_obs(obs, self.n_actions)
        if self.name == "random":
            return int(self.rng.integers(self.n_actions))

        if self.name == "oracle":
            if s5[3] < 0.5 and np.any(self.oracle_map == 4):
                return int(np.flatnonzero(self.oracle_map == 4)[0]) + 1
            if s5[4] < 0.5 and np.any(self.oracle_map == 5):
                return int(np.flatnonzero(self.oracle_map == 5)[0]) + 1
            ac = int(np.flatnonzero(self.oracle_map == 0)[0]) + 1
            ht = int(np.flatnonzero(self.oracle_map == 1)[0]) + 1
            pred_t = s5[0] + 0.85 * self.slope
            if self.parity[ht]:
                return ht if pred_t >= 23.8 else 0
            if self.parity[ac]:
                return ac if pred_t <= 24.35 else 0
            if pred_t >= 24.65 or s5[0] >= 24.55:
                return ac
            return ht if (pred_t <= 23.25 or s5[0] <= 23.3) else 0

        if self.name in ("dictionary_mem", "knn_mem", "vector_sim_mem", "linear_assoc_mem", "hopfield_mem"):
            recalled = [self.predict(obs, a) for a in range(self.n_actions)]
            delta = np.array([v[0] for v, _ in recalled])
            conf = np.array([c for _, c in recalled])
            imp = np.where(self.parity > 0, -delta, delta)
            imp[0] = 0.0
            fc = s5[0] + 1.25 * (self.slope + imp)
            sc = -np.abs(fc - 24.0 + self.integral)
            sc[1:] -= 0.12
            # 2-step rollout for enabling bits (fair comparison with V1/V2)
            for a in range(1, self.n_actions):
                v, c = recalled[a]
                if c > 0.25 and np.max(np.abs(v[3:5])) > 0.35:
                    s_nxt = s5.copy()
                    s_nxt[1:5] = np.clip(s5[1:5] + (1.0 - 2.0 * self.parity[a]) * v[1:5], 0.0, 1.0)
                    o_nxt = {"state": s_nxt, "context": ctx, "action_features": af}
                    best2 = -1e9
                    for b in range(1, self.n_actions):
                        if b == a:
                            continue
                        v2, c2 = self.predict(o_nxt, b)
                        if c2 > 0.25:
                            s2 = -abs(s5[0] + 1.25 * (self.slope + imp[a] + v2[0]) - 24.0 + self.integral) - 0.20
                            best2 = max(best2, s2)
                    if best2 > sc[a]:
                        sc[a] = best2
            urg = min(1.0, max(0.0, abs(s5[0] - 24.0) - 0.65) / 4.35)
            sc[1:] += urg * 1.15 * (1.0 - np.clip(conf[1:], 0.0, 1.0))
            sc += self.rng.uniform(0.0, 0.04, self.n_actions)
            return int(np.argmax(sc))

        if self.name == "tabular_rl":
            if self.rng.random() < 0.12:
                return int(self.rng.integers(self.n_actions))
            key = self._tab_key(s5)
            return int(np.argmax(self.q_table[key] + self.rng.uniform(0, 1e-6, self.n_actions)))

        # Gradient ANNs (online_grad_ann, recurrent_ann, mem_augmented_ann)
        x = self._rl_features(s5)
        h, q = self._q_forward(x)
        if self.name == "recurrent_ann":
            self.hidden = h
        if self.rng.random() < 0.12:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(q + self.rng.uniform(0, 1e-6, self.n_actions)))

    def _tab_key(self, s5: np.ndarray) -> tuple[int, int, int]:
        n_bits = min(5, self.n_actions - 1)
        p_idx = int(self.parity[1 : 1 + n_bits] @ (2 ** np.arange(n_bits)))
        return (
            int(np.digitize(s5[0], [18, 21, 23, 24, 25, 27, 32, 40])),
            int(np.digitize(self.slope, [-0.15, 0.15])),
            p_idx,
        )

    def observe(self, before: Any, action: int, after: Any, reward: float) -> None:
        b5, b_ctx, b_af = _extract_obs(before, self.n_actions)
        a5, _, _ = _extract_obs(after, self.n_actions)
        a = int(action)
        prior_p = float(self.parity[a])
        if a > 0:
            self.parity[a] = 1.0 - prior_p
        delta = a5 - b5
        innov = np.zeros(OUTCOME_DIM, dtype=float)
        innov[:5] = delta
        innov[0] = float(delta[0] - self.slope)
        innov[5] = float(reward)

        if self.name in ("dictionary_mem", "knn_mem", "vector_sim_mem", "linear_assoc_mem", "hopfield_mem"):
            # Maintain a small pending trace queue (same info budget, matching multi-step delay)
            if a > 0:
                self.pending_queue.append((a, b5.copy(), prior_p, self.slope, 0))
            if self.pending_queue:
                nxt_q = []
                triggered = abs(innov[0]) > 0.12 or bool(np.any(np.abs(delta[1:5]) > 0.25))
                for qa, qb5, qp, qsl, qage in self.pending_queue:
                    if triggered or qage == 0:
                        adj = innov.copy()
                        adj[0] = float(delta[0] - qsl)
                        adj[:5] *= (1.0 - 2.0 * qp)
                        w = (0.85 ** qage) * (1.0 if triggered else 0.15)
                        self._learn_assoc(qb5, b_ctx, b_af, qa, adj, weight=w)
                    if not triggered and qage < 5:
                        nxt_q.append((qa, qb5, qp, qsl, qage + 1))
                self.pending_queue = nxt_q[-3:]
        elif self.name == "tabular_rl":
            k1 = self._tab_key(b5)
            old_sl = self.slope
            self.slope = float(delta[0])
            k2 = self._tab_key(a5)
            err = float(np.tanh(reward / 20.0)) + 0.9 * float(self.q_table[k2].max()) - self.q_table[k1][a]
            self.q_table[k1][a] += 0.24 * err
            self.stats["updates"] += 1
            self.slope = old_sl
        elif self.name in ("online_grad_ann", "recurrent_ann", "mem_augmented_ann"):
            x1 = self._rl_features(b5)
            h1, q1 = self._q_forward(x1)
            old_sl = self.slope
            self.slope = float(delta[0])
            x2 = self._rl_features(a5)
            _, q2 = self._q_forward(x2)
            self.slope = old_sl
            td = float(np.clip(np.tanh(reward / 20.0) + 0.9 * float(q2.max()) - q1[a], -1.5, 1.5))
            lr = 0.025
            h1_b = np.r_[h1, 1.0]
            dW2 = lr * td * h1_b
            dW1 = lr * td * np.outer(x1, (1.0 - h1 ** 2) * self.W2[:-1, a])
            self.W2[:, a] = np.clip(self.W2[:, a] + dW2, -5.0, 5.0)
            self.W1 = np.clip(self.W1 + dW1, -5.0, 5.0)
            if self.name == "recurrent_ann":
                dWh = 0.5 * lr * td * np.outer(self.hidden, (1.0 - h1 ** 2) * self.W2[:-1, a])
                self.Wh = np.clip(self.Wh + dWh, -3.0, 3.0)
            if self.name == "mem_augmented_ann":
                self.mem_K[self.mem_ptr] = x1
                self.mem_V[self.mem_ptr, a] = float(np.tanh(reward / 20.0) + 0.9 * float(q2.max()))
                self.mem_ptr = (self.mem_ptr + 1) % len(self.mem_K)
            self.stats["updates"] += dW1.size + dW2.size

        self.slope = float(delta[0])
        self.integral = float(np.clip(0.88 * self.integral + 0.18 * np.clip(a5[0] - 24.0, -2.0, 2.0), -1.2, 1.2))

    def observe_instruction(self, obs: Any, action: int, grounded: np.ndarray) -> None:
        s5, ctx, af = _extract_obs(obs, self.n_actions)
        out = np.zeros(OUTCOME_DIM, dtype=float)
        g = np.asarray(grounded, dtype=float).ravel()
        out[: min(OUTCOME_DIM, g.size)] = g[: min(OUTCOME_DIM, g.size)]
        self._learn_assoc(s5, ctx, af, int(action), out, weight=1.0)

    def resource_stats(self) -> dict[str, Any]:
        n_params = (
            self.W_lin.size + self.q_table.size + self.W1.size + self.Wh.size
            + self.W2.size + self.mem_K.size + self.mem_V.size
            + sum(v.size for v in self.dict_mem.values())
            + len(self.vec_keys) * (CUE_DIM + OUTCOME_DIM)
        )
        return {
            "total_units": int(24 if self.name in ("online_grad_ann", "recurrent_ann", "mem_augmented_ann") else 0),
            "spiking_neurons": 0,
            "continuous_units": int(24 if "ann" in self.name else 0),
            "memory_units": int(len(self.vec_keys) + len(self.dict_mem)),
            "trainable_parameters": int(n_params),
            **self.stats,
        }


def make_v2_baseline(
    name: str,
    seed: int,
    n_actions: int = 5,
    *,
    v2_genome: dict[str, Any] | None = None,
    v1_genome: dict[str, Any] | None = None,
    mapping: np.ndarray | None = None,
) -> Any:
    if name == "v2_neural_native":
        return NeuralOrganismV2(v2_genome or DEFAULT_GENOME_V2, seed, n_actions=n_actions)
    if name == "snn_fast_mem":
        return NeuralOrganismV2(DEFAULT_GENOME_V2, seed, n_actions=n_actions, interventions={"disable_slow_memory": True})
    if name == "pure_snn":
        return NeuralOrganismV2(DEFAULT_GENOME_V2, seed, n_actions=n_actions,
                                interventions={"disable_fast_memory": True, "disable_slow_memory": True, "disable_plasticity": True})
    if name == "snn_stdp":
        return NeuralOrganismV2(DEFAULT_GENOME_V2, seed, n_actions=n_actions,
                                interventions={"disable_fast_memory": True, "disable_slow_memory": True, "disable_reward_mod": True})
    if name == "snn_rstdp":
        return NeuralOrganismV2(DEFAULT_GENOME_V2, seed, n_actions=n_actions,
                                interventions={"disable_fast_memory": True, "disable_slow_memory": True})
    if name == "v1_evolved":
        return V1Adapter("evolved", v1_genome or V1_DEFAULT_GENOME, seed, n_actions=n_actions)
    if name == "v1_unevolved":
        return V1Adapter("fast_slow", V1_DEFAULT_GENOME, seed, n_actions=n_actions)
    return ClassicalBaseline(name, seed, n_actions=n_actions, mapping=mapping)
