"""Batched vectorized masked-matrix neural substrate (CTRNN and switchable LIF)."""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np

from temper.config import SubstrateConfig
from .graph import GraphTopology
from .homeostasis import l2_normalize_incoming, symlog


class WeightCascadeProtocol(Protocol):
    """Protocol implemented by BennaFusiCascade (or simple scalar fallback)."""

    @property
    def efficacy(self) -> np.ndarray: ...

    def reset(self, init_u0: np.ndarray, mask: np.ndarray) -> None: ...


class _ScalarWeightFallback:
    """Minimal depth=1 weight matrix store used before a multi-timescale cascade is attached."""

    def __init__(self, n_nodes: int) -> None:
        self.u0 = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    @property
    def efficacy(self) -> np.ndarray:
        return self.u0

    def reset(self, init_u0: np.ndarray, mask: np.ndarray) -> None:
        self.u0 = np.where(mask, init_u0, 0.0)


class NeuralSubstrate:
    """Vectorized neural network supporting CTRNN and LIF modes over a masked GraphTopology.

    Convention: adjacency[post, pre] == True means directed edge pre -> post.
    Batched state tensors have shape (B, N), so r @ W_eff.T computes incoming weighted sums.
    """

    def __init__(
        self,
        topology: GraphTopology,
        config: SubstrateConfig,
        cascade: WeightCascadeProtocol | None = None,
    ) -> None:
        config.validate()
        self.topology = topology
        self.config = config
        self.n = topology.max_nodes
        self.cascade: WeightCascadeProtocol = (
            cascade if cascade is not None else _ScalarWeightFallback(self.n)
        )

        self.W_base = np.zeros((self.n, self.n), dtype=np.float64)
        self.plasticity_mask = np.ones((self.n, self.n), dtype=np.float64)
        self.bias = np.zeros(self.n, dtype=np.float64)

        self.batch_size = 1
        self.x = np.zeros((1, self.n), dtype=np.float64)
        self.r = np.zeros((1, self.n), dtype=np.float64)
        self.v = np.zeros((1, self.n), dtype=np.float64)
        self.last_perturb = np.zeros((1, self.n), dtype=np.float64)
        self._drive = np.zeros((1, self.n), dtype=np.float64)
        self._s_idx = self.topology.sensory_idx
        self._m_idx = self.topology.motor_idx
        self._s_slice = slice(0, int(self._s_idx.size)) if np.array_equal(self._s_idx, np.arange(self._s_idx.size)) else self._s_idx
        self._m_slice = (
            slice(self.n - int(self._m_idx.size), self.n)
            if np.array_equal(self._m_idx, np.arange(self.n - int(self._m_idx.size), self.n))
            else self._m_idx
        )

    def reset_lifetime(self, rng: np.random.Generator, batch_size: int = 1) -> None:
        """Reset activations and re-initialize weights at birth (tabula rasa when configured)."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.batch_size = int(batch_size)
        self.x = np.zeros((self.batch_size, self.n), dtype=np.float64)
        self.r = np.zeros((self.batch_size, self.n), dtype=np.float64)
        self.v = np.zeros((self.batch_size, self.n), dtype=np.float64)
        self.last_perturb = np.zeros((self.batch_size, self.n), dtype=np.float64)
        self._drive = np.zeros((self.batch_size, self.n), dtype=np.float64)

        adj = self.topology.adjacency
        scale = self.config.init_weight_scale
        init_plastic = rng.uniform(-scale, scale, size=(self.n, self.n))
        init_plastic = np.where(adj, init_plastic, 0.0)
        if self.config.tabula_rasa:
            self.W_base.fill(0.0)
        else:
            self.W_base = np.where(adj, self.W_base, 0.0)
        if self.config.l2_norm:
            init_plastic = l2_normalize_incoming(init_plastic, adj, gain=self.config.l2_gain)
        self.cascade.reset(init_plastic, adj)

    def reset_activations(self, batch_size: int | None = None) -> None:
        """Reset only membrane/firing states while preserving synaptic memory."""
        bs = self.batch_size if batch_size is None else int(batch_size)
        self.batch_size = bs
        self.x = np.zeros((bs, self.n), dtype=np.float64)
        self.r = np.zeros((bs, self.n), dtype=np.float64)
        self.v = np.zeros((bs, self.n), dtype=np.float64)
        self.last_perturb = np.zeros((bs, self.n), dtype=np.float64)
        self._drive = np.zeros((bs, self.n), dtype=np.float64)

    def effective_weights(self) -> np.ndarray:
        """Return active masked synaptic weight matrix (N, N)."""
        adj = self.topology.adjacency
        w_plastic = self.cascade.efficacy
        return np.where(adj, self.W_base + self.plasticity_mask * w_plastic, 0.0)

    def step(
        self,
        sensory_input: np.ndarray,
        rng: np.random.Generator | None = None,
        inject_perturbation: bool = False,
        substeps: int = 2,
    ) -> np.ndarray:
        """Advance neural dynamics by `substeps` ticks and return motor node outputs."""
        obs = np.asarray(sensory_input, dtype=np.float64)
        single = obs.ndim == 1
        if single:
            obs = obs[None, :]
        if obs.shape[0] != self.batch_size:
            self.reset_activations(obs.shape[0])

        s_idx = self._s_slice
        if obs.shape[1] != self._s_idx.size:
            raise ValueError(f"Expected sensory_dim={self._s_idx.size}, got {obs.shape[1]}")

        if self.config.use_symlog:
            obs = symlog(obs)

        w_eff_t = self.effective_weights().T
        active_f = self.topology.active_nodes.astype(np.float64)[None, :]
        alpha = self.config.dt / self.config.tau
        one_minus_alpha = 1.0 - alpha
        drive = self._drive
        self.last_perturb.fill(0.0)

        for _ in range(substeps):
            self.r[:, s_idx] = obs
            self.x[:, s_idx] = obs
            np.matmul(self.r, w_eff_t, out=drive)
            drive += self.bias[None, :]
            if self.config.mode == "ctrnn":
                if inject_perturbation and rng is not None and self.config.perturb_prob > 0.0:
                    mask = rng.random((self.batch_size, self.n)) < self.config.perturb_prob
                    xi = np.where(
                        mask,
                        rng.uniform(-self.config.perturb_amp, self.config.perturb_amp, size=(self.batch_size, self.n)),
                        0.0,
                    )
                    xi[:, s_idx] = 0.0
                    xi *= active_f
                    self.last_perturb += xi
                    drive += xi
                self.x *= one_minus_alpha
                self.x += alpha * drive
                np.tanh(self.x, out=self.r)
                self.r *= active_f
                self.r[:, s_idx] = obs
                self.x[:, s_idx] = obs
            else:
                # Switchable LIF spiking mode
                self.v *= self.config.lif_decay
                self.v += drive
                spikes = (self.v >= self.config.lif_threshold).astype(np.float64)
                self.v -= spikes * self.config.lif_threshold
                self.r = spikes * active_f
                self.r[:, s_idx] = obs
                self.v[:, s_idx] = 0.0

        out = self.r[:, self._m_slice]
        return out[0] if single else out


def benchmark_substrate_vs_scalar(
    n_nodes: int = 48,
    steps: int = 200,
    batch_size: int = 128,
    seed: int = 7,
) -> dict[str, float]:
    """Compare batched vectorized NeuralSubstrate throughput against a scalar Python dict/Counter loop."""
    from collections import Counter
    from .graph import make_default_topology

    rng = np.random.default_rng(seed)
    sensory_dim = 12
    motor_dim = 2
    cfg = SubstrateConfig(max_nodes=n_nodes, sensory_dim=sensory_dim, motor_dim=motor_dim, schema_nodes=4)
    topo = make_default_topology(sensory_dim, motor_dim, hidden_count=n_nodes - 18, max_nodes=n_nodes, rng=rng, schema_count=4)
    sub = NeuralSubstrate(topo, cfg)
    sub.reset_lifetime(rng, batch_size=batch_size)
    obs_batch = rng.normal(size=(steps, batch_size, sensory_dim))

    # Warmup once
    sub.step(obs_batch[0], substeps=2)

    t0 = time.perf_counter()
    for t in range(steps):
        sub.step(obs_batch[t], substeps=2)
    vec_elapsed = time.perf_counter() - t0
    vec_steps_per_sec = (steps * batch_size) / max(vec_elapsed, 1e-9)

    # Pure-Python dict/Counter-style scalar reference simulating v3 inner loop
    active_edges = {(int(i), int(j)): float(sub.effective_weights()[i, j])
                    for i, j in zip(*np.nonzero(topo.adjacency), strict=True)}
    active_nodes = [int(i) for i in np.flatnonzero(topo.active_nodes)]
    sensory_set = set(int(i) for i in topo.sensory_idx)
    non_sensory = [i for i in active_nodes if i not in sensory_set]
    alpha = cfg.dt / cfg.tau
    r_dict = {i: 0.0 for i in active_nodes}
    x_dict = {i: 0.0 for i in active_nodes}
    sample_steps = min(steps, 100)
    sample_batch = min(batch_size, 4)

    t1 = time.perf_counter()
    for b in range(sample_batch):
        for t in range(sample_steps):
            for idx, val in enumerate(obs_batch[t, b]):
                r_dict[idx] = float(val)
            for _ in range(2):
                acc = Counter()
                for (post, pre), w in active_edges.items():
                    acc[post] += r_dict[pre] * w
                for i in non_sensory:
                    x_dict[i] = (1.0 - alpha) * x_dict[i] + alpha * acc[i]
                    r_dict[i] = float(np.tanh(x_dict[i]))
    scalar_elapsed = time.perf_counter() - t1
    scalar_steps_per_sec = (sample_steps * sample_batch) / max(scalar_elapsed, 1e-9)

    return {
        "vec_elapsed_s": vec_elapsed,
        "vec_steps_per_sec": vec_steps_per_sec,
        "scalar_steps_per_sec": scalar_steps_per_sec,
        "speedup": vec_steps_per_sec / max(scalar_steps_per_sec, 1e-9),
    }
