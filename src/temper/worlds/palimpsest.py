"""Benna-Fusi (2016) & V2 1,000-Distractor Palimpsest Associative Recall Assay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from temper.rng import seed_for


@dataclass
class PalimpsestResult:
    distractor_counts: tuple[int, ...]
    accuracies_by_d: dict[int, float]
    snr_by_d: dict[int, float]
    trial_accs_by_d: dict[int, list[float]]


def run_palimpsest_assay(
    memory_write_fn: callable,
    memory_query_fn: callable,
    memory_reset_fn: callable,
    *,
    key_dim: int = 64,
    val_dim: int = 16,
    distractor_counts: tuple[int, ...] = (10, 100, 500, 1000),
    cue_noise: float = 0.0,
    sparsity: float = 0.5,
    n_trials: int = 20,
    seed: int = 0,
) -> PalimpsestResult:
    """Measure one-shot associative recall after D distinct random distractor bindings.

    When sparsity == 0.5, generates dense centered bipolar keys in {-1, +1} / sqrt(d).
    When sparsity < 0.5, generates centered sparse covariance keys in {1 - f, -f} / sqrt(d*f*(1-f))
    (Benna & Fusi #39 Sec. 14).
    """
    rng = np.random.default_rng(seed_for("palimpsest", int(seed)))
    checkpoints = tuple(sorted(set(distractor_counts)))
    max_d = max(checkpoints)
    acc_acc: dict[int, list[float]] = {d: [] for d in checkpoints}
    snr_acc: dict[int, list[float]] = {d: [] for d in checkpoints}

    def _sample_key() -> np.ndarray:
        if abs(sparsity - 0.5) < 1e-9:
            return rng.choice((-1.0, 1.0), size=key_dim) / np.sqrt(key_dim)
        active = (rng.random(key_dim) < sparsity).astype(np.float64)
        return (active - sparsity) / np.sqrt(key_dim * sparsity * (1.0 - sparsity))

    for _ in range(n_trials):
        memory_reset_fn(rng)
        # Steady-state burn-in
        for _ in range(32):
            kb = _sample_key()
            vb = rng.choice((-1.0, 1.0), size=val_dim)
            memory_write_fn(kb, vb)

        # Target 1-shot association
        k0 = _sample_key()
        v0 = rng.choice((-1.0, 1.0), size=val_dim)
        memory_write_fn(k0, v0)

        cp_idx = 0
        for step in range(1, max_d + 1):
            kd = _sample_key()
            vd = rng.choice((-1.0, 1.0), size=val_dim)
            memory_write_fn(kd, vd)
            if cp_idx < len(checkpoints) and step == checkpoints[cp_idx]:
                q = k0.copy()
                if cue_noise > 0.0:
                    flip = rng.random(key_dim) < cue_noise
                    q = np.where(flip, -q, q)
                pred = np.asarray(memory_query_fn(q), dtype=np.float64)
                bit_acc = float(np.mean(np.sign(pred) == v0))
                signal = float(np.mean(pred * v0))
                noise = float(np.std(pred * v0)) + 1e-8
                acc_acc[step].append(bit_acc)
                snr_acc[step].append(signal / noise)
                cp_idx += 1

    return PalimpsestResult(
        distractor_counts=checkpoints,
        accuracies_by_d={d: float(np.mean(acc_acc[d])) for d in checkpoints},
        snr_by_d={d: float(np.mean(snr_acc[d])) for d in checkpoints},
        trial_accs_by_d={d: list(acc_acc[d]) for d in checkpoints},
    )
