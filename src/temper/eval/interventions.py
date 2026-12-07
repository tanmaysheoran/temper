"""Causal interventions and seed-level paired bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np


def bootstrap_ci(
    values: np.ndarray | list[float],
    *,
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Compute mean and paired percentile bootstrap CI over independent training seeds."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot bootstrap empty array")
    mean = float(np.mean(arr))
    if arr.size == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return {"mean": mean, "ci_low": lo, "ci_high": hi, "n": int(arr.size)}


def paired_delta_ci(
    a_per_seed: np.ndarray | list[float],
    b_per_seed: np.ndarray | list[float],
    *,
    n_resamples: int = 5000,
    seed: int = 0,
) -> dict[str, float]:
    """Compute paired seed-level difference (a - b) and 95% bootstrap CI."""
    a = np.asarray(a_per_seed, dtype=np.float64)
    b = np.asarray(b_per_seed, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched shapes: {a.shape} vs {b.shape}")
    return bootstrap_ci(a - b, n_resamples=n_resamples, seed=seed)
