"""Homeostatic scaling, symlog transforms, and local synaptic competition."""

from __future__ import annotations

import numpy as np


def symlog(x: np.ndarray | float) -> np.ndarray | float:
    """DreamerV3 symmetric logarithm compressing arbitrary magnitudes near zero cleanly."""
    return np.sign(x) * np.log1p(np.abs(x))


def symexp(x: np.ndarray | float) -> np.ndarray | float:
    """Exact inverse of symlog."""
    return np.sign(x) * np.expm1(np.abs(x))


class RunningPercentileNormalizer:
    """EMA 5th-95th percentile normalizer with minimum scale floor (DreamerV3)."""

    def __init__(self, decay: float = 0.99, floor: float = 1.0) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError("decay must be in [0, 1)")
        if floor <= 0.0:
            raise ValueError("floor must be positive")
        self.decay = float(decay)
        self.floor = float(floor)
        self.initialized = False
        self.low = 0.0
        self.high = 0.0

    def update(self, values: np.ndarray | float) -> float:
        arr = np.asarray(values, dtype=np.float64).ravel()
        if arr.size == 0:
            return self.scale()
        q_low = float(np.percentile(arr, 5))
        q_high = float(np.percentile(arr, 95))
        if not self.initialized:
            self.low = q_low
            self.high = q_high
            self.initialized = True
        else:
            d = self.decay
            self.low = d * self.low + (1.0 - d) * q_low
            self.high = d * self.high + (1.0 - d) * q_high
        return self.scale()

    def scale(self) -> float:
        if not self.initialized:
            return self.floor
        return max(self.floor, self.high - self.low)

    def normalize(self, values: np.ndarray | float, update: bool = True) -> np.ndarray | float:
        if update:
            scale = self.update(values)
        else:
            scale = self.scale()
        return np.asarray(values, dtype=np.float64) / scale


def l2_normalize_incoming(
    weights: np.ndarray,
    mask: np.ndarray,
    gain: float = 1.0,
    eps: float = 1e-8,
    cap_only: bool = False,
) -> np.ndarray:
    """Normalize active incoming weights per postsynaptic neuron (rows) to L2 norm = gain.

    When `cap_only=True`, only scales rows whose norm exceeds `gain` (preserving orthogonal
    inactive pathways against shrinkage). Rows with zero active edges remain zero.
    """
    masked = np.where(mask, weights, 0.0)
    sq_norms = np.sum(masked * masked, axis=-1, keepdims=True)
    norms = np.sqrt(np.maximum(sq_norms, eps))
    has_edges = np.any(mask, axis=-1, keepdims=True)
    if cap_only:
        scale = np.minimum(1.0, gain / norms)
        scaled = np.where(has_edges, masked * scale, 0.0)
    else:
        scaled = np.where(has_edges, masked * (gain / norms), 0.0)
    return np.where(mask, scaled, 0.0)


def oja_decay(weights: np.ndarray, post_r: np.ndarray) -> np.ndarray:
    """Compute Oja stabilizing heterosynaptic decay term: -post^2 * W."""
    return -(post_r[..., None] ** 2) * weights
