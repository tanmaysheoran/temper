"""Continuum Memory System (CMS, #35) + online Synaptic Intelligence (#33)."""

from __future__ import annotations

import numpy as np

from temper.config import CMSConfig


class ContinuumMemorySystem:
    """Multi-frequency associative memory hierarchy with online Synaptic Intelligence protection.

    Maintains K nested associative weight blocks W^{(0..K-1)} updating at chunk intervals
    C^{(0)} < C^{(1)} < ... < C^{(K-1)}, plus running path-integral importance omega_k (#33)
    to anchor high-contribution slow weights across sequential tasks.
    """

    def __init__(self, shape: tuple[int, int], config: CMSConfig) -> None:
        config.validate()
        self.shape = tuple(shape)
        self.config = config
        self.chunk_sizes = tuple(config.chunk_sizes)
        self.k = len(self.chunk_sizes)
        self.blocks = [np.zeros(self.shape, dtype=np.float64) for _ in range(self.k)]
        self.pending = [np.zeros(self.shape, dtype=np.float64) for _ in range(self.k)]
        self.anchors = [np.zeros(self.shape, dtype=np.float64) for _ in range(self.k)]
        self.omega = [np.zeros(self.shape, dtype=np.float64) for _ in range(self.k)]
        self.step_count = 0

    def reset(self) -> None:
        for i in range(self.k):
            self.blocks[i].fill(0.0)
            self.pending[i].fill(0.0)
            self.anchors[i].fill(0.0)
            self.omega[i].fill(0.0)
        self.step_count = 0

    def consolidate_task_boundary(self, mask: np.ndarray | None = None) -> None:
        """Snapshot slow-block anchors at a task/room boundary without external Fisher passes."""
        for i in range(1, self.k):
            self.anchors[i] = self.blocks[i].copy()
            if mask is not None:
                self.anchors[i] = np.where(mask, self.anchors[i], 0.0)

    def step(
        self,
        delta_w: np.ndarray,
        mask: np.ndarray | None = None,
        grad_proxy: np.ndarray | None = None,
    ) -> list[int]:
        """Accumulate updates and apply block updates strictly on matching chunk frequencies.

        Returns the list of block indices updated on this tick.
        """
        self.step_count += 1
        dw = np.asarray(delta_w, dtype=np.float64)
        if mask is not None:
            dw = np.where(mask, dw, 0.0)

        # Online Synaptic Intelligence path-integral accumulation (#33 Eq. 4)
        if grad_proxy is not None:
            gp = np.asarray(grad_proxy, dtype=np.float64)
            contrib = np.maximum(0.0, -gp * dw)
        else:
            contrib = np.abs(dw) * 0.1

        updated_blocks: list[int] = []
        for idx, c_len in enumerate(self.chunk_sizes):
            self.pending[idx] += dw
            if self.step_count % c_len == 0:
                avg_dw = self.pending[idx] / float(c_len)
                if idx > 0 and self.config.si_lambda > 0.0:
                    # Anchor slow blocks proportionally to accumulated SI importance omega
                    si_pull = self.config.si_lambda * self.omega[idx] * (self.blocks[idx] - self.anchors[idx])
                    avg_dw = avg_dw - np.clip(si_pull, -0.1, 0.1)
                self.blocks[idx] = np.clip(self.blocks[idx] + avg_dw, -2.0, 2.0)
                if idx > 0:
                    self.omega[idx] = 0.99 * self.omega[idx] + contrib
                self.pending[idx].fill(0.0)
                if mask is not None:
                    self.blocks[idx] = np.where(mask, self.blocks[idx], 0.0)
                updated_blocks.append(idx)
        return updated_blocks

    def composite_weights(self, weights: tuple[float, ...] | None = None) -> np.ndarray:
        """Combine fast and slow memory blocks into effective associative weights."""
        if weights is None:
            raw = np.array([1.0 / (i + 1.0) for i in range(self.k)], dtype=np.float64)
            raw /= np.sum(raw)
        else:
            raw = np.asarray(weights, dtype=np.float64)
        out = np.zeros(self.shape, dtype=np.float64)
        for w, blk in zip(raw, self.blocks, strict=True):
            out += w * blk
        return out
