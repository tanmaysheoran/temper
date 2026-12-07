"""Hierarchical Invariant Schema Partitioning (#36 Elder et al. 2026)."""

from __future__ import annotations

import numpy as np

from temper.substrate.graph import GraphTopology, NodeRole


class HierarchicalSchemaPartition:
    """Separates fast plastic upstream interfaces from protected downstream relational schemas.

    Upstream edges (SENSORY -> ASSOCIATION, ASSOCIATION -> MOTOR) keep lr_scale=1.0 to adapt
    rapidly to panel remaps or seasonal flips.
    Downstream schema edges (touching SCHEMA nodes) receive slower lr_scale = slow_factor and
    reduced plasticity volatility so invariant task logic (e.g. 'cold -> seek heat', 'avoid walls')
    is topologically protected from upstream remapping overwrites (#36).
    """

    def __init__(self, slow_factor: float = 0.1, lock_threshold: float = 0.65) -> None:
        if not (0.0 < slow_factor <= 1.0):
            raise ValueError("slow_factor must be in (0, 1]")
        self.slow_factor = float(slow_factor)
        self.lock_threshold = float(lock_threshold)

    def compute_lr_scale(
        self,
        topology: GraphTopology,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return per-edge learning-rate scale matrix (N, N)."""
        roles = topology.roles
        is_schema = roles == NodeRole.SCHEMA
        schema_edge = is_schema[:, None] | is_schema[None, :]
        lr_scale = np.where(schema_edge, self.slow_factor, 1.0)

        # Quasi-digital topological protection (#36): strongly saturated schema edges freeze further
        if weights is not None:
            saturated = schema_edge & (np.abs(weights) >= self.lock_threshold)
            lr_scale = np.where(saturated, self.slow_factor * 0.2, lr_scale)
        return np.where(topology.adjacency, lr_scale, 0.0)
