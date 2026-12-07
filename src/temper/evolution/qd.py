"""2D MAP-Elites Quality-Diversity Archive preventing convergence to brittle habits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ArchiveCell:
    fitness: float
    theta: np.ndarray
    behavior: tuple[float, float]
    metadata: dict[str, Any]


class MAPElitesArchive:
    """2D behavioral grid (e.g. wiring_cost x adaptation_speed)."""

    def __init__(
        self,
        bins_x: int = 6,
        bins_y: int = 6,
        range_x: tuple[float, float] = (0.0, 1.0),
        range_y: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        self.bins_x = int(bins_x)
        self.bins_y = int(bins_y)
        self.range_x = range_x
        self.range_y = range_y
        self.grid: dict[tuple[int, int], ArchiveCell] = {}

    def _bin(self, bx: float, by: float) -> tuple[int, int]:
        nx = (bx - self.range_x[0]) / max(self.range_x[1] - self.range_x[0], 1e-9)
        ny = (by - self.range_y[0]) / max(self.range_y[1] - self.range_y[0], 1e-9)
        ix = int(np.clip(np.floor(nx * self.bins_x), 0, self.bins_x - 1))
        iy = int(np.clip(np.floor(ny * self.bins_y), 0, self.bins_y - 1))
        return (ix, iy)

    def add(
        self,
        theta: np.ndarray,
        fitness: float,
        behavior_x: float,
        behavior_y: float,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        key = self._bin(behavior_x, behavior_y)
        existing = self.grid.get(key)
        if existing is None or fitness > existing.fitness:
            self.grid[key] = ArchiveCell(
                fitness=float(fitness),
                theta=np.asarray(theta, dtype=np.float64).copy(),
                behavior=(float(behavior_x), float(behavior_y)),
                metadata=dict(metadata or {}),
            )
            return True
        return False

    def sample(self, rng: np.random.Generator) -> ArchiveCell | None:
        if not self.grid:
            return None
        keys = list(self.grid.keys())
        return self.grid[keys[int(rng.integers(0, len(keys)))]]

    def best(self) -> ArchiveCell | None:
        if not self.grid:
            return None
        return max(self.grid.values(), key=lambda c: c.fitness)

    def coverage(self) -> float:
        return len(self.grid) / float(self.bins_x * self.bins_y)

    def qd_score(self) -> float:
        return float(sum(max(0.0, c.fitness) for c in self.grid.values()))
