"""Shared world protocol and step result container for Temper v4."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class StepResult:
    obs: np.ndarray
    drive: float
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


class WorldProtocol(Protocol):
    obs_dim: int
    action_dim: int

    def reset(self, seed: int) -> np.ndarray: ...

    def step(self, action: int) -> StepResult: ...
