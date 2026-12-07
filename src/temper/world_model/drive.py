"""Keramati-Gutkin physiological drive reduction (#37*) + DreamerV3 symlog RPE (#44)."""

from __future__ import annotations

import numpy as np

from temper.substrate.homeostasis import RunningPercentileNormalizer, symlog


class HomeostaticDriveController:
    """Computes domain-agnostic drive-reduction reward and percentile-normalized RPE modulator."""

    def __init__(self, ema_decay: float = 0.9, floor: float = 0.5) -> None:
        self.normalizer = RunningPercentileNormalizer(decay=0.98, floor=floor)
        self.ema_decay = float(ema_decay)
        self.expected_reward = 0.0
        self.prev_drive: float | None = None
        self.initialized = False

    def reset(self) -> None:
        self.expected_reward = 0.0
        self.prev_drive = None
        self.initialized = False

    def step(self, drive: float, curiosity_bonus: float = 0.0) -> dict[str, float]:
        """Convert raw domain drive into symlog drive-reduction reward and modulator m_t in [-1, 1]."""
        d = max(0.0, float(drive))
        if self.prev_drive is None:
            raw_reduction = -symlog(d) * 0.1
        else:
            raw_reduction = float(symlog(self.prev_drive) - symlog(d))
        self.prev_drive = d

        total_signal = raw_reduction + float(curiosity_bonus)
        if not self.initialized:
            self.expected_reward = total_signal
            self.initialized = True
        rpe = total_signal - self.expected_reward
        self.expected_reward = self.ema_decay * self.expected_reward + (1.0 - self.ema_decay) * total_signal
        scaled_rpe = float(self.normalizer.normalize(np.array([rpe]), update=True)[0])
        modulator = float(np.tanh(scaled_rpe))
        return {
            "drive": d,
            "drive_reduction": raw_reduction,
            "rpe": rpe,
            "modulator": modulator,
        }
