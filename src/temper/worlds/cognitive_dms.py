"""Miconi (2023) 16-Boolean Sequential Working-Memory Cognitive Task Universe."""

from __future__ import annotations

from typing import Literal

import numpy as np

from temper.rng import seed_for
from .base import StepResult

# 16 Boolean mappings of (S1, S2) -> {0, 1}.
# Bit index = (S1 << 1) | S2: 0->(0,0), 1->(0,1), 2->(1,0), 3->(1,1).
# Task 9 = 0b1001 = XNOR (DMS: S1 == S2)
# Task 6 = 0b0110 = XOR  (DNMS: S1 != S2)
DMS_TASK_ID = 9
DNMS_TASK_ID = 6
TRAIN_TASK_IDS = tuple(t for t in range(16) if t not in (DMS_TASK_ID, DNMS_TASK_ID))


def boolean_task_output(task_id: int, s1: int, s2: int) -> int:
    idx = (int(s1) << 1) | int(s2)
    return (int(task_id) >> idx) & 1


class CognitiveDMSWorld:
    """Sequential working-memory task block over the 16 Boolean mappings.

    Strictly withholds BOTH DMS (XNOR) and its logical negation DNMS (XOR) from `split='train'`.
    Each trial takes `ticks_per_trial=8` steps:
      t=0: S1 clamped
      t=1: delay
      t=2: S2 clamped
      t=3: delay
      t=4,5: response readout window (agent action at t=5 is scored)
      t=6,7: feedback window (feedback signal & modulator provided)
    """

    obs_dim = 6  # [s1_on, s1_off, s2_on, s2_off, response_cue, feedback_error]
    action_dim = 2  # binary response 0 or 1

    def __init__(
        self,
        split: Literal["train", "heldout_dms", "heldout_dnms"] = "train",
        n_trials: int = 80,
        ticks_per_trial: int = 8,
    ) -> None:
        if split not in ("train", "heldout_dms", "heldout_dnms"):
            raise ValueError(f"Invalid split: {split}")
        self.split = split
        self.n_trials = int(n_trials)
        self.ticks_per_trial = int(ticks_per_trial)
        self.rng = np.random.default_rng(0)
        self.task_id = 0
        self.trial_idx = 0
        self.trial_tick = 0
        self.s1 = 0
        self.s2 = 0
        self.target = 0
        self.last_choice = 0
        self.last_error = 0.0
        self.trial_outcomes: list[bool] = []

    def reset(self, seed: int) -> np.ndarray:
        self.rng = np.random.default_rng(seed_for("cognitive_dms", self.split, int(seed)))
        if self.split == "train":
            self.task_id = int(self.rng.choice(TRAIN_TASK_IDS))
        elif self.split == "heldout_dms":
            self.task_id = DMS_TASK_ID
        else:
            self.task_id = DNMS_TASK_ID
        self.trial_idx = 0
        self.trial_outcomes = []
        self._sample_trial()
        return self._observe()

    def _sample_trial(self) -> None:
        self.trial_tick = 0
        self.s1 = int(self.rng.integers(0, 2))
        self.s2 = int(self.rng.integers(0, 2))
        self.target = boolean_task_output(self.task_id, self.s1, self.s2)
        self.last_error = 0.0

    def _observe(self) -> np.ndarray:
        t = self.trial_tick
        s1_on = float(t == 0 and self.s1 == 1)
        s1_off = float(t == 0 and self.s1 == 0)
        s2_on = float(t == 2 and self.s2 == 1)
        s2_off = float(t == 2 and self.s2 == 0)
        resp_cue = float(t in (4, 5))
        fb_err = float(self.last_error if t in (6, 7) else 0.0)
        return np.array([s1_on, s1_off, s2_on, s2_off, resp_cue, fb_err], dtype=np.float64)

    def step(self, action: int) -> StepResult:
        if self.trial_idx >= self.n_trials:
            raise RuntimeError("CognitiveDMSWorld lifetime ended")
        if action not in (0, 1):
            raise ValueError(f"Invalid binary action: {action}")

        t = self.trial_tick
        reward = 0.0
        drive = 0.0
        info: dict[str, object] = {}

        if t == 5:
            self.last_choice = int(action)
            correct = self.last_choice == self.target
            self.last_error = 1.0 if correct else -1.0
            reward = 1.0 if correct else -1.0
            drive = 0.0 if correct else 1.0
            self.trial_outcomes.append(correct)
            info = {"trial_idx": self.trial_idx, "correct": correct, "task_id": self.task_id}

        self.trial_tick += 1
        done = False
        if self.trial_tick >= self.ticks_per_trial:
            self.trial_idx += 1
            if self.trial_idx >= self.n_trials:
                done = True
            else:
                self._sample_trial()

        return StepResult(
            obs=self._observe(),
            drive=drive,
            reward=reward,
            done=done,
            info=info,
        )
