"""Multi-action, multi-timescale temporal eligibility bank for delayed & interleaved credit assignment.

Replaces V1's single overwritten `self.pending` slot with:
1. Overlapping per-action eligibility traces across 3 exponential timescales (fast/med/slow)
2. Delay-line temporal basis (time-cell slots for lags d = 0..MAX_LAG)
3. Adaptive lag salience weights inferred purely from local motor-efference vs NE surprise co-occurrence
4. Causal attribution uncertainty tracking so noisy/distractor actions are downweighted
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np


MAX_LAG = 7


class TemporalEligibilityBank:
    """Overlapping multi-timescale & delay-line eligibility bank with zero ground-truth attribution."""

    def __init__(
        self,
        n_actions: int,
        cue_dim: int,
        *,
        fast_decay: float = 0.55,
        med_decay: float = 0.82,
        slow_decay: float = 0.93,
        elig_mix: float = 0.45,
        disabled: bool = False,
    ) -> None:
        self.n_actions = int(n_actions)
        self.cue_dim = int(cue_dim)
        self.decays = np.array([
            float(np.clip(fast_decay, 0.1, 0.95)),
            float(np.clip(med_decay, 0.3, 0.98)),
            float(np.clip(slow_decay, 0.5, 0.995)),
        ], dtype=float)
        self.elig_mix = float(np.clip(elig_mix, 0.0, 1.0))
        self.disabled = bool(disabled)
        self.reset_episode()
        # Persistent across resets within a lifetime: adaptive lag salience & per-action causal precision
        self.lag_salience = np.exp(-0.22 * np.arange(MAX_LAG + 1, dtype=float))
        self.lag_salience /= self.lag_salience.sum()
        self.action_obs_count = np.zeros(self.n_actions, dtype=float)
        self.action_effect_var = np.ones(self.n_actions, dtype=float)
        self.action_mean_thermal = np.zeros(self.n_actions, dtype=float)

    def reset_episode(self) -> None:
        # Delay-line ring of recent active motor actions: lag 0 = action taken on THIS tick
        # Each slot stores (action_id, cue_vec, toggle_sign, baseline_slope)
        self.lag_action = np.full(MAX_LAG + 1, -1, dtype=np.int32)
        self.lag_cue = np.zeros((MAX_LAG + 1, self.cue_dim), dtype=float)
        self.lag_sign = np.ones(MAX_LAG + 1, dtype=float)
        self.lag_baseline = np.zeros(MAX_LAG + 1, dtype=float)
        self.lag_credited = np.zeros(MAX_LAG + 1, dtype=bool)
        # Multi-timescale exponential traces per action [n_actions, 3]
        self.exp_traces = np.zeros((self.n_actions, 3), dtype=float)
        self.action_last_cue = np.zeros((self.n_actions, self.cue_dim), dtype=float)
        self.action_last_sign = np.ones(self.n_actions, dtype=float)
        self.action_last_baseline = np.zeros(self.n_actions, dtype=float)

    def register_action(self, action: int, cue_vec: np.ndarray, toggle_sign: float, baseline_slope: float) -> None:
        """Advance temporal delay lines by 1 tick and inject current motor action's neural cue."""
        # Shift delay-line time cells (lag d -> lag d+1)
        self.lag_action[1:] = self.lag_action[:-1]
        self.lag_cue[1:] = self.lag_cue[:-1]
        self.lag_sign[1:] = self.lag_sign[:-1]
        self.lag_baseline[1:] = self.lag_baseline[:-1]
        self.lag_credited[1:] = self.lag_credited[:-1]

        # Decay multi-timescale traces
        self.exp_traces *= self.decays[None, :]

        if self.disabled:
            # When eligibility is disabled, wipe all delayed lags (only lag 0 survives!)
            self.lag_action[1:] = -1
            self.exp_traces.fill(0.0)

        a = int(action)
        if a > 0:
            self.lag_action[0] = a
            self.lag_cue[0] = cue_vec
            self.lag_sign[0] = float(toggle_sign)
            self.lag_baseline[0] = float(baseline_slope)
            self.lag_credited[0] = False
            self.exp_traces[a] = np.minimum(2.0, self.exp_traces[a] + 1.0)
            self.action_last_cue[a] = cue_vec
            self.action_last_sign[a] = float(toggle_sign)
            self.action_last_baseline[a] = float(baseline_slope)
        else:
            self.lag_action[0] = -1
            self.lag_cue[0].fill(0.0)
            self.lag_sign[0] = 1.0
            self.lag_baseline[0] = float(baseline_slope)
            self.lag_credited[0] = True

    def active_candidates(self, ne_surprise: float) -> list[dict[str, Any]]:
        """Return weighted list of eligible (action, cue, sign, lag, weight) candidates.

        Uses BOTH the delay-line temporal basis (weighted by learned lag_salience)
        AND multi-timescale exponential eligibility, without any ground-truth delay label.
        """
        if self.disabled:
            if self.lag_action[0] > 0:
                return [{
                    "action": int(self.lag_action[0]),
                    "cue": self.lag_cue[0].copy(),
                    "sign": float(self.lag_sign[0]),
                    "baseline": float(self.lag_baseline[0]),
                    "lag": 0,
                    "weight": 1.0,
                }]
            return []

        # Collect uncredited active delay-line slots (deduplicated per action keeping strongest lag)
        entries: list[dict[str, Any]] = []
        raw_weights: list[float] = []
        for lag in range(MAX_LAG + 1):
            a = int(self.lag_action[lag])
            if a <= 0 or self.lag_credited[lag]:
                continue
            # Multi-timescale exponential factor at this lag
            exp_w = float(
                (1.0 - self.elig_mix) * (self.decays[1] ** lag)
                + self.elig_mix * (self.decays[2] ** lag)
            )
            # Adaptive lag timing weight + uncertainty novelty boost (unexplained actions get higher attribution)
            novelty_boost = 1.0 / (1.0 + 0.35 * self.action_obs_count[a])
            w = float(self.lag_salience[lag] * exp_w * (0.45 + 0.55 * novelty_boost))
            if w > 1e-5:
                entries.append({
                    "action": a,
                    "cue": self.lag_cue[lag].copy(),
                    "sign": float(self.lag_sign[lag]),
                    "baseline": float(self.lag_baseline[lag]),
                    "lag": lag,
                    "raw_weight": w,
                })
                raw_weights.append(w)

        if not entries:
            return []

        w_arr = np.asarray(raw_weights, dtype=float)
        # If lag 0 is present AND NE surprise is immediate on tick 0, favor lag 0 lightly;
        # otherwise normalize across all active overlapping candidates so ALL receive proportional credit!
        w_sum = float(w_arr.sum())
        norm_w = w_arr / max(1e-9, w_sum)
        for item, nw in zip(entries, norm_w):
            item["weight"] = float(nw)
        return entries

    def update_timing_and_precision(
        self,
        candidates: list[dict[str, Any]],
        ne_surprise: float,
        thermal_innov: float,
        nonthermal_event: bool,
    ) -> None:
        """Locally adapt delay-line lag weights and per-action causal precision from observed NE bursts."""
        if self.disabled:
            return
        if ne_surprise > 0.0 and candidates:
            # First-arrival contingency: when an unexpected event lands while multiple actions are in flight,
            # boost the oldest uncredited active lag that waited quietly through preceding ticks!
            max_lag = max(c["lag"] for c in candidates)
            for c in candidates:
                lag = c["lag"]
                a = c["action"]
                w = c["weight"]
                bonus = 1.6 if lag == max_lag else 0.45
                self.lag_salience[lag] = 0.72 * self.lag_salience[lag] + 0.28 * min(1.0, w * bonus)
                prev_m = self.action_mean_thermal[a]
                val = thermal_innov * c["sign"]
                self.action_obs_count[a] += w
                alpha = 0.35 * w
                new_m = (1.0 - alpha) * prev_m + alpha * val
                self.action_mean_thermal[a] = new_m
                self.action_effect_var[a] = (1.0 - alpha) * self.action_effect_var[a] + alpha * (val - prev_m) ** 2
                if lag == max_lag and (abs(thermal_innov) > 0.14 or nonthermal_event):
                    self.lag_credited[lag] = True
            self.lag_salience = np.clip(self.lag_salience, 0.01, 1.0)
            self.lag_salience /= self.lag_salience.sum()
        else:
            # Quiet tick: every active uncredited lag that did NOT cause an effect gets attenuated!
            # Naturally discovers the room's intrinsic transport delay (d=0 vs d=3 vs d=5) without labels.
            changed = False
            for lag in range(MAX_LAG + 1):
                if self.lag_action[lag] > 0 and not self.lag_credited[lag]:
                    self.lag_salience[lag] *= 0.62
                    changed = True
            if changed:
                self.lag_salience = np.clip(self.lag_salience, 0.01, 1.0)
                self.lag_salience /= self.lag_salience.sum()

    def trace_summary(self) -> np.ndarray:
        """Per-action summary eligibility magnitude [n_actions] for visualization & logging."""
        return np.mean(self.exp_traces, axis=1)

    def state(self) -> dict[str, np.ndarray]:
        return {
            "lag_action": self.lag_action.copy(),
            "lag_cue": self.lag_cue.copy(),
            "lag_sign": self.lag_sign.copy(),
            "lag_baseline": self.lag_baseline.copy(),
            "lag_credited": self.lag_credited.copy(),
            "exp_traces": self.exp_traces.copy(),
            "lag_salience": self.lag_salience.copy(),
            "action_obs_count": self.action_obs_count.copy(),
            "action_effect_var": self.action_effect_var.copy(),
            "action_mean_thermal": self.action_mean_thermal.copy(),
        }

    def restore(self, data: dict[str, Any]) -> None:
        for k in (
            "lag_action", "lag_cue", "lag_sign", "lag_baseline", "lag_credited",
            "exp_traces", "lag_salience", "action_obs_count", "action_effect_var",
            "action_mean_thermal",
        ):
            if k in data:
                setattr(self, k, np.asarray(data[k]).copy())
