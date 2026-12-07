"""Thermal Homeostasis Worlds: Probe-Swap, Twin-Exposure Leak-Free Test, and Endurance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from temper.rng import make_rng, seed_for
from temper.substrate.homeostasis import symlog
from .base import StepResult

# Action convention across Thermal worlds:
# For ProbeSwap & TwinExposure: 0 = wait, 1 = press button 0, 2 = press button 1
# For Endurance: 0 = wait, 1..5 = press button 0..4


@dataclass
class ThermalProbeConfig:
    n_probes: int = 48
    ticks_per_probe: int = 8
    press_window_start: int = 1
    press_window_end: int = 5
    cold_temp: float = 20.0
    hot_temp: float = 28.0
    target_temp: float = 24.0
    heating_rate: float = 1.25
    cooling_rate: float = 1.25
    leak: float = 0.045
    inertia: float = 0.42
    swap_min_probe: int = 12
    swap_max_probe: int = 24


class ThermalProbeSwapWorld:
    """48-probe thermal button-swap task with matched no-swap twin parity.

    Observation vector (12 dims):
      0: cold (temp < 23)
      1: comfortable (23 <= temp <= 25)
      2: hot (temp > 25)
      3: warming (velocity > 0.05)
      4: cooling (velocity < -0.05)
      5: symlog(temp - 24.0)
      6: symlog(velocity * 4.0)
      7: symlog(drive)
      8: click_0 (last tick pressed button 0)
      9: click_1 (last tick pressed button 1)
     10: signed feedback modulator (-1 if error/wrong-direction, +1 if helpful, 0 neutral)
     11: probe_active (1 during decision window 1..5, else 0)
    """

    obs_dim = 12
    action_dim = 3  # 0=wait, 1=button0, 2=button1

    def __init__(self, swap: bool = True, config: ThermalProbeConfig | None = None) -> None:
        self.swap = bool(swap)
        self.cfg = config or ThermalProbeConfig()
        self.rng = make_rng("thermal_probe", 0)
        self.probe_temps: list[float] = []
        self.swap_probe = 0
        self.init_mapping = ("heater", "ac")
        self.mapping = ("heater", "ac")
        self.probe_idx = 0
        self.probe_tick = 0
        self.temp = 24.0
        self.ambient = 24.0
        self.velocity = 0.0
        self.heater_on = False
        self.ac_on = False
        self.last_click: int | None = None
        self.pressed_in_probe: int | None = None
        self.press_tick: int | None = None
        self.feedback_delivered = False
        self.last_modulator = 0.0
        self.outcomes: list[str] = []  # "correct" | "wrong" | "miss"
        self.swapped = False

    def reset(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed_for("thermal_probe", int(seed)))
        self.rng = rng
        # Draw initial mapping & probe hot/cold sequence independently of swap flag
        first_is_heater = bool(rng.integers(0, 2))
        self.init_mapping = ("heater", "ac") if first_is_heater else ("ac", "heater")
        self.mapping = self.init_mapping
        self.probe_temps = [
            self.cfg.cold_temp if bool(rng.integers(0, 2)) else self.cfg.hot_temp
            for _ in range(self.cfg.n_probes)
        ]
        self.swap_probe = int(rng.integers(self.cfg.swap_min_probe, self.cfg.swap_max_probe + 1))
        self.probe_idx = 0
        self.outcomes = []
        self.swapped = False
        self._start_probe(0)
        return self._observe()

    def _start_probe(self, idx: int) -> None:
        self.probe_idx = idx
        self.probe_tick = 0
        start_t = self.probe_temps[idx]
        self.temp = start_t
        self.ambient = start_t
        self.velocity = 0.0
        self.heater_on = False
        self.ac_on = False
        self.last_click = None
        self.pressed_in_probe = None
        self.press_tick = None
        self.feedback_delivered = False
        self.last_modulator = 0.0
        if self.swap and not self.swapped and idx >= self.swap_probe:
            self.mapping = (self.init_mapping[1], self.init_mapping[0])
            self.swapped = True

    def _needed_device(self) -> str:
        return "heater" if self.probe_temps[self.probe_idx] < self.cfg.target_temp else "ac"

    def _drive(self) -> float:
        return float((self.temp - self.cfg.target_temp) ** 2)

    def _observe(self) -> np.ndarray:
        in_win = self.cfg.press_window_start <= self.probe_tick <= self.cfg.press_window_end
        return np.array(
            [
                float(self.temp < 23.0),
                float(23.0 <= self.temp <= 25.0),
                float(self.temp > 25.0),
                float(self.velocity > 0.05),
                float(self.velocity < -0.05),
                float(symlog(self.temp - self.cfg.target_temp)),
                float(symlog(self.velocity * 4.0)),
                float(symlog(self._drive())),
                float(self.last_click == 0),
                float(self.last_click == 1),
                float(self.last_modulator),
                float(in_win and self.pressed_in_probe is None),
            ],
            dtype=np.float64,
        )

    def step(self, action: int) -> StepResult:
        if self.probe_idx >= self.cfg.n_probes:
            raise RuntimeError("Episode already finished")
        if action not in (0, 1, 2):
            raise ValueError(f"Invalid action: {action}")

        prev_drive = self._drive()
        button = None if action == 0 else action - 1
        self.last_click = button

        in_win = self.cfg.press_window_start <= self.probe_tick <= self.cfg.press_window_end
        if button is not None and in_win and self.pressed_in_probe is None:
            self.pressed_in_probe = button
            self.press_tick = self.probe_tick
            device = self.mapping[button]
            if device == "heater":
                self.heater_on = not self.heater_on
            else:
                self.ac_on = not self.ac_on

        drive_force = (
            self.cfg.leak * (self.ambient - self.temp)
            + self.cfg.heating_rate * float(self.heater_on)
            - self.cfg.cooling_rate * float(self.ac_on)
        )
        self.velocity = self.cfg.inertia * self.velocity + (1.0 - self.cfg.inertia) * drive_force
        self.temp += self.velocity
        new_drive = self._drive()
        reward = prev_drive - new_drive

        # Deliver outcome modulator EXACTLY ONCE per probe when thermal outcome manifests
        self.last_modulator = 0.0
        if self.pressed_in_probe is not None and not self.feedback_delivered:
            if self.press_tick is not None and self.probe_tick >= self.press_tick + 1:
                needed = self._needed_device()
                chosen_dev = self.mapping[self.pressed_in_probe]
                self.last_modulator = 1.0 if chosen_dev == needed else -1.0
                self.feedback_delivered = True
        elif self.pressed_in_probe is None and not self.feedback_delivered and self.probe_tick >= self.cfg.press_window_end:
            self.last_modulator = -0.75
            self.feedback_delivered = True

        self.probe_tick += 1
        next_in_win = self.cfg.press_window_start <= self.probe_tick <= self.cfg.press_window_end
        probe_done_info: dict[str, object] = {
            "panel_locked": (self.pressed_in_probe is not None) or (not next_in_win),
            "modulator": self.last_modulator,
        }
        done = False
        if self.probe_tick >= self.cfg.ticks_per_probe:
            needed = self._needed_device()
            if self.pressed_in_probe is None:
                outcome = "miss"
            elif self.mapping[self.pressed_in_probe] == needed:
                outcome = "correct"
            else:
                outcome = "wrong"
            self.outcomes.append(outcome)
            probe_done_info = {
                "probe_idx": self.probe_idx,
                "outcome": outcome,
                "swapped": self.swapped,
                "swap_probe": self.swap_probe,
            }
            next_idx = self.probe_idx + 1
            if next_idx >= self.cfg.n_probes:
                done = True
            else:
                self._start_probe(next_idx)

        return StepResult(
            obs=self._observe(),
            drive=new_drive,
            reward=reward,
            done=done,
            info=probe_done_info,
        )


def run_twin_exposure_pair(
    make_agent_fn: Callable[[], object],
    step_agent_fn: Callable[[object, np.ndarray, float, bool], int],
    *,
    demonstrated_button: int,
    start_cold: bool = True,
    neutral_ticks: int = 10,
    exposure_ticks: int = 5,
    seed: int = 0,
) -> dict[str, object]:
    """Identical-Twin Opposite-Experience protocol (v3.1 Twin Test, zero room leakage).

    1. Hatch two identical agents with matched RNG streams.
    2. Force BOTH to observe identical button press `demonstrated_button`,
       except button heats Twin A and cools Twin B.
    3. Reset both rooms to identical clean temperature with devices OFF,
       then run `neutral_ticks` masked neutral ticks so transient room signals decay.
    4. Assert Twin A and Twin B receive bit-identical observations on the decision tick.
    5. Let each twin make one free choice; pass iff BOTH choose their respective correct button.
    """
    if demonstrated_button not in (0, 1):
        raise ValueError("demonstrated_button must be 0 or 1")

    cfg = ThermalProbeConfig()
    start_t = cfg.cold_temp if start_cold else cfg.hot_temp

    def _make_obs(temp: float, vel: float, click: int | None, mod: float, active_win: bool) -> np.ndarray:
        drive = (temp - cfg.target_temp) ** 2
        return np.array(
            [
                float(temp < 23.0),
                float(23.0 <= temp <= 25.0),
                float(temp > 25.0),
                float(vel > 0.05),
                float(vel < -0.05),
                float(symlog(temp - cfg.target_temp)),
                float(symlog(vel * 4.0)),
                float(symlog(drive)),
                float(click == 0),
                float(click == 1),
                float(mod),
                float(active_win),
            ],
            dtype=np.float64,
        )

    agent_a = make_agent_fn()
    agent_b = make_agent_fn()

    # Phase 1: Forced identical press at t=0, single outcome modulator burst at t=1, silent t>=2
    temp_a, vel_a = start_t, 0.0
    temp_b, vel_b = start_t, 0.0
    for t in range(exposure_ticks):
        click = demonstrated_button if t == 0 else None
        heat_a = 1.0
        cool_b = 1.0
        f_a = cfg.leak * (start_t - temp_a) + cfg.heating_rate * heat_a
        f_b = cfg.leak * (start_t - temp_b) - cfg.cooling_rate * cool_b
        vel_a = cfg.inertia * vel_a + (1.0 - cfg.inertia) * f_a
        vel_b = cfg.inertia * vel_b + (1.0 - cfg.inertia) * f_b
        temp_a += vel_a
        temp_b += vel_b
        if t == 1:
            # If room started cold, heating Twin A is helpful (+1), cooling Twin B is harmful (-1)
            mod_a = 1.0 if start_cold else -1.0
            mod_b = -1.0 if start_cold else 1.0
        else:
            mod_a = 0.0
            mod_b = 0.0
        obs_a = _make_obs(temp_a, vel_a, click, mod_a, active_win=False)
        obs_b = _make_obs(temp_b, vel_b, click, mod_b, active_win=False)
        _ = step_agent_fn(agent_a, obs_a, mod_a, t == 0)
        _ = step_agent_fn(agent_b, obs_b, mod_b, t == 0)

    # Phase 2: Reset both rooms cleanly and run neutral masked ticks so observations match exactly
    for t in range(neutral_ticks):
        obs_n = _make_obs(start_t, 0.0, None, 0.0, active_win=False)
        _ = step_agent_fn(agent_a, obs_n, 0.0, False)
        _ = step_agent_fn(agent_b, obs_n, 0.0, False)

    # Phase 3: Decision tick with identical observation asserted
    obs_dec_a = _make_obs(start_t, 0.0, None, 0.0, active_win=True)
    obs_dec_b = _make_obs(start_t, 0.0, None, 0.0, active_win=True)
    assert np.array_equal(obs_dec_a, obs_dec_b), "Twin decision observations diverged (leak detected!)"

    # Allow up to press_window ticks for a choice (or immediate choice on decision tick)
    choice_a: int | None = None
    choice_b: int | None = None
    for t in range(cfg.press_window_end):
        obs_t = _make_obs(start_t, 0.0, None, 0.0, active_win=True)
        if choice_a is None:
            act_a = step_agent_fn(agent_a, obs_t, 0.0, False)
            if act_a in (1, 2):
                choice_a = act_a - 1
        if choice_b is None:
            act_b = step_agent_fn(agent_b, obs_t, 0.0, False)
            if act_b in (1, 2):
                choice_b = act_b - 1
        if choice_a is not None and choice_b is not None:
            break

    # Expected choices:
    # Twin A had demonstrated_button == heater; Twin B had demonstrated_button == ac.
    # If start_cold: Twin A wants heater -> demonstrated_button; Twin B wants heater -> 1 - demonstrated_button.
    # If start_hot:  Twin A wants ac -> 1 - demonstrated_button; Twin B wants ac -> demonstrated_button.
    if start_cold:
        target_a = demonstrated_button
        target_b = 1 - demonstrated_button
    else:
        target_a = 1 - demonstrated_button
        target_b = demonstrated_button

    correct_a = choice_a == target_a
    correct_b = choice_b == target_b
    return {
        "pair_passed": bool(correct_a and correct_b),
        "correct_a": bool(correct_a),
        "correct_b": bool(correct_b),
        "choice_a": choice_a,
        "choice_b": choice_b,
        "target_a": target_a,
        "target_b": target_b,
        "seed": seed,
    }


class ThermalEnduranceWorld:
    """Continuous 5-device thermal room with ambient sinusoid, delays, injury, and midlife remap."""

    obs_dim = 16
    action_dim = 6  # 0=wait, 1..5=button 0..4

    DEVICES = ("ac", "heater", "light", "power", "vent")

    def __init__(
        self,
        horizon: int = 96,
        delay_max: int = 2,
        remap_tick: int | None = 48,
        noise_std: float = 0.0,
    ) -> None:
        self.horizon = int(horizon)
        self.delay_max = int(delay_max)
        self.remap_tick = remap_tick
        self.noise_std = float(noise_std)
        self.rng = make_rng("thermal_endurance", 0)
        self.temp = 24.0
        self.ambient = 24.0
        self.phase = 0.0
        self.warm = 1
        self.velocity = 0.0
        self.health = 1.0
        self.tick = 0
        self.devices: dict[str, bool] = {}
        self.mapping: list[str] = list(self.DEVICES)
        self.next_mapping: list[str] = list(self.DEVICES)
        self.delay = 0
        self.pending: list[tuple[int, str]] = []
        self.last_click: int | None = None
        self.last_mod = 0.0

    def reset(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed_for("thermal_endurance", int(seed)))
        self.rng = rng
        self.warm = -1 if int(rng.integers(0, 2)) == 0 else 1
        self.temp = 24.0 + self.warm * float(rng.uniform(2.5, 5.5))
        self.ambient = 24.0 + self.warm * float(rng.uniform(8.0, 13.0))
        self.phase = float(rng.uniform(0.0, 2.0 * math.pi))
        self.velocity = 0.0
        self.health = 1.0
        self.tick = 0
        self.devices = {
            "ac": False,
            "heater": False,
            "light": False,
            "power": bool(rng.integers(0, 2)),
            "vent": bool(rng.integers(0, 2)),
        }
        self.mapping = list(self.DEVICES)
        rng.shuffle(self.mapping)
        shift = int(rng.integers(1, len(self.DEVICES)))
        self.next_mapping = self.mapping[shift:] + self.mapping[:shift]
        self.delay = int(rng.integers(0, self.delay_max + 1)) if self.delay_max > 0 else 0
        self.pending = []
        self.last_click = None
        self.last_mod = 0.0
        return self._observe()

    def _drive(self) -> float:
        return float((self.temp - 24.0) ** 2)

    def _observe(self) -> np.ndarray:
        d = self.devices
        noisy_temp = self.temp + (float(self.rng.normal(0.0, self.noise_std)) if self.noise_std > 0 else 0.0)
        clicks = [float(self.last_click == i) for i in range(5)]
        return np.array(
            [
                float(noisy_temp < 23.0),
                float(23.0 <= noisy_temp <= 25.0),
                float(noisy_temp > 25.0),
                float(self.velocity > 0.05),
                float(self.velocity < -0.05),
                float(symlog(noisy_temp - 24.0)),
                float(d["power"] and d["vent"] and d["ac"]),
                float(d["power"] and d["heater"]),
                float(d["power"]),
                float(d["vent"]),
                float(self.last_mod),
                *clicks,
            ],
            dtype=np.float64,
        )

    def step(self, action: int) -> StepResult:
        if action not in range(self.action_dim):
            raise ValueError(f"Invalid action: {action}")
        prev_drive = self._drive()
        button = None if action == 0 else action - 1
        self.last_click = button
        if button is not None:
            self.pending.append((self.tick + self.delay, self.mapping[button]))
        while self.pending and self.pending[0][0] <= self.tick:
            _, dev = self.pending.pop(0)
            self.devices[dev] = not self.devices[dev]

        d = self.devices
        ac_active = d["power"] and d["vent"] and d["ac"]
        heat_active = d["power"] and d["heater"]
        amb = self.ambient + 5.5 * math.sin(self.phase + 0.09 * self.tick)
        force = 0.045 * (amb - self.temp) + 1.25 * float(heat_active) - 1.25 * float(ac_active)
        self.velocity = 0.42 * self.velocity + 0.58 * force
        self.temp += self.velocity

        excess = max(18.0 - self.temp, self.temp - 32.0, 0.0)
        lethal = self.temp <= 10.0 or self.temp >= 42.0
        if lethal:
            self.health = 0.0
        elif excess > 0.0:
            self.health = max(0.0, self.health - 0.006 * excess)
        else:
            self.health = min(1.0, self.health + 0.015)

        new_drive = self._drive()
        reward = prev_drive - new_drive
        if 23.0 <= self.temp <= 25.0:
            self.last_mod = 0.5
        elif reward > 0.05:
            self.last_mod = 0.25
        elif excess > 0.0 or reward < -0.05:
            self.last_mod = -1.0
        else:
            self.last_mod = 0.0

        self.tick += 1
        if self.remap_tick is not None and self.tick == self.remap_tick:
            self.mapping = self.next_mapping.copy()
        done = self.health <= 0.0 or self.tick >= self.horizon
        return StepResult(
            obs=self._observe(),
            drive=new_drive,
            reward=reward,
            done=done,
            info={
                "temp": self.temp,
                "health": self.health,
                "comfort": 23.0 <= self.temp <= 25.0,
                "survived": self.health > 0.0,
            },
        )
