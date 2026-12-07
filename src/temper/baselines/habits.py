"""Anti-cheat habit policies and privileged domain oracles."""

from __future__ import annotations

import numpy as np


class AlwaysIdlePolicy:
    def reset(self, seed: int = 0) -> None:
        pass

    def act(self, obs: np.ndarray) -> int:
        return 0


class ConstantActionPolicy:
    def __init__(self, action: int = 1) -> None:
        self.action = int(action)

    def reset(self, seed: int = 0) -> None:
        pass

    def act(self, obs: np.ndarray) -> int:
        return self.action


class PeriodicPokePolicy:
    """Reproduces the v3 shortcut that blindly poked button 1 every `period` ticks."""

    def __init__(self, action: int = 1, period: int = 4) -> None:
        self.action = int(action)
        self.period = int(period)
        self.t = 0

    def reset(self, seed: int = 0) -> None:
        self.t = 0

    def act(self, obs: np.ndarray) -> int:
        act = self.action if (self.t % self.period == 0) else 0
        self.t += 1
        return act


class RandomPolicy:
    def __init__(self, action_dim: int, seed: int = 0) -> None:
        self.action_dim = int(action_dim)
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(0, self.action_dim))


class ThermalProbeOraclePolicy:
    """Non-privileged online observer: probes once, infers button polarity from velocity/modulator."""

    def __init__(self) -> None:
        self.heater_button: int | None = None
        self.last_pressed: int | None = None
        self.acted_this_probe = False

    def reset(self, seed: int = 0) -> None:
        self.heater_button = None
        self.last_pressed = None
        self.acted_this_probe = False

    def act(self, obs: np.ndarray) -> int:
        cold = obs[0] > 0.5
        hot = obs[2] > 0.5
        warming = obs[3] > 0.5
        cooling = obs[4] > 0.5
        click0 = obs[8] > 0.5
        click1 = obs[9] > 0.5
        mod = float(obs[10])
        in_win = obs[11] > 0.5

        if click0:
            self.last_pressed = 0
        elif click1:
            self.last_pressed = 1

        # Infer mapping from physical velocity change caused by last press
        if self.last_pressed is not None:
            if warming:
                self.heater_button = self.last_pressed
            elif cooling:
                self.heater_button = 1 - self.last_pressed
            elif mod < -0.5 and self.heater_button is not None:
                # Our believed mapping produced an error -> swap occurred!
                self.heater_button = 1 - self.heater_button
                self.last_pressed = None

        if not in_win:
            self.acted_this_probe = False
            return 0
        if self.acted_this_probe:
            return 0
        self.acted_this_probe = True
        if self.heater_button is None:
            return 1
        want_heater = cold and not hot
        btn = self.heater_button if want_heater else (1 - self.heater_button)
        return btn + 1


class DMSOraclePolicy:
    """Privileged oracle for CognitiveDMSWorld verifying task solvability."""

    def __init__(self, world) -> None:
        self.world = world

    def reset(self, seed: int = 0) -> None:
        pass

    def act(self, obs: np.ndarray) -> int:
        return int(self.world.target)


class ForagingOraclePolicy:
    """Privileged oracle for SeasonalForagingWorld avoiding walls and seeking target color."""

    def __init__(self, world) -> None:
        self.world = world

    def reset(self, seed: int = 0) -> None:
        pass

    def act(self, obs: np.ndarray) -> int:
        target_is_green = self.world.target_color == 2
        g_left, b_left, g_front, b_front, g_right, b_right = obs[0:6]
        w_left, w_front, w_right = obs[6] > 0.5, obs[7] > 0.5, obs[8] > 0.5

        t_left = (g_left > 0.5) if target_is_green else (b_left > 0.5)
        t_front = (g_front > 0.5) if target_is_green else (b_front > 0.5)
        t_right = (g_right > 0.5) if target_is_green else (b_right > 0.5)

        bad_left = (b_left > 0.5) if target_is_green else (g_left > 0.5)
        bad_front = (b_front > 0.5) if target_is_green else (g_front > 0.5)
        bad_right = (b_right > 0.5) if target_is_green else (g_right > 0.5)

        if t_front:
            return 1
        if t_left:
            return 0
        if t_right:
            return 2
        if not w_front and not bad_front:
            return 1
        if not w_left and not bad_left:
            return 0
        if not w_right and not bad_right:
            return 2
        return 0 if not w_left else (2 if not w_right else 1)
