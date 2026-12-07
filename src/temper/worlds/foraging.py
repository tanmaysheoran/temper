"""Yaman et al. (2021) Non-Stationary Seasonal Foraging Grid World."""

from __future__ import annotations

import numpy as np

from temper.rng import seed_for
from .base import StepResult

# Cell codes: 0=empty, 1=wall, 2=green, 3=blue
EMPTY, WALL, GREEN, BLUE = 0, 1, 2, 3
# Directions: 0=N, 1=E, 2=S, 3=W
DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))


class SeasonalForagingWorld:
    """Grid foraging with 4 alternating Summer/Winter seasons and invariant walls.

    Summer seasons reward collecting GREEN (+1) and punish BLUE (-1).
    Winter seasons reverse item contingencies: BLUE (+1), GREEN (-1).
    Walls are always punished (-1), providing a cross-skill interference probe right after flips.

    Observation vector (10 dims):
      0..1: left cell (is_green, is_blue)
      2..3: front cell (is_green, is_blue)
      4..5: right cell (is_green, is_blue)
      6:    left cell is wall
      7:    front cell is wall
      8:    right cell is wall
      9:    last signed reinforcement modulator (-1, 0, +1)
    """

    obs_dim = 10
    action_dim = 3  # 0=turn_left, 1=straight, 2=turn_right

    def __init__(
        self,
        grid_size: int = 20,
        n_items_per_color: int = 16,
        steps_per_season: int = 200,
        n_seasons: int = 4,
        random_explore_prob: float = 0.02,
    ) -> None:
        self.grid_size = int(grid_size)
        self.n_items_per_color = int(n_items_per_color)
        self.steps_per_season = int(steps_per_season)
        self.n_seasons = int(n_seasons)
        self.random_explore_prob = float(random_explore_prob)
        self.rng = np.random.default_rng(0)
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int8)
        self.agent_r = 1
        self.agent_c = 1
        self.heading = 1
        self.step_count = 0
        self.last_mod = 0.0
        self.correct_items = 0
        self.wrong_items = 0
        self.wall_hits = 0
        self.wall_hits_post_flip = 0
        self.wall_hits_steady = 0

    def reset(self, seed: int) -> np.ndarray:
        self.rng = np.random.default_rng(seed_for("foraging", int(seed)))
        g = np.zeros((self.grid_size, self.grid_size), dtype=np.int8)
        g[0, :] = WALL
        g[-1, :] = WALL
        g[:, 0] = WALL
        g[:, -1] = WALL
        self.grid = g
        self.agent_r = self.grid_size // 2
        self.agent_c = self.grid_size // 2
        self.heading = int(self.rng.integers(0, 4))
        for color in (GREEN, BLUE):
            for _ in range(self.n_items_per_color):
                self._spawn_item(color)
        self.step_count = 0
        self.last_mod = 0.0
        self.correct_items = 0
        self.wrong_items = 0
        self.wall_hits = 0
        self.wall_hits_post_flip = 0
        self.wall_hits_steady = 0
        return self._observe()

    def _spawn_item(self, color: int) -> None:
        for _ in range(200):
            r = int(self.rng.integers(1, self.grid_size - 1))
            c = int(self.rng.integers(1, self.grid_size - 1))
            if (r, c) != (self.agent_r, self.agent_c) and self.grid[r, c] == EMPTY:
                self.grid[r, c] = color
                return

    @property
    def season(self) -> int:
        return min(self.n_seasons - 1, self.step_count // self.steps_per_season)

    @property
    def target_color(self) -> int:
        return GREEN if self.season % 2 == 0 else BLUE

    def _cell_ahead(self, rel_dir: int) -> int:
        d = (self.heading + rel_dir) % 4
        dr, dc = DIRS[d]
        nr, nc = self.agent_r + dr, self.agent_c + dc
        if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size):
            return WALL
        return int(self.grid[nr, nc])

    def _observe(self) -> np.ndarray:
        left = self._cell_ahead(-1)
        front = self._cell_ahead(0)
        right = self._cell_ahead(1)
        return np.array(
            [
                float(left == GREEN),
                float(left == BLUE),
                float(front == GREEN),
                float(front == BLUE),
                float(right == GREEN),
                float(right == BLUE),
                float(left == WALL),
                float(front == WALL),
                float(right == WALL),
                float(self.last_mod),
            ],
            dtype=np.float64,
        )

    def step(self, action: int) -> StepResult:
        if action not in (0, 1, 2):
            raise ValueError(f"Invalid foraging action: {action}")
        random_action = False
        if self.random_explore_prob > 0.0 and self.rng.random() < self.random_explore_prob:
            action = int(self.rng.integers(0, 3))
            random_action = True

        # Snapshot sensory state before move for Yaman empty-space turn penalty
        left_c = self._cell_ahead(-1)
        front_c = self._cell_ahead(0)
        right_c = self._cell_ahead(1)
        all_empty = (left_c == EMPTY) and (front_c == EMPTY) and (right_c == EMPTY)

        if action == 0:
            self.heading = (self.heading - 1) % 4
        elif action == 2:
            self.heading = (self.heading + 1) % 4

        dr, dc = DIRS[self.heading]
        nr, nc = self.agent_r + dr, self.agent_c + dc
        cell = int(self.grid[nr, nc])

        season_tick = self.step_count % self.steps_per_season
        post_flip = self.season > 0 and season_tick < 40
        reward = 0.0
        drive = 0.2
        self.last_mod = 0.0

        if cell == WALL:
            self.wall_hits += 1
            if post_flip:
                self.wall_hits_post_flip += 1
            else:
                self.wall_hits_steady += 1
            reward = -0.5
            drive = 1.0
            self.last_mod = -1.0
            # Bounce back cleanly
            self.heading = (self.heading + 2) % 4
        else:
            self.agent_r, self.agent_c = nr, nc
            if cell in (GREEN, BLUE):
                is_good = cell == self.target_color
                if is_good:
                    self.correct_items += 1
                    reward = 1.0
                    drive = 0.0
                    self.last_mod = 1.0
                else:
                    self.wrong_items += 1
                    reward = -1.0
                    drive = 1.0
                    self.last_mod = -1.0
                self.grid[nr, nc] = EMPTY
                self._spawn_item(cell)
            elif action == 1:
                reward = 0.02
                self.last_mod = 0.2
            elif all_empty:
                # Punish spinning in empty space (Yaman et al. #05 App. C.1)
                reward = -0.05
                self.last_mod = -0.5

        self.step_count += 1
        total_steps = self.steps_per_season * self.n_seasons
        done = self.step_count >= total_steps
        return StepResult(
            obs=self._observe(),
            drive=drive,
            reward=reward,
            done=done,
            info={
                "season": self.season,
                "correct_items": self.correct_items,
                "wrong_items": self.wrong_items,
                "wall_hits": self.wall_hits,
                "wall_hits_post_flip": self.wall_hits_post_flip,
                "wall_hits_steady": self.wall_hits_steady,
                "modulator": self.last_mod,
                "random_action": random_action,
            },
        )
