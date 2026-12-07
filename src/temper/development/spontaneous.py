"""Pre-experience Spontaneous Activity (SA) phase using learnable Ornstein-Uhlenbeck waves (#13)."""

from __future__ import annotations

import numpy as np


class SpontaneousActivityPhase:
    """Generates correlated pre-birth sensory waves through an evolved Ornstein-Uhlenbeck process."""

    def __init__(
        self,
        obs_dim: int,
        mu: np.ndarray | None = None,
        alpha: float = 0.2,
        sigma: float = 0.35,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.mu = np.zeros(self.obs_dim, dtype=np.float64) if mu is None else np.asarray(mu, dtype=np.float64)
        self.alpha = float(np.clip(alpha, 0.01, 1.0))
        self.sigma = float(np.clip(sigma, 0.0, 2.0))

    def run(
        self,
        agent,
        steps: int,
        rng: np.random.Generator,
        modulator_amp: float = -0.25,
    ) -> int:
        """Drive `agent` for `steps` pre-birth ticks using the exact same plasticity machinery."""
        if steps <= 0:
            return 0
        state = self.mu.copy()
        for t in range(steps):
            noise = rng.normal(0.0, self.sigma, size=self.obs_dim)
            state = state + self.alpha * (self.mu - state) + noise
            # Alternate mild negative/zero internal homeostasis pulses to sculpt early attractors
            mod = modulator_amp if (t % 4 == 3) else 0.0
            agent.act(np.tanh(state), modulator=mod, salience=0.2)
        agent.reset_for_new_episode_keep_memory()
        return steps
