"""Benna & Fusi (2016) bidirectional multi-timescale synaptic cascade + Titans active forgetting."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from temper.config import CascadeConfig


class BennaFusiCascade:
    """Exact matrix-exponential implementation of bidirectional multi-timescale synaptic dynamics.

    Each synapse holds `m = config.depth` internal variables (u_0, u_1, ..., u_{m-1}) with
    exponentially increasing capacities C_k = c0 * beta^k and conductances g_k = g0 * beta^{-k}.
    Readout efficacy is u_0 = U[..., 0].
    When forget_rate == 0 and no clipping occurs, sum_k C_k u_k is conserved to machine precision.
    """

    def __init__(self, shape: tuple[int, ...], config: CascadeConfig) -> None:
        config.validate()
        self.shape = tuple(shape)
        self.config = config
        self.m = int(config.depth)
        k = np.arange(self.m, dtype=np.float64)
        self.capacities = config.c0 * (config.beta ** k)
        self.conductances = config.g0 * (config.beta ** (-np.arange(max(self.m - 1, 1), dtype=np.float64)))
        self.bounds = config.max_bound * np.maximum(0.25, 1.0 - 0.12 * k)

        # Build m x m continuous-time generator matrix L: dU/dt = L @ U
        L = np.zeros((self.m, self.m), dtype=np.float64)
        for i in range(self.m - 1):
            g = self.conductances[i]
            L[i, i] -= g / self.capacities[i]
            L[i, i + 1] += g / self.capacities[i]
            L[i + 1, i] += g / self.capacities[i + 1]
            L[i + 1, i + 1] -= g / self.capacities[i + 1]
        if config.forget_rate > 0.0:
            L[self.m - 1, self.m - 1] -= config.forget_rate / self.capacities[self.m - 1]

        self.generator = L
        self.transition = expm(L * config.dt)  # Unconditionally stable for any dt
        self.U = np.zeros((*self.shape, self.m), dtype=np.float64)
        self.last_saturation_fraction = 0.0

    @property
    def efficacy(self) -> np.ndarray:
        return self.U[..., 0]

    def reset(self, init_u0: np.ndarray, mask: np.ndarray | None = None) -> None:
        self.U.fill(0.0)
        u0 = np.asarray(init_u0, dtype=np.float64)
        if mask is not None:
            u0 = np.where(mask, u0, 0.0)
        self.U[..., 0] = np.clip(u0, -self.bounds[0], self.bounds[0])
        self.last_saturation_fraction = 0.0

    def conserved_quantity(self) -> np.ndarray:
        """Return sum_k C_k * u_k per synapse (nearly conserved when forget_rate is small)."""
        return np.tensordot(self.U, self.capacities, axes=([-1], [0]))

    def apply_update(
        self,
        delta_u0: np.ndarray,
        active_mask: np.ndarray | None = None,
        salience: float = 0.0,
        event_mask: np.ndarray | None = None,
        forget_boost: float = 0.0,
    ) -> None:
        """Inject plasticity update into u_0 (and optionally u_1 under high salience) and diffuse."""
        du0 = np.asarray(delta_u0, dtype=np.float64)
        if active_mask is not None:
            du0 = np.where(active_mask, du0, 0.0)

        if forget_boost > 0.0 and self.config.forget_rate > 0.0:
            keep = 1.0 - float(np.clip(forget_boost, 0.0, 0.9))
            if event_mask is not None:
                ev_f = np.asarray(event_mask, dtype=bool)
                if active_mask is not None:
                    ev_f = ev_f & active_mask
                if np.any(ev_f):
                    self.U[ev_f] *= keep
            else:
                self.U *= keep

        self.U[..., 0] += du0
        if self.m >= 2 and salience > 0.0 and self.config.salience_inject > 0.0:
            # Direct deeper-variable salience injection (#39 Sec. 3)
            self.U[..., 1] += float(salience * self.config.salience_inject) * du0

        if self.m == 1 and self.config.forget_rate > 0.0:
            decay = float(self.transition[0, 0])
            if self.config.event_triggered and event_mask is not None:
                ev = np.asarray(event_mask, dtype=bool)
                if active_mask is not None:
                    ev = ev & active_mask
                if np.any(ev):
                    self.U[ev, 0] *= decay
            else:
                self.U *= decay
        elif self.m > 1 or self.config.forget_rate > 0.0:
            if self.config.event_triggered and event_mask is not None:
                ev = np.asarray(event_mask, dtype=bool)
                if active_mask is not None:
                    ev = ev & active_mask
                if np.any(ev):
                    self.U[ev] = self.U[ev] @ self.transition.T
            else:
                self.U = self.U @ self.transition.T

        if active_mask is not None:
            self.U[~active_mask] = 0.0

        # Tapered bounds per timescale level (#39 Fig. S1)
        b_view = self.bounds.reshape((1,) * len(self.shape) + (self.m,))
        np.clip(self.U, -b_view, b_view, out=self.U)
        if active_mask is not None and np.any(active_mask):
            sat = np.abs(self.U[active_mask, 0]) >= (self.bounds[0] - 1e-6)
            self.last_saturation_fraction = float(np.mean(sat))
        else:
            sat = np.abs(self.U[..., 0]) >= (self.bounds[0] - 1e-6)
            self.last_saturation_fraction = float(np.mean(sat))
