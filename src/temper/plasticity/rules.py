"""Local biologically plausible plasticity rules: ErrorGatedABCD, NodePerturbation, BioRandomFeedback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from temper.config import PlasticityConfig
from temper.substrate.homeostasis import l2_normalize_incoming, oja_decay


@dataclass
class ErrorGatedABCDParams:
    """12-parameter local plasticity rule split across positive vs. negative reinforcement.

    Includes explicit silent-postsynaptic recruitment `e_neg` / `e_pos` corresponding to
    Yaman et al. (#05) Rule ID:1's `(pre=1, post=0, m=-1) -> +1` discovery.
    """

    eta_pos: float = 0.0
    a_pos: float = 0.0
    b_pos: float = 0.0
    c_pos: float = 0.0
    d_pos: float = 0.0
    e_pos: float = 0.0
    eta_neg: float = 0.15
    a_neg: float = -1.0
    b_neg: float = 0.0
    c_neg: float = 0.0
    d_neg: float = 0.0
    e_neg: float = 0.8

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "ErrorGatedABCDParams":
        arr = np.asarray(vec, dtype=np.float64)
        if arr.size != 12:
            raise ValueError(f"Expected 12 parameters, got {arr.size}")
        return cls(
            eta_pos=float(np.clip(arr[0], 0.0, 1.0)),
            a_pos=float(np.clip(arr[1], -2.0, 2.0)),
            b_pos=float(np.clip(arr[2], -2.0, 2.0)),
            c_pos=float(np.clip(arr[3], -2.0, 2.0)),
            d_pos=float(np.clip(arr[4], -2.0, 2.0)),
            e_pos=float(np.clip(arr[5], -2.0, 2.0)),
            eta_neg=float(np.clip(arr[6], 0.0, 1.0)),
            a_neg=float(np.clip(arr[7], -2.0, 2.0)),
            b_neg=float(np.clip(arr[8], -2.0, 2.0)),
            c_neg=float(np.clip(arr[9], -2.0, 2.0)),
            d_neg=float(np.clip(arr[10], -2.0, 2.0)),
            e_neg=float(np.clip(arr[11], -2.0, 2.0)),
        )

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.eta_pos, self.a_pos, self.b_pos, self.c_pos, self.d_pos, self.e_pos,
                self.eta_neg, self.a_neg, self.b_neg, self.c_neg, self.d_neg, self.e_neg,
            ],
            dtype=np.float64,
        )


class ErrorGatedABCDRule:
    """Error/surprise-gated local ABCD + silent-post recruitment rule with eligibility traces."""

    def __init__(self, n_nodes: int, config: PlasticityConfig, params: ErrorGatedABCDParams | None = None) -> None:
        config.validate()
        self.n = int(n_nodes)
        self.config = config
        self.params = params or ErrorGatedABCDParams()
        self.trace_corr = np.zeros((self.n, self.n), dtype=np.float64)
        self.trace_pre = np.zeros((self.n, self.n), dtype=np.float64)
        self.trace_post = np.zeros((self.n, self.n), dtype=np.float64)
        self.trace_silent = np.zeros((self.n, self.n), dtype=np.float64)
        self.last_delta = np.zeros((self.n, self.n), dtype=np.float64)

    def reset(self) -> None:
        self.trace_corr.fill(0.0)
        self.trace_pre.fill(0.0)
        self.trace_post.fill(0.0)
        self.trace_silent.fill(0.0)
        self.last_delta.fill(0.0)

    def record_activity(self, pre_r: np.ndarray, post_r: np.ndarray, mask: np.ndarray) -> None:
        """Update local pre/post eligibility traces for active edges."""
        g = self.config.trace_decay
        pre = np.asarray(pre_r, dtype=np.float64).ravel()
        post = np.asarray(post_r, dtype=np.float64).ravel()
        # Map [-1, 1] tanh or [0, 1] LIF activations cleanly for silent-post recruitment:
        # pre_pos captures positive presynaptic drive; post_silence is 1 when postsynaptic neuron is suppressed/idle.
        pre_pos = np.clip(pre, 0.0, 1.0)
        post_01 = np.clip(0.5 * (post + 1.0), 0.0, 1.0)
        post_silence = 1.0 - post_01

        self.trace_corr = g * self.trace_corr + np.outer(post, pre)
        self.trace_pre = g * self.trace_pre + pre[None, :]
        self.trace_post = g * self.trace_post + post[:, None]
        self.trace_silent = g * self.trace_silent + np.outer(post_silence, pre_pos)
        if mask is not None:
            self.trace_corr *= mask
            self.trace_pre *= mask
            self.trace_post *= mask
            self.trace_silent *= mask

    def compute_delta(
        self,
        modulator: float,
        mask: np.ndarray,
        lr_scale: np.ndarray | float = 1.0,
    ) -> np.ndarray:
        """Compute signed synaptic weight delta driven by modulator m_t in [-1, 1]."""
        m = float(np.clip(modulator, -1.0, 1.0))
        p = self.params
        if abs(m) < 1e-9 or self.config.rule == "none":
            self.last_delta.fill(0.0)
            return np.zeros_like(self.last_delta)

        if m > 0.0:
            if self.config.quiesce_on_positive or p.eta_pos <= 0.0:
                self.last_delta.fill(0.0)
                return np.zeros_like(self.last_delta)
            raw = p.eta_pos * m * (
                p.a_pos * self.trace_corr
                + p.b_pos * self.trace_pre
                + p.c_pos * self.trace_post
                + p.d_pos
                + p.e_pos * self.trace_silent
            )
        else:
            if p.eta_neg <= 0.0:
                self.last_delta.fill(0.0)
                return np.zeros_like(self.last_delta)
            raw = p.eta_neg * abs(m) * (
                p.a_neg * self.trace_corr
                + p.b_neg * self.trace_pre
                + p.c_neg * self.trace_post
                + p.d_neg
                + p.e_neg * self.trace_silent
            )

        delta = np.clip(raw * lr_scale, -self.config.clip_update, self.config.clip_update)
        delta = np.where(mask, delta, 0.0)
        self.last_delta = delta.copy()
        return delta


class NodePerturbationRule:
    """Miconi (2023) reward-modulated node-perturbation eligibility traces."""

    def __init__(self, n_nodes: int, eta: float = 0.05, trace_decay: float = 0.9, clip_update: float = 0.5) -> None:
        self.n = int(n_nodes)
        self.eta = float(eta)
        self.trace_decay = float(trace_decay)
        self.clip_update = float(clip_update)
        self.H = np.zeros((self.n, self.n), dtype=np.float64)
        self.last_delta = np.zeros((self.n, self.n), dtype=np.float64)

    def reset(self) -> None:
        self.H.fill(0.0)
        self.last_delta.fill(0.0)

    def record_perturbation(self, delta_x: np.ndarray, pre_r: np.ndarray, mask: np.ndarray) -> None:
        self.H = self.trace_decay * self.H + (1.0 - self.trace_decay) * np.outer(delta_x.ravel(), pre_r.ravel())
        self.H *= mask

    def compute_delta(self, modulator: float, mask: np.ndarray) -> np.ndarray:
        delta = np.clip(self.eta * float(modulator) * self.H, -self.clip_update, self.clip_update)
        delta = np.where(mask, delta, 0.0)
        self.last_delta = delta
        return delta


class BioRandomFeedbackRule:
    """Shervani-Tabar & Rosenbaum (2023) F_bio = F_0 + F_eHebb + F_Oja rule without weight transport."""

    def __init__(
        self,
        post_dim: int,
        pre_dim: int,
        err_dim: int,
        seed: int = 0,
        c0: float = 0.05,
        c1: float = 0.05,
        c2: float = 0.02,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.B = rng.normal(0.0, 1.0 / np.sqrt(max(err_dim, 1)), size=(post_dim, err_dim))
        self.c0 = float(c0)
        self.c1 = float(c1)
        self.c2 = float(c2)

    def compute_delta(self, W: np.ndarray, pre_r: np.ndarray, post_r: np.ndarray, err: np.ndarray) -> np.ndarray:
        """Compute local update F_0 + F_eHebb + F_Oja using fixed random feedback B."""
        mod_err = self.B @ err
        f0 = self.c0 * np.outer(mod_err, pre_r)
        f_ehebb = self.c1 * np.outer(mod_err * post_r, pre_r)
        f_oja = self.c2 * oja_decay(W, post_r)
        return f0 + f_ehebb + f_oja


def apply_plastic_step(
    substrate,
    cascade,
    rule: ErrorGatedABCDRule,
    pre_r: np.ndarray,
    post_r: np.ndarray,
    modulator: float,
    salience: float = 0.0,
    lr_scale: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Convenience helper uniting local rule -> Benna-Fusi cascade -> optional L2 normalization."""
    mask = substrate.topology.adjacency
    rule.record_activity(pre_r, post_r, mask)
    delta = rule.compute_delta(modulator, mask, lr_scale=lr_scale)
    event_mask = np.abs(delta) > 1e-12
    cascade.apply_update(delta, active_mask=mask, salience=salience, event_mask=event_mask)
    if substrate.config.l2_norm and rule.config.normalize_after_update and np.any(event_mask):
        cascade.U[..., 0] = l2_normalize_incoming(cascade.U[..., 0], mask, gain=substrate.config.l2_gain)
    return delta
