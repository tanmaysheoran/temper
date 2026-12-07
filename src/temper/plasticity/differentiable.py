"""PyTorch CPU differentiable plasticity (#15) and Titans surprise-gated memory (#34)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiablePlasticLayer(nn.Module):
    """Miconi et al. (2018) differentiable Hebbian/Oja plastic layer: W_eff = W_base + alpha * H."""

    def __init__(self, in_features: int, out_features: int, eta: float = 0.1, oja: bool = True) -> None:
        super().__init__()
        torch.set_num_threads(1)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.oja = bool(oja)

        self.w_base = nn.Parameter(torch.randn(out_features, in_features) * (0.5 / (in_features ** 0.5)))
        self.alpha = nn.Parameter(torch.full((out_features, in_features), 0.1))
        self.eta = nn.Parameter(torch.tensor(float(eta)))

    def init_trace(self, batch_size: int = 1) -> torch.Tensor:
        return torch.zeros(batch_size, self.out_features, self.in_features, dtype=self.w_base.dtype)

    def forward(
        self,
        x: torch.Tensor,
        trace: torch.Tensor,
        modulator: float | torch.Tensor = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, in_features), trace: (B, out_features, in_features) -> (y, next_trace)."""
        w_eff = self.w_base.unsqueeze(0) + self.alpha.unsqueeze(0) * trace
        y = torch.tanh(torch.bmm(w_eff, x.unsqueeze(-1)).squeeze(-1))
        eta = torch.clamp(self.eta, 0.0, 1.0) * modulator
        hebb = torch.bmm(y.unsqueeze(-1), x.unsqueeze(1))
        if self.oja:
            # Oja normalization prevents Hebbian explosion during long rollouts
            decay = (y.unsqueeze(-1) ** 2) * trace
            next_trace = trace + eta * (hebb - decay)
        else:
            next_trace = (1.0 - eta) * trace + eta * hebb
        next_trace = torch.clamp(next_trace, -2.0, 2.0)
        return y, next_trace


class TitansSurpriseMemory(nn.Module):
    """Behrouz et al. (2025) Titans test-time MLP memory with surprise momentum & forgetting gate."""

    def __init__(self, key_dim: int, val_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        torch.set_num_threads(1)
        self.key_dim = int(key_dim)
        self.val_dim = int(val_dim)
        self.hidden_dim = int(hidden_dim)

        # Initial meta-learned weights M_0
        self.w1_init = nn.Parameter(torch.randn(hidden_dim, key_dim) * (1.0 / (key_dim ** 0.5)))
        self.w2_init = nn.Parameter(torch.randn(val_dim, hidden_dim) * (1.0 / (hidden_dim ** 0.5)))
        # Learnable gating parameters (forgetting alpha, momentum eta, step lr theta)
        self.logit_forget = nn.Parameter(torch.tensor(-3.0))  # sigmoid ~ 0.047
        self.logit_momentum = nn.Parameter(torch.tensor(0.5))  # sigmoid ~ 0.62
        self.log_lr = nn.Parameter(torch.tensor(-1.5))

    def init_memory(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (W1, W2, S1, S2) initialized from meta-parameters."""
        w1 = self.w1_init.clone()
        w2 = self.w2_init.clone()
        s1 = torch.zeros_like(w1)
        s2 = torch.zeros_like(w2)
        return w1, w2, s1, s2

    def query(self, k: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        w1, w2, _, _ = state
        h = F.silu(F.linear(k, w1))
        return F.linear(h, w2)

    def write(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        use_forgetting: bool = True,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], float]:
        """One test-time surprise-momentum gradient update on ||M(k) - v||^2."""
        w1, w2, s1, s2 = state
        k_1d = k.view(1, self.key_dim)
        v_1d = v.view(1, self.val_dim)

        # Analytical gradient of 0.5 * ||W2 @ silu(W1 @ k) - v||^2
        z1 = F.linear(k_1d, w1)
        sig = torch.sigmoid(z1)
        h = z1 * sig  # silu
        pred = F.linear(h, w2)
        err = pred - v_1d
        loss_val = float(0.5 * torch.mean(err * err).item())

        grad_w2 = err.t() @ h
        dh = err @ w2
        dsilu = sig * (1.0 + z1 * (1.0 - sig))
        dz1 = dh * dsilu
        grad_w1 = dz1.t() @ k_1d

        eta = torch.sigmoid(self.logit_momentum)
        theta = torch.exp(self.log_lr)
        alpha = torch.sigmoid(self.logit_forget) if use_forgetting else 0.0

        s1_new = eta * s1 - theta * grad_w1
        s2_new = eta * s2 - theta * grad_w2
        w1_new = (1.0 - alpha) * w1 + s1_new
        w2_new = (1.0 - alpha) * w2 + s2_new
        return (w1_new, w2_new, s1_new, s2_new), loss_val
