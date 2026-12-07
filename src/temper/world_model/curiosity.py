"""Pathak et al. (2017) Intrinsic Curiosity Module (ICM) in PyTorch CPU (#42)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class IntrinsicCuriosityModule(nn.Module):
    """Inverse + forward dynamics predictive curiosity immune to uncontrollable Noisy-TV distractors."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        latent_dim: int = 16,
        eta: float = 0.5,
        beta: float = 0.2,
        lr: float = 3e-3,
    ) -> None:
        super().__init__()
        torch.set_num_threads(1)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.eta = float(eta)
        self.beta = float(beta)

        self.encoder = nn.Sequential(
            nn.Linear(self.obs_dim, 32),
            nn.ReLU(),
            nn.Linear(32, self.latent_dim),
        )
        self.inverse_head = nn.Sequential(
            nn.Linear(2 * self.latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, self.action_dim),
        )
        self.forward_head = nn.Sequential(
            nn.Linear(self.latent_dim + self.action_dim, 32),
            nn.ReLU(),
            nn.Linear(32, self.latent_dim),
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def observe_transition(
        self,
        obs_t: np.ndarray,
        action: int,
        obs_next: np.ndarray,
        train: bool = True,
    ) -> dict[str, float]:
        """Compute intrinsic curiosity reward r_cur = 0.5 * eta * ||phi_hat - phi_next||^2 and update online."""
        s_t = torch.as_tensor(obs_t, dtype=torch.float32).view(1, self.obs_dim)
        s_next = torch.as_tensor(obs_next, dtype=torch.float32).view(1, self.obs_dim)
        a_idx = torch.tensor([int(action)], dtype=torch.long)
        a_onehot = F.one_hot(a_idx, num_classes=self.action_dim).float()

        phi_t = self.encoder(s_t)
        phi_next = self.encoder(s_next)

        # Inverse dynamics predicts action strictly from controllable latent changes
        inv_logits = self.inverse_head(torch.cat([phi_t, phi_next], dim=-1))
        inv_loss = F.cross_entropy(inv_logits, a_idx)

        # Forward dynamics predicts next controllable latent state given action
        phi_hat = self.forward_head(torch.cat([phi_t.detach(), a_onehot], dim=-1))
        fwd_err = 0.5 * torch.sum((phi_hat - phi_next.detach()) ** 2, dim=-1)
        fwd_loss = fwd_err.mean()

        if train:
            loss = (1.0 - self.beta) * inv_loss + self.beta * fwd_loss
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        curiosity = float(self.eta * fwd_err.item())
        return {
            "curiosity": curiosity,
            "inv_loss": float(inv_loss.item()),
            "fwd_loss": float(fwd_loss.item()),
        }
