"""PyTorch CPU compact recurrent baseline (GRU / tanh-RNN) with ES & autograd support."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class SmallRNNPolicy(nn.Module):
    """Compact recurrent policy matched for ES parameter search or actor-critic BPTT."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 16,
        cell: str = "gru",
    ) -> None:
        super().__init__()
        torch.set_num_threads(1)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.cell_type = cell.lower()
        if self.cell_type == "gru":
            self.rnn = nn.GRUCell(self.obs_dim, self.hidden_dim)
        elif self.cell_type == "tanh":
            self.rnn = nn.RNNCell(self.obs_dim, self.hidden_dim, nonlinearity="tanh")
        else:
            raise ValueError(f"Unsupported RNN cell: {cell}")
        self.head = nn.Linear(self.hidden_dim, self.action_dim)
        self.h: torch.Tensor | None = None

    def reset_state(self) -> None:
        self.h = torch.zeros(1, self.hidden_dim, dtype=torch.float32)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True, rng: np.random.Generator | None = None) -> int:
        if self.h is None:
            self.reset_state()
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        self.h = self.rnn(x, self.h)
        logits = self.head(self.h).squeeze(0)
        if deterministic:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits, dim=-1).numpy()
        if rng is None:
            return int(np.random.choice(self.action_dim, p=probs))
        return int(rng.choice(self.action_dim, p=probs))

    def forward_step(self, obs_t: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        next_h = self.rnn(obs_t, h)
        logits = self.head(next_h)
        return logits, next_h

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([p.detach().cpu().numpy().ravel() for p in self.parameters()]).astype(np.float64)

    @torch.no_grad()
    def set_flat_params(self, vec: np.ndarray) -> None:
        arr = np.asarray(vec, dtype=np.float32)
        offset = 0
        for p in self.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(arr[offset : offset + n].reshape(p.shape)))
            offset += n
        if offset != arr.size:
            raise ValueError(f"Expected {offset} parameters, got {arr.size}")
