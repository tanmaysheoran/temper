"""PyTorch CPU Tiny Causal Transformer baseline (1 block, 1 head, 64-tick window)."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn


class TinyCausalTransformerPolicy(nn.Module):
    """Single-block, single-head causal Transformer matching v3-comparison specification."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        d_model: int = 16,
        nhead: int = 1,
        d_ff: int = 32,
        context_len: int = 64,
    ) -> None:
        super().__init__()
        torch.set_num_threads(1)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)
        self.context_len = int(context_len)

        self.in_proj = nn.Linear(self.obs_dim, self.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.context_len, self.d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.block = nn.TransformerEncoder(encoder_layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Linear(self.d_model, self.action_dim)
        self._buffer: deque[np.ndarray] = deque(maxlen=self.context_len)

    def reset_state(self) -> None:
        self._buffer.clear()

    def forward_sequence(self, seq: torch.Tensor) -> torch.Tensor:
        """seq shape: (B, T, obs_dim) -> logits (B, T, action_dim)."""
        bsz, seq_len, _ = seq.shape
        if seq_len > self.context_len:
            seq = seq[:, -self.context_len :, :]
            seq_len = self.context_len
        h = self.in_proj(seq) + self.pos_emb[:, :seq_len, :]
        mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=seq.device), diagonal=1)
        out = self.block(h, mask=mask)
        return self.head(out)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True, rng: np.random.Generator | None = None) -> int:
        self._buffer.append(np.asarray(obs, dtype=np.float32))
        arr = np.stack(list(self._buffer), axis=0)
        seq = torch.from_numpy(arr).unsqueeze(0)
        logits = self.forward_sequence(seq)[0, -1]
        if deterministic:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits, dim=-1).numpy()
        if rng is None:
            return int(np.random.choice(self.action_dim, p=probs))
        return int(rng.choice(self.action_dim, p=probs))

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
