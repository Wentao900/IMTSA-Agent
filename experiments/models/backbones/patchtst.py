"""PatchTST-style stub backbone (shape-compatible, deterministic)."""

from __future__ import annotations

import torch
import torch.nn as nn


class StubPatchTST(nn.Module):
    """Minimal temporal encoder for logic tests; not full PatchTST paper impl."""

    def __init__(
        self,
        n_channels: int = 20,
        lookback: int = 60,
        d_model: int = 64,
        horizon: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.lookback = lookback
        self.horizon = horizon
        flat = lookback * n_channels
        self.net = nn.Sequential(
            nn.Linear(flat, d_model),
            nn.ReLU(),
            nn.Linear(d_model, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        b = x.shape[0]
        flat = x.reshape(b, -1)
        return self.net(flat)


class StubITransformer(nn.Module):
    def __init__(self, n_channels: int = 20, lookback: int = 60, horizon: int = 1, seed: int = 43):
        super().__init__()
        self.encoder = StubPatchTST(n_channels, lookback, 32, horizon, seed=seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
