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


class NativePatchTST(nn.Module):
    """Compact PatchTST-style encoder.

    It uses patching over the time dimension, a Transformer encoder over patches,
    and a horizon projection. This is a native implementation suitable for real
    experiments without vendoring an external repository.
    """

    def __init__(
        self,
        n_channels: int = 20,
        lookback: int = 60,
        d_model: int = 64,
        horizon: int = 1,
        patch_len: int = 16,
        stride: int = 8,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.lookback = lookback
        self.horizon = horizon
        self.patch_len = patch_len
        self.stride = stride
        self.n_channels = n_channels
        n_patches = max(1, (lookback - patch_len) // stride + 1)
        self.patch_proj = nn.Linear(patch_len * n_channels, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, n_patches, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, horizon))

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        # x [B,L,C] -> [B,N,patch_len*C]
        if x.shape[1] < self.patch_len:
            pad = self.patch_len - x.shape[1]
            x = torch.cat([torch.zeros(x.shape[0], pad, x.shape[2], device=x.device), x], dim=1)
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        # unfold returns [B,N,C,patch_len]
        patches = patches.permute(0, 1, 3, 2).reshape(x.shape[0], patches.shape[1], -1)
        return patches

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self._patchify(x)
        z = self.patch_proj(patches)
        z = z + self.pos_emb[:, : z.shape[1], :]
        z = self.encoder(z)
        pooled = z.mean(dim=1)
        return self.head(pooled)


class StubITransformer(nn.Module):
    def __init__(self, n_channels: int = 20, lookback: int = 60, horizon: int = 1, seed: int = 43):
        super().__init__()
        self.encoder = StubPatchTST(n_channels, lookback, 32, horizon, seed=seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class NativeITransformer(nn.Module):
    """Small inverted-transformer style baseline over variable tokens."""

    def __init__(
        self,
        n_channels: int = 20,
        lookback: int = 60,
        d_model: int = 64,
        horizon: int = 1,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        seed: int = 43,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.lookback = lookback
        self.n_channels = n_channels
        self.var_proj = nn.Linear(lookback, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x [B,L,C] -> variables as tokens [B,C,L]
        z = x.transpose(1, 2)
        z = self.var_proj(z)
        z = self.encoder(z)
        return self.head(z.mean(dim=1))
