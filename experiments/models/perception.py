"""Perception: numeric encoder + gated text + regime."""

from __future__ import annotations

import torch
import torch.nn as nn

from experiments.models.backbones.patchtst import StubPatchTST
from experiments.models.fusion import GatedFusion


class Perception(nn.Module):
    def __init__(
        self,
        n_numeric: int = 20,
        n_text: int = 32,
        lookback: int = 60,
        d_model: int = 64,
        use_text: bool = True,
        use_macro: bool = True,
        gate_mode: str = "learned",
        n_macro: int = 7,
    ):
        super().__init__()
        self.use_text = use_text
        self.use_macro = use_macro
        n_ch = n_numeric if use_macro else n_numeric - n_macro
        self.encoder = StubPatchTST(n_channels=n_ch, lookback=lookback, d_model=d_model, horizon=d_model)
        self.gated = GatedFusion(n_num=d_model, n_txt=n_text, hidden=d_model, horizon=d_model, gate_mode=gate_mode)
        self.regime_emb = nn.Embedding(3, 16)
        self._regime_map = {"bull": 0, "bear": 1, "sideways": 2}
        out_dim = d_model + (d_model if use_text else 0) + 16
        self.out_proj = nn.Linear(out_dim, d_model)

    def _regime_idx(self, regimes: list[str], device: torch.device) -> torch.Tensor:
        idx = [self._regime_map.get(r, 2) for r in regimes]
        return torch.tensor(idx, device=device, dtype=torch.long)

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_num = batch["x_num"]
        if not self.use_macro:
            x_num = x_num[..., :13]
        enc = self.encoder(x_num)
        if self.use_text:
            y, gate = self.gated(enc, batch["x_txt"], batch["event_count"])
            regime = self.regime_emb(self._regime_idx(batch["market_regime"], enc.device))
            emb = torch.cat([enc, y, regime], dim=-1)
        else:
            gate = torch.zeros(enc.shape[0], device=enc.device)
            regime = self.regime_emb(self._regime_idx(batch["market_regime"], enc.device))
            emb = torch.cat([enc, regime], dim=-1)
        return self.out_proj(emb), gate, enc
