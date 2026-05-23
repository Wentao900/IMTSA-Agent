"""B8 TimeCMA-lite cross-attention (event-gated)."""

from __future__ import annotations

import torch
import torch.nn as nn


class TimeCMALite(nn.Module):
    def __init__(self, d_num: int = 64, d_txt: int = 32, horizon: int = 1):
        super().__init__()
        self.num_proj = nn.Linear(20, d_num)
        self.txt_proj = nn.Linear(32, d_num)
        self.attn = nn.MultiheadAttention(d_num, num_heads=4, batch_first=True)
        self.head = nn.Linear(d_num, horizon)

    def forward(
        self,
        x_num_last: torch.Tensor,
        x_txt: torch.Tensor,
        is_event: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.num_proj(x_num_last).unsqueeze(1)
        k = self.txt_proj(x_txt).unsqueeze(1)
        out, _ = self.attn(q, k, k)
        delta = self.head(out.squeeze(1))
        gate = is_event.float()
        y = delta * gate.unsqueeze(-1)
        return y.squeeze(-1) if y.shape[-1] == 1 else y, gate
