"""B6 ConcatFusion and B7 GatedFusion."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    """B6: always concatenate text (Hard-Concat)."""

    def __init__(self, n_num: int = 20, n_txt: int = 32, hidden: int = 64, horizon: int = 1):
        super().__init__()
        self.gate_mode = "always_on"
        in_dim = n_num + n_txt
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, horizon),
        )

    def forward(
        self,
        x_num_last: torch.Tensor,
        x_txt: torch.Tensor,
        event_count: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate = torch.ones(x_num_last.shape[0], device=x_num_last.device)
        fused = torch.cat([x_num_last, x_txt], dim=-1)
        return self.mlp(fused), gate


class GatedFusion(nn.Module):
    """B7: gate text by event_count or learned sigmoid."""

    def __init__(
        self,
        n_num: int = 20,
        n_txt: int = 32,
        hidden: int = 64,
        horizon: int = 1,
        gate_mode: str = "event",
        null_token: bool = True,
    ):
        super().__init__()
        self.gate_mode = gate_mode
        self.null_token = null_token
        self.txt_proj = nn.Linear(n_txt, n_txt)
        if null_token:
            self.register_parameter("n0", nn.Parameter(torch.zeros(n_txt)))
        self.gate_linear = nn.Linear(n_txt + 1, 1)
        in_dim = n_num + n_txt
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, horizon),
        )

    def forward(
        self,
        x_num_last: torch.Tensor,
        x_txt: torch.Tensor,
        event_count: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = x_num_last.shape[0]
        if self.gate_mode == "always_on":
            gate = torch.ones(b, device=x_num_last.device)
        elif self.gate_mode == "event":
            gate = (event_count > 0).float()
        else:
            gate = torch.sigmoid(self.gate_linear(torch.cat([x_txt, event_count.unsqueeze(-1)], dim=-1))).squeeze(-1)

        txt = self.txt_proj(x_txt)
        if self.null_token:
            txt = gate.unsqueeze(-1) * txt + (1 - gate).unsqueeze(-1) * self.n0.unsqueeze(0)
        else:
            txt = gate.unsqueeze(-1) * txt
        fused = torch.cat([x_num_last, txt], dim=-1)
        return self.mlp(fused), gate
