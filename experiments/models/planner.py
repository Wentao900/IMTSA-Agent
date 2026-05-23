"""Dual-head planner: forecast + action + modality weights."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Planner(nn.Module):
    def __init__(self, d_in: int = 96, n_actions: int = 3):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU())
        self.forecast_head = nn.Linear(64, 1)
        self.action_head = nn.Linear(64, n_actions)
        self.weight_head = nn.Linear(64, 2)

    def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.shared(state)
        w = F.softmax(self.weight_head(h), dim=-1)
        return {
            "y_hat": self.forecast_head(h).squeeze(-1),
            "action_logits": self.action_head(h),
            "modality_weights": w,
        }
