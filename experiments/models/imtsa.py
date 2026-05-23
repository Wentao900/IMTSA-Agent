"""IMTSA full model (B12-B16 via config)."""

from __future__ import annotations

import torch
import torch.nn as nn

from experiments.models.memory import EpisodicMemory
from experiments.models.perception import Perception
from experiments.models.planner import Planner


class IMTSA(nn.Module):
    def __init__(
        self,
        lookback: int = 60,
        use_text: bool = True,
        use_macro: bool = True,
        use_memory: bool = True,
        gate_mode: str = "learned",
        d_model: int = 64,
    ):
        super().__init__()
        self.use_memory = use_memory
        self.perception = Perception(
            lookback=lookback,
            use_text=use_text,
            use_macro=use_macro,
            gate_mode=gate_mode,
        )
        self.memory = EpisodicMemory(d_model, 32)
        self.planner = Planner(d_in=d_model + 32)

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        e_t, gate, _ = self.perception(batch)
        tickers = batch["ticker"]
        m_t = self.memory(
            e_t,
            tickers,
            actions_prev=batch.get("action_prev"),
            r_net_prev=batch.get("r_net_prev"),
            enabled=self.use_memory,
        )
        state = torch.cat([e_t, m_t], dim=-1)
        out = self.planner(state)
        out["gate"] = gate
        return out
