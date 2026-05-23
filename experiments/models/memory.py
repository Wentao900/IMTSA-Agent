"""Episodic memory per ticker (GRU), uses t-1 action and r_net."""

from __future__ import annotations

import torch
import torch.nn as nn


class EpisodicMemory(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru = nn.GRUCell(input_dim + 3, hidden_dim)
        self._state: dict[str, torch.Tensor] = {}
        self._prev: dict[str, tuple[int, float]] = {}

    def reset_ticker(self, ticker: str) -> None:
        self._state.pop(ticker, None)
        self._prev.pop(ticker, None)

    def forward(
        self,
        e_t: torch.Tensor,
        tickers: list[str],
        actions_prev: torch.Tensor | None = None,
        r_net_prev: torch.Tensor | None = None,
        enabled: bool = True,
    ) -> torch.Tensor:
        if not enabled:
            return torch.zeros(e_t.shape[0], self.hidden_dim, device=e_t.device)

        outs = []
        for i, ticker in enumerate(tickers):
            if ticker not in self._state:
                self._state[ticker] = torch.zeros(self.hidden_dim, device=e_t.device)
            ap = float(actions_prev[i].item()) if actions_prev is not None else 0.0
            rn = float(r_net_prev[i].item()) if r_net_prev is not None else 0.0
            extra = torch.tensor([ap, rn, 1.0], device=e_t.device)
            inp = torch.cat([e_t[i], extra])
            h = self.gru(inp.unsqueeze(0), self._state[ticker].unsqueeze(0)).squeeze(0)
            self._state[ticker] = h.detach()
            outs.append(h)
        return torch.stack(outs, dim=0)
