"""Minimal training loop for dry-run / logic checks."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from experiments.data.dataset import EpisodeDataset


def collate_batch(items: list[dict]) -> dict:
    batch: dict[str, Any] = {
        "x_num": torch.stack([x["x_num"] for x in items]),
        "x_txt": torch.stack([x["x_txt"] for x in items]),
        "event_count": torch.stack([x["event_count"] for x in items]),
        "is_event": torch.stack([x["is_event"] for x in items]),
        "y_1d": torch.stack([x["y_1d"] for x in items]),
        "action": torch.stack([x["action"] for x in items]),
        "r_net": torch.stack([x["r_net"] for x in items]),
        "ticker": [x["ticker"] for x in items],
        "market_regime": [x["market_regime"] for x in items],
        "split": [x["split"] for x in items],
    }
    return batch


def train_steps(
    model: nn.Module,
    dataset: EpisodeDataset,
    *,
    max_steps: int = 1,
    batch_size: int = 8,
    device: str = "cpu",
) -> dict[str, float]:
    model = model.to(device)
    model.train()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    steps = 0
    total = 0.0
    for batch in loader:
        if steps >= max_steps:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        opt.zero_grad()
        if hasattr(model, "forward") and model.__class__.__name__ == "IMTSA":
            out = model(batch)
            loss = loss_fn(out["y_hat"], batch["y_1d"])
        elif hasattr(model, "forward") and "Fusion" in model.__class__.__name__:
            last = batch["x_num"][:, -1, :]
            y, _ = model(last, batch["x_txt"], batch["event_count"])
            loss = loss_fn(y.squeeze(-1), batch["y_1d"])
        else:
            continue
        loss.backward()
        opt.step()
        total += float(loss.item())
        steps += 1
    return {"steps": steps, "loss": total / max(steps, 1)}
