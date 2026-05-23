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
        "date": [x.get("date", "") for x in items],
        "market_regime": [x["market_regime"] for x in items],
        "split": [x.get("split", "") for x in items],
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


def train_supervised_model(
    model: nn.Module,
    train_dataset: EpisodeDataset,
    val_dataset: EpisodeDataset | None = None,
    *,
    max_epochs: int = 20,
    max_steps: int | None = None,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    device: str = "cpu",
    train_action_head: bool = True,
) -> dict[str, float]:
    """Train a torch baseline/IMTSA model on real train windows.

    This is intentionally small and dependency-light, but it is a real train loop:
    it optimizes forecasting MSE and, when available, action CE for IMTSA.
    """
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    mse_loss = nn.MSELoss()
    ce_loss = nn.CrossEntropyLoss()
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    total_steps = 0

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch
    )

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            if max_steps is not None and total_steps >= max_steps:
                break
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            opt.zero_grad()
            if model.__class__.__name__ == "IMTSA":
                out = model(batch)
                loss = mse_loss(out["y_hat"], batch["y_1d"])
                if train_action_head and "action_logits" in out:
                    loss = loss + 0.2 * ce_loss(out["action_logits"], batch["action"])
            elif "Fusion" in model.__class__.__name__:
                y, _ = model(batch["x_num"][:, -1, :], batch["x_txt"], batch["event_count"])
                loss = mse_loss(y.squeeze(-1), batch["y_1d"])
            elif model.__class__.__name__ == "TimeCMALite":
                y, _ = model(batch["x_num"][:, -1, :], batch["x_txt"], batch["is_event"])
                loss = mse_loss(y.squeeze(-1), batch["y_1d"])
            else:
                y = model(batch["x_num"]).squeeze(-1)
                loss = mse_loss(y, batch["y_1d"])
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
            n_batches += 1
            total_steps += 1

        val_loss = epoch_loss / max(n_batches, 1)
        if val_dataset is not None and len(val_dataset) > 0:
            from experiments.pipeline.eval_loop import evaluate_model

            val_res = evaluate_model(
                model, val_dataset, max_batches=None, batch_size=batch_size, device=device
            )
            val_loss = float(val_res["mse"])

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if max_steps is not None and total_steps >= max_steps:
            break
        if bad_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {"steps": total_steps, "best_val_mse": float(best_val)}
