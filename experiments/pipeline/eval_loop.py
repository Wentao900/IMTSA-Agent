"""Evaluation loop helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.data.dataset import EpisodeDataset
from experiments.metrics import mae, mse
from experiments.pipeline.train_loop import collate_batch


def evaluate_model(
    model: torch.nn.Module,
    dataset: EpisodeDataset,
    *,
    max_batches: int | None = 1,
    batch_size: int = 8,
    device: str = "cpu",
) -> dict[str, Any]:
    model = model.to(device)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    preds: list[dict] = []
    gates: list[float] = []
    batches = 0
    with torch.no_grad():
        for batch in loader:
            if max_batches is not None and batches >= max_batches:
                break
            batch_t = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            if hasattr(model, "forward") and model.__class__.__name__ == "IMTSA":
                out = model(batch_t)
                y_hat = out["y_hat"].cpu().numpy()
                gates.extend(out["gate"].cpu().numpy().tolist())
            elif "Fusion" in model.__class__.__name__ or model.__class__.__name__ == "TimeCMALite":
                last = batch_t["x_num"][:, -1, :]
                ec = batch_t["event_count"]
                if model.__class__.__name__ == "TimeCMALite":
                    y, g = model(last, batch_t["x_txt"], batch_t["is_event"])
                else:
                    y, g = model(last, batch_t["x_txt"], ec)
                y_hat = y.cpu().numpy().ravel()
                gates.extend(g.cpu().numpy().tolist())
            else:
                y = model(batch_t["x_num"]).squeeze(-1)
                y_hat = y.cpu().numpy().ravel()
            y_true = batch_t["y_1d"].cpu().numpy()
            for i in range(len(y_true)):
                preds.append(
                    {
                        "ticker": batch["ticker"][i],
                        "date": batch.get("date", [""] * len(y_true))[i] if "date" in batch else "",
                        "is_event": bool(batch_t["is_event"][i].cpu().item()),
                        "market_regime": batch["market_regime"][i],
                        "r_net": float(batch_t["r_net"][i].cpu().item()),
                        "y_true": float(y_true[i]),
                        "y_pred": float(y_hat[i]),
                    }
                )
            batches += 1
    y_t = np.array([p["y_true"] for p in preds])
    y_p = np.array([p["y_pred"] for p in preds])
    return {
        "preds": preds,
        "mse": mse(y_t, y_p) if len(preds) else 0.0,
        "mae": mae(y_t, y_p) if len(preds) else 0.0,
        "gates": gates,
        "n": len(preds),
    }
