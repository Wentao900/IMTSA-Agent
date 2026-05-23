"""Faithfulness / FAR under text masking (H3a)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.data.fixtures import build_synthetic_panel
from experiments.metrics import faithfulness_ratio
from experiments.models.imtsa import IMTSA
from experiments.pipeline.train_loop import collate_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/faithfulness/far.json")
    args = parser.parse_args()

    df = build_synthetic_panel()
    model = IMTSA(use_text=True)
    model.eval()

    delta_e, delta_c = [], []
    for ticker in df["ticker"].unique()[:1]:
        g = df[df["ticker"] == ticker].sort_values("Date").iloc[60:80]
        for _, row in g.iterrows():
            item = {
                "x_num": torch.randn(60, 20),
                "x_txt": torch.tensor([row[f"text_emb_{i}"] for i in range(32)], dtype=torch.float32),
                "event_count": torch.tensor(float(row["event_count"])),
                "is_event": torch.tensor(row["event_count"] > 0),
                "ticker": ticker,
                "market_regime": str(row["market_regime"]),
            }
            batch = collate_batch([item])
            with torch.no_grad():
                y0 = model(batch)["y_hat"].item()
            batch_mask = dict(batch)
            batch_mask["x_txt"] = torch.zeros_like(batch["x_txt"])
            with torch.no_grad():
                y1 = model(batch_mask)["y_hat"].item()
            d = abs(y1 - y0)
            if row["event_count"] > 0:
                delta_e.append(d)
            else:
                delta_c.append(d)

    far = faithfulness_ratio(np.array(delta_e), np.array(delta_c))
    out = {"far": far, "n_event": len(delta_e), "n_non_event": len(delta_c)}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(path)


if __name__ == "__main__":
    main()
