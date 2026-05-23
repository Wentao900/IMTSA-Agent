"""Faithfulness / FAR under text masking (H3a)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.config_loader import load_default_config
from experiments.data.dataset import EpisodeDataset, fit_scaler_on_train, load_merged_panel
from experiments.data.fixtures import write_fixture_parquets
from experiments.metrics import faithfulness_ratio
from experiments.models.imtsa import IMTSA
from experiments.pipeline.train_loop import collate_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/faithfulness/far.json")
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--max-samples", type=int, default=512)
    args = parser.parse_args()

    cfg = load_default_config()
    root = Path(cfg["project_root"])
    if args.fixture:
        fixture_root = root / "results" / "_fixture_data"
        aligned_path, labels_path = write_fixture_parquets(fixture_root)
        cfg["paths"]["aligned"] = str(aligned_path)
        cfg["paths"]["labels"] = str(labels_path)
    df = load_merged_panel(Path(cfg["paths"]["aligned"]), Path(cfg["paths"]["labels"]))
    scaler = fit_scaler_on_train(df)
    ds = EpisodeDataset(df, split="test", scaler=scaler)
    model = IMTSA(use_text=True)
    model.eval()

    delta_e, delta_c = [], []
    for i in range(min(len(ds), args.max_samples)):
        item = ds[i]
        batch = collate_batch([item])
        with torch.no_grad():
            y0 = model(batch)["y_hat"].item()
        batch_mask = dict(batch)
        batch_mask["x_txt"] = torch.zeros_like(batch["x_txt"])
        with torch.no_grad():
            y1 = model(batch_mask)["y_hat"].item()
        d = abs(y1 - y0)
        if bool(item["is_event"].item()):
            delta_e.append(d)
        else:
            delta_c.append(d)

    import numpy as np

    far = faithfulness_ratio(np.array(delta_e), np.array(delta_c))
    out = {"far": far, "n_event": len(delta_e), "n_non_event": len(delta_c)}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(path)


if __name__ == "__main__":
    main()
