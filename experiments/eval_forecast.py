"""Forecast evaluation with optional event stratification (P1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.config_loader import load_default_config
from experiments.data.dataset import EpisodeDataset, fit_scaler_on_train, load_merged_panel
from experiments.data.fixtures import write_fixture_parquets
from experiments.metrics import mae, mse
from experiments.run import run_baseline


def stratify_by_event(preds: list[dict], events: list[bool]) -> dict:
    e_idx = [i for i, b in enumerate(events) if b]
    c_idx = [i for i, b in enumerate(events) if not b]
    out = {}
    for name, idx in [("event", e_idx), ("non_event", c_idx)]:
        if not idx:
            out[name] = {"mse": None, "n": 0}
            continue
        yt = np.array([preds[i]["y_true"] for i in idx])
        yp = np.array([preds[i]["y_pred"] for i in idx])
        out[name] = {"mse": mse(yt, yp), "mae": mae(yt, yp), "n": len(idx)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="B16")
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--stratify", choices=["none", "event"], default="event")
    args = parser.parse_args()

    cfg = load_default_config()
    root = Path(cfg["project_root"])
    if args.fixture:
        fixture_root = root / "results" / "_fixture_data"
        aligned_path, labels_path = write_fixture_parquets(fixture_root)
        cfg["paths"]["aligned"] = str(aligned_path)
        cfg["paths"]["labels"] = str(labels_path)

    out_dir = run_baseline(args.baseline, dry_run=args.dry_run, use_fixture=False, split="test")
    with open(out_dir / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)

    if args.stratify == "event":
        pred_path = out_dir / "predictions.parquet"
        import pandas as pd

        pred_df = pd.read_parquet(pred_path)
        events = pred_df["is_event"].astype(bool).tolist()
        preds = pred_df[["y_true", "y_pred"]].to_dict("records")
        metrics["stratified"] = stratify_by_event(preds, events)
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
    print(out_dir)


if __name__ == "__main__":
    main()
