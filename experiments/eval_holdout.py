"""Holdout evaluation + ticker disjoint check (H4a)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.config_loader import load_default_config, resolve_path
from experiments.data.dataset import fit_scaler_on_train, load_merged_panel


def main() -> None:
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    cfg = load_default_config()
    splits_path = resolve_path(cfg["paths"]["splits"])
    holdout = []
    if splits_path.exists():
        with open(splits_path, encoding="utf-8") as f:
            holdout = json.load(f).get("holdout_tickers", [])

    aligned = Path(cfg["paths"]["aligned"])
    labels = Path(cfg["paths"]["labels"])
    if not aligned.exists():
        print(json.dumps({"status": "skipped", "reason": "no data"}, indent=2))
        return

    df = load_merged_panel(aligned, labels)
    scaler = fit_scaler_on_train(df, holdout_tickers=holdout)
    overlap = set(scaler.fit_tickers) & set(holdout)
    print(
        json.dumps(
            {
                "holdout_tickers": holdout,
                "train_fit_tickers_n": len(scaler.fit_tickers),
                "overlap": sorted(overlap),
                "disjoint_ok": len(overlap) == 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
