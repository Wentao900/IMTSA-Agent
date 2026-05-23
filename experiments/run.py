"""Run a single baseline (supports --dry-run)."""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.config_loader import load_baselines_registry, load_default_config
from experiments.data.dataset import EpisodeDataset, fit_scaler_on_train, load_merged_panel
from experiments.data.fixtures import write_fixture_parquets
from experiments.eval_trading import simulate_r_net
from experiments.metrics import (
    build_metrics_payload,
    cumulative_return,
    direction_accuracy,
    mae,
    max_drawdown,
    mse,
    sharpe_ratio,
)
from experiments.protocols import RunContext
from experiments.registry import build_runner


def _results_dir() -> Path:
    root = Path(__file__).resolve().parent.parent / "results"
    root.mkdir(parents=True, exist_ok=True)
    return root


def run_baseline(
    baseline_id: str,
    *,
    dry_run: bool = True,
    use_fixture: bool = False,
    split: str = "test",
    seed: int = 42,
    mock: bool | None = None,
    max_steps: int | None = None,
) -> Path:
    cfg = load_default_config()
    registry = load_baselines_registry()
    if baseline_id not in registry:
        raise KeyError(f"Unknown baseline {baseline_id}")

    project_root = Path(cfg["project_root"])
    if use_fixture:
        fixture_root = project_root / "results" / "_fixture_data"
        aligned_path, labels_path = write_fixture_parquets(fixture_root)
        cfg["paths"]["aligned"] = str(aligned_path)
        cfg["paths"]["labels"] = str(labels_path)
        cfg["paths"]["splits"] = str(fixture_root / "data" / "metadata" / "splits.json")

    paths = cfg["paths"]
    df = load_merged_panel(Path(paths["aligned"]), Path(paths["labels"]))
    holdout = []
    splits_path = Path(paths.get("splits", project_root / "data/metadata/splits.json"))
    if splits_path.exists():
        with open(splits_path, encoding="utf-8") as f:
            holdout = json.load(f).get("holdout_tickers", [])

    scaler = fit_scaler_on_train(df, holdout_tickers=holdout)
    lookback = int(cfg.get("lookback", 60))
    train_ds = EpisodeDataset(df, lookback=lookback, split="train", scaler=scaler)
    val_ds = EpisodeDataset(df, lookback=lookback, split="val", scaler=scaler)
    ds = EpisodeDataset(df, lookback=lookback, split=split, scaler=scaler)

    meta = registry[baseline_id]
    ctx = RunContext(
        baseline_id=baseline_id,
        split=split,
        seed=seed,
        mock=bool(meta.get("mock", False) if mock is None else mock),
        dry_run=dry_run,
        hypothesis_ids=list(meta.get("hypothesis_ids", [])),
        config={**cfg, **meta, "baseline_id": baseline_id, "max_steps": max_steps},
    )

    runner = build_runner(ctx)
    fit_info = runner.fit(train_ds, val_ds)
    preds, extras = runner.run_dataset(ds, max_batches=1 if dry_run else None)

    y_true = np.array([p["y_true"] for p in preds], dtype=np.float64)
    y_pred = np.array([p["y_pred"] for p in preds], dtype=np.float64)
    metrics = build_metrics_payload(
        baseline_id,
        split,
        ctx.hypothesis_ids,
        forecast={
            "mse": mse(y_true, y_pred),
            "mae": mae(y_true, y_pred),
            "direction_accuracy": direction_accuracy(y_true, y_pred),
            "n": len(preds),
        },
        trading=(
            lambda r: {
                "cumulative_return": cumulative_return(r),
                "sharpe": sharpe_ratio(r),
                "mdd": max_drawdown(r),
            }
        )(
            simulate_r_net(
                y_pred,
                y_true,
                float(cfg["labels"]["buy_threshold"]),
                float(cfg["labels"]["sell_threshold"]),
            )
        ),
        extra={**extras, "fit": fit_info, "dry_run": dry_run},
    )

    run_id = f"{baseline_id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    out_dir = _results_dir() / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "baseline": meta, "dry_run": dry_run}, f)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if cfg.get("save_predictions", True):
        pd.DataFrame(preds).to_parquet(out_dir / "predictions.parquet", index=False)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="B16")
    parser.add_argument("--split", default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--no-dry-run", action="store_false", dest="dry_run")
    parser.add_argument("--fixture", action="store_true", help="Write/use synthetic parquet")
    parser.add_argument("--mock", action="store_true", help="Force mock/fallback tools")
    parser.add_argument("--max-steps", type=int, default=None, help="Limit training steps")
    args = parser.parse_args()
    out = run_baseline(
        args.baseline,
        dry_run=args.dry_run,
        use_fixture=args.fixture,
        split=args.split,
        seed=args.seed,
        mock=args.mock if args.mock else None,
        max_steps=args.max_steps,
    )
    print(out)


if __name__ == "__main__":
    main()
