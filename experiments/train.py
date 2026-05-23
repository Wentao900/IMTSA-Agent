"""Training entry (S1-S4 stages, max_steps for dry-run)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from pathlib import Path

from experiments.config_loader import load_baselines_registry, load_default_config, resolve_path
from experiments.data.dataset import EpisodeDataset, fit_scaler_on_train, load_merged_panel
from experiments.data.fixtures import write_fixture_parquets
from experiments.models.imtsa import IMTSA
from experiments.pipeline.eval_loop import evaluate_model
from experiments.pipeline.train_loop import train_steps
from experiments.pipeline.train_loop import train_supervised_model
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="B16")
    parser.add_argument("--stage", choices=["S1", "S2", "S3", "S4"], default="S1")
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = load_default_config()
    if args.fixture:
        fixture_root = resolve_path("results/_fixture_data")
        aligned_path, labels_path = write_fixture_parquets(fixture_root)
        cfg["paths"]["aligned"] = str(aligned_path)
        cfg["paths"]["labels"] = str(labels_path)

    df = load_merged_panel(Path(cfg["paths"]["aligned"]), Path(cfg["paths"]["labels"]))
    scaler = fit_scaler_on_train(df)
    train_ds = EpisodeDataset(df, split="train", scaler=scaler)
    val_ds = EpisodeDataset(df, split="val", scaler=scaler)

    meta = load_baselines_registry().get(args.baseline, {})
    use_text = args.stage != "S1" and bool(meta.get("use_text", True))
    model = IMTSA(
        lookback=int(cfg.get("lookback", 60)),
        use_text=use_text,
        use_macro=bool(meta.get("use_macro", True)),
        use_memory=args.stage in ("S3", "S4"),
        gate_mode=meta.get("gate_mode", "learned"),
    )
    if args.max_epochs:
        stats = train_supervised_model(
            model,
            train_ds,
            val_ds,
            max_epochs=args.max_epochs,
            max_steps=args.max_steps,
            batch_size=int(cfg.get("batch_size", 32)),
            lr=float(cfg.get("learning_rate", 1e-3)),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
            patience=int(cfg.get("early_stopping_patience", 5)),
            device=str(cfg.get("device", "cpu")),
        )
    else:
        stats = train_steps(model, train_ds, max_steps=args.max_steps)

    val_metrics = evaluate_model(model, val_ds, max_batches=None)
    out_root = Path(args.out_dir) if args.out_dir else Path("results") / "checkpoints" / f"{args.baseline}_{args.stage}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    out_root.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_root / "model.pt")
    payload = {"stage": args.stage, **stats, "val_mse": val_metrics["mse"], "val_mae": val_metrics["mae"]}
    (out_root / "train_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
