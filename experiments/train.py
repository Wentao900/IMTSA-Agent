"""Training entry (S1-S4 stages, max_steps for dry-run)."""

from __future__ import annotations

import argparse

from pathlib import Path

from experiments.config_loader import load_baselines_registry, load_default_config, resolve_path
from experiments.data.dataset import EpisodeDataset, fit_scaler_on_train, load_merged_panel
from experiments.data.fixtures import write_fixture_parquets
from experiments.models.imtsa import IMTSA
from experiments.pipeline.train_loop import train_steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="B16")
    parser.add_argument("--stage", choices=["S1", "S2", "S3", "S4"], default="S1")
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()

    cfg = load_default_config()
    if args.fixture:
        write_fixture_parquets(resolve_path("."))

    df = load_merged_panel(Path(cfg["paths"]["aligned"]), Path(cfg["paths"]["labels"]))
    scaler = fit_scaler_on_train(df)
    train_ds = EpisodeDataset(df, split="train", scaler=scaler)

    meta = load_baselines_registry().get(args.baseline, {})
    use_text = args.stage != "S1" and bool(meta.get("use_text", True))
    model = IMTSA(
        lookback=int(cfg.get("lookback", 60)),
        use_text=use_text,
        use_macro=bool(meta.get("use_macro", True)),
        use_memory=args.stage in ("S3", "S4"),
        gate_mode=meta.get("gate_mode", "learned"),
    )
    stats = train_steps(model, train_ds, max_steps=args.max_steps)
    print({"stage": args.stage, **stats})


if __name__ == "__main__":
    main()
