"""Train/val/test split manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from utils.io import ensure_dir, load_settings, load_symbols, resolve_path


def write_splits_manifest(dates: pd.Series | None = None) -> dict:
    settings = load_settings()
    train_end = settings["splits"]["train_end"]
    val_end = settings["splits"]["val_end"]

    universe = settings.get("dataset", {}).get("universe", "core30")
    manifest = {
        "universe": universe,
        "main_tickers": load_symbols("main"),
        "holdout_tickers": load_symbols("holdout"),
        "train": {"start": None, "end": train_end},
        "val": {"start": pd.Timestamp(train_end) + pd.Timedelta(days=1), "end": val_end},
        "test": {"start": pd.Timestamp(val_end) + pd.Timedelta(days=1), "end": None},
        "policy": "strict temporal; no shuffle; features at t use info <= t close",
        "holdout_policy": "holdout tickers excluded from train/val/test tuning",
    }

    if dates is not None:
        dates = pd.to_datetime(dates)
        manifest["train"]["start"] = str(dates.min().date())
        manifest["test"]["end"] = str(dates.max().date())
        manifest["val"]["start"] = str(manifest["val"]["start"].date())
        manifest["test"]["start"] = str(manifest["test"]["start"].date())

    for k in ("train", "val", "test"):
        for sk in ("start", "end"):
            v = manifest[k][sk]
            if v is not None and not isinstance(v, str):
                manifest[k][sk] = str(pd.Timestamp(v).date())

    out = ensure_dir(resolve_path(settings["paths"]["metadata_dir"]))
    path = resolve_path(settings["paths"]["splits_file"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def assign_split(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    settings = load_settings()
    train_end = pd.Timestamp(settings["splits"]["train_end"])
    val_end = pd.Timestamp(settings["splits"]["val_end"])
    d = pd.to_datetime(df[date_col])
    split = pd.Series("test", index=df.index)
    split[d <= train_end] = "train"
    split[(d > train_end) & (d <= val_end)] = "val"
    df = df.copy()
    df["split"] = split
    return df
