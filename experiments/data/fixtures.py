"""Synthetic mini panel for pytest (2 tickers x 100 days)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.data.constants import (
    MACRO_FEATURES,
    NUMERIC_INPUT_COLS,
    PRICE_FEATURES,
    TEXT_EMB_COLS,
    TRADING_COLS,
)

FIXTURE_TICKERS = ["AAA", "BBB"]
N_DAYS = 100


def _make_ticker_frame(ticker: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=N_DAYS)
    n = len(dates)
    ret = rng.normal(0, 0.01, size=n)
    close = 100 * np.exp(np.cumsum(ret))

    df = pd.DataFrame(
        {
            "Date": dates,
            "ticker": ticker,
            "Open": close * (1 + rng.normal(0, 0.001, n)),
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1_000_000, 2_000_000, n),
        }
    )
    for col in PRICE_FEATURES:
        if col not in df.columns:
            df[col] = rng.normal(0, 0.01, n)
    for col in MACRO_FEATURES:
        df[col] = rng.normal(0, 1, n)

    df["future_ret_1d"] = rng.normal(0, 0.01, n)
    df["future_ret_5d"] = df["future_ret_1d"].rolling(5).sum().fillna(0)
    df["future_ret_20d"] = df["future_ret_1d"].rolling(20).sum().fillna(0)
    df["spy_roll_ret"] = rng.normal(0, 0.05, n)
    df["market_regime"] = rng.choice(["bull", "bear", "sideways"], n)
    df["spy_ret_1d_bench"] = rng.normal(0, 0.01, n)
    df["excess_ret_1d"] = df["ret_1d"] if "ret_1d" in df.columns else df["future_ret_1d"]

    if "ret_1d" not in df.columns:
        df["ret_1d"] = df["future_ret_1d"]

    df["event_count"] = 0
    event_idx = rng.choice(n, size=max(1, n // 50), replace=False)
    df.loc[event_idx, "event_count"] = 1
    df["has_10k"] = 0
    df["has_10q"] = 0
    df["has_8k"] = 0
    df.loc[event_idx, "has_8k"] = 1
    df["days_since_event"] = 999
    df["text_summary"] = ""

    for i, col in enumerate(TEXT_EMB_COLS):
        df[col] = rng.normal(0, 0.1, n)
        df.loc[event_idx, col] += 1.0

    split_bound = int(n * 0.7)
    splits = np.array(["train"] * n, dtype=object)
    splits[split_bound : split_bound + 10] = "val"
    splits[split_bound + 10 :] = "test"
    df["split"] = splits

    action = np.where(
        df["future_ret_1d"] > 0.005,
        1,
        np.where(df["future_ret_1d"] < -0.005, 2, 0),
    )
    df["action"] = action
    df["action_name"] = df["action"].map({0: "Hold", 1: "Buy", 2: "Sell"})
    df["label_up_1d"] = (df["future_ret_1d"] > 0).astype(int)
    df["position"] = 0.0
    df["delta_position"] = 0.0
    df["r_gross"] = df["future_ret_1d"] * 0.5
    df["r_net"] = df["r_gross"] - 0.0005
    df["turnover"] = 0.01

    return df


def build_synthetic_panel() -> pd.DataFrame:
    frames = [_make_ticker_frame(t, 42 + i) for i, t in enumerate(FIXTURE_TICKERS)]
    return pd.concat(frames, ignore_index=True)


def build_synthetic_splits() -> dict:
    return {
        "main_tickers": FIXTURE_TICKERS,
        "holdout_tickers": ["H1", "H2"],
        "train": {"start": "2020-01-01", "end": "2020-08-01"},
        "val": {"start": "2020-08-02", "end": "2020-09-01"},
        "test": {"start": "2020-09-02", "end": "2020-12-31"},
    }


def write_fixture_parquets(root: Path) -> tuple[Path, Path]:
    root = Path(root)
    proc = root / "data" / "processed"
    meta = root / "data" / "metadata"
    proc.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)

    aligned = build_synthetic_panel()
    label_cols = ["Date", "ticker", "future_ret_1d"] + TRADING_COLS
    labels = aligned[[c for c in dict.fromkeys(label_cols) if c in aligned.columns]].copy()

    aligned_path = proc / "aligned_daily_multimodal.parquet"
    labels_path = proc / "labels_trading.parquet"
    aligned.to_parquet(aligned_path, index=False)
    labels.to_parquet(labels_path, index=False)

    splits_path = meta / "splits.json"
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(build_synthetic_splits(), f, indent=2)

    return aligned_path, labels_path
