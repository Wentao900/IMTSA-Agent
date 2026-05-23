"""Build daily technical features from prices_clean."""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.io import load_settings, load_symbols, resolve_path, save_parquet


def add_price_features(group: pd.DataFrame) -> pd.DataFrame:
    g = group.sort_values("Date").copy()
    g["ret_1d"] = g["Close"].pct_change(1)
    g["ret_5d"] = g["Close"].pct_change(5)
    g["ret_20d"] = g["Close"].pct_change(20)
    g["log_ret_1d"] = np.log(g["Close"] / g["Close"].shift(1))
    g["momentum_20"] = g["Close"] / g["Close"].shift(20) - 1
    g["momentum_60"] = g["Close"] / g["Close"].shift(60) - 1
    g["volatility_20"] = g["ret_1d"].rolling(20).std()
    g["volatility_60"] = g["ret_1d"].rolling(60).std()
    g["ma_20"] = g["Close"].rolling(20).mean()
    g["ma_60"] = g["Close"].rolling(60).mean()
    g["ma_gap_20"] = g["Close"] / g["ma_20"] - 1
    g["ma_gap_60"] = g["Close"] / g["ma_60"] - 1
    g["volume_chg_20"] = g["Volume"] / g["Volume"].shift(20) - 1
    g["hl_range"] = (g["High"] - g["Low"]) / g["Close"]
    g["oc_gap"] = g["Open"] / g["Close"].shift(1) - 1
    g["future_ret_1d"] = g["Close"].shift(-1) / g["Close"] - 1
    g["future_ret_5d"] = g["Close"].shift(-5) / g["Close"] - 1
    g["future_ret_20d"] = g["Close"].shift(-20) / g["Close"] - 1
    return g


def build_daily_features(prices_path=None, output_path=None) -> pd.DataFrame:
    settings = load_settings()
    prices_path = resolve_path(
        prices_path or settings["paths"].get("prices_clean", "data/processed/prices_clean.parquet")
    )
    if not prices_path.exists():
        prices_path = resolve_path("data/processed/prices_clean.parquet")
    output_path = resolve_path(
        output_path or settings["paths"]["daily_features"]
    )

    df = pd.read_parquet(prices_path)
    df["Date"] = pd.to_datetime(df["Date"])
    symbols = load_symbols("main")
    df = df[df["ticker"].isin(symbols)].copy()
    parts = [add_price_features(g) for _, g in df.groupby("ticker")]
    featured = pd.concat(parts, ignore_index=True)
    save_parquet(featured, output_path)
    return featured
