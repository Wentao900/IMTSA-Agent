"""Merge features, macro, text events, and market regime."""

from __future__ import annotations

import pandas as pd

from utils.io import load_settings, resolve_path, save_parquet
from utils.splits import assign_split


def compute_spy_regime(prices: pd.DataFrame, settings: dict) -> pd.DataFrame:
    w = settings["dataset"]["regime_window"]
    bull = settings["dataset"]["regime_bull_threshold"]
    bear = settings["dataset"]["regime_bear_threshold"]
    spy = prices.loc[prices["ticker"] == "SPY", ["Date", "Close"]].sort_values("Date")
    spy["spy_ret_1d"] = spy["Close"].pct_change()
    spy["spy_roll_ret"] = spy["Close"].pct_change(w)
    regime = pd.cut(
        spy["spy_roll_ret"],
        bins=[-float("inf"), bear, bull, float("inf")],
        labels=["bear", "sideways", "bull"],
    )
    spy["market_regime"] = regime.astype(str)
    return spy[["Date", "spy_ret_1d", "spy_roll_ret", "market_regime"]]


def build_aligned_daily(
    features_path=None,
    macro_path=None,
    text_path=None,
    output_path=None,
) -> pd.DataFrame:
    settings = load_settings()
    features_path = resolve_path(features_path or settings["paths"]["daily_features"])
    macro_path = resolve_path("data/processed/macro_clean.parquet")
    text_path = resolve_path(text_path or settings["paths"]["text_events"])
    output_path = resolve_path(output_path or settings["paths"]["aligned_daily"])

    feat = pd.read_parquet(features_path)
    feat["Date"] = pd.to_datetime(feat["Date"])

    macro = pd.read_parquet(macro_path)
    macro["Date"] = pd.to_datetime(macro["Date"])

    text = pd.read_parquet(text_path)
    text["Date"] = pd.to_datetime(text["Date"])

    regime = compute_spy_regime(feat, settings)

    df = feat.merge(macro, on="Date", how="left")
    df = df.merge(regime, on="Date", how="left")
    text_cols = [c for c in text.columns if c not in feat.columns or c in ("Date", "ticker")]
    df = df.merge(text[text_cols], on=["Date", "ticker"], how="left")

    macro_cols = [c for c in macro.columns if c != "Date"]
    df[macro_cols] = df.groupby("ticker")[macro_cols].ffill()

    if "event_count" in df.columns:
        df["event_count"] = df["event_count"].fillna(0).astype(int)
    if "text_summary" in df.columns:
        df["text_summary"] = df["text_summary"].fillna("")

    spy_ret = feat.loc[feat["ticker"] == "SPY", ["Date", "ret_1d"]].rename(
        columns={"ret_1d": "spy_ret_1d_bench"}
    )
    df = df.merge(spy_ret, on="Date", how="left")
    df["excess_ret_1d"] = df["ret_1d"] - df["spy_ret_1d_bench"]

    df = assign_split(df)
    df = df.sort_values(["ticker", "Date"]).reset_index(drop=True)
    save_parquet(df, output_path)
    return df
