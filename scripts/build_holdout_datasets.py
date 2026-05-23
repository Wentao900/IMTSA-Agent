"""Build aligned datasets for held-out stocks (OOS generalization)."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.align import build_aligned_daily
from utils.features import add_price_features
from utils.io import load_settings, load_symbols, resolve_path, save_parquet
from utils.labels import build_trading_labels
from utils.splits import assign_split
from utils.text_events import build_text_events_daily


def build_holdout_features(prices_path: Path, output_path: Path) -> pd.DataFrame:
    symbols = load_symbols("holdout")
    df = pd.read_parquet(prices_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[df["ticker"].isin(symbols)].copy()
    parts = [add_price_features(g) for _, g in df.groupby("ticker")]
    featured = pd.concat(parts, ignore_index=True)
    save_parquet(featured, output_path)
    return featured


def build_holdout_aligned(features: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    settings = load_settings()
    macro = pd.read_parquet(resolve_path("data/processed/macro_clean.parquet"))
    macro["Date"] = pd.to_datetime(macro["Date"])
    text = build_text_events_daily()
    text = text[text["ticker"].isin(load_symbols("holdout"))]

    from utils.align import compute_spy_regime

    regime = compute_spy_regime(
        pd.read_parquet(resolve_path(settings["paths"]["daily_features"])), settings
    )
    df = features.merge(macro, on="Date", how="left")
    df = df.merge(regime, on="Date", how="left")
    text_cols = [c for c in text.columns if c not in features.columns or c in ("Date", "ticker")]
    df = df.merge(text[text_cols], on=["Date", "ticker"], how="left")
    macro_cols = [c for c in macro.columns if c != "Date"]
    df[macro_cols] = df.groupby("ticker")[macro_cols].ffill()
    if "event_count" in df.columns:
        df["event_count"] = df["event_count"].fillna(0).astype(int)
    spy_ret = features.loc[features["ticker"] == "SPY", ["Date", "ret_1d"]]
    if spy_ret.empty:
        spy = pd.read_parquet(resolve_path(settings["paths"]["daily_features"]))
        spy_ret = spy.loc[spy["ticker"] == "SPY", ["Date", "ret_1d"]]
    spy_ret = spy_ret.rename(columns={"ret_1d": "spy_ret_1d_bench"})
    df = df.merge(spy_ret, on="Date", how="left")
    df["excess_ret_1d"] = df["ret_1d"] - df["spy_ret_1d_bench"]
    df = assign_split(df)
    save_parquet(df.sort_values(["ticker", "Date"]), output_path)
    return df


def main() -> None:
    settings = load_settings()
    prices = resolve_path("data/processed/prices_clean.parquet")
    tmp_feat = resolve_path("data/processed/_holdout_features_tmp.parquet")
    aligned_out = resolve_path(settings["paths"]["holdout_aligned"])
    labels_out = resolve_path(settings["paths"]["holdout_labels"])

    feat = build_holdout_features(prices, tmp_feat)
    aligned = build_holdout_aligned(feat, aligned_out)
    labels = build_trading_labels(aligned_out, labels_out)
    print(f"holdout aligned: {len(aligned)} rows, {aligned['ticker'].nunique()} tickers")
    print(f"holdout labels: {len(labels)} rows")


if __name__ == "__main__":
    main()
