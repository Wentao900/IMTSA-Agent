"""Data cleaning utilities for prices, fundamentals, and macro."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils.io import load_settings, resolve_path, save_parquet, update_clean_report

PRICE_COLS = ["Date", "Open", "High", "Low", "Close", "Volume", "ticker"]


def _count_stats(before: int, after: int, removals: dict) -> dict:
    return {
        "rows_before": before,
        "rows_after": after,
        "rows_removed": before - after,
        "removals_by_reason": removals,
    }


def clean_prices(raw_dir: Path, output_path: Path, meta_dir: Path) -> pd.DataFrame:
    settings = load_settings()
    clean_cfg = settings.get("clean", {})
    ret_cap = clean_cfg.get("price_ret_abs_cap", 0.5)
    align_spy = clean_cfg.get("align_to_spy_calendar", True)

    files = list(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No price parquet files in {raw_dir}")

    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    rows_before = len(df)
    removals: dict[str, int] = {}

    df["Date"] = pd.to_datetime(df["Date"])
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    keep_cols = [c for c in PRICE_COLS if c in df.columns]
    df = df[keep_cols]

    n = len(df)
    df = df.drop_duplicates(subset=["Date", "ticker"])
    removals["duplicates"] = n - len(df)

    n = len(df)
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    removals["missing_ohlcv"] = n - len(df)

    if clean_cfg.get("drop_price_leq_zero", True):
        n = len(df)
        bad = (df["Open"] <= 0) | (df["High"] <= 0) | (df["Low"] <= 0) | (df["Close"] <= 0)
        df = df[~bad]
        removals["invalid_price"] = n - len(df)

    n = len(df)
    df = df[df["High"] >= df["Low"]]
    removals["high_lt_low"] = n - len(df)

    if align_spy and "SPY" in set(df["ticker"].values):
        spy_dates = set(df.loc[df["ticker"] == "SPY", "Date"])
        n = len(df)
        df = df[df["Date"].isin(spy_dates)]
        removals["non_spy_calendar"] = n - len(df)

    df = df.sort_values(["ticker", "Date"])
    df["ret_1d"] = df.groupby("ticker")["Close"].pct_change()

    outlier_mask = df["ret_1d"].abs() > ret_cap
    outliers = df[outlier_mask].copy()
    if not outliers.empty:
        outliers.to_csv(meta_dir / "outliers.csv", index=False)
    n = len(df)
    df = df[~outlier_mask]
    removals["outlier_returns"] = n - len(df)

    df = df.drop(columns=["ret_1d"], errors="ignore")
    df = df.sort_values(["ticker", "Date"]).reset_index(drop=True)

    save_parquet(df, output_path)
    stats = _count_stats(rows_before, len(df), removals)
    update_clean_report("prices", stats)
    return df


def clean_fundamentals(staging_path: Path, output_path: Path) -> pd.DataFrame:
    if not staging_path.exists():
        raise FileNotFoundError(
            f"Staging fundamentals not found: {staging_path}. Run 03_download_fundamentals.py first."
        )

    df = pd.read_parquet(staging_path)
    rows_before = len(df)
    removals: dict[str, int] = {}

    df["filed_date"] = pd.to_datetime(df["filed_date"], errors="coerce")
    df["end_date"] = pd.to_datetime(df["end_date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    n = len(df)
    df = df.dropna(subset=["value", "filed_date"])
    removals["missing_value_or_date"] = n - len(df)

    n = len(df)
    df = df.sort_values(["ticker", "concept", "filed_date", "end_date"])
    df = df.drop_duplicates(
        subset=["ticker", "filed_date", "form", "concept", "end_date"],
        keep="last",
    )
    removals["duplicates"] = n - len(df)

    n = len(df)
    bad_assets = (df["concept"] == "Assets") & (df["value"] < 0)
    if bad_assets.any():
        removals["negative_assets"] = int(bad_assets.sum())
        df = df[~bad_assets]

    df = df.sort_values(["ticker", "filed_date", "concept"]).reset_index(drop=True)

    df["revenue_growth"] = np.nan
    df["eps_growth"] = np.nan
    for ticker, grp in df.groupby("ticker"):
        rev = grp.loc[grp["concept"] == "Revenues", "value"]
        eps = grp.loc[grp["concept"] == "EarningsPerShareBasic", "value"]
        if len(rev) > 1:
            idx = rev.index
            df.loc[idx, "revenue_growth"] = rev.pct_change().values
        if len(eps) > 1:
            idx = eps.index
            df.loc[idx, "eps_growth"] = eps.pct_change().values

    save_parquet(df, output_path)
    stats = _count_stats(rows_before, len(df), removals)
    stats["tickers_with_data"] = int(df["ticker"].nunique())
    update_clean_report("fundamentals", stats)
    return df


def clean_macro(raw_dir: Path, output_path: Path, series: list[str]) -> pd.DataFrame:
    settings = load_settings()
    start = pd.to_datetime(settings["data"]["start_date"])
    ffill_limit = settings.get("clean", {}).get("fred_ffill_limit", 5)

    frames = []
    for sid in series:
        path = raw_dir / f"{sid}.parquet"
        if not path.exists():
            continue
        s = pd.read_parquet(path)
        s["Date"] = pd.to_datetime(s["Date"])
        s = s.set_index("Date")[[sid]]
        frames.append(s)

    if not frames:
        raise FileNotFoundError(f"No macro parquet files in {raw_dir}")

    df = pd.concat(frames, axis=1)
    rows_before = len(df)
    removals: dict[str, int] = {}

    df = df.sort_index()
    df = df[df.index >= start]
    df = df[df.index <= pd.Timestamp.today()]

    n = len(df)
    df = df.dropna(how="all")
    removals["all_nan_rows"] = n - len(df)

    df = df.ffill(limit=ffill_limit)
    df = df.astype("float64")
    df.index.name = "Date"

    df_reset = df.reset_index()
    save_parquet(df_reset, output_path)

    stats = _count_stats(rows_before, len(df), removals)
    stats["columns"] = list(df.columns)
    update_clean_report("macro", stats)
    return df_reset
