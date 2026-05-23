"""yfinance price download utilities."""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from utils.io import append_failed, ensure_dir, load_settings, resolve_path, save_parquet


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df


def download_ticker(
    ticker: str,
    start: str,
    end: str | None = None,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    settings = load_settings()
    max_retry = settings["download"]["max_retry"]
    last_error: Exception | None = None

    for attempt in range(max_retry):
        try:
            df = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=auto_adjust,
                progress=False,
                threads=False,
            )
            if df is None or df.empty:
                return pd.DataFrame()
            df = flatten_columns(df)
            df = df.reset_index()
            if "Date" not in df.columns and "Datetime" in df.columns:
                df = df.rename(columns={"Datetime": "Date"})
            df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
            df["ticker"] = ticker
            return df
        except Exception as e:
            last_error = e
            time.sleep(settings["download"]["sleep_seconds"] * (attempt + 1))

    if last_error:
        raise last_error
    return pd.DataFrame()


def save_ticker(df: pd.DataFrame, ticker: str, save_dir: Path) -> None:
    ensure_dir(save_dir)
    path = save_dir / f"{ticker}.parquet"
    save_parquet(df, path)


def get_last_date(file_path: Path) -> object | None:
    if not file_path.exists():
        return None
    df = pd.read_parquet(file_path)
    if df.empty:
        return None
    df["Date"] = pd.to_datetime(df["Date"])
    return df["Date"].max().date()


def download_all(symbols: list[str] | None = None) -> list[str]:
    settings = load_settings()
    if symbols is None:
        from utils.io import load_symbols

        symbols = load_symbols()

    save_dir = resolve_path(settings["paths"]["raw_price_dir"])
    start = settings["data"]["start_date"]
    end = settings["data"].get("end_date")
    auto_adjust = settings["data"].get("auto_adjust", True)
    sleep_seconds = settings["download"]["sleep_seconds"]
    failed: list[str] = []

    for ticker in symbols:
        try:
            df = download_ticker(ticker, start, end, auto_adjust)
            if df.empty:
                failed.append(ticker)
                append_failed("download_prices", ticker, "empty dataframe")
                continue
            save_ticker(df, ticker, save_dir)
            time.sleep(sleep_seconds)
        except Exception as e:
            failed.append(ticker)
            append_failed("download_prices", ticker, str(e))

    return failed


def update_all(symbols: list[str] | None = None) -> pd.DataFrame:
    settings = load_settings()
    if symbols is None:
        from utils.io import load_symbols

        symbols = load_symbols()

    save_dir = resolve_path(settings["paths"]["raw_price_dir"])
    meta_dir = ensure_dir(resolve_path(settings["paths"]["metadata_dir"]))
    start_default = settings["data"]["start_date"]
    auto_adjust = settings["data"].get("auto_adjust", True)
    sleep_seconds = settings["download"]["sleep_seconds"]
    logs = []

    for ticker in symbols:
        file_path = save_dir / f"{ticker}.parquet"
        last_date = get_last_date(file_path)
        if last_date is None:
            start_date = start_default
        else:
            start_date = str(last_date + timedelta(days=1))

        try:
            new_df = download_ticker(ticker, start_date, None, auto_adjust)
            if new_df.empty:
                logs.append({"ticker": ticker, "updated": False, "reason": "no new data"})
            else:
                if file_path.exists():
                    old_df = pd.read_parquet(file_path)
                    df = pd.concat([old_df, new_df], ignore_index=True)
                else:
                    df = new_df
                df["Date"] = pd.to_datetime(df["Date"])
                df = df.drop_duplicates(subset=["Date", "ticker"])
                df = df.sort_values(["ticker", "Date"])
                save_parquet(df, file_path)
                logs.append({"ticker": ticker, "updated": True, "rows": len(df)})
            time.sleep(sleep_seconds)
        except Exception as e:
            logs.append({"ticker": ticker, "updated": False, "error": str(e)})
            append_failed("update_prices", ticker, str(e))

    log_df = pd.DataFrame(logs)
    log_df.to_csv(meta_dir / "update_log.csv", index=False)
    return log_df
