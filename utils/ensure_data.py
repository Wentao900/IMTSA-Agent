"""Ensure raw and clean price data exist for all configured symbols."""

from __future__ import annotations

from pathlib import Path

from utils.download_prices import download_ticker, save_ticker
from utils.download_sec import download_all as download_sec_all
from utils.io import load_all_symbols_for_download, load_settings, load_symbols, resolve_path
from utils.clean import clean_prices


def missing_price_tickers() -> list[str]:
    settings = load_settings()
    raw_dir = resolve_path(settings["paths"]["raw_price_dir"])
    symbols = load_all_symbols_for_download()
    missing = []
    for t in symbols:
        if not (raw_dir / f"{t}.parquet").exists():
            missing.append(t)
    return missing


def ensure_prices() -> list[str]:
    settings = load_settings()
    missing = missing_price_tickers()
    if not missing:
        return []
    raw_dir = resolve_path(settings["paths"]["raw_price_dir"])
    start = settings["data"]["start_date"]
    end = settings["data"].get("end_date")
    auto = settings["data"].get("auto_adjust", True)
    failed = []
    for t in missing:
        try:
            df = download_ticker(t, start, end, auto)
            if df.empty:
                failed.append(t)
            else:
                save_ticker(df, t, raw_dir)
        except Exception:
            failed.append(t)
    proc = resolve_path(settings["paths"]["processed_dir"])
    meta = resolve_path(settings["paths"]["metadata_dir"])
    raw = resolve_path(settings["paths"]["raw_price_dir"])
    clean_prices(raw, proc / "prices_clean.parquet", meta)
    return failed


def ensure_fundamentals_stocks() -> list[str]:
    etfs = {"SPY", "QQQ", "DIA", "IWM", "XLK", "SMH", "XLE", "XLF", "XLV"}
    stocks = [s for s in load_all_symbols_for_download() if s not in etfs]
    raw_dir = resolve_path(load_settings()["paths"]["raw_fundamentals_dir"])
    missing = [s for s in stocks if not (raw_dir / f"{s}_companyfacts.json").exists()]
    if missing:
        download_sec_all(missing)
    return missing
