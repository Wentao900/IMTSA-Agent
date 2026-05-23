"""FRED macro data download utilities."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

from utils.io import append_failed, ensure_dir, load_settings, resolve_path, save_parquet

FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"


def _api_key_configured(api_key: str) -> bool:
    if not api_key or api_key.startswith("${"):
        return False
    lowered = api_key.lower()
    return "your_fred" not in lowered and "here" not in lowered


def download_series_api(
    series_id: str, api_key: str, start: str, timeout: int = 60
) -> pd.DataFrame:
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start,
    }
    resp = requests.get(FRED_API_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    obs = payload.get("observations", [])
    if not obs:
        return pd.DataFrame()
    rows = []
    for o in obs:
        val = o.get("value")
        if val in (".", None, ""):
            continue
        rows.append({"Date": o["date"], series_id: float(val)})
    return pd.DataFrame(rows)


def download_series_fredapi(series_id: str, api_key: str, start: str) -> pd.DataFrame:
    from fredapi import Fred

    fred = Fred(api_key=api_key)
    s = fred.get_series(series_id, observation_start=start)
    if s is None or s.empty:
        return pd.DataFrame()
    df = s.reset_index()
    df.columns = ["Date", series_id]
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def download_all(series_list: list[str] | None = None) -> list[str]:
    settings = load_settings()
    api_key = settings["fred"].get("api_key", "")

    if not _api_key_configured(api_key):
        raise ValueError(
            "FRED_API_KEY not configured. Set a valid key in .env "
            "(see https://fred.stlouisfed.org/docs/api/api_key.html)."
        )

    if series_list is None:
        series_list = settings["fred"]["series"]

    start = settings["data"]["start_date"]
    raw_dir = ensure_dir(resolve_path(settings["paths"]["raw_macro_dir"]))
    failed: list[str] = []
    sleep_seconds = settings["download"].get("sleep_seconds", 1.0)

    for series_id in series_list:
        try:
            try:
                df = download_series_api(series_id, api_key, start)
            except Exception:
                df = download_series_fredapi(series_id, api_key, start)
            if df.empty:
                failed.append(series_id)
                append_failed("download_fred", series_id, "empty series")
                continue
            df["Date"] = pd.to_datetime(df["Date"])
            save_parquet(df, raw_dir / f"{series_id}.parquet")
            time.sleep(sleep_seconds)
        except Exception as e:
            failed.append(series_id)
            append_failed("download_fred", series_id, str(e))

    return failed
