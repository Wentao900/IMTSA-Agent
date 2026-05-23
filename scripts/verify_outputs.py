"""Verify cleaned datasets meet acceptance criteria."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.io import load_settings, load_symbols, resolve_path


def verify_prices(path: Path, expected_tickers: int) -> list[str]:
    errors = []
    if not path.exists():
        return [f"Missing {path}"]
    df = pd.read_parquet(path)
    if df["ticker"].nunique() < expected_tickers:
        errors.append(f"Expected {expected_tickers} tickers, got {df['ticker'].nunique()}")
    dup = df.duplicated(subset=["Date", "ticker"]).sum()
    if dup > 0:
        errors.append(f"Found {dup} duplicate Date+ticker rows")
    bad_price = ((df["Close"] <= 0) | (df["Open"] <= 0)).sum()
    if bad_price > 0:
        errors.append(f"Found {bad_price} rows with price <= 0")
    df = df.sort_values(["ticker", "Date"])
    ret = df.groupby("ticker")["Close"].pct_change()
    if (ret.abs() > 0.5).any():
        errors.append("Found daily returns with abs > 50%")
    return errors


def verify_fundamentals(path: Path, min_tickers: int = 15) -> list[str]:
    errors = []
    if not path.exists():
        return [f"Missing {path}"]
    df = pd.read_parquet(path)
    if df["ticker"].nunique() < min_tickers:
        errors.append(f"Expected >= {min_tickers} tickers, got {df['ticker'].nunique()}")
    if df["value"].isna().all():
        errors.append("All values are NaN")
    return errors


def verify_macro(path: Path, expected_series: int) -> list[str]:
    errors = []
    if not path.exists():
        return [f"Missing {path} (configure FRED_API_KEY and ensure network access to FRED)"]
    df = pd.read_parquet(path)
    series_cols = [c for c in df.columns if c != "Date"]
    if len(series_cols) < expected_series:
        errors.append(f"Expected {expected_series} series, got {len(series_cols)}")
    if df[series_cols].isna().all().all():
        errors.append("All macro columns are NaN")
    return errors


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-macro",
        action="store_true",
        help="Skip macro checks when FRED is unreachable or API key not set",
    )
    args = parser.parse_args()

    settings = load_settings()
    symbols = load_symbols("main")
    proc = resolve_path(settings["paths"]["processed_dir"])
    meta = resolve_path(settings["paths"]["metadata_dir"])
    fred_series = len(settings["fred"]["series"])

    all_errors: dict[str, list[str]] = {
        "aligned_main": verify_prices(proc / "aligned_daily_multimodal.parquet", len(symbols)),
        "fundamentals": verify_fundamentals(proc / "fundamentals_clean.parquet"),
    }
    if not args.skip_macro:
        all_errors["macro"] = verify_macro(proc / "macro_clean.parquet", fred_series)

    report_path = meta / "clean_report.json"
    print("=== Verification ===")
    for name, errs in all_errors.items():
        if errs:
            print(f"[FAIL] {name}:")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"[OK] {name}")

    if report_path.exists():
        print(f"\nClean report: {report_path}")

    failed = [k for k, v in all_errors.items() if v]
    if failed:
        raise SystemExit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
