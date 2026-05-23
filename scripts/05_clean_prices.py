"""Clean price data into prices_clean.parquet."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.clean import clean_prices
from utils.io import ensure_dir, load_settings, resolve_path


def main() -> None:
    settings = load_settings()
    raw_dir = resolve_path(settings["paths"]["raw_price_dir"])
    proc_dir = ensure_dir(resolve_path(settings["paths"]["processed_dir"]))
    meta_dir = ensure_dir(resolve_path(settings["paths"]["metadata_dir"]))
    out = proc_dir / "prices_clean.parquet"
    df = clean_prices(raw_dir, out, meta_dir)
    print(f"Saved {len(df)} rows -> {out}")
    print(f"Tickers: {df['ticker'].nunique()}")


if __name__ == "__main__":
    main()
