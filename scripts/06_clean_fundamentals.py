"""Clean fundamentals into fundamentals_clean.parquet."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.clean import clean_fundamentals
from utils.io import ensure_dir, load_settings, resolve_path


def main() -> None:
    settings = load_settings()
    raw_dir = resolve_path(settings["paths"]["raw_fundamentals_dir"])
    proc_dir = ensure_dir(resolve_path(settings["paths"]["processed_dir"]))
    staging = raw_dir / "_fundamentals_staging.parquet"
    out = proc_dir / "fundamentals_clean.parquet"
    df = clean_fundamentals(staging, out)
    print(f"Saved {len(df)} rows -> {out}")
    print(f"Tickers: {df['ticker'].nunique()}")


if __name__ == "__main__":
    main()
