"""Clean macro data into macro_clean.parquet."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.clean import clean_macro
from utils.io import ensure_dir, load_settings, resolve_path


def main() -> None:
    settings = load_settings()
    raw_dir = resolve_path(settings["paths"]["raw_macro_dir"])
    proc_dir = ensure_dir(resolve_path(settings["paths"]["processed_dir"]))
    series = settings["fred"]["series"]
    out = proc_dir / "macro_clean.parquet"
    df = clean_macro(raw_dir, out, series)
    print(f"Saved {len(df)} rows x {len(df.columns)-1} series -> {out}")


if __name__ == "__main__":
    main()
