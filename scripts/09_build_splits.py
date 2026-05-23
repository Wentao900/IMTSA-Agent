import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.io import resolve_path
from utils.splits import write_splits_manifest

if __name__ == "__main__":
    p = resolve_path("data/processed/prices_clean.parquet")
    dates = pd.read_parquet(p)["Date"]
    m = write_splits_manifest(dates)
    print("splits.json written:", m)
