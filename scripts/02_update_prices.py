"""Incremental update of daily prices."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tqdm import tqdm

from utils.download_prices import update_all
from utils.io import load_symbols


def main() -> None:
    symbols = load_symbols()
    log_df = update_all(symbols)
    print(log_df.to_string())


if __name__ == "__main__":
    main()
