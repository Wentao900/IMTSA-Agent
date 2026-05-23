"""Full download of daily prices for all symbols."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.download_prices import download_all


def main() -> None:
    failed = download_all()
    print(f"Done. Failed tickers ({len(failed)}): {failed}")


if __name__ == "__main__":
    main()
