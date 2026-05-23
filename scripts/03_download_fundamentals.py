"""Download SEC EDGAR fundamentals."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.download_sec import download_all
from utils.io import load_all_symbols_for_download


def main() -> None:
    symbols = load_all_symbols_for_download()
    etfs = {"SPY", "QQQ", "DIA", "IWM", "XLK", "SMH", "XLE", "XLF", "XLV"}
    stocks_only = [s for s in symbols if s not in etfs]
    failed = download_all(stocks_only)
    print(f"Done. Failed tickers ({len(failed)}): {failed}")


if __name__ == "__main__":
    main()
