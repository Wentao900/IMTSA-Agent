import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.features import build_daily_features

if __name__ == "__main__":
    df = build_daily_features()
    print(f"daily_features: {len(df)} rows, {df['ticker'].nunique()} tickers")
