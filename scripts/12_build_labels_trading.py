import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.labels import build_trading_labels

if __name__ == "__main__":
    df = build_trading_labels()
    print(f"labels_trading: {len(df)} rows")
    print(df["action_name"].value_counts())
