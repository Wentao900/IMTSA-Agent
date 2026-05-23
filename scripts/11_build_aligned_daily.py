import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.align import build_aligned_daily

if __name__ == "__main__":
    df = build_aligned_daily()
    print(f"aligned_daily: {len(df)} rows, cols={len(df.columns)}")
