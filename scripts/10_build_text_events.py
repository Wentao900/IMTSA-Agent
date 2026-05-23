import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.text_events import build_text_events_daily

if __name__ == "__main__":
    df = build_text_events_daily()
    print(f"text_events: {len(df)} rows, event rows={(df['event_count']>0).sum()}")
