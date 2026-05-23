"""Full dataset construction pipeline (daily, multimodal-ready)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

STEPS = [
    ("ensure prices for all symbols", "_ensure_prices"),
    ("ensure SEC for stocks", "_ensure_sec"),
    ("08_build_daily_features.py", "scripts/08_build_daily_features.py"),
    ("09_build_splits.py", "scripts/09_build_splits.py"),
    ("10_build_text_events.py", "scripts/10_build_text_events.py"),
    ("11_build_aligned_daily.py", "scripts/11_build_aligned_daily.py"),
    ("12_build_labels_trading.py", "scripts/12_build_labels_trading.py"),
    ("build_holdout_datasets.py", "scripts/build_holdout_datasets.py"),
    ("13_build_audit_report.py", "scripts/13_build_audit_report.py"),
]


def _ensure_prices() -> None:
    from utils.ensure_data import ensure_prices

    failed = ensure_prices()
    if failed:
        print(f"Warning: failed to download: {failed}")


def _ensure_sec() -> None:
    from utils.ensure_data import ensure_fundamentals_stocks

    ensure_fundamentals_stocks()


def main() -> None:
    for name, target in STEPS:
        print(f"\n=== {name} ===")
        if target.startswith("_"):
            {"_ensure_prices": _ensure_prices, "_ensure_sec": _ensure_sec}[target]()
        else:
            path = ROOT / target
            r = subprocess.run([sys.executable, str(path)], cwd=str(ROOT))
            if r.returncode != 0:
                raise SystemExit(f"Failed: {target}")
    print("\n=== Dataset build complete ===")


if __name__ == "__main__":
    main()
