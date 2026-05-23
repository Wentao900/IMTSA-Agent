"""Run full pipeline: download -> clean."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = [
    "01_download_prices.py",
    "03_download_fundamentals.py",
    "04_download_macro.py",
    "05_clean_prices.py",
    "06_clean_fundamentals.py",
    "07_clean_macro.py",
    "verify_outputs.py",
]


def run(script: str) -> None:
    path = ROOT / "scripts" / script
    print(f"\n=== {script} ===")
    result = subprocess.run([sys.executable, str(path)], cwd=str(ROOT))
    if result.returncode != 0:
        raise SystemExit(f"{script} failed with code {result.returncode}")


def main() -> None:
    for script in SCRIPTS:
        if script == "verify_outputs.py":
            macro_path = ROOT / "data" / "processed" / "macro_clean.parquet"
            cmd = [sys.executable, str(ROOT / "scripts" / script)]
            if not macro_path.exists():
                cmd.append("--skip-macro")
            print(f"\n=== {script} ===")
            result = subprocess.run(cmd, cwd=str(ROOT))
            if result.returncode != 0:
                raise SystemExit(f"{script} failed with code {result.returncode}")
            continue
        run(script)
    print("\n=== Pipeline complete ===")
    print("Outputs: data/processed/prices_clean.parquet")
    print("         data/processed/fundamentals_clean.parquet")
    print("         data/processed/macro_clean.parquet")


if __name__ == "__main__":
    main()
