"""One-shot logic audit: pytest + dry-run all baselines."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from experiments.config_loader import load_yaml
from experiments.run import run_baseline


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    print("Running pytest...")
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q"],
        cwd=root,
        capture_output=False,
    )
    if r.returncode != 0:
        return r.returncode

    print("Dry-run baselines...")
    suites = load_yaml("baselines.yaml").get("suites", {})
    from experiments.data.fixtures import write_fixture_parquets

    write_fixture_parquets(root)
    for bid in suites.get("full", []):
        run_baseline(bid, dry_run=True, use_fixture=False)
        print(f"  OK {bid}")
    print("logic_audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
