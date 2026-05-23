"""Run baseline suites."""

from __future__ import annotations

import argparse
import json

from experiments.config_loader import load_yaml
from experiments.run import run_baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["minimal", "full"], default="minimal")
    parser.add_argument("--fixture", action="store_true", default=False)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--mock", action="store_true", default=False)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    suites = load_yaml("baselines.yaml").get("suites", {})
    ids = suites[args.suite]
    summary = {}
    for bid in ids:
        out = run_baseline(
            bid,
            dry_run=args.dry_run,
            use_fixture=args.fixture,
            mock=args.mock,
            max_steps=args.max_steps,
        )
        summary[bid] = str(out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
