"""Ablation suite config validation (H2a-g)."""

from __future__ import annotations

import argparse
import json

from experiments.config_loader import load_baselines_registry, load_yaml
from experiments.run import run_baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="mechanism")
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--fixture", action="store_true", default=False)
    parser.add_argument("--mock", action="store_true", default=False)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    reg = load_baselines_registry()
    suites = load_yaml("baselines.yaml").get("suites", {})
    ids = suites.get("minimal", ["B6", "B7", "B16"])
    if args.suite == "mechanism":
        ids = ["B6", "B7", "B12", "B13", "B14", "B16"]

    results = {}
    for bid in ids:
        if bid not in reg:
            continue
        try:
            out = run_baseline(
                bid,
                dry_run=args.dry_run,
                use_fixture=args.fixture,
                mock=args.mock,
                max_steps=args.max_steps,
            )
            results[bid] = {"ok": True, "path": str(out), "hypothesis_ids": reg[bid].get("hypothesis_ids", [])}
        except Exception as e:
            results[bid] = {"ok": False, "error": str(e)}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
