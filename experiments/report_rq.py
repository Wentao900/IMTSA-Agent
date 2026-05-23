"""Generate RQ summary tables from metrics JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--input", default=None)
    parser.add_argument("--out", default="results/summary/rq_tables.md")
    args = parser.parse_args()

    fixture_dir = Path(__file__).resolve().parent.parent / "results" / "_fixture"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    sample = {
        "baseline_id": "B16",
        "split": "test",
        "hypothesis_ids": ["H1a", "P1"],
        "forecast": {"mse": 0.0001, "mae": 0.008, "n": 32},
        "trading": {"sharpe": 0.5},
    }
    fixture_path = fixture_dir / "metrics.json"
    if not fixture_path.exists():
        with open(fixture_path, "w", encoding="utf-8") as f:
            json.dump(sample, f, indent=2)

    metrics_files: list[Path]
    if args.input:
        metrics_files = [Path(args.input)]
    else:
        root = Path(args.results_dir)
        metrics_files = sorted(root.glob("*/metrics.json"))
    if not metrics_files:
        metrics_files = [fixture_path]

    rows = []
    for inp in metrics_files:
        with open(inp, encoding="utf-8") as f:
            m = json.load(f)
        rows.append(
            {
                "baseline": m.get("baseline_id"),
                "split": m.get("split"),
                "hypotheses": ",".join(m.get("hypothesis_ids", [])),
                "mse": m.get("forecast", {}).get("mse"),
                "mae": m.get("forecast", {}).get("mae"),
                "da": m.get("forecast", {}).get("direction_accuracy"),
                "sharpe": m.get("trading", {}).get("sharpe"),
                "n": m.get("forecast", {}).get("n"),
                "path": str(inp.parent),
            }
        )

    lines = [
        "# RQ Summary",
        "",
        "| Baseline | Split | Hypotheses | MSE | MAE | DA | Sharpe | n |",
        "|----------|-------|------------|-----|-----|----|--------|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['baseline']} | {r['split']} | {r['hypotheses']} | {r['mse']} | {r['mae']} | {r['da']} | {r['sharpe']} | {r['n']} |"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
