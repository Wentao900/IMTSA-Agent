"""Generate RQ summary tables from metrics JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/_fixture/metrics.json")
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

    inp = Path(args.input)
    if not inp.exists():
        inp = fixture_path
    with open(inp, encoding="utf-8") as f:
        m = json.load(f)

    lines = [
        "# RQ Summary (dry-run fixture)",
        "",
        f"- Baseline: **{m.get('baseline_id')}**",
        f"- Split: {m.get('split')}",
        f"- Hypotheses: {', '.join(m.get('hypothesis_ids', []))}",
        "",
        "## Forecast",
        "",
        f"| MSE | MAE | n |",
        f"|-----|-----|---|",
        f"| {m.get('forecast', {}).get('mse')} | {m.get('forecast', {}).get('mae')} | {m.get('forecast', {}).get('n')} |",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
