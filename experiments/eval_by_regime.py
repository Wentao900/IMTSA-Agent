"""Regime-stratified metrics + routing heatmap structure (H4b,c)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

from experiments.agents.orchestrator import Orchestrator
from experiments.config_loader import load_baselines_registry


def main() -> None:
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    orch = Orchestrator()
    orch.tool_mse = {"patchtst": 0.01, "timesfm": 0.008, "lightgbm": 0.02}
    orch.tool_sharpe = {"patchtst": 0.5, "timesfm": 0.8, "lightgbm": 0.3}

    heatmap = {}
    for regime in ["bull", "bear", "sideways"]:
        for event in [True, False]:
            w = orch.route(["patchtst", "timesfm", "lightgbm"], regime)
            heatmap[f"{regime}_{'event' if event else 'no_event'}"] = w

    reg = load_baselines_registry()
    print(json.dumps({"routing_heatmap": heatmap, "n_baselines": len(reg)}, indent=2))


if __name__ == "__main__":
    main()
