"""B18 TimeCopilot-style: orchestrator + registry only (no IMTSA gate/memory)."""

from __future__ import annotations

from experiments.agents.orchestrator import Orchestrator


class TimeCopilotLite:
    def __init__(self, tools: dict):
        self.tools = tools
        self.orchestrator = Orchestrator()

    def predict(self, context, regime: str, mse_only: bool = False) -> float:
        candidates = list(self.tools.keys())
        weights = self.orchestrator.route(candidates, regime, mse_only=mse_only)
        preds = {k: float(self.tools[k].predict(context, 1)[0]) for k in candidates}
        return self.orchestrator.ensemble_predict(preds, weights)
