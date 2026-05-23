"""Orchestrator: forecast-decision co-routing (C2)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OrchestratorConfig:
    alpha_mse: float = 1.0
    beta_sharpe: float = 0.5
    gamma_regime: float = 0.2


class Orchestrator:
    def __init__(self, config: OrchestratorConfig | None = None):
        self.config = config or OrchestratorConfig()
        self.tool_mse: dict[str, float] = {}
        self.tool_sharpe: dict[str, float] = {}

    def score_tool(
        self,
        name: str,
        regime: str,
        mse_only: bool = False,
    ) -> float:
        mse = self.tool_mse.get(name, 1.0)
        sharpe = self.tool_sharpe.get(name, 0.0)
        regime_penalty = 0.1 if regime == "bear" and "timesfm" not in name else 0.0
        if mse_only:
            return -mse
        return (
            -self.config.alpha_mse * mse
            + self.config.beta_sharpe * sharpe
            - self.config.gamma_regime * regime_penalty
        )

    def route(self, candidates: list[str], regime: str, mse_only: bool = False) -> dict[str, float]:
        scores = {c: self.score_tool(c, regime, mse_only=mse_only) for c in candidates}
        mx = max(scores.values())
        exp = {k: pow(2.0, v - mx) for k, v in scores.items()}
        s = sum(exp.values()) or 1.0
        return {k: v / s for k, v in exp.items()}

    def ensemble_predict(
        self,
        preds: dict[str, float],
        weights: dict[str, float],
    ) -> float:
        return float(sum(weights.get(k, 0) * preds[k] for k in preds))
