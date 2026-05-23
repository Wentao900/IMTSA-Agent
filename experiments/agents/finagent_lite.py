"""B17 FinAgent-style lite: dual-level reflection hooks."""

from __future__ import annotations

from experiments.agents.reflector import Reflector, ReflectorConfig


class FinAgentLite:
    def __init__(self, orchestrator, perception_runner):
        self.orchestrator = orchestrator
        self.perception_runner = perception_runner
        self.low_reflector = Reflector(ReflectorConfig(mode="event_triggered"))
        self.high_reflector = Reflector(ReflectorConfig(mode="periodic", periodic_days=15))

    def step(self, batch_meta: dict, split: str) -> dict:
        low = self.low_reflector.should_reflect(
            day_index=batch_meta.get("day_index", 0),
            is_event=batch_meta.get("is_event", False),
            forecast_error=batch_meta.get("forecast_error", 0.0),
            r_net=batch_meta.get("r_net", 0.0),
            error_threshold=0.02,
            r_net_threshold=-0.02,
        )
        self.low_reflector.update(low, split)
        high = []
        if batch_meta.get("day_index", 0) % 15 == 0:
            high = self.high_reflector.should_reflect(
                day_index=batch_meta["day_index"],
                is_event=False,
                forecast_error=0,
                r_net=0,
                error_threshold=1,
                r_net_threshold=-1,
            )
            self.high_reflector.update(high, split)
        return {"low_triggers": [t.name for t in low], "high_triggers": [t.name for t in high]}
