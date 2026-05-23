"""Reflector: event / error / periodic triggers (C3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


class TriggerKind(Enum):
    EVENT = auto()
    ERROR = auto()
    PERIODIC = auto()


@dataclass
class ReflectorConfig:
    mode: str = "event_triggered"  # off | periodic | event_triggered
    periodic_days: int = 15
    error_quantile: float = 0.9


@dataclass
class ReflectorState:
    tool_weights: dict[str, float] = field(default_factory=lambda: {"patchtst": 0.5, "lightgbm": 0.5})
    buy_threshold: float = 0.005
    frozen: bool = False
    updates: list[dict] = field(default_factory=list)


class Reflector:
    def __init__(self, config: ReflectorConfig | None = None):
        self.config = config or ReflectorConfig()
        self.state = ReflectorState()

    def should_reflect(
        self,
        *,
        day_index: int,
        is_event: bool,
        forecast_error: float,
        r_net: float,
        error_threshold: float,
        r_net_threshold: float,
    ) -> list[TriggerKind]:
        if self.config.mode == "off":
            return []
        triggers: list[TriggerKind] = []
        if self.config.mode == "periodic":
            if day_index > 0 and day_index % self.config.periodic_days == 0:
                triggers.append(TriggerKind.PERIODIC)
            return triggers
        if is_event:
            triggers.append(TriggerKind.EVENT)
        if abs(forecast_error) >= error_threshold:
            triggers.append(TriggerKind.ERROR)
        if r_net <= r_net_threshold:
            triggers.append(TriggerKind.ERROR)
        if not triggers and day_index > 0 and day_index % self.config.periodic_days == 0:
            triggers.append(TriggerKind.PERIODIC)
        return triggers

    def update(self, triggers: list[TriggerKind], split: str, tool_mse: dict[str, float] | None = None) -> None:
        if self.state.frozen or split == "test":
            return
        if not triggers:
            return
        if tool_mse:
            inv = {k: 1.0 / (v + 1e-6) for k, v in tool_mse.items()}
            s = sum(inv.values()) or 1.0
            self.state.tool_weights = {k: v / s for k, v in inv.items()}
        self.state.updates.append({"triggers": [t.name for t in triggers], "weights": dict(self.state.tool_weights)})

    def freeze_for_test(self) -> None:
        self.state.frozen = True
