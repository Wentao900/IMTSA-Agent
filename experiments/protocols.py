"""Protocols for tools and experiment runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


class ForecastTool(Protocol):
    name: str

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs: Any) -> None:
        ...

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        """context: [L, C] or [L]; returns shape (horizon,)."""
        ...


@dataclass
class RunContext:
    baseline_id: str
    split: str = "test"
    seed: int = 42
    mock: bool = True
    dry_run: bool = False
    hypothesis_ids: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
