"""B9/B10 mock TSFM tools."""

from __future__ import annotations

import numpy as np


class MockTSFMTool:
    def __init__(self, backend: str = "timesfm") -> None:
        self.name = f"B9_{backend}" if backend == "timesfm" else f"B10_{backend}"
        self.backend = backend
        self.train_only_fit = True

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs) -> None:
        self.train_only_fit = bool(kwargs.get("train_only", True))

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        ctx = np.asarray(context, dtype=np.float64).ravel()
        w = min(5, len(ctx))
        base = float(np.mean(ctx[-w:])) if w else 0.0
        return np.full(horizon, base, dtype=np.float64)
