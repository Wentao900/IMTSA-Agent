"""B1 naive forecasts."""

from __future__ import annotations

import numpy as np


class NaiveTool:
    name = "B1_naive"

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs) -> None:
        pass

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        ctx = np.asarray(context, dtype=np.float64)
        if ctx.ndim == 2:
            last = ctx[-1, 0]
        else:
            last = ctx[-1]
        return np.full(horizon, last, dtype=np.float64)
