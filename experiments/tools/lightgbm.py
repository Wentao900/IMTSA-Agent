"""B3 LightGBM tool (mock: Ridge regression)."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


class LightGBMTool:
    name = "B3_lightgbm"

    def __init__(self, mock: bool = True) -> None:
        self.mock = mock
        self._model: Ridge | None = None

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs) -> None:
        ctx = np.asarray(context, dtype=np.float64)
        if ctx.ndim == 2:
            x = ctx.reshape(-1)
        else:
            x = ctx
        if y is None:
            y = np.zeros(1)
        X = np.array([x])
        self._model = Ridge(alpha=1.0)
        self._model.fit(X, np.asarray(y, dtype=np.float64)[:1] if np.ndim(y) else [float(y)])

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        ctx = np.asarray(context, dtype=np.float64)
        x = ctx.reshape(1, -1) if ctx.ndim == 2 else ctx.reshape(1, -1)
        if self._model is None:
            self.fit(ctx)
        pred = float(self._model.predict(x)[0])
        return np.full(horizon, pred, dtype=np.float64)
