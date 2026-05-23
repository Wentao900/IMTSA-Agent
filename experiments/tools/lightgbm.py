"""B3 LightGBM tool with sklearn fallback."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


class LightGBMTool:
    name = "B3_lightgbm"

    def __init__(self, mock: bool = True) -> None:
        self.mock = mock
        self._model = None
        self._fallback = False

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs) -> None:
        ctx = np.asarray(context, dtype=np.float64)
        if ctx.ndim == 2:
            x = ctx.reshape(-1)
        else:
            x = ctx
        if y is None:
            y = np.zeros(1)
        X = ctx.reshape(ctx.shape[0], -1) if ctx.ndim == 3 else np.array([x])
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(y_arr) != len(X):
            y_arr = np.resize(y_arr, len(X))
        if not self.mock:
            try:
                from lightgbm import LGBMRegressor

                self._model = LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.03,
                    num_leaves=31,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=42,
                )
                self._model.fit(X, y_arr)
                return
            except Exception:
                self._fallback = True
        self._model = Ridge(alpha=1.0)
        self._model.fit(X, y_arr)

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        ctx = np.asarray(context, dtype=np.float64)
        x = ctx.reshape(1, -1) if ctx.ndim == 2 else ctx.reshape(1, -1)
        if self._model is None:
            self.fit(ctx)
        # If model was trained on batched flattened windows, keep matching shape.
        try:
            pred = float(self._model.predict(x)[0])
        except ValueError:
            pred = float(np.mean(ctx[-5:, 0] if ctx.ndim == 2 else ctx[-5:]))
        return np.full(horizon, pred, dtype=np.float64)
