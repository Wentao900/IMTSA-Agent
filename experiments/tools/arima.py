"""B2 ARIMA/ETS tool with statsmodels fallback."""

from __future__ import annotations

import numpy as np


class ArimaTool:
    name = "B2_arima"
    _fitted_on_train_only: bool = False

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs) -> None:
        self._fitted_on_train_only = bool(kwargs.get("train_only", True))
        ctx = np.asarray(context, dtype=np.float64).ravel()
        self._last = float(ctx[-1]) if len(ctx) else 0.0
        self._drift = float(np.mean(np.diff(ctx[-20:]))) if len(ctx) > 1 else 0.0
        self._model_fit = None
        if len(ctx) >= 20 and not kwargs.get("mock", False):
            try:
                from statsmodels.tsa.arima.model import ARIMA

                self._model_fit = ARIMA(ctx, order=(1, 0, 0)).fit()
            except Exception:
                self._model_fit = None

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        if getattr(self, "_model_fit", None) is not None:
            try:
                return np.asarray(self._model_fit.forecast(steps=horizon), dtype=np.float64)
            except Exception:
                pass
        return np.array([self._last + (i + 1) * self._drift for i in range(horizon)], dtype=np.float64)
