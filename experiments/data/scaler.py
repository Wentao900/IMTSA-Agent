"""Train-only feature scaling."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler


class TrainOnlyScaler:
    def __init__(self) -> None:
        self._scaler = StandardScaler()
        self._fitted = False
        self.fit_tickers: list[str] = []

    def fit(self, x: np.ndarray, tickers: list[str] | None = None) -> None:
        self._scaler.fit(x)
        self._fitted = True
        if tickers is not None:
            self.fit_tickers = sorted(set(tickers))

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Scaler not fitted")
        return self._scaler.transform(x)

    def fit_transform(self, x: np.ndarray, tickers: list[str] | None = None) -> np.ndarray:
        self.fit(x, tickers=tickers)
        return self.transform(x)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> TrainOnlyScaler:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls}, got {type(obj)}")
        return obj
