"""B11 mock LLM prompt tool."""

from __future__ import annotations

import numpy as np


class MockLLMTool:
    name = "B11_llm"

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs) -> None:
        pass

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        return np.zeros(horizon, dtype=np.float64)

    def embed(self, summary: str, dim: int = 32) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(summary)) % (2**32))
        return rng.normal(0, 0.1, size=dim).astype(np.float64)
