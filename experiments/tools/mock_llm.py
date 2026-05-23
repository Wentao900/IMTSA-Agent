"""B11 LLM prompt tool with optional OpenAI backend."""

from __future__ import annotations

import numpy as np


class MockLLMTool:
    name = "B11_llm"

    def __init__(
        self,
        enabled: bool = False,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
    ) -> None:
        self.enabled = enabled
        self.provider = provider
        self.model = model
        self._client = None
        self._load_error: str | None = None
        if enabled and provider == "openai":
            try:
                from openai import OpenAI  # type: ignore

                self._client = OpenAI()
            except Exception as exc:
                self._load_error = str(exc)

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs) -> None:
        pass

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        if self._client is not None:
            try:
                stats = {
                    "mean": float(np.mean(context)),
                    "std": float(np.std(context)),
                    "last": float(np.asarray(context).ravel()[-1]),
                    "horizon": horizon,
                }
                prompt = (
                    "Return only comma-separated numeric forecasts for a financial time-series "
                    f"given stats: {stats}."
                )
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                text = resp.choices[0].message.content or ""
                vals = [float(x.strip()) for x in text.replace("\n", ",").split(",") if x.strip()]
                if vals:
                    return np.resize(np.asarray(vals, dtype=np.float64), horizon)
            except Exception as exc:
                self._load_error = str(exc)
        return np.zeros(horizon, dtype=np.float64)

    def embed(self, summary: str, dim: int = 32) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(summary)) % (2**32))
        return rng.normal(0, 0.1, size=dim).astype(np.float64)


LLMPromptTool = MockLLMTool
