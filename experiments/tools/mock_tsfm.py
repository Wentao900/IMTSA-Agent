"""B9/B10 TSFM tools with optional real TimesFM/Chronos backends."""

from __future__ import annotations

import numpy as np


class MockTSFMTool:
    def __init__(self, backend: str = "timesfm", model_name: str | None = None, enabled: bool = True) -> None:
        self.name = f"B9_{backend}" if backend == "timesfm" else f"B10_{backend}"
        self.backend = backend
        self.model_name = model_name
        self.enabled = enabled
        self.train_only_fit = True
        self._real_model = None
        self._load_error: str | None = None
        if enabled:
            self._try_load_real_backend()

    def _try_load_real_backend(self) -> None:
        try:
            if self.backend == "timesfm":
                import timesfm  # type: ignore

                name = self.model_name or "google/timesfm-2.5-200m-pytorch"
                self._real_model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(name)
                self._real_model.compile(
                    timesfm.ForecastConfig(
                        max_context=1024,
                        max_horizon=256,
                        normalize_inputs=True,
                    )
                )
            elif self.backend == "chronos":
                from chronos import ChronosPipeline  # type: ignore

                name = self.model_name or "amazon/chronos-t5-small"
                self._real_model = ChronosPipeline.from_pretrained(name)
        except Exception as exc:
            self._real_model = None
            self._load_error = str(exc)

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs) -> None:
        self.train_only_fit = bool(kwargs.get("train_only", True))

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        ctx = np.asarray(context, dtype=np.float64).ravel()
        if self._real_model is not None:
            try:
                if self.backend == "timesfm":
                    point, _ = self._real_model.forecast(horizon=horizon, inputs=[ctx])
                    return np.asarray(point[0], dtype=np.float64)[:horizon]
                if self.backend == "chronos":
                    import torch

                    samples = self._real_model.predict(
                        context=torch.tensor(ctx, dtype=torch.float32),
                        prediction_length=horizon,
                    )
                    return np.asarray(samples[0].mean(axis=0), dtype=np.float64)[:horizon]
            except Exception as exc:
                self._load_error = str(exc)
        w = min(5, len(ctx))
        base = float(np.mean(ctx[-w:])) if w else 0.0
        return np.full(horizon, base, dtype=np.float64)


TimesFMTool = MockTSFMTool
ChronosTool = MockTSFMTool
