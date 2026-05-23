"""B5 iTransformer tool (stub backbone)."""

from __future__ import annotations

import numpy as np
import torch

from experiments.models.backbones.patchtst import NativeITransformer, StubITransformer


class ITransformerTool:
    name = "B5_itransformer"

    def __init__(
        self,
        lookback: int = 60,
        n_channels: int = 20,
        seed: int = 43,
        native: bool = True,
        **kwargs,
    ) -> None:
        cls = NativeITransformer if native else StubITransformer
        self.model = cls(n_channels=n_channels, lookback=lookback, seed=seed, **kwargs)
        self.model.eval()

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs) -> None:
        pass

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        ctx = np.asarray(context, dtype=np.float32)
        if ctx.ndim == 1:
            ctx = ctx.reshape(-1, 1)
        lookback = getattr(self.model, "lookback", getattr(self.model.encoder, "lookback", 60))
        x = torch.from_numpy(ctx[-lookback:]).unsqueeze(0)
        with torch.no_grad():
            out = self.model(x).numpy().ravel()
        return np.resize(out, horizon).astype(np.float64)
