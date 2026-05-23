"""B4 PatchTST tool wrapping StubPatchTST."""

from __future__ import annotations

import numpy as np
import torch

from experiments.models.backbones.patchtst import NativePatchTST, StubPatchTST


class PatchTSTTool:
    name = "B4_patchtst"

    def __init__(
        self,
        lookback: int = 60,
        n_channels: int = 20,
        seed: int = 42,
        native: bool = True,
        **kwargs,
    ) -> None:
        cls = NativePatchTST if native else StubPatchTST
        self.model = cls(n_channels=n_channels, lookback=lookback, seed=seed, **kwargs)
        self.model.eval()

    def fit(self, context: np.ndarray, y: np.ndarray | None = None, **kwargs) -> None:
        pass

    def predict(self, context: np.ndarray, horizon: int = 1) -> np.ndarray:
        ctx = np.asarray(context, dtype=np.float32)
        if ctx.ndim == 1:
            ctx = ctx.reshape(-1, 1)
        if ctx.shape[0] < self.model.lookback:
            pad = np.zeros((self.model.lookback - ctx.shape[0], ctx.shape[1]), dtype=np.float32)
            ctx = np.vstack([pad, ctx])
        x = torch.from_numpy(ctx[-self.model.lookback :]).unsqueeze(0)
        with torch.no_grad():
            out = self.model(x).numpy().ravel()
        if len(out) < horizon:
            out = np.resize(out, horizon)
        return out[:horizon].astype(np.float64)
