import numpy as np

from experiments.tools.arima import ArimaTool
from experiments.tools.lightgbm import LightGBMTool
from experiments.tools.naive import NaiveTool
from experiments.tools.patchtst_tool import PatchTSTTool


def test_tool_predict_horizon():
    ctx = np.random.randn(60, 20).astype(np.float64)
    for tool in [NaiveTool(), ArimaTool(), LightGBMTool(mock=True), PatchTSTTool(lookback=60)]:
        tool.fit(ctx, train_only=True)
        out = tool.predict(ctx, horizon=3)
        assert out.shape == (3,)
