"""Factory for baseline runners."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from experiments.agents.finagent_lite import FinAgentLite
from experiments.agents.orchestrator import Orchestrator
from experiments.agents.reflector import Reflector, ReflectorConfig
from experiments.agents.timecopilot_lite import TimeCopilotLite
from experiments.data.dataset import EpisodeDataset
from experiments.models.alignment import TimeCMALite
from experiments.models.fusion import ConcatFusion, GatedFusion
from experiments.models.imtsa import IMTSA
from experiments.protocols import RunContext
from experiments.tools.arima import ArimaTool
from experiments.tools.itransformer_tool import ITransformerTool
from experiments.tools.lightgbm import LightGBMTool
from experiments.tools.mock_llm import MockLLMTool
from experiments.tools.mock_tsfm import MockTSFMTool
from experiments.tools.naive import NaiveTool
from experiments.tools.patchtst_tool import PatchTSTTool


class BaselineRunner:
    def __init__(self, ctx: RunContext):
        self.ctx = ctx
        self.meta = ctx.config
        self.lookback = int(ctx.config.get("lookback", 60))

    def run_dataset(
        self, dataset: EpisodeDataset, max_batches: int | None = 1
    ) -> tuple[list[dict], dict[str, Any]]:
        raise NotImplementedError


class ToolRunner(BaselineRunner):
    def __init__(self, ctx: RunContext, tool):
        super().__init__(ctx)
        self.tool = tool

    def run_dataset(self, dataset: EpisodeDataset, max_batches: int | None = 1) -> tuple[list[dict], dict[str, Any]]:
        preds = []
        n = 0
        limit = (max_batches or 1) * 8
        for i in range(min(len(dataset), limit)):
            item = dataset[i]
            ctx_np = item["x_num"].numpy()
            self.tool.fit(ctx_np, y=np.array([item["y_1d"].item()]), train_only=True)
            pred = float(self.tool.predict(ctx_np, 1)[0])
            preds.append({"y_true": float(item["y_1d"].item()), "y_pred": pred})
            n += 1
        return preds, {"runner": "tool", "tool": self.tool.name, "n": n}


class TorchModelRunner(BaselineRunner):
    def __init__(self, ctx: RunContext, model: torch.nn.Module):
        super().__init__(ctx)
        self.model = model

    def run_dataset(self, dataset: EpisodeDataset, max_batches: int | None = 1) -> tuple[list[dict], dict[str, Any]]:
        from experiments.pipeline.eval_loop import evaluate_model

        res = evaluate_model(
            self.model,
            dataset,
            max_batches=max_batches,
            device=str(self.ctx.config.get("device", "cpu")),
        )
        return res["preds"], {"runner": "torch", "mse": res["mse"], "gates": res.get("gates", [])}


class IMTSARunner(BaselineRunner):
    def run_dataset(self, dataset: EpisodeDataset, max_batches: int | None = 1) -> tuple[list[dict], dict[str, Any]]:
        reflector_mode = self.meta.get("reflector", "event_triggered")
        ref_cfg = ReflectorConfig(
            mode="off" if reflector_mode == "off" else ("periodic" if reflector_mode == "periodic" else "event_triggered")
        )
        reflector = Reflector(ref_cfg)
        if self.ctx.split == "test":
            reflector.freeze_for_test()

        model = IMTSA(
            lookback=self.lookback,
            use_text=bool(self.meta.get("use_text", True)),
            use_macro=bool(self.meta.get("use_macro", True)),
            use_memory=bool(self.meta.get("use_memory", True)),
            gate_mode=self.meta.get("gate_mode", "learned"),
        )
        from experiments.pipeline.eval_loop import evaluate_model

        res = evaluate_model(model, dataset, max_batches=max_batches)
        extras = {
            "reflector_updates": len(reflector.state.updates),
            "reflector_frozen": reflector.state.frozen,
            "gates": res.get("gates", []),
        }
        return res["preds"], extras


class FinAgentRunner(BaselineRunner):
    def run_dataset(self, dataset: EpisodeDataset, max_batches: int | None = 1) -> tuple[list[dict], dict[str, Any]]:
        agent = FinAgentLite(Orchestrator(), None)
        traces = []
        for i in range(min(len(dataset), (max_batches or 1) * 4)):
            item = dataset[i]
            traces.append(
                agent.step(
                    {
                        "day_index": i,
                        "is_event": bool(item["is_event"].item()),
                        "forecast_error": 0.03,
                        "r_net": float(item["r_net"].item()),
                    },
                    split=self.ctx.split,
                )
            )
        runner = ToolRunner(self.ctx, PatchTSTTool(lookback=self.lookback))
        preds, ex = runner.run_dataset(dataset, max_batches=max_batches)
        ex["finagent_traces"] = traces
        return preds, ex


class TimeCopilotRunner(BaselineRunner):
    def run_dataset(self, dataset: EpisodeDataset, max_batches: int | None = 1) -> tuple[list[dict], dict[str, Any]]:
        tools = {
            "patchtst": PatchTSTTool(lookback=self.lookback),
            "lightgbm": LightGBMTool(mock=True),
        }
        agent = TimeCopilotLite(tools)
        preds = []
        for i in range(min(len(dataset), (max_batches or 1) * 8)):
            item = dataset[i]
            ctx = item["x_num"].numpy()
            for t in tools.values():
                t.fit(ctx, train_only=True)
            pred = agent.predict(ctx, item["market_regime"], mse_only=bool(self.meta.get("mse_only_routing", False)))
            preds.append({"y_true": float(item["y_1d"].item()), "y_pred": pred})
        return preds, {"runner": "timecopilot_lite"}


def build_runner(ctx: RunContext) -> BaselineRunner:
    bid = ctx.baseline_id
    meta = ctx.config
    cls = meta.get("class", "")

    if bid in ("B1",) or cls == "NaiveTool":
        return ToolRunner(ctx, NaiveTool())
    if bid == "B2" or cls == "ArimaTool":
        return ToolRunner(ctx, ArimaTool())
    if bid == "B3" or cls == "LightGBMTool":
        return ToolRunner(ctx, LightGBMTool(mock=ctx.mock))
    if bid == "B4" or cls == "PatchTSTTool":
        return ToolRunner(ctx, PatchTSTTool(lookback=int(ctx.config.get("lookback", 60))))
    if bid == "B5" or cls == "ITransformerTool":
        return ToolRunner(ctx, ITransformerTool(lookback=int(ctx.config.get("lookback", 60))))
    if bid == "B6" or cls == "ConcatFusion":
        return TorchModelRunner(ctx, ConcatFusion())
    if bid == "B7" or cls == "GatedFusion":
        return TorchModelRunner(ctx, GatedFusion(gate_mode=meta.get("gate_mode", "event")))
    if bid == "B8" or cls == "TimeCMALite":
        return TorchModelRunner(ctx, TimeCMALite())
    if bid in ("B9", "B10") or cls == "MockTSFMTool":
        return ToolRunner(ctx, MockTSFMTool(backend=meta.get("backend", "timesfm")))
    if bid == "B11" or cls == "MockLLMTool":
        return ToolRunner(ctx, MockLLMTool())
    if cls == "IMTSA" or bid in ("B12", "B13", "B14", "B15", "B16"):
        return IMTSARunner(ctx)
    if bid == "B17" or cls == "FinAgentLite":
        return FinAgentRunner(ctx)
    if bid == "B18" or cls == "TimeCopilotLite":
        return TimeCopilotRunner(ctx)
    raise ValueError(f"No runner for {bid} / {cls}")
