"""Factory for baseline runners.

Runners now support real train/eval paths. Heavy backends still fall back
gracefully when optional dependencies or model weights are unavailable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from experiments.agents.finagent_lite import FinAgentLite
from experiments.agents.orchestrator import Orchestrator
from experiments.agents.reflector import Reflector, ReflectorConfig
from experiments.agents.timecopilot_lite import TimeCopilotLite
from experiments.data.dataset import EpisodeDataset
from experiments.metrics import modality_usage_rate
from experiments.models.alignment import TimeCMALite
from experiments.models.backbones.patchtst import NativeITransformer, NativePatchTST
from experiments.models.fusion import ConcatFusion, GatedFusion
from experiments.models.imtsa import IMTSA
from experiments.pipeline.eval_loop import evaluate_model
from experiments.pipeline.train_loop import train_supervised_model
from experiments.protocols import RunContext
from experiments.tools.arima import ArimaTool
from experiments.tools.itransformer_tool import ITransformerTool
from experiments.tools.lightgbm import LightGBMTool
from experiments.tools.mock_llm import LLMPromptTool
from experiments.tools.mock_tsfm import ChronosTool, TimesFMTool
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

    def fit(self, train_dataset: EpisodeDataset, val_dataset: EpisodeDataset | None = None) -> dict[str, Any]:
        return {}


class ToolRunner(BaselineRunner):
    def __init__(self, ctx: RunContext, tool):
        super().__init__(ctx)
        self.tool = tool

    def fit(self, train_dataset: EpisodeDataset, val_dataset: EpisodeDataset | None = None) -> dict[str, Any]:
        if isinstance(self.tool, LightGBMTool):
            X, y = [], []
            for i in range(len(train_dataset)):
                item = train_dataset[i]
                X.append(item["x_num"].numpy())
                y.append(float(item["y_1d"].item()))
            if X:
                self.tool.fit(np.stack(X), y=np.asarray(y), train_only=True, mock=self.ctx.mock)
        return {"fitted": True}

    def run_dataset(self, dataset: EpisodeDataset, max_batches: int | None = 1) -> tuple[list[dict], dict[str, Any]]:
        preds = []
        n = 0
        limit = len(dataset) if max_batches is None else (max_batches or 1) * 8
        for i in range(min(len(dataset), limit)):
            item = dataset[i]
            ctx_np = item["x_num"].numpy()
            if not isinstance(self.tool, LightGBMTool):
                self.tool.fit(ctx_np, y=np.array([item["y_1d"].item()]), train_only=True, mock=self.ctx.mock)
            pred = float(self.tool.predict(ctx_np, 1)[0])
            preds.append(
                {
                    "ticker": item["ticker"],
                    "date": item["date"],
                    "is_event": bool(item["is_event"].item()),
                    "market_regime": item["market_regime"],
                    "r_net": float(item["r_net"].item()),
                    "y_true": float(item["y_1d"].item()),
                    "y_pred": pred,
                }
            )
            n += 1
        extra = {"runner": "tool", "tool": self.tool.name, "n": n}
        for attr in ("_load_error", "_fallback"):
            if hasattr(self.tool, attr):
                extra[attr.lstrip("_")] = getattr(self.tool, attr)
        return preds, extra


class TorchModelRunner(BaselineRunner):
    def __init__(self, ctx: RunContext, model: torch.nn.Module):
        super().__init__(ctx)
        self.model = model

    def fit(self, train_dataset: EpisodeDataset, val_dataset: EpisodeDataset | None = None) -> dict[str, Any]:
        if self.ctx.dry_run:
            return {}
        return train_supervised_model(
            self.model,
            train_dataset,
            val_dataset,
            max_epochs=int(self.ctx.config.get("max_epochs", 20)),
            max_steps=self.ctx.config.get("max_steps"),
            batch_size=int(self.ctx.config.get("batch_size", 32)),
            lr=float(self.ctx.config.get("learning_rate", 1e-3)),
            weight_decay=float(self.ctx.config.get("weight_decay", 1e-4)),
            patience=int(self.ctx.config.get("early_stopping_patience", 5)),
            device=str(self.ctx.config.get("device", "cpu")),
        )

    def run_dataset(self, dataset: EpisodeDataset, max_batches: int | None = 1) -> tuple[list[dict], dict[str, Any]]:
        res = evaluate_model(
            self.model,
            dataset,
            max_batches=max_batches,
            device=str(self.ctx.config.get("device", "cpu")),
        )
        gates = res.get("gates", [])
        return res["preds"], {
            "runner": "torch",
            "mse": res["mse"],
            "gates": gates,
            "mur": modality_usage_rate(np.asarray(gates)),
        }


class IMTSARunner(BaselineRunner):
    def __init__(self, ctx: RunContext):
        super().__init__(ctx)
        self.model: IMTSA | None = None
        self.reflector: Reflector | None = None

    def _build_model(self) -> IMTSA:
        return IMTSA(
            lookback=self.lookback,
            use_text=bool(self.meta.get("use_text", True)),
            use_macro=bool(self.meta.get("use_macro", True)),
            use_memory=bool(self.meta.get("use_memory", True)),
            gate_mode=self.meta.get("gate_mode", "learned"),
        )

    def fit(self, train_dataset: EpisodeDataset, val_dataset: EpisodeDataset | None = None) -> dict[str, Any]:
        self.model = self._build_model()
        if self.ctx.dry_run:
            return {}
        return train_supervised_model(
            self.model,
            train_dataset,
            val_dataset,
            max_epochs=int(self.ctx.config.get("max_epochs", 20)),
            max_steps=self.ctx.config.get("max_steps"),
            batch_size=int(self.ctx.config.get("batch_size", 32)),
            lr=float(self.ctx.config.get("learning_rate", 1e-3)),
            weight_decay=float(self.ctx.config.get("weight_decay", 1e-4)),
            patience=int(self.ctx.config.get("early_stopping_patience", 5)),
            device=str(self.ctx.config.get("device", "cpu")),
        )

    def run_dataset(self, dataset: EpisodeDataset, max_batches: int | None = 1) -> tuple[list[dict], dict[str, Any]]:
        reflector_mode = self.meta.get("reflector", "event_triggered")
        ref_cfg = ReflectorConfig(
            mode="off" if reflector_mode == "off" else ("periodic" if reflector_mode == "periodic" else "event_triggered")
        )
        reflector = Reflector(ref_cfg)
        if self.ctx.split == "test":
            reflector.freeze_for_test()
        self.reflector = reflector

        model = self.model or self._build_model()

        res = evaluate_model(model, dataset, max_batches=max_batches)
        gates = res.get("gates", [])
        extras = {
            "reflector_updates": len(reflector.state.updates),
            "reflector_frozen": reflector.state.frozen,
            "gates": gates,
            "mur": modality_usage_rate(np.asarray(gates)),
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
        patch_cfg = dict(ctx.config.get("backends", {}).get("patchtst", {}))
        native = patch_cfg.pop("mode", "native") == "native"
        if native:
            return TorchModelRunner(ctx, NativePatchTST(lookback=int(ctx.config.get("lookback", 60)), **patch_cfg))
        return ToolRunner(ctx, PatchTSTTool(lookback=int(ctx.config.get("lookback", 60)), native=False, **patch_cfg))
    if bid == "B5" or cls == "ITransformerTool":
        return TorchModelRunner(ctx, NativeITransformer(lookback=int(ctx.config.get("lookback", 60))))
    if bid == "B6" or cls == "ConcatFusion":
        return TorchModelRunner(ctx, ConcatFusion())
    if bid == "B7" or cls == "GatedFusion":
        return TorchModelRunner(ctx, GatedFusion(gate_mode=meta.get("gate_mode", "event")))
    if bid == "B8" or cls == "TimeCMALite":
        return TorchModelRunner(ctx, TimeCMALite())
    if bid == "B9" or cls in ("MockTSFMTool", "TimesFMTool"):
        tcfg = ctx.config.get("backends", {}).get("timesfm", {})
        return ToolRunner(ctx, TimesFMTool(backend="timesfm", model_name=tcfg.get("model_name"), enabled=bool(tcfg.get("enabled", True)) and not ctx.mock))
    if bid == "B10" or cls == "ChronosTool":
        ccfg = ctx.config.get("backends", {}).get("chronos", {})
        return ToolRunner(ctx, ChronosTool(backend="chronos", model_name=ccfg.get("model_name"), enabled=bool(ccfg.get("enabled", True)) and not ctx.mock))
    if bid == "B11" or cls in ("MockLLMTool", "LLMPromptTool"):
        lcfg = ctx.config.get("backends", {}).get("llm", {})
        return ToolRunner(ctx, LLMPromptTool(enabled=bool(lcfg.get("enabled", False)) and not ctx.mock, provider=lcfg.get("provider", "openai"), model=lcfg.get("model", "gpt-4o-mini")))
    if cls == "IMTSA" or bid in ("B12", "B13", "B14", "B15", "B16"):
        return IMTSARunner(ctx)
    if bid == "B17" or cls == "FinAgentLite":
        return FinAgentRunner(ctx)
    if bid == "B18" or cls == "TimeCopilotLite":
        return TimeCopilotRunner(ctx)
    raise ValueError(f"No runner for {bid} / {cls}")
