# IMTSA 实验逻辑审计清单

与 [DESIGN.md](./DESIGN.md) §3、[LITERATURE_AND_EXPERIMENT_PLAN.md](./LITERATURE_AND_EXPERIMENT_PLAN.md) §四 同步。

## Invariants

1. **防泄漏**：`NUMERIC_INPUT_COLS` 不含 `future_ret_*`；scaler 仅 `split==train` fit；Dataset 不 shuffle 时序。
2. **C1 门控**：B6 `ConcatFusion` gate=1；B7/B16 非事件日 gate=0（event 模式）。
3. **C2/C3**：Orchestrator 路由含 MSE/Sharpe/regime；Reflector `test` 不更新权重。
4. **指标**：FAR、MUR 定义见 `experiments/metrics.py`。
5. **Holdout**：`fit_scaler_on_train(..., holdout_tickers=...)` 排除 holdout 标的。

## B1–B18 → 假设 ID

见 [`experiments/config/baselines.yaml`](../experiments/config/baselines.yaml) 各条 `hypothesis_ids`。

## 验证命令

```bash
pip install -r requirements-experiments.txt
python -m pytest tests/ -q
python -m experiments.logic_audit
python -m experiments.run_all --suite minimal --fixture --mock --max-steps 1
python -m experiments.report_rq
```

## Dry-run 单基线

```bash
python -m experiments.run --baseline B16 --fixture --mock --max-steps 1
python -m experiments.ablate --fixture --mock --max-steps 1
```

`--fixture` 写入 `results/_fixture_data/`，不会覆盖真实 `data/processed/`。

## 完整实验入口

```bash
# 真实 processed 数据，核心模型训练 + 评估
python -m experiments.run --baseline B16 --split test --max-steps 500

# 完整 suite（会尝试真实后端；TSFM/LLM 缺依赖时 fallback）
python -m experiments.run_all --suite full --max-steps 500
```

论文级训练时应在集群上增大 `max_epochs/max_steps`，并按需安装可选 TSFM/LLM 依赖。
