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
python -m experiments.run_all --suite minimal --fixture
python -m experiments.report_rq
```

## Dry-run 单基线

```bash
python -m experiments.run --baseline B16 --fixture
python -m experiments.ablate --fixture
```

本阶段**不要求**全量 parquet 训练收敛；集群训练时去掉 `--dry-run` / 增大 `max_steps` 即可。
