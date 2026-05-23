# 美股多模态时序与 IMTSA-Agent 实验

研究用项目：构建**日频美股多模态面板**（价量 + FRED 宏观 + 稀疏 SEC 文本），并实现 **IMTSA-Agent**（*Interpretable Multimodal Time Series Agent*）实验框架，支持预测与成本后交易评估。

---

## 项目结构

```
111/
├── config/                 # 标的列表、settings（切分、标签阈值）
├── data/
│   ├── processed/          # 训练/实验用 Parquet（gitignore，需本地生成）
│   └── metadata/           # splits.json、审计报告
├── docs/
│   ├── DESIGN.md           # 系统设计与 RQ 假设
│   ├── LOGIC.md            # 逻辑 invariant 与验证命令
│   ├── EXPERIMENT_DATA_GUIDE.md
│   └── LITERATURE_AND_EXPERIMENT_PLAN.md
├── experiments/            # IMTSA 实验代码（B1–B18 + 评估）
├── scripts/                # 数据采集与数据集构建
├── tests/                  # pytest（防泄漏、门控、IMTSA forward 等）
├── utils/                  # 清洗、对齐、标签、特征
├── requirements.txt        # 数据管道依赖
└── requirements-experiments.txt
```

---

## 快速开始

### 1. 环境

```bash
cd D:\Personal-file\Project\111
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install -r requirements-experiments.txt
copy .env.example .env
```

在 `.env` 中配置：

| 变量 | 说明 |
|------|------|
| `FRED_API_KEY` | [FRED API](https://fred.stlouisfed.org/docs/api/api_key.html) 免费申请 |
| `SEC_USER_AGENT` | 格式：`YourName your.email@example.com`（SEC 必填，否则 403） |

### 2. 验证实验逻辑（无需全量数据）

使用合成面板即可跑通测试与 dry-run：

```bash
python -m pytest tests/ -q
python -m experiments.logic_audit
```

### 3. 验证数据管道（需已生成 Parquet）

```bash
python scripts/verify_outputs.py
```

---

## 数据管道

### 爬取与清洗

```bash
# 爬取
python scripts/01_download_prices.py
python scripts/03_download_fundamentals.py
python scripts/04_download_macro.py

# 清洗
python scripts/05_clean_prices.py
python scripts/06_clean_fundamentals.py
python scripts/07_clean_macro.py

# 或一键
python scripts/run_all.py
```

日常增量：`python scripts/02_update_prices.py` → `python scripts/05_clean_prices.py`

### 构建实验数据集

```bash
python scripts/build_datasets.py
```

| 子集 | 数量 | 配置 | 用途 |
|------|------|------|------|
| **Main** | 30 股 + SPY/QQQ | `config/symbols.yaml` | 训练 / 验证 / 测试 / 消融 |
| **Holdout** | 15 股 | `config/symbols_holdout.yaml` | OOS 泛化（RQ4，不参与调参） |

| 产出文件 | 说明 |
|----------|------|
| `aligned_daily_multimodal.parquet` | 多模态对齐面板（主实验输入） |
| `labels_trading.parquet` | B/S/H、`r_net` 等交易标签 |
| `holdout_aligned_daily.parquet` | Holdout 面板 |
| `holdout_labels_trading.parquet` | Holdout 标签 |
| `metadata/splits.json` | 时间切分（train 2015–2022 / val 2023 / test 2024+） |
| `metadata/data_audit_report.md` | 样本量与事件稀疏性审计 |

**时间切分（严禁泄漏）**：特征仅用 `Date <= t` 可得信息；`future_ret_*` 仅作标签；scaler 只在 `train` 上 fit。详见 [docs/EXPERIMENT_DATA_GUIDE.md](docs/EXPERIMENT_DATA_GUIDE.md)。

### 原始清洗交付物

| 文件 | 说明 |
|------|------|
| `prices_clean.parquet` | 干净日线 |
| `fundamentals_clean.parquet` | SEC 财报 |
| `macro_clean.parquet` | FRED 宏观 |

统计见 `data/metadata/clean_report.json`。

---

## IMTSA 实验框架

### 方法概要

IMTSA-Agent 采用 **Perception → Memory → Planner → Reflector** 四模块，并编排多种预测工具（统计 / DL / Mock TSFM）：

| 机制 | 说明 |
|------|------|
| **C1** Event-Gated Abstention | 稀疏 SEC 文本（约 1.5% 事件日）；无事件时关闭或削弱文本支路 |
| **C2** Forecast–Decision Co-Routing | 按 MSE / Sharpe / regime 动态集成工具 |
| **C3** Event-Triggered Reflection | 事件日 / 大误差触发反思；test 默认冻结权重 |

完整设计与假设见 [docs/DESIGN.md](docs/DESIGN.md)、[docs/LITERATURE_AND_EXPERIMENT_PLAN.md](docs/LITERATURE_AND_EXPERIMENT_PLAN.md)。

### 基线矩阵（B1–B18）

| ID | 类型 | 说明 |
|----|------|------|
| B1–B2 | 统计 | Naive / ARIMA |
| B3–B5 | 数值 / DL | LightGBM、native PatchTST-style、native iTransformer-style |
| B6–B8 | 多模态 | Hard-Concat、Gated Fusion、TimeCMA-lite |
| B9–B11 | TSFM / LLM | TimesFM、Chronos、LLM prompt（依赖缺失时自动 fallback） |
| B12–B16 | IMTSA 消融 | w/o Reflector / Memory / Text / Macro；**B16 Full** |
| B17–B18 | Agent 对照 | FinAgent-lite、TimeCopilot-lite |

配置与 `hypothesis_ids` 见 [`experiments/config/baselines.yaml`](experiments/config/baselines.yaml)。

### 常用命令

```bash
# 逻辑审计：pytest + B1–B18 dry-run
python -m experiments.logic_audit

# 单基线真实入口（默认会 train -> eval；--fixture 使用隔离的合成数据）
python -m experiments.run --baseline B16 --fixture --max-steps 1 --mock

# 最小可发表集真实入口（B3, B4, B6, B7, B16）
python -m experiments.run_all --suite minimal --fixture --mock --max-steps 1

# 机制消融
python -m experiments.ablate --fixture --mock --max-steps 1

# 显式训练 IMTSA（保存 checkpoint + val metrics）
python -m experiments.train --baseline B16 --stage S3 --fixture --max-epochs 3 --max-steps 50

# 评估脚本
python -m experiments.eval_faithfulness
python -m experiments.eval_holdout
python -m experiments.eval_by_regime
python -m experiments.report_rq

# 使用真实 processed 数据（需先 build_datasets.py；不加 --fixture）
python -m experiments.run --baseline B16 --split test --max-steps 500
```

结果写入 `results/{run_id}/`：`config.yaml`、`metrics.json`（含 `hypothesis_ids`）、`predictions.parquet`。

`--fixture` 现在写入 `results/_fixture_data/`，不会覆盖真实 `data/processed/`。`--mock` 会强制 TimesFM/Chronos/LLM 走 fallback；若要真实下载模型，去掉 `--mock` 并安装可选依赖。

### 可选模型下载与配置（TimesFM / Chronos / LLM）

默认命令加 `--mock` 时不会下载任何大模型。若要运行 **B9 TimesFM**、**B10 Chronos**、**B11 LLM prompt** 的真实后端，按需安装并配置：

#### 1. TimesFM（B9）

安装：

```bash
pip install timesfm
```

默认模型在 [`experiments/config/default.yaml`](experiments/config/default.yaml) 中配置：

```yaml
backends:
  timesfm:
    enabled: true
    model_name: "google/timesfm-2.5-200m-pytorch"
```

首次运行会从 Hugging Face 下载权重到本机缓存：

```bash
python -m experiments.run --baseline B9 --split test
```

如需强制不下载、只测试流程：

```bash
python -m experiments.run --baseline B9 --split test --mock
```

#### 2. Chronos（B10）

安装：

```bash
pip install chronos-forecasting transformers accelerate
```

默认模型：

```yaml
backends:
  chronos:
    enabled: true
    model_name: "amazon/chronos-t5-small"
```

首次运行会下载 Hugging Face 权重：

```bash
python -m experiments.run --baseline B10 --split test
```

如果网络或依赖不可用，代码会自动 fallback 到滑动均值预测，并在 `metrics.json` 的 `extra.load_error` 中记录原因。

#### 3. LLM Prompt（B11）

当前支持 OpenAI API。安装：

```bash
pip install openai
```

设置环境变量（PowerShell）：

```powershell
$env:OPENAI_API_KEY="你的 OpenAI API Key"
```

在 [`experiments/config/default.yaml`](experiments/config/default.yaml) 中启用：

```yaml
backends:
  llm:
    enabled: true
    provider: openai
    model: "gpt-4o-mini"
```

运行：

```bash
python -m experiments.run --baseline B11 --split test
```

不想调用 API 时保持 `enabled: false` 或运行时加 `--mock`：

```bash
python -m experiments.run --baseline B11 --split test --mock
```

#### 4. 模型缓存与离线环境

- Hugging Face 模型通常缓存到用户目录（如 `~/.cache/huggingface` 或 Windows 对应缓存目录）。
- 可提前设置 `HF_HOME` / `TRANSFORMERS_CACHE` 指向大盘目录。
- 无网络环境建议提前在联网机器下载模型缓存，或始终使用 `--mock` / fallback 路径。

### 逻辑验收标准

| 检查项 | 命令 |
|--------|------|
| 单元测试（14 项） | `python -m pytest tests/ -q` |
| 全基线 dry-run | `python -m experiments.logic_audit` |
| Invariant 说明 | [docs/LOGIC.md](docs/LOGIC.md) |

当前实现已具备真实 train/val/test 入口；默认命令可限制 `--max-steps` 做烟测。**论文级完整训练**建议在集群上增大 `max_epochs/max_steps`，并按需安装 TimesFM/Chronos/LLM 可选依赖。

---

## 文档索引

| 文档 | 内容 |
|------|------|
| [docs/DESIGN.md](docs/DESIGN.md) | 架构、创新主线、训练阶段 S1–S4 |
| [docs/LOGIC.md](docs/LOGIC.md) | 逻辑 invariant、验证命令 |
| [docs/EXPERIMENT_DATA_GUIDE.md](docs/EXPERIMENT_DATA_GUIDE.md) | 字段、切分、DataLoader 模板 |
| [docs/LITERATURE_AND_EXPERIMENT_PLAN.md](docs/LITERATURE_AND_EXPERIMENT_PLAN.md) | 文献、基线、RQ/H 假设表 |

---

## 研究问题（RQ）速览

| RQ | 内容 | 主要代码 |
|----|------|----------|
| RQ1 | 整体预测 / 交易有效性 | `run.py`, `eval_forecast.py`, `eval_trading.py` |
| RQ2 | C1–C3 机制消融 | `ablate.py`, B6–B16 |
| RQ3 | 稀疏文本 Faithfulness（FAR） | `eval_faithfulness.py` |
| RQ4 | Holdout + regime 泛化 | `eval_holdout.py`, `eval_by_regime.py` |

---

## 合规

- SEC：遵守 [fair access](https://www.sec.gov/os/webmaster-faq#developers)，限速 ≤10 req/s
- yfinance：非官方 API，仅供研究
- 实盘或商业用途需购买授权数据

---

## 合并宏观示例

```python
import pandas as pd

prices = pd.read_parquet("data/processed/prices_clean.parquet")
macro = pd.read_parquet("data/processed/macro_clean.parquet")
macro = macro.reset_index().rename(columns={"index": "Date"})
merged = prices.merge(macro, on="Date", how="left").ffill()
```

---

## 许可证与引用

仅供学术研究。使用本仓库数据与代码发表论文时，请说明：日频对齐多模态面板、严格时间切分、IMTSA-Agent 框架及对应基线配置（`baselines.yaml`）。
