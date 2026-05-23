# 多模态 AI Agent 时间序列预测：文献调研与实验方案

> 基于项目当前数据集（`aligned_daily_multimodal.parquet` 等）与 IMTSA-Agent 设计方向。  
> **创新主线与系统细节**见 [DESIGN.md](./DESIGN.md) §2–§3；本文档侧重文献与**可执行实验矩阵**。  
> 更新日期：2026-05-23

---

## 一、研究定位与问题陈述

### 1.1 我们要解决什么

在**日频美股面板**上，同时利用：

| 模态 | 当前数据 | 稀疏性 |
|------|----------|--------|
| 数值 \(X^{(p)}\) | 价量技术特征 13 维 + 宏观 7 维 | 每日可得 |
| 文本 \(X^{(n)}\) | SEC 事件 `text_emb_0..31` + `text_summary` | **约 1.5%** 行有事件 |
| 状态 \(M\) | `market_regime`（bull/bear/sideways） | 每日 |

完成两类耦合任务：

1. **预测（Forecasting）**：\(\hat{y}_{t+\Delta}\)，\(\Delta \in \{1,5,20\}\) 交易日（`future_ret_*`）
2. **决策（Decision）**：\(a_t \in \{\text{Hold},\text{Buy},\text{Sell}\}\)，优化成本后收益 `r_net`

与纯 TSF 论文的区别：**Agent 负责模态选择、工具调用、反思与可解释推理**；底层预测器可插拔（统计 / DL / TSFM / LLM）。

### 1.2 与现有工作的差异化（投稿叙事）

| 维度 | 主流 MM-TSF | 金融 Agent（FinAgent 等） | **本工作（IMTSA-Agent）** |
|------|-------------|---------------------------|---------------------------|
| 数据 | Time-MMD 等多域基准 | 新闻+K线，常分钟/日混合 | **自建对齐面板**：SEC+宏观+价量，严格时间切分 |
| 架构 | 端到端融合 / TimeCMA 对齐 | 单一大 Agent + 记忆 | **Perception–Memory–Planner–Reflector** 模块化 |
| 文本 | 丰富新闻流 | 新闻为主 | **极稀疏 SEC 事件**（更贴近真实披露节奏） |
| 评估 | MSE/MAE | 累计收益 | **预测指标 + 交易指标 + 可解释性 + OOS 标的** |
| 泄漏控制 | 部分工作较弱 | 不一 | **train-only 标准化、禁止 shuffle、holdout 15 只** |

---

## 二、文献地图（按技术脉络）

### 2.1 综述与分类学（必读）

| 文献 | 会议/年份 | 核心贡献 | 对本项目的启示 |
|------|-----------|----------|----------------|
| **MM4TSA** Survey ([arXiv:2503.11835](https://arxiv.org/abs/2503.11835)) | 2025 | 三范式：**TimeAsX**（复用其他模态基础模型）、**Time+X**（多模态增强）、**Time2X/X2Time**（跨模态交互） | 我们将 Agent 定位为 **Time+X + 轻量 Time2X**（文本检索/过滤后再融合） |
| **Cross-Modality Modeling in LLM Era** ([IJCAI 2025](https://www.ijcai.org/proceedings/2025/1173)) | IJCAI 2025 | 文本四类（数值/统计/上下文 prompt、token embedding）；策略：**对齐**（检索、对比、蒸馏）vs **融合**（concat/add） | 消融需覆盖 **对齐 vs 早期融合**；统计 prompt 可自动生成 |
| **LLM-based TS Analytics Survey** ([arXiv:2507.10620](https://arxiv.org/abs/2507.10620)) | 2025 | 转换/对齐/融合三策略；指出 **multi-agent LLM** 为前沿 | 直接支撑多 Agent 架构合理性 |

**GitHub 资源库**：[AdityaLab/MM4TSA](https://github.com/AdityaLab/MM4TSA)（持续更新的论文列表）

### 2.2 多模态时序预测（Time+X）

| 文献 | 会议 | 方法要点 | 基线优先级 |
|------|------|----------|------------|
| **Time-MMD** + MM-TSFlib | NeurIPS 2024 D&B | 9 域多模态对齐；文本可带来 **15–40% MSE↓** | 方法论标杆；可在子集上做 **外部对照**（非主实验） |
| **TimeCMA** | AAAI 2025 | 双流：弱解耦 TS 编码 + LLM prompt 编码；**跨模态对齐**检索；末 token 降本 | **强基线**：对齐模块可移植到 Perception |
| **ChatTime** | AAAI 2025 | TS 作“外语”；零样本 + 文本引导预测 | 文本丰富时对照；我们文本稀疏，预期增益更小 → **验证 RQ2** |
| **From News to Forecast** | NeurIPS 2024 | **LLM Agent 过滤新闻** + **Reflection** 迭代 + 微调 LLM | **Agent 流程最接近**；借鉴 Reflector 与事件筛选 |
| **GPT4MTS** | AAAI 2024 | Prompt 驱动多模态 TSF | Prompt 基线 |
| **SGCMA** | arXiv 2025 | 结构引导（HMM/MEMM）序列级对齐 | 可选进阶对齐基线 |

### 2.3 LLM / 基础模型作时序预测器（TimeAsX）

| 文献 | 会议 | 方法要点 | 基线角色 |
|------|------|----------|----------|
| **Time-LLM** | ICLR 2024 | Reprogramming + 声明式 prompt；冻结 LLM | LLM 预测对照 |
| **AutoTimes** | NeurIPS 2024 | 自回归继承 LLM token 转移；in-context forecasting | 长上下文对照 |
| **TimesFM 2.5** | Google 2025 | 200M TSFM；zero-shot；支持 quantile | **零样本预测工具** |
| **Chronos / Moirai** | 2024–25 | 预训练 TSFM 族 | Agent **Tool** 层 |

### 2.4 Agent 化时序分析（核心对标）

| 文献 | 类型 | 架构 | 可借鉴组件 |
|------|------|------|------------|
| **FinAgent** | KDD 2024 | 多模态市场情报 + **双层反思** + 多样化记忆 + 工具 | Memory 检索、Reflector 双层设计 |
| **TimeCopilot** | arXiv 2025 | LLM 编排多 TSFM/统计模型；统一 API | **Planner 工具路由**、可解释 NL 输出 |
| **TimeSeriesScientist (TSci)** | 2025 | Curator–Planner–Forecaster–Reporter | 数据诊断 Agent → 我们的 **Perception 预处理** |
| **CastClaw** | 开源 | Planner–Forecaster–Critic；并行实验 + 反思 | Critic 与 Reflector 合并设计 |
| **MAS4TS** | arXiv 2026 | Analyzer–Reasoner–Executor；VLM 看图 | 宏观/价量 **可视化推理**（可选扩展） |
| **TimeSeriesCouncil** | Salesforce | Council 多角色审议 + 多 TSFM | **多 Agent 辩论** 消融 |
| **TradingAgents** | 2024 | 多 Agent 金融交易框架 | 角色划分参考 |

### 2.5 金融时序与交易（领域基准）

| 文献 | 说明 |
|------|------|
| **FinRL / FinGPT 系列** | Dow30 规模、日频 B/S/H；我们的 **32 标的** 与之对齐 |
| **FinAgent** | 多模态交易 Agent 的 SOTA 叙事 |
| **实证资产定价** | 因子+宏观；支持宏观模态消融 |

---

## 三、方法框架：IMTSA-Agent

### 3.1 总览

```
                    ┌─────────────────────────────────────┐
                    │         Orchestrator (LLM)          │
                    │  任务分解 / 工具路由 / 停止条件       │
                    └───────────┬─────────────────────────┘
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
 ┌─────────────┐        ┌─────────────┐        ┌─────────────┐
 │ Perception  │        │   Memory    │        │   Planner   │
 │ f_p, f_n    │───────►│  m_t (epis.)│───────►│ π, ŷ, â    │
 └─────────────┘        └──────┬──────┘        └──────┬──────┘
                               │                      │
                               ▼                      ▼
                        ┌─────────────┐        ┌─────────────┐
                        │  Reflector  │◄───────│    Tools    │
                        │  (每 K 日)  │        │ TSFM/统计/RL│
                        └─────────────┘        └─────────────┘
```

### 3.2 模块与数据映射（对接 `EXPERIMENT_DATA_GUIDE.md`）

| 模块 | 输入 | 输出 | 文献对应 |
|------|------|------|----------|
| **Perception** | `NUMERIC_INPUT_COLS` + `TEXT_EMB_COLS` + `event_count` 门控 | 状态向量 \(s_t\) | TimeCMA 对齐；ChatTime 双模态 |
| **Memory** | 历史 \(a_{t-1}, r^{net}_{t-1}\)，关键事件摘要 | \(m_t\) | FinAgent 记忆；TSci Curator |
| **Planner** | \(s_t, m_t\) | \(\hat{y}_{t+\Delta}\)，\(a_t\)，置信度 | TimeCopilot 工具选择 |
| **Reflector** | 预测误差、交易 PnL、遮蔽实验 | 更新 prompt / 门控 / 工具权重 | From News to Forecast；FinAgent 高层反思 |

### 3.3 稀疏文本的处理策略（数据特点决定）

当前仅 **~1.5%** 行含 SEC 文本，需在论文中显式处理：

1. **Event-gated fusion**：`event_count > 0` 时启用文本支路，否则仅用数值+宏观
2. **Agent 事件检索**：对 `text_summary` 做相关性打分（借鉴 From News to Forecast 的 filter agent）
3. **Phase-2 数据增强**（可选）：补充 FRED 新闻摘要 / 财报电话会文本，单独作为扩展实验

### 3.4 工具集（Planner 可调）

| 工具 | 实现 | 用途 |
|------|------|------|
| `forecast_tsf` | PatchTST / iTransformer / DLinear | 强监督数值基线 |
| `forecast_zero_shot` | TimesFM / Chronos（推理） | 冷启动 / 少样本 |
| `forecast_llm` | Time-LLM 风格轻量头 或 API | 文本丰富日 |
| `describe_regime` | `market_regime`, VIX, SPY roll | 情境感知 |
| `align_text` | 跨模态注意力 / TimeCMA 式检索 | 事件日融合 |

---

## 四、研究问题（RQ）与可检验假设

> 与 [DESIGN.md](./DESIGN.md) §3 **保持同步**。机制编号：**C1** Event-Gated Abstention · **C2** Forecast–Decision Co-Routing · **C3** Event-Triggered Reflection · **C4** Faithfulness under Sparsity。

### 4.0 RQ 总览

| RQ | 研究问题 | 核心假设 ID | 创新机制 |
|----|----------|-------------|----------|
| **RQ1** | IMTSA-Full 是否在预测与交易上优于强基线？ | H1a–c；探针 P1–P2 | C1 + 整体框架 |
| **RQ2** | C1–C3 与 Memory 是否必要？ | H2a–g | C1, C2, C3 |
| **RQ3** | 稀疏文本下是否「该用才依赖文本」？ | H3a–d | C4 |
| **RQ4** | 是否泛化到 holdout 标的与不同 regime？ | H4a–d | C2, C5 协议 |

### 4.1 符号与评估协议

- **主评估**：`aligned_daily_multimodal` + `labels_trading`，`split=test`（2024-01-01 起）  
- **事件日子集**：\(\mathcal{E} = \{ (t,i) : \texttt{event\_count}_{t,i} > 0 \}\)（约 test 行 1.5% 量级，以 `data_audit_report.md` 为准）  
- **非事件日**：\(\mathcal{E}^c\)  
- **Holdout**：`holdout_aligned_daily` + `holdout_labels_trading`（15 标的，**不参与调参**）  
- **显著性**：Diebold–Mariano（MSE）；block bootstrap Sharpe（块长 20 日）；\(p<0.05\)；多假设 **Holm–Bonferroni**  
- **可选登记**：`results/{run_id}/hypothesis_{id}.json` 记录假设 ID 与先验方向  

---

### 4.2 RQ1：整体有效性

**研究问题**：IMTSA-Full 是否在 **预测** 与 **交易** 上优于强基线？

| 假设 ID | 陈述 | 对比（基线 ID） | 指标 | 拒绝域（支持备择） |
|---------|------|-----------------|------|-------------------|
| **H1a** | test 上 \(\text{MSE}_{1d}\)(IMTSA) < \(\text{MSE}_{1d}\)(最佳单模态 DL) | B4 PatchTST / B3 LightGBM | MSE, MAE, DA | DM \(p<0.05\) |
| **H1b** | test 上 \(\text{Sharpe}(r^{net})\)(IMTSA) > 最佳「预测-only→规则交易」 | B4 + 固定阈值策略 | Sharpe, 累计 \(r^{net}\), MDD | bootstrap \(p<0.05\) |
| **H1c** | IMTSA 相对 **静态多模态**（无 Agent 路由）有增量 | B7 Gated Fusion | 同 H1a、H1b | 至少一项显著 |

**创新探针（建议先于主表报告）**：

| 探针 ID | 陈述 | 实验操作 | 若成立 → |
|---------|------|----------|----------|
| **P1** | \(\mathcal{E}\) 上 IMTSA vs Numeric-only 的 MSE 降幅 **大于** \(\mathcal{E}^c\) | 分层汇报 MSE / DA | 支撑 **C1 / SEMF** 设定 |
| **P2** | **Hard-Concat**（B6，无事件日仍融合文本）劣于 IMTSA-Full | B6 vs B16 | False Fusion 存在，abstention 必要 |

---

### 4.3 RQ2：机制消融（C1–C3）

**研究问题**：三项机制及 Memory 是否 **必要**？

| 假设 ID | 机制 | 变体 / 对照实验 | 预期 | 主要指标 |
|---------|------|-----------------|------|----------|
| **H2a** | **C1** Abstention | `Hard-Concat` / `w/o Learned Gate`（≈ B6） | Full 优于变体；\(\mathcal{E}^c\) 上差距更大 | 分 \(\mathcal{E},\mathcal{E}^c\) MSE |
| **H2b** | **C1** | B14 `w/o Text`（Numeric-only） | Full 在 \(\mathcal{E}\) 显著更优；\(\mathcal{E}^c\) 无显著差 | 交互：regime×event |
| **H2c** | **C2** Co-Routing | `Fixed-Tool`（仅 B4） | Full 在 bear / 高 VIX 子集 Sharpe 更高 | regime 分层 Sharpe |
| **H2d** | **C2** | `MSE-only Routing` | Full 优于仅按 val MSE 选工具 | test Sharpe + MSE |
| **H2e** | **C3** Reflection | `Periodic-only`（每 15 日）vs **Event-Triggered** | 同反思预算下 Event-Triggered 更优 | val 校准 → test Sharpe |
| **H2f** | **C3** | B12 `w/o Reflector` | Full 优于 w/o Reflector | H1a, H1b |
| **H2g** | Memory | B13 `w/o Memory` | Full 优于 w/o Memory | Sharpe, 换手 |

**报告性指标（非假设，主文一张小表）**——模态使用率：

\[
\text{MUR} = \frac{1}{|\mathcal{T}|}\sum_{t,i} \mathbb{1}[g_{t,i} > \tau_g]
\]

预期 MUR 与事件率同量级（~1.5%），而非接近 100%。

---

### 4.4 RQ3：稀疏条件下的可解释性（C4）

**研究问题**：模型是否在 **该用文本的日子** 才真正依赖文本？

| 假设 ID | 陈述 | 操作 | 预期 |
|---------|------|------|------|
| **H3a** | Faithfulness（预测） | \(\mathcal{E}\) 上遮蔽 `text_emb_*` | \(\mathbb{E}[|\Delta \hat{y}^{(1)}|]_{\mathcal{E}} \gg \mathbb{E}[|\Delta \hat{y}^{(1)}|]_{\mathcal{E}^c}\) |
| **H3b** | Faithfulness（决策） | 同上，\(\Delta p(\text{Buy})\) | 事件日右尾显著重于非事件日 |
| **H3c** | 归因一致性 | `modality_weights` vs 遮蔽排序 | Spearman \(\rho>0\)，事件日显著 |
| **H3d** | 案例可审计 | 2020-03、2022 加息、财报集中日 | 权重↑文本且与 `text_summary` 一致 |

**Faithfulness 比（FAR）**：

\[
\text{FAR} = \frac{\mathbb{E}[|\Delta \hat{y}|_{\mathcal{E}}]}{\mathbb{E}[|\Delta \hat{y}|_{\mathcal{E}^c}] + \epsilon}
\]

预期 FAR > 1.5（阈值可在 val 上校准后固定，写入 `config`）。

**对应脚本（规划）**：`experiments/eval_faithfulness.py` → `results/{run_id}/far.json`

---

### 4.5 RQ4：泛化与稳健性

| 假设 ID | 陈述 | 设置 | 预期 |
|---------|------|------|------|
| **H4a** | Holdout 15 只上 IMTSA 优于 Numeric-only + Fixed-Tool | `holdout_*`，test，零标的调参 | MSE 或 Sharpe 至少一项显著 |
| **H4b** | bear 下 co-routing 偏稳健工具（B9 TimesFM 等） | `market_regime=bear` | 路由热力图与 H2c 一致 |
| **H4c** | Regime-conditional gain：bear 上文本 MSE 降幅 > bull | 分 regime 重复 P1 | CI 不重叠或交互显著 |
| **H4d** | Holdout 降幅有界：相对 Main test Sharpe 降幅 < X% | X 在 val 定（如 30%） | 避免过拟合 32 标的 |

**对应脚本（规划）**：`eval_holdout.py`、`eval_by_regime.py`

---

### 4.6 RQ ↔ 假设 ↔ 实验速查表

| RQ | 假设 | 必跑基线/变体 | 论文章节图表 |
|----|------|---------------|--------------|
| **RQ1** | H1a–c, P1–P2 | B1–B11 + B16；§5.3 主表 | 预测/交易柱状图；事件日分层 MSE |
| **RQ2** | H2a–g | §5.4 消融 + B6/B12–B15 | MUR；Routing Heatmap；Hard-Concat vs Full |
| **RQ3** | H3a–d | §5.5 遮蔽 | FAR 分布；case 时间线 |
| **RQ4** | H4a–d | §5.6 holdout/regime | regime×event 热力图 |

### 4.7 最小可发表实验集（资源受限时）

1. **P2 + H2a**：B6 Hard-Concat vs B16 Full  
2. **P1 + H1a**：\(\mathcal{E}\) / \(\mathcal{E}^c\) 分层 MSE  
3. **H2e**：Event-Triggered vs Periodic Reflection  
4. **H3a**：遮蔽 → FAR  
5. **H4a**：holdout 一张表  

### 4.8 假设不成立时的叙事预案

| 结果 | 调整 |
|------|------|
| P2 不成立 | 弱化 C1；主打的改为 **C2 co-routing** |
| P1 不成立 | 诚实负结果；Phase-2 增强文本（附录） |
| H2e 不成立 | C3 降为工程项；保留周期反思 |
| H4a 不成立 | 主结论限 in-distribution；holdout 放附录 |

---

## 五、实验设计

### 5.1 数据与切分（严格执行）

| 项 | 配置 |
|----|------|
| 主面板 | `aligned_daily_multimodal.parquet`（91,616 行 × 32 标的） |
| 标签 | `labels_trading.parquet`（`action`, `r_net`） |
| Train / Val / Test | 2015–2022 / 2023 / 2024–2026-05（`split` 列） |
| OOS | `holdout_*`（15 标的，**不参与调参**） |
| 窗口 | 主实验 **L=60** 交易日；敏感性 **L∈{20,60,120}** |
| 标准化 | `StandardScaler` **仅在 train fit** |
| 禁止 | `future_ret_*` 作输入；全表 fit scaler；shuffle 样本 |

### 5.2 任务定义

**任务 A — 收益率预测（主预测任务）**

- 目标：`future_ret_1d`（主）、`future_ret_5d`、`future_ret_20d`（辅）
- 指标：MSE、MAE、RMSE、MAPE；方向准确率 DA
- 协议：按 ticker 滚动窗口；test **顺序**前向

**任务 B — 交易决策（主应用任务）**

- 目标：`action`（分类）或最大化累计 `r_net`（策略层）
- 指标：累计收益、年化 Sharpe、MDD、胜率、平均 `turnover`
- 成本：与 `settings.yaml` 一致（单边 5bp）

**任务 C — 联合（IMTSA 完整管线）**

- Planner 先出 \(\hat{y}\)，再结合 Memory/Reflector 出 \(a_t\)
- 报告：预测误差 vs 交易绩效的 **Pareto** 分析

### 5.3 基线矩阵（至少 12 组）

#### 数值单模态

| ID | 方法 | 说明 |
|----|------|------|
| B1 | Last-value / Seasonal Naive | 下界 |
| B2 | ARIMA / ETS | 统计 |
| B3 | LightGBM | 表格 ML，用 20 维特征 |
| B4 | PatchTST | SOTA DL |
| B5 | iTransformer | 多变量 |

#### 多模态（无 Agent）

| ID | 方法 | 说明 |
|----|------|------|
| B6 | Concat Fusion | `[num; text_emb]` → MLP |
| B7 | Gated Fusion | `event_count` 门控 |
| B8 | TimeCMA-lite | 对齐模块（移植或简化） |

#### LLM / TSFM

| ID | 方法 | 说明 |
|----|------|------|
| B9 | TimesFM zero-shot | 工具/零样本 |
| B10 | Chronos | 同上 |
| B11 | LLM prompt-only | 统计 prompt + API，无微调 |

#### Agent 系

| ID | 方法 | 说明 |
|----|------|------|
| B12 | **IMTSA w/o Reflector** | 消融 |
| B13 | **IMTSA w/o Memory** | 消融 |
| B14 | **IMTSA w/o Text** | 消融 |
| B15 | **IMTSA w/o Macro** | 消融 |
| B16 | **IMTSA-Full** | 完整 |
| B17 | FinAgent-style | 双层反思对照（复现核心流程） |
| B18 | TimeCopilot-style | 工具路由对照 |

### 5.4 消融实验（RQ2 → H2a–g）

| 变体 | 改动 | 假设 ID | 对应基线 ID |
|------|------|---------|-------------|
| **Hard-Concat** | 无事件日仍 concat 文本（无门控） | **H2a**, **P2** | B6 |
| **w/o Learned Gate** | 固定 concat，不学 \(g_t\) | H2a | B6 变体 |
| **w/o Text** | `TEXT_EMB_COLS` 置零 | **H2b** | B14 |
| **w/o Macro** | 去掉 7 维宏观 | （扩展） | B15 |
| **Fixed-Tool** | 仅 PatchTST，无 Orchestrator | **H2c** | B4 封装 |
| **MSE-only Routing** | 路由分数不含 \(r^{net}\) / regime | **H2d** | B16 变体 |
| **Periodic-only Reflection** | 仅每 15 日反思，无事件/误差触发 | **H2e** | B16 变体 |
| **w/o Reflector** | 关闭反思与 val 权重更新 | **H2f** | B12 |
| **w/o Memory** | 去掉 \(a_{t-1}, r_{t-1}\) | **H2g** | B13 |
| **w/o Explain** | 去掉 \(\mathcal{L}_{exp}\) | H3c 辅助 | B16 变体 |
| **Numeric-only** | 仅 `NUMERIC_INPUT_COLS` | H2b 对照 | 同 B14 |

### 5.5 可解释性（RQ3 → H3a–d）

| 实验项 | 操作 | 验证假设 |
|--------|------|----------|
| 遮蔽 `text_emb_*` | 全零或 shuffle | **H3a**, **H3b**；计算 **FAR** |
| Attention / `modality_weights` | 事件日 vs \(\mathcal{E}^c\) 分布 | **H3c** |
| Case study | 2020-03、2022 加息、财报集中日 | **H3d** |
| Reflector 日志 | 事件触发后规则/工具权重变化 | 支撑 **C3** 叙事 |

### 5.6 泛化（RQ4 → H4a–d）

| 设置 | 数据 | 假设 ID |
|------|------|---------|
| 跨标的 OOS | `holdout_aligned_daily.parquet`（15 只） | **H4a**, **H4d** |
| 跨市况 | `market_regime`：bull / bear / sideways | **H4b**, **H4c** |
| 跨窗口 | L ∈ {20, 60, 120} | 敏感性（不写主假设） |
| 跨任务 | 仅预测 vs 仅交易 vs 联合 | 任务 C Pareto 图 |

### 5.7 统计检验

- 多重比较：**Diebold–Mariano** 检验预测误差差异
- 交易：**Jobson–Korkie** 或 bootstrap Sharpe 差异（block bootstrap，块长=20 日）
- 显著性：\(p < 0.05\)，Holm–Bonferroni 校正（基线多时）

### 5.8 计算与复现

| 项 | 建议 |
|----|------|
| 随机种子 | 3 seeds：42, 123, 456 |
| 硬件记录 | GPU 型号、API 模型版本 |
| 日志 | `experiments/{run_id}/config.yaml` + metrics.json + 预测 parquet |
| 代码结构 | `experiments/baselines/`, `experiments/imtsa/`, `experiments/eval/` |

---

## 六、实施路线图（建议 8–10 周）

| 阶段 | 周 | 交付物 |
|------|-----|--------|
| **P0** | 1 | DataLoader + 滚动窗口 + 指标库（预测+交易） |
| **P1** | 2–3 | B1–B5 数值基线复现；test 流水线冻结 |
| **P2** | 4 | B6–B8 多模态融合；事件门控 |
| **P3** | 5 | B9–B11 TSFM/LLM 工具接入 |
| **P4** | 6–7 | IMTSA-Full（B16）+ Event-Triggered Reflector（**H2e**） |
| **P5** | 8 | §4.7 最小集：P1–P2、H2a–g、H3a（FAR） |
| **P6** | 9 | Holdout + regime（**H4a–d**） |
| **P7** | 10 | 论文图表、失败案例分析、可选 Time-MMD 子集对照 |

---

## 七、预期风险与应对

| 风险 | 影响 | 应对 |
|------|------|------|
| 文本过稀疏 | 多模态增益不显著 | 强调 Agent **事件筛选**价值；Phase-2 补新闻 |
| LLM API 成本 | 全量回测昂贵 | Reflector 仅 val/test 子采样；小模型本地部署 |
| 过拟合 32 标的 | 泛化弱 | Holdout 15 + 正则 + 简单 Planner |
| 前视偏差 | 审稿拒稿 | 严格协议写入 §4.2；代码审查 checklist |
| 标签噪声 | B/S/H 不稳定 | 报告多阈值敏感性；辅以纯预测任务 |

---

## 八、论文结构草案

1. **Introduction**：MM4TSA 缺口 + 金融稀疏文本 + Agent 必要性  
2. **Related Work**：§2 文献地图压缩  
3. **Problem & Data**：面板构造、对齐、切分、稀疏性统计  
4. **Method**：IMTSA-Agent 四模块 + 工具 + 训练目标  
5. **Experiments**：§4 RQ1–4 与 H1–H4、P1–P2；FAR / MUR / 路由热力图  
6. **Discussion**：假设预案（§4.8）、稀疏文本、成本  
7. **Conclusion**

---

## 九、核心参考文献（BibTeX 友好简表）

```text
@article{mm4tsa2025survey,  title={Multiple Modalities for Time Series Analysis}, year={2025}}
@inproceedings{crossmodality_ijcai2025, title={Towards Cross-Modality Modeling for TSA in the LLM Era}, booktitle={IJCAI}, year={2025}}
@inproceedings{timemmd2024, title={Time-MMD}, booktitle={NeurIPS D&B}, year={2024}}
@inproceedings{timecma2025, title={TimeCMA}, booktitle={AAAI}, year={2025}}
@inproceedings{chattime2025, title={ChatTime}, booktitle={AAAI}, year={2025}}
@inproceedings{newstoforecast2024, title={From News to Forecast}, booktitle={NeurIPS}, year={2024}}
@inproceedings{timellm2024, title={Time-LLM}, booktitle={ICLR}, year={2024}}
@inproceedings{autotimes2024, title={AutoTimes}, booktitle={NeurIPS}, year={2024}}
@inproceedings{finagent2024, title={FinAgent}, booktitle={KDD}, year={2024}}
@article{timecopilot2025, title={TimeCopilot}, year={2025}}
@article{mas4ts2026, title={MAS4TS}, year={2026}}
```

---

## 十、下一步行动（实现优先级）

1. 搭建 `experiments/`：`dataset.py`、`metrics.py`（含 MSE、Sharpe、**FAR**、**MUR**）  
2. 跑通 **B3 + B4**（**H1a** 对照）  
3. 跑通 **B6 Hard-Concat** vs **B7** vs **B16**（**P2**, **H2a**, **H1c**）  
4. 事件日分层评估（**P1**）与 `eval_faithfulness.py`（**H3a**, FAR）  
5. Reflector 对照：**Event-Triggered** vs **Periodic-only**（**H2e**）  
6. `eval_holdout.py`（**H4a**）  

文档索引：[DESIGN.md](./DESIGN.md)（§2 贡献 · §3 假设）· [EXPERIMENT_DATA_GUIDE.md](./EXPERIMENT_DATA_GUIDE.md)（数据字段）
