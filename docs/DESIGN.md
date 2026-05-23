# IMTSA-Agent：多模态 AI Agent 时间序列预测 — 完整设计思路

> **IMTSA** = *Interpretable Multimodal Time Series Agent*  
> 本文档是系统级设计说明，与 [EXPERIMENT_DATA_GUIDE.md](./EXPERIMENT_DATA_GUIDE.md)、[LITERATURE_AND_EXPERIMENT_PLAN.md](./LITERATURE_AND_EXPERIMENT_PLAN.md) 配套。

---

## 0. 设计总览（一句话）

在**严格因果、日频对齐**的美股多模态面板上，提出 **IMTSA-Agent**：面向 **稀疏 SEC 披露事件** 的多模态 Agent，通过 **「何时读公告」（Event-Gated Abstention）**、**「预测–交易双误差」工具共路由** 与 **「事件触发反思」**，在预测与成本后交易两任务上获得可验证、可解释的增益。

---

## 1. 设计目标与边界

### 1.1 核心目标

| 层级 | 目标 | 可度量 |
|------|------|--------|
| **G1 预测** | 对未来收益 \(\hat{y}_{t+\Delta}\) 准确 | MSE, MAE, 方向准确率 |
| **G2 决策** | 在成本约束下提升风险调整收益 | Sharpe(\(r^{net}\)), MDD, 换手 |
| **G3 可解释** | 决策可追溯到模态与事件 | Faithfulness, 案例归因 |
| **G4 泛化** | 未见标的、不同市况仍可用 | Holdout 15 只 + regime 分层 |
| **G5 可复现** | 无信息泄漏、流程可审计 | 时间切分、固定协议 |

### 1.2 非目标（第一版不做）

- 分钟级高频、订单簿、期权希腊字母
- 全自动实盘下单与风控合规系统
- 端到端微调 70B+ LLM（成本与复现性）
- 用 test 集调参或全表标准化

### 1.3 设计原则

1. **因果优先**：时刻 \(t\) 的输入 \(\subseteq\) 当日收盘前可得信息。  
2. **Agent 编排、模型可插拔**：Agent 不替代 TSFM，而是 **选工具、融结果、解释**。  
3. **稀疏文本显式建模**：1.5% 事件率不是缺陷，而是 **门控与筛选** 的设计输入。  
4. **预测与决策解耦又耦合**：共享 Perception/Memory；Planner 双头；Reflector 同时看 \(\hat{y}\) 与 \(r^{net}\)。  
5. **渐进复杂度**：先数值基线 → 多模态融合 → 完整 Agent，每步可独立发表消融。

---

## 2. 创新主线与贡献（Contribution）

### 2.1 问题定义：稀疏事件多模态时序（SEMF）

现有工作（Time-MMD、FinAgent、From News to Forecast 等）多假设 **文本相对稠密**（新闻流、日报）。本项目的设定不同：

| 维度 | 常见设定 | 本项目（可主张的问题贡献） |
|------|----------|---------------------------|
| 文本来源 | 新闻 / 社交媒体 | **SEC 10-K / 10-Q / 8-K**（慢、结构化） |
| 文本密度 | 中–高 | **约 1.5% 交易日有事件**（`data_audit_report`） |
| 任务 | 预测 **或** 交易 | **预测 + 成本后交易** 联合 |
| 评估 | 同分布 MSE / 收益 | **时间切分 + 15 只 holdout + regime 分层** |

我们将该设定形式化为 **Sparse-Event Multimodal Forecasting (SEMF)**：模型需学会 **何时融合文本、何时弃权（abstain）**，而非默认每日多模态有效。

### 2.2 创新主线（一条贡献链）

```text
SEMF 问题设定（稀疏 SEC + 日频因果面板）
        ↓
机制 C1：Event-Gated Abstention（该用才用文本）
        ↓
机制 C2：Forecast–Decision Co-Routing（双误差驱动工具路由）
        ↓
机制 C3：Asymmetric Event-Triggered Reflection（事件/大误差触发反思）
        ↓
证据：事件日 vs 非事件日分层 + Faithfulness + Holdout/Regime
```

**IMTSA-Agent** 是上述链条的 **整体框架实现**（Perception–Memory–Planner–Reflector + 工具层），而非单一新网络结构。

### 2.3 与代表性先验工作的差异（投稿用）

| 先验工作 | 其核心 | 本工作差异 |
|----------|--------|------------|
| **TimeCMA / ChatTime** | 跨模态对齐 / TS 作外语 | 不对 dense text 假设；强调 **abstention** 与 **事件日条件增益** |
| **From News to Forecast** | 新闻过滤 + LLM 反思 + 微调 | 文本为 **稀疏 SEC**；反思同时看 **MSE 与 \(r^{net}\)**；工具层含 TSFM |
| **FinAgent** | 稠密多模态 + 双层反思 + 交易 | 显式 **预测头**；路由基于 **regime×事件** 格；test 默认冻结反思参数 |
| **TimeCopilot** | 预测管线工具编排 | **交易目标进入路由分数**；非仅 MSE |
| **Time-MMD** | 多域稠密文本基准 | 提供 **金融日频稀疏披露** 协议与探针实验 |

### 2.4 声称的贡献列表（论文 Abstract / Introduction）

1. **问题（C0）**：提出并实例化 SEMF——在严格因果的美股日频面板上，联合 **收益率预测** 与 **成本后交易**，文本为 **对齐 SEC 披露** 且 **极度稀疏**。  
2. **方法（C1）**：**Event-Gated Abstention**——可学习门控 \(g_t\)，在无事件日主动削弱或关闭文本支路，避免 **False Fusion**（错误融合伤害）。  
3. **方法（C2）**：**Forecast–Decision Co-Routing**——Orchestrator 依据 **预测误差、交易遗憾、regime** 在 TSFM / DL / 多模态工具间动态集成。  
4. **方法（C3）**：**Asymmetric Event-Triggered Reflection**——相对固定周期反思，在 **事件日 / 大预测误差 / 大交易亏损** 触发更新，同预算下更高效。  
5. **证据（C4）**：**Faithfulness under Sparsity**——在事件日遮蔽文本应显著改变输出，在非事件日改变应接近零。  
6. **资源（C5，可选）**：可复现的 **32+15 标的、时间切分、防泄漏** 实验协议（与 `splits.json` 绑定）。

### 2.5 模块–创新映射

| 模块 | 承载的创新机制 |
|------|----------------|
| **Perception** | C1：\(g_t\) 门控、null token、事件日 CrossAttn |
| **Memory** |  episodic：支持 C2/C3 的路径依赖（连续亏损、距上次事件天数） |
| **Planner + Orchestrator** | C2：双头输出 + co-routing 集成 |
| **Reflector** | C3：非对称触发；输出工具权重 / 阈值 / 事件过滤规则 |
| **评估协议** | C4/C5：事件日分层、holdout、regime、test 冻结反思 |

### 2.6 不作为主贡献的内容（诚实边界）

- 四模块 Agent 命名本身  
- 单独替换 hash embedding 为 BERT（实现升级，需配合 C1–C3 才有叙事）  
- 堆叠更多 TSFM 工具而无路由证据  
- 「首个 LLM 时序 Agent」类表述  

---

## 3. 研究问题与可检验假设（RQ ↔ Hypotheses）

本节与 [LITERATURE_AND_EXPERIMENT_PLAN.md](./LITERATURE_AND_EXPERIMENT_PLAN.md) **§四** 双向同步；实现时每个假设可登记至 `results/{run_id}/hypothesis_{id}.json`（可选）。

### 3.1 符号与数据集

- **主评估**：`aligned_daily_multimodal` + `labels_trading`，`split=test`（2024-01-01 起）  
- **事件日子集**：\(\mathcal{E} = \{ (t,i) : \texttt{event\_count}_{t,i} > 0 \}\)（约占 test 行的 1.5% 量级，以实际审计为准）  
- **非事件日**：\(\mathcal{E}^c\)  
- **Holdout**：`holdout_aligned_daily` + `holdout_labels_trading`（15 标的，不参与调参）  
- **显著性**：DM 检验（MSE）；block bootstrap（Sharpe，块长 20 日）；\(p<0.05\)，多假设 Holm 校正  

---

### 3.2 RQ1：整体有效性

**研究问题**：IMTSA-Full 是否在 **预测** 与 **交易** 上优于强基线？

| 假设 ID | 陈述 | 对比 | 指标 | 拒绝域（支持备择） |
|---------|------|------|------|-------------------|
| **H1a** | test 上 \(\text{MSE}_{1d}\)(IMTSA) < \(\text{MSE}_{1d}\)(最佳单模态 DL) | vs PatchTST / LightGBM | MSE, MAE, DA | DM \(p<0.05\) |
| **H1b** | test 上 \(\text{Sharpe}(r^{net})\)(IMTSA) > 最佳「预测-only→规则交易」管线 | vs PatchTST+阈值策略 | Sharpe, 累计 \(r^{net}\), MDD | bootstrap \(p<0.05\) |
| **H1c** | IMTSA 相对 **静态多模态融合**（Gated Fusion 无 Agent）有增量 | vs B7 Gated Fusion | H1a + H1b 同上 | 至少一项显著 |

**探针（创新是否成立的前置）**：

| 探针 ID | 陈述 | 若成立的含义 |
|---------|------|--------------|
| **P1** | 在 \(\mathcal{E}\) 上 IMTSA vs Numeric-only 的 MSE 降幅 **大于** 在 \(\mathcal{E}^c\) 上的降幅 | 文本增益集中在事件日 → 支撑 C1 |
| **P2** | **Hard-Concat**（无事件日仍融合文本）劣于 IMTSA | False Fusion 存在 → abstention 必要 |

---

### 3.3 RQ2：机制消融（C1–C3）

**研究问题**：三项机制是否 **必要**？

| 假设 ID | 机制 | 变体 | 预期 | 指标 |
|---------|------|------|------|------|
| **H2a** | C1 Abstention | `w/o Learned Gate`（恒 concat） | Full **优于** 变体（\(\mathcal{E}^c\) 上 MSE 差距更大） | 分 \(\mathcal{E},\mathcal{E}^c\) 的 MSE |
| **H2b** | C1 | `w/o Text`（Numeric-only） | Full 在 \(\mathcal{E}\) 上 **显著优于** Numeric-only；在 \(\mathcal{E}^c\) 上 **无显著差** | 交互效应：regime×事件 分组 |
| **H2c** | C2 Co-Routing | `Fixed-Tool`（仅 PatchTST） | Full 在 bear / 高 VIX 子集 Sharpe **更高** | regime 分层 Sharpe |
| **H2d** | C2 | `MSE-only Routing` | Full **优于** 仅按 MSE 选工具 | test Sharpe + MSE |
| **H2e** | C3 Reflection | `Periodic-only`（每 15 日，不看事件） | `Event-Triggered` **优于** Periodic（**同反思预算**） | val 校准后 test Sharpe |
| **H2f** | C3 | `w/o Reflector` | Full **优于** w/o Reflector | H1a, H1b |
| **H2g** | Memory | `w/o Memory` | Full **优于** w/o Memory（交易指标优先） | Sharpe, 换手 |

**模态使用率（报告性指标，非假设）**：

\[
\text{MUR} = \frac{1}{|\mathcal{T}|}\sum_{t,i} \mathbb{1}[g_{t,i} > \tau_g]
\]

预期 MUR 接近数据集事件率（~1.5%）数量级，而非接近 100%。

---

### 3.4 RQ3：稀疏条件下的可解释性（C4）

**研究问题**：模型是否在 **该用文本的日子** 才真正依赖文本？

| 假设 ID | 陈述 | 操作 | 预期 |
|---------|------|------|------|
| **H3a** | **Faithfulness（事件日）** | 在 \(\mathcal{E}\) 上遮蔽 `text_emb_*` | \(\mathbb{E}[|\Delta \hat{y}^{(1)}|]_{\mathcal{E}} \gg \mathbb{E}[|\Delta \hat{y}^{(1)}|]_{\mathcal{E}^c}\) |
| **H3b** | **Faithfulness（决策）** | 同上，看 \(\Delta p(\text{Buy})\) | 事件日分布右偏显著（检验或 CI 不重叠） |
| **H3c** | **归因一致性** | 比较 `modality_weights` 与遮蔽实验排序 | Spearman \(\rho > 0\) 且 event 日显著 |
| **H3d** | **案例可审计** | 2020-03、2022 加息、财报集中日 case study | 权重↑文本且叙述与 `text_summary` 一致 |

**Faithfulness 比（FAR，可写入论文）**：

\[
\text{FAR} = \frac{\mathbb{E}[|\Delta \hat{y}|_{\mathcal{E}}]}{\mathbb{E}[|\Delta \hat{y}|_{\mathcal{E}^c}] + \epsilon}
\]

预期 FAR > 1.5（具体阈值可在 val 上校准后写死）。

---

### 3.5 RQ4：泛化与稳健性

**研究问题**：增益是否在 **未见标的** 与 **不同市况** 下仍成立？

| 假设 ID | 陈述 | 设置 | 预期 |
|---------|------|------|------|
| **H4a** | Holdout 15 只上 IMTSA **优于** Numeric-only + Fixed-Tool | `holdout_*`，test 段，**零标的调参** | MSE 或 Sharpe 至少一项 DM/bootstrap 显著 |
| **H4b** | bear 市况下 co-routing 更偏稳健工具（TimesFM 等） | `market_regime=bear` | 路由热力图与 H2c 一致 |
| **H4c** | **Regime-conditional gain**：文本在 bear 的 MSE 降幅 **大于** bull | 分 regime 的 P1 重复 | 交互显著或 CI 不重叠 |
| **H4d** | 相对增益有界：Holdout Sharpe 降幅 < Main test 的 X%（X 在 val 定，如 30%） | Main vs Holdout | 避免过拟合 32 标的叙事 |

---

### 3.6 RQ ↔ 假设 ↔ 实验速查表

| RQ | 核心假设 | 必做实验 | 必画图 |
|----|----------|----------|--------|
| **RQ1** | H1a–c, P1–P2 | 主表：Full vs B1–B11 | 预测/交易柱状图；P1 事件日分层 |
| **RQ2** | H2a–g | 消融表 §7 | MUR；Routing Heatmap；Hard-Concat vs Full |
| **RQ3** | H3a–d | 遮蔽实验 | FAR；case 时间线 |
| **RQ4** | H4a–d | holdout + regime 表 | regime×event 热力图 |

### 3.7 最小可发表集（若资源有限）

若算力/时间受限，**至少跑通以下组合**即可支撑创新主线：

1. **P2 + H2a**：Hard-Concat vs IMTSA（证明 C1）  
2. **P1 + H1a**：事件日 / 非事件日分层 MSE（证明 SEMF 设定有意义）  
3. **H2e**：Event-Triggered vs Periodic Reflection（证明 C3）  
4. **H3a**：遮蔽 faithfulness（证明 C4）  
5. **H4a**：Holdout 一张表（证明泛化）

### 3.8 假设不成立时的预案（预注册式）

| 若拒绝/无法支持 | 叙事调整 |
|-----------------|----------|
| P2 不成立（Hard-Concat ≈ Full） | 弱化 C1；强调 C2 co-routing |
| P1 不成立（事件日无额外增益） | 报告为 **负结果**；讨论文本 embedding 过弱 → Phase-2 增强文本 |
| H2e 不成立 | 保留 Periodic；C3 降级为工程优化 |
| H4a 不成立 | 强调 in-distribution；holdout 仅作附录 |

---

## 4. 问题形式化

### 4.1 符号

- 标的 \(i \in \mathcal{U}\)（Main 32 或 Holdout 15）  
- 交易日 \(t\)，历史窗口长度 \(L=60\)  
- 数值序列：\(\mathbf{X}^{(p)}_{t-L+1:t,i} \in \mathbb{R}^{L \times d_p}\)，\(d_p=20\)  
- 文本：\(\mathbf{x}^{(n)}_{t,i} \in \mathbb{R}^{d_n}\)（\(d_n=32\)）+ 元数据（`event_count`, 表单类型）  
- 市场状态：\(m_t \in \{\text{bull},\text{bear},\text{sideways}\}\)  
- 记忆：\(h_{t,i}\)（该标的 episodic state）  
- 全局记忆：\(H_t\)（跨标的 regime / 宏观摘要，可选）

### 4.2 任务

**预测头**（监督）  
\[
\hat{y}_{t,i}^{(\Delta)} = f_{\text{forecast}}\big(s_{t,i}, h_{t,i}, \theta\big), \quad \Delta \in \{1,5,20\}
\]
标签 \(y_{t,i}^{(\Delta)} = \texttt{future\_ret\_\(\Delta\)d}\)。

**决策头**（监督 + 可选 RL 微调）  
\[
\hat{a}_{t,i} \sim \pi(a \mid s_{t,i}, h_{t,i}, \hat{\mathbf{y}}_{t,i}), \quad a \in \{0,1,2\}
\]
标签 `action`；奖励 \(r^{net}_{t,i}\) 用于 Reflector 与可选 policy 微调。

### 4.3 状态表示（Agent 的「世界模型」输入）

\[
s_{t,i} = \text{Concat}\Big( \underbrace{\phi_p(\mathbf{X}^{(p)})}_{\text{Perception-数值}},\; \underbrace{\phi_n(\mathbf{x}^{(n)}, g_{t,i})}_{\text{Perception-文本}},\; \underbrace{\psi(m_t)}_{\text{regime}} \Big)
\]

其中 \(g_{t,i} = \mathbb{1}[\texttt{event\_count}>0]\) 为门控信号。

---

## 5. 系统架构

### 5.1 逻辑分层

```
┌──────────────────────────────────────────────────────────────────┐
│ L4  交互与审计：日志、可视化、论文图表、人工 case study              │
├──────────────────────────────────────────────────────────────────┤
│ L3  Agent 认知层：Orchestrator + Reflector（LLM 可选）             │
├──────────────────────────────────────────────────────────────────┤
│ L2  学习与推理层：Perception encoders + Memory + Planner heads     │
├──────────────────────────────────────────────────────────────────┤
│ L1  工具层：统计 / DL / TSFM / 对齐模块（统一 forecast API）         │
├──────────────────────────────────────────────────────────────────┤
│ L0  数据层：aligned_* parquet、splits、scaler、episode 构造        │
└──────────────────────────────────────────────────────────────────┘
```

### 5.2 运行时数据流（单日、单标的）

```mermaid
sequenceDiagram
  participant D as L0 Data
  participant P as Perception
  participant M as Memory
  participant O as Orchestrator
  participant T as Tools
  participant Pl as Planner
  participant R as Reflector

  D->>P: 窗口 X_p, x_n, regime
  P->>M: 嵌入 e_t
  M->>O: 状态 s_t, h_t
  O->>T: 路由调用 forecast_*
  T-->>O: 候选 ŷ_1..ŷ_K
  O->>Pl: s_t, h_t, 工具输出
  Pl->>Pl: ŷ, â, 置信度, 归因权重
  Pl->>R: 预测与动作（每 K 日或误差触发）
  R->>M: 更新摘要 / 门控 / 工具权重
```

### 5.3 与 MM4TSA 三范式的对应

| 范式 | 本系统中的落点 |
|------|----------------|
| **TimeAsX** | Tools 中的 TimesFM / Chronos / Time-LLM 风格头 |
| **Time+X** | Perception 双支路 + 门控融合 |
| **Time2X** | 事件日 LLM 过滤 `text_summary`；TimeCMA-lite 对齐 |

---

## 6. 四大模块详细设计

### 6.1 Perception（感知）

**职责**：把原始多模态窗口变成固定维、可学习的 \(e_{t,i} \in \mathbb{R}^{d_e}\)。

#### 6.1.1 数值支路 \(\phi_p\)

- **输入**：`NUMERIC_INPUT_COLS`（20 维）× 窗口 \(L\)  
- **结构（推荐）**：  
  - Stage-1：`StandardScaler`（train-only fit）  
  - Stage-2：轻量 **Temporal Encoder**（二选一）  
    - **A**：1D-CNN + 全局池化（快、稳）  
    - **B**：2 层 Transformer encoder（与 PatchTST 对齐，便于公平对比）  
- **输出**：\(\mathbf{z}^{(p)}_{t,i} \in \mathbb{R}^{d_p'}\)（建议 \(d_p'=128\)）

#### 6.1.2 文本支路 \(\phi_n\)（稀疏感知）

- **输入**：`text_emb_0..31` + `has_10k/10q/8k` + `days_since_event`  
- **门控**：  
  \[
  \mathbf{z}^{(n)}_{t,i} = g_{t,i} \cdot \text{MLP}(\mathbf{x}^{(n)}) + (1-g_{t,i}) \cdot \mathbf{0}
  \]
  或 **可学习 null token** \(\mathbf{n}_0\) 代替零向量（避免梯度消失）。  
- **事件日增强（可选）**：对 `text_summary` 用小型 LLM / 规则模板生成 **统计 prompt**（IJCAI 2025 四类 prompt 之一），再经冻结文本编码器 → 与 hash emb 拼接。

#### 6.1.3 跨模态对齐（TimeCMA-lite）

仅在 \(g_{t,i}=1\) 或 val 上启用完整对齐，训练时：

\[
\mathbf{z}_{t,i} = \mathbf{z}^{(p)} + \alpha_{t,i} \cdot \text{CrossAttn}\big(\mathbf{z}^{(p)},\, \mathbf{z}^{(n)}\big)
\]
\(\alpha_{t,i}\) 由 `event_count` 与 attention 共同决定。

#### 6.1.4 Regime 支路

- `market_regime` one-hot + `spy_roll_ret` 标量 → \(\psi(m_t) \in \mathbb{R}^{16}\)  
- 与 \(\mathbf{z}^{(p)}, \mathbf{z}^{(n)}\) concat 得 **\(e_{t,i}\)**（建议 \(d_e=256\)）。

---

### 6.2 Memory（记忆）

**职责**：为每个标的维护 **episodic** 轨迹，为全局维护 **semantic** 摘要（可选）。

#### 6.2.1 Episodic Memory \(h_{t,i}\)

- **写入**：每步 \((e_{t,i}, a_{t-1,i}, r^{net}_{t-1,i})\)  
- **更新**：GRU / 小 Transformer  
  \[
  h_{t,i} = \text{GRU}\big(e_{t,i},\, h_{t-1,i}\big)
  \]
- **按 ticker 分组**：禁止跨股票混 batch 破坏因果（DataLoader 设计关键）。

#### 6.2.2 Semantic Memory \(H_t\)（可选，第二版）

- 存储：**Reflector 生成的自然语言摘要**（宏观阶段、行业共性错误）  
- 检索：按 `market_regime` + 行业 sector 检索 top-k 片段（FinAgent 式 diversified memory）  
- 第一版可简化为：**固定长度滑动文本 buffer**（最近 K 次反思要点）。

#### 6.2.3 与「预测」的关系

Memory 不直接输出 \(\hat{y}\)，而是让 Planner 知道「近期是否连续亏损、是否刚发生 8-K」等 **路径依赖**。

---

### 6.3 Planner（规划）

**职责**：融合工具预测 + 内部表示，输出 **多步收益预测** 与 **交易动作**。

#### 6.3.1 双头结构

```
e_t, h_t  ──►  Shared MLP  ──┬──► Forecast Head  → ŷ^(1), ŷ^(5), ŷ^(20)
                              └──► Action Head     → logits → â (H/B/S)
```

- **Forecast loss**：\(\mathcal{L}_{fc} = \sum_{\Delta} w_\Delta \cdot \text{Huber}(y^{(\Delta)}, \hat{y}^{(\Delta)})\)  
- **Action loss**：\(\mathcal{L}_{act} = \text{CE}(a, \hat{a})\)  
- **联合**：\(\mathcal{L} = \mathcal{L}_{fc} + \lambda_{act}\mathcal{L}_{act} + \lambda_{exp}\mathcal{L}_{exp}\)

#### 6.3.2 工具增强 Planner（Agent 核心）

**Orchestrator**（可为规则 + 小 LLM）在 val 上学习 **工具选择策略**：

| 情境 | 优先工具 |
|------|----------|
| 无事件、低波动 | PatchTST / LightGBM |
| 有 SEC 事件 | 多模态融合头 + LLM prompt 工具 |
| 冷启动 / 新 holdout 标的 | TimesFM zero-shot |
| 高 VIX、bear regime | 保守集成（加权平均 + 降杠杆） |

**集成预测**：
\[
\hat{y}_{t,i} = \sum_{k=1}^{K} w_{t,i}^{(k)} \cdot \hat{y}_{t,i}^{(k)}, \quad \sum_k w^{(k)}=1
\]
权重 \(w^{(k)}\) 由 Orchestrator 根据 \(s_t\)、工具历史 val MSE 产出。

#### 6.3.3 决策逻辑（从预测到动作）

两阶段（推荐，可解释）：

1. **信号**：\(\hat{y}^{(1)}_{t,i}\) 与阈值 \(\tau\)（来自 `buy_threshold/sell_threshold` 或 learnable）  
2. **修正**：Memory 含连续亏损 → Reflector 建议降频交易；事件日 → 允许突破阈值

输出：`action` + **confidence** + **modality_weights**（用于 RQ3）。

#### 6.3.4 解释损失 \(\mathcal{L}_{exp}\)（可选）

- 鼓励 attention 在 **有事件日** 对文本维更高权重  
- 或与 **遮蔽后 CE 增量** 一致的对比损失（faithfulness 训练）

---

### 6.4 Reflector（反思）

**职责**：在 **事件 / 大误差** 触发下评估错误，更新 **非梯度状态**（prompt、工具权重、门控阈值）。对应创新机制 **C3**（§2.2）。

#### 6.4.1 触发条件（默认：非对称事件触发）

**主模式（C3，论文默认）**：

| 触发器 | 条件 | 更新对象 |
|--------|------|----------|
| **事件触发** | `event_count > 0` 且当日预测/交易误差超阈 | 事件过滤、`g_t` 校准 |
| **预测触发** | \(|\hat{y}^{(1)} - y^{(1)}|\) > val 上分位（如 90%） | 工具 MSE 权重 |
| **交易触发** | \(r^{net} <\) val 下分位（如 10%） | 买卖阈值 \(\tau\)、换手约束 |
| **定时兜底** | 每 \(K=15\) 交易日无上述触发时 | regime 级摘要 |

**消融对照**：`Periodic-only`（仅每 15 日）用于验证 **H2e**（§3.3）。

- **范围**：按 ticker 局部反思 + 按 regime 全局反思（FinAgent 双层）  
- **Test 协议**：默认 **冻结** Reflector 输出权重（§8.3）；在线适应需单独实验声明

#### 6.4.2 输入与输出

| 输入 | 输出（写入 Memory / 配置） |
|------|---------------------------|
| 最近 K 窗的 \(\hat{y}\) vs \(y\) | 是否高估波动、宏观滞后 |
| 最近 K 窗的 \(a\) vs 最优事后动作 | 阈值 \(\tau\) 微调建议 |
| 错误日的 `text_summary` | 事件过滤规则 / 关键词 |
| 各工具误差 | 更新 Orchestrator 工具权重 |

#### 6.4.3 实现档位

| 档位 | 实现 | 适用阶段 |
|------|------|----------|
| **R0 规则** | 固定模板：「若 bear 且 VIX>25 则 w_timesfm↑」 | P4 前 |
| **R1 统计** | 滚动 val MSE 重加权工具 | P4 |
| **R2 LLM** | API 生成反思段落 → 写入 semantic memory | 论文最终版 |

借鉴 **From News to Forecast** 的 reflection loop，但反思对象包括 **数值预测误差** 与 **交易 PnL**。

---

## 7. 工具层（L1）统一接口

### 7.1 API 约定

```python
class ForecastTool(Protocol):
    name: str
    def fit(self, train_windows) -> None: ...      # 可选
    def predict(self, context: np.ndarray, horizon: int) -> np.ndarray: ...
    def supports_multimodal(self) -> bool: ...
```

### 7.2 工具清单与角色

| 工具 | 训练需求 | 多模态 | 角色 |
|------|----------|--------|------|
| `naive` / `arima` | 无/轻 | 否 | 下界 |
| `lightgbm` | 中 | 否（仅数值） | 强表格基线 |
| `patchtst` | 重 | 否 | 主数值 SOTA 对照 |
| `gated_fusion` | 重 | 是 | 无 Agent 多模态上限 |
| `timesfm` | 无 | 否 | 零样本 / holdout |
| `imtsa_perception` | 重 | 是 | 本方法 Perception+Planner 内置 |

### 7.3 Orchestrator 路由（伪代码）

```text
ON each (t, i):
  IF event_count > 0 AND split != train-only-blind:
      candidates = [gated_fusion, patchtst, timesfm]
  ELIF market_regime == bear:
      candidates = [timesfm, patchtst]  # 稳健优先
  ELSE:
      candidates = [patchtst, lightgbm]
  weights = softmax(-val_mse_history[candidates])
  ŷ_ensemble = Σ w_k * tool_k.predict(...)
  RETURN Planner.merge(s_t, h_t, ŷ_ensemble)
```

---

## 8. 训练与推理流程

### 8.1 三阶段训练（推荐）

| 阶段 | 训练内容 | 冻结 |
|------|----------|------|
| **S1** | \(\phi_p\) + Forecast Head，仅数值 | 文本支路 |
| **S2** | 加入 \(\phi_n\) + 门控 + \(\mathcal{L}_{fc}\) | Reflector |
| **S3** | 加 Action Head + \(\mathcal{L}_{act}\)；可选小步 RL on \(r^{net}\) | Tools 主体 |
| **S4（离线）** | Val 上校准 Orchestrator 工具权重；Reflector R1/R2 | — |

### 8.2 DataLoader 契约

- `groupby("ticker")` 滑动窗口，长度 \(L\)，步长 1  
- 样本键：`(ticker, Date)`；**禁止 shuffle**（训练可用 ticker 间交替 batch，但窗口内时间有序）  
- 返回：`x_num [L,20]`, `x_txt [32]`, `meta`, `y_{1,5,20}`, `action`, `r_net`, `split`, `regime`

### 8.3 推理（Test / Holdout）

1. 加载 train-fit 的 scaler 与 checkpoint  
2. 按时间顺序遍历 test；**顺序前向**  
3. Memory 状态逐日更新；Reflector 仅写日志 **不改变 test 权重**（除非做「在线适应」消融，需单独声明）  
4. 输出：`predictions.parquet`（ŷ, â, weights, regime）

---

## 9. 评估设计（执行摘要）

完整假设与拒绝域见 **§3**。实验落地时建议目录：

| RQ | 运行脚本（规划） | 输出 |
|----|------------------|------|
| RQ1 | `eval_forecast.py` + `eval_trading.py` | `metrics_main.json`，验证 H1a–c、P1–P2 |
| RQ2 | `ablate.py --suite mechanism` | `metrics_ablation.json`，验证 H2a–g（含 Hard-Concat） |
| RQ3 | `eval_faithfulness.py` | `far.json`，遮蔽实验，验证 H3a–d |
| RQ4 | `eval_holdout.py` + `eval_by_regime.py` | 分面表，验证 H4a–d |

**主结论指标**：预测 → test \(\text{MSE}_{1d}\) / MAE / DA；交易 → test 累计 \(r^{net}\)、Sharpe、MDD、换手。  
**创新支撑指标**：MUR、FAR、事件日 vs 非事件日 \(\Delta\)MSE、Routing Heatmap（regime × event）。

---

## 10. 工程目录规划

```
experiments/
  config/
    default.yaml          # L, λ, 路径, 特征列
    baselines.yaml
  data/
    dataset.py            # EpisodeDataset
    collate.py
  models/
    perception.py
    memory.py
    planner.py
    imtsa.py              # 组装
  tools/
    registry.py
    patchtst_tool.py
    timesfm_tool.py
    ...
  agents/
    orchestrator.py
    reflector.py
  train.py
  eval_forecast.py
  eval_trading.py
  ablate.py
results/
  {run_id}/
    config.yaml
    metrics.json
    predictions.parquet
```

与现有 `utils/`、`scripts/build_datasets.py` 的关系：**L0 已就绪**，实验代码只读 `processed/` 与 `metadata/splits.json`。

---

## 11. 关键设计决策（ADR 摘要）

| 决策 | 选项 | 选择 | 理由 |
|------|------|------|------|
| Agent vs 端到端 | 纯 PatchTST+concat | **Agent 编排** | 稀疏文本、多工具、可解释是论文贡献 |
| 文本 | 全量微调 LLM | **门控 + 32d emb** | 数据稀疏；SEC 已对齐 |
| 决策 | 纯 RL | **CE + \(r^{net}\) 反思** | 标签已有；稳定可复现 |
| Reflector | 每步 LLM | **每 K 日 + val 重加权** | 成本可控 |
| Test 反思 | 在线改权重 | **默认冻结** | 避免 test 泄漏争议 |
| SPY/QQQ | 与普通股同训 B/S/H | **仅 regime / benchmark** | 避免指数交易标签噪声 |

---

## 12. 风险与演进路线

| 阶段 | 能力 | 里程碑 |
|------|------|--------|
| **MVP** | Perception(数值) + Planner(预测) | 跑通 B4 对标 MSE |
| **v0.5** | + 文本门控 + Action 头 | 多模态消融 |
| **v1.0** | + Memory + 工具集成 | IMTSA-Full, RQ1 |
| **v1.1** | + Reflector R1（事件触发 C3） | RQ2–3，H2e |
| **v2.0** | + Semantic memory / 新闻增强 | 扩展实验 |

**已知风险**：文本增益弱 → 突出 Agent **事件筛选**与 **regime 工具路由**；LLM 成本 → Reflector 仅 val 子集。

---

## 13. 论文叙事线（与实现对齐）

1. **问题（§2.1 SEMF）**：金融日频中 SEC 披露 **极度稀疏**，静态多模态融合易产生 False Fusion。  
2. **方法（§2.2–2.5）**：IMTSA-Agent = Abstention + Co-Routing + Event-Triggered Reflection。  
3. **数据**：32+15 标的、严格时间切分、~1.5% 事件率（诚实报告）。  
4. **实验（§3）**：RQ1–4 与 H1–H4、探针 P1–P2 一一验证。  
5. **结论**：增益集中在 **事件日** 与 **特定 regime**；「何时读公告」比「始终读公告」更重要。

---

## 14. 下一步实现清单

- [ ] `experiments/data/dataset.py`：按 §8.2 契约
- [ ] `experiments/eval_faithfulness.py`：H3a–b，输出 FAR
- [ ] 探针 P1–P2：事件日分层 + Hard-Concat 对照  
- [ ] `experiments/models/perception.py`：\(\phi_p,\phi_n\)，门控  
- [ ] `experiments/train.py`：S1→S3 阶段训练  
- [ ] `experiments/tools/registry.py` + PatchTST / LightGBM  
- [ ] `experiments/eval_*.py`：RQ1–4 自动出表  
- [ ] `experiments/agents/reflector.py`：R0→R1  

相关文档：[EXPERIMENT_DATA_GUIDE.md](./EXPERIMENT_DATA_GUIDE.md) · [LITERATURE_AND_EXPERIMENT_PLAN.md](./LITERATURE_AND_EXPERIMENT_PLAN.md)
