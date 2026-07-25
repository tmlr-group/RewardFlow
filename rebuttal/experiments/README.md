# RewardFlow NeurIPS 2026 Rebuttal 实验管理清单

> 用途：作为 rebuttal 实验的单一推进看板，持续记录状态、负责人、运行来源、结果和 reviewer 覆盖情况。  
> 当前日期：2026-07-24（HKT）  
> Rebuttal 截止：2026-07-28 19:59（HKT）  
> 建议新证据截止：2026-07-27 12:00（HKT）  
> 可执行技术规格以各 reviewer 目录中的 `instruction_*.md` 为准；`../experiment_execution_plan.md`
> 含早期 topology-ablation 设计，仅保留为规划历史，不得作为启动指令。  
> Reviewer 问题与写作策略见：`../response_matrix.md`、`../rebuttal.md`

## 实验目录规范

所有 reviewer-facing 实验按以下目录管理：

```text
experiments/{审稿人ID}_{回复编号}/
```

例如：

```text
experiments/JQtu_W4_Q5/
```

目录内文件命名：

```text
instruction_{实验描述}.md
result_{实验描述}.md
diagnostics_{实验描述}.json
handoff_{实验描述}.md
```

管理规则：

- `instruction_*.md`：冻结实验问题、变量、实现边界、测试、运行协议和验收标准。
- `result_*.md`：只写已完成或明确失败的运行结果、provenance、逐 inference-seed 数值和结论边界。
- `diagnostics_*`：保存小型、可审计的结构化统计；大日志和 checkpoint 只记录绝对路径及 checksum。
- `handoff_*.md`：记录远端 handoff bundle 路径、checksum 和导入状态。
- 同一实验的 instruction 与 result 必须放在同一 reviewer 目录。
- 一个实验同时回答多个 reviewer 时，以提出该实验要求的主 reviewer 为目录，其他 reviewer 在总看板和 result 中交叉引用。
- 禁止把未验证结果写入 `result_*.md` 后直接用于 rebuttal；仍需通过本文件的数字准入检查。

远端代码仓库中的 rebuttal 启动脚本统一使用：

```text
exp/neurips_2026_rebuttal/{审稿人ID}/{问题编号}_{实验描述}.sh
```

例如：

```text
exp/neurips_2026_rebuttal/JQtu/W4_Q5_gigpo_matched_preprocessing.sh
```

## 0. 使用规则

### 状态定义

- `NOT STARTED`：尚未开始。
- `SPEC READY`：实验定义已冻结，可以实现。
- `IMPLEMENTING`：正在实现或补测试。
- `SMOKE RUNNING`：正在运行小规模 smoke test。
- `FORMAL RUNNING`：正式实验运行中。
- `ANALYZING`：运行结束，正在核对日志和结果。
- `VERIFIED`：通过本文件的验收门，可作为 rebuttal 新证据。
- `BLOCKED`：存在明确阻塞，必须填写阻塞原因和下一动作。
- `DROPPED`：经决策不再执行，必须说明原因。

### 证据类别

- `SUBMISSION`：投稿 PDF 中已经报告的有效结果。
- `NEW VERIFIED`：新 rebuttal 实验，且已通过完整验收。
- `DIAGNOSTIC ONLY`：只用于理解实现或失败原因，不用于任务性能结论。
- `EXCLUDED`：配置、实现、来源或比较不可靠，禁止进入 rebuttal。

### 非协商规则

- [ ] 投稿 PDF 中的实验结果可以使用，不因最近的错误实验而失效。
- [ ] 最近配置或实现有误的 runs 全部标为 `EXCLUDED`。
- [ ] 新结果缺少 commit、resolved config、seed、run ID、日志或 checkpoint 时，不得进入 `rebuttal.md`。
- [ ] 每个 arm 只训练一次；所有 arm 使用同一个固定 training seed。
- [ ] 每个 checkpoint 使用同一组 multi-seed inference 评估。
- [ ] 必须分开记录 training seed 与 inference seeds；推理 seed 方差不得写成训练 seed 方差。
- [ ] 不上传新 figure；新增证据只整理为紧凑表格或文字统计。
- [ ] Full RewardFlow 投稿基线默认不重跑。
- [ ] Table 14 只能称为 protocol/budget-matched GiGPO，不能称为 topology-matched 或 preprocessing-matched。
- [ ] 不在 NeurIPS rebuttal 中使用 ICML Pick2 aliasing 诊断。
- [ ] 默认 RewardFlow 路径必须保持不变。
- [ ] `envs.state_preprocess(...)` 每个 rollout batch 只调用一次。

---

## 1. Reviewer 问题编号

| ID | 来源 | 问题 | 必须用新实验回答？ |
|---|---|---|---:|
| R1 | JQtu W1/Q1；AC | 相对 PBRS、reward machines、trajectory propagation 的新颖性边界 | 否，文字澄清 |
| R2 | JQtu W2/Q6；gegM W2；AC | state representation/equivalence 的鲁棒性与新领域可迁移性 | 是，E2/E3/E12 + E13 |
| R3 | JQtu Q2；AC | false merge / false split 敏感性 | 是，E2/E3 |
| R4 | JQtu W4/Q5；AC | component attribution / 与 GiGPO 的公平比较 | 是，E1 + 方法差异表 |
| R5 | JQtu W3/Q4；AC | 缺少直接 agentic PRM / step-level baseline | 条件性，优先文字矩阵 |
| R6 | JQtu Q3 | shortest-hop、success probability、frequency、soft propagation | 否，投稿已有 Table 10/13 |
| R7 | gegM W3；CXkL W2/Q2；AC | stochastic、partial observation、irreversibility、open-ended setting | 否，收窄理论 + 现有证据 |
| R8 | gegM W1；AC | 数学符号和定义不清楚 | 否，逐项解释 notation + revision 承诺 |
| R9 | CXkL W3；AC | 实现细节和复现性不足 | 验证为主，E5/E9 |
| R10 | CXkL limitations；AC | poor exploration、no-success group 和失败模式 | 文字澄清 + 现有 rollout-budget 证据 E8 |
| R11 | gegM W3；AC | DeepResearch 增益较小，开放环境图质量存疑 | 现有证据 + 可选离线诊断 |

### “下一步做什么”的固定汇报格式

后续每次决定下一项实验时，必须依次给出：

1. Reviewer 的原始问题或原始 concern。
2. 当前投稿证据为什么没有完全回答。
3. 拟做实验改变什么、保持什么不变。
4. 该实验能够支持的 reviewer-facing claim。
5. 优先级、GPU、运行时长和启动条件。

不得只给实验名或配置项而不说明其 reviewer 目标。

### E1 GiGPO matched preprocessing 对应的原始问题

**Reviewer JQtu，component attribution concern：**

> RewardFlow differs from GiGPO in state normalization, invalid-action filtering, graph construction,
> BFS propagation, action-level reward shaping, and trajectory-level advantage integration; the current
> ablations do not isolate the effect of cross-trajectory graph topology.

**Reviewer JQtu Q5：**

> Can the authors add ablations that isolate the topology component, such as trajectory-only propagation
> or GiGPO with the same preprocessing and invalid-action filtering?

**Meta-review / AC 汇总：**

> Missing items include topology-isolating ablations, and the current comparison changes several
> components simultaneously.

当前执行方案不实现 `graph_scope=trajectory`。GiGPO 本身已经跨轨迹 merge repeated states，并有
step-level relative advantage 与 trajectory-level advantage integration；trajectory-only 会破坏
RewardFlow 所需的跨轨迹 state grouping，不能作为干净的 step-level estimator 对照。

E1 因此采用 reviewer 同时建议的 `GiGPO with the same preprocessing and invalid-action filtering`：
在投稿 GiGPO 的原始训练路径上，只加入 RewardFlow 的 state normalization 与 invalid-action
filtering，不加入 RewardFlow graph、BFS/min-distance potential 或 dense shaping。该结果估计
preprocessing/filtering 的联合影响；matched GiGPO 与 Full RewardFlow 的剩余差距只表述为
RewardFlow graph-based estimator 整体相关的 residual difference，不声称单独识别 topology 或
BFS 的因果贡献。

---

## 2. 总体实验看板

| ID | 实验/证据任务 | 优先级 | 回答问题 | 当前状态 | Owner | 依赖 | Reviewer-facing 产物 |
|---|---|---:|---|---|---|---|---|
| E0 | 投稿 Full RewardFlow 基线溯源 | P0 | R4、R9 | NOT STARTED | Xiao | 无 | 基线数值与 provenance |
| E1 | GiGPO + matched state normalization / invalid-action filtering | P0 | R4 | SPEC READY | TBD | E0 + 投稿 GiGPO provenance | 单次训练 + 多-seed推理表 |
| E2 | False-merge sensitivity：offline + 10% formal | P0 | R2、R3、R11 | SPEC READY | TBD | corruption helper | reward-noise + task table |
| E3 | False-split sensitivity：offline mandatory, formal conditional | P1 | R2、R3、R11 | SPEC READY | TBD | corruption helper | reward-noise table |
| E4 | No-success 共同探索前提澄清（原实验方案） | — | R8、R10 | DROPPED | Xiao | — | 只做文字澄清，不做无区分度实验 |
| E5 | Submitted-environment state-equivalence facts | P1 | CXkL Q1、R9 | NOT STARTED | Xiao | 实际代码 | WebShop/DeepResearch 等实现事实总表 |
| E6 | DeepResearch threshold/graph 证据整理 | P1 | R2、R7、R11 | NOT STARTED | Xiao | 投稿日志/PDF | 紧凑统计 |
| E7 | Shortest-hop 替代传播证据整理 | P1 | R6、R7 | NOT STARTED | Xiao | 投稿 PDF | Table 10/13 数值 |
| E8 | Poor-exploration/rollout-budget 证据整理 | P1 | R10、R11 | NOT STARTED | Xiao | 投稿 PDF | Table 12 数值 |
| E9 | Default-path 与复现性 regression | P0 | R9 | NOT STARTED | TBD | 代码实现 | regression + provenance |
| E10 | Occurrence/no-merge graph（早期方案） | — | R3、R4 | DROPPED | — | — | 不执行；避免破坏核心 estimator 后产生不可解释对照 |
| E11a | AgentPRM-PRM matched ALFWorld policy training | P1 | R5 | SPEC READY | TBD | 公开 PRM + 原 PRM-table pipeline | 150-step task-performance row |
| E11b | Web-Shepherd-PRM matched WebShop policy training | P1 | R5 | SPEC READY | TBD | 公开 PRM + 原 PRM-table pipeline | 150-step task-performance row |
| E12 | DeepResearch controlled additional merge/split analysis | P1 | R2、R3、R7、R11 | SPEC READY | TBD | 投稿 rollout/clustering provenance | 固定 rollout 的 graph/reward/advantage noise table |
| E13 | AlphaApollo Math-TIR + general-LLM state normalization | P1 | R2、R7、R11 | SPEC READY WITH MODEL GATE | TBD | 当前 A800 P0 jobs 完成 + normalizer model/deployment frozen | GRPO/Raw/LLMNorm matched table |

### P0 完成标准

- [ ] E0 投稿基线 provenance 已登记。
- [ ] E1 一个正式训练 run 和 multi-seed inference 全部 `VERIFIED`。
- [ ] E2/E3 完成 5%、10%、20% paired offline reward/advantage diagnostics。
- [ ] E2 完成一个 false-merge 10% 正式训练 run 和同协议 multi-seed inference。
- [ ] E3 false-split 10% 正式训练仅在时间允许时执行。
- [ ] R10 已明确写成 RewardFlow/GRPO/GiGPO 共同的 sparse-reward exploration limitation。
- [ ] E9 默认路径无回归，所有正式 runs provenance 完整。

### GPU 并行队列（6 GPUs；当前包含单卡 baseline jobs）

可用资源：

- A800：RewardFlow 使用 GPU `2,3,6,7`，组成 `2,3` 和 `6,7` 两组。
- A800 GPU `4,5` 保留给 CoLe，RewardFlow 实验不得占用。
- h20-v2：GPU 0、1，可组成一组。

硬件分工原则：

- E11a AgentPRM-PRM 优先尝试 h20-v2 GPU 0 单卡训练。
- E11b Web-Shepherd-PRM 优先尝试 h20-v2 GPU 1 单卡训练，与 E11a 并行。
- 若任一 submitted PRM-baseline 配置无法单卡容纳，必须先报告实测显存，再把两组改为
  h20-v2 GPU 0,1 双卡顺序运行；不得静默抢卡或改变模型/训练协议。
- E1 当前执行版本为 GiGPO matched preprocessing，使用 A800 GPU 6,7。
- E2/E3 false-merge/false-split 在 A800 GPU 2,3 上顺序完成，并使用同一个 final commit。
- 每个训练 checkpoint 均使用相同的 multi-seed inference protocol。
- 投稿 Full RewardFlow 和 GiGPO 不占 GPU。
- 离线 diagnostics、E5–E9 证据整理优先使用 CPU。

| 阶段 | A800 GPU 2,3 | A800 GPU 6,7 | h20-v2 GPU 0,1 |
|---:|---|---|---|
| 0 | E2/E3 CPU tests 与 E2 smoke | GiGPO matched-preprocessing smoke/implementation | GPU0 AgentPRM-PRM；GPU1 Web-Shepherd-PRM smoke |
| 1 | E2 false-merge 10% formal/analysis | GiGPO matched-preprocessing formal training | 两个单卡 150-step formal；若 OOM 则双卡顺序运行 |
| 2 | E2 multi-seed inference | GiGPO multi-seed inference | 两个 checkpoint 的 inference seeds 0/1/2 |
| 3 | E3 false-split 10% 条件性正式训练 | rerun reserve / free | rerun reserve / free |

启动约束：

- [ ] RewardFlow E9 default regression 是 RewardFlow 训练类正式 run 的前置条件；不阻塞隔离的官方 checkpoint evaluation。
- [ ] E11a/E11b 必须各自固定官方 repository/model/dataset revision，且不得共享可写环境。
- [ ] E11a/E11b 必须复用原文 PRM table 的 downstream policy-training protocol，只替换 PRM scorer。
- [ ] 结果命名为 `AgentPRM-PRM` / `Web-Shepherd-PRM`，不得称为完整 AgentPRM/Web-Shepherd 方法复现。
- [ ] E12 只使用固定 DeepResearch rollouts；不得重训、改变 baseline \(\tau\)，或把 injected
  label corruption 称为真实语义错误。
- [ ] E13 以 AlphaApollo `run_rl_informal_math_tool.sh` 为 protocol anchor；A800 `2,3,6,7`
  只在当前 P0 jobs 完成后使用，`4,5` 继续保留给 CoLe。
- [ ] E13 formal LLMNorm 在 normalizer model/revision/precision/prompt/schema 未冻结前 hard stop；
  不得静默量化、换模型或把 normalizer 写成 PRM。
- [ ] E1 必须先恢复产生投稿 GiGPO `75.2 ± 1.6` 的准确 launcher/config/run/commit；不得从
  RewardFlow launcher 推断 GiGPO 训练配置。
- [ ] E2/E3 corruption 只变换 normalized-state equivalence labels，不得重写 topology builder。
- [ ] 第三组 GPU 不用于重复跑 Full RewardFlow 或 GiGPO。

---

## 3. E0 — 投稿 Full RewardFlow 基线溯源

**优先级：P0**  
**回答：R4、R9**  
**训练：不重跑**

### 已知投稿结果

| Setting | Method | Result | Evaluation seeds | Evidence |
|---|---|---:|---:|---|
| ALFWorld, Qwen2.5-3B, 150 steps | GiGPO | 75.2 ± 1.6 | inference seeds 0,1,2 | SUBMISSION, Table 14 |
| ALFWorld, Qwen2.5-3B, 150 steps | RewardFlow | 82.8 ± 0.7 | inference seeds 0,1,2 | SUBMISSION, Table 14；E1/E2/E3 matched reference |

### 待办

- [ ] 确认论文中的准确 table/section 引用。
- [x] 原始 training seed：`0`。
- [x] Multi-seed inference：`0,1,2`。
- [x] ALFWorld/WebShop 使用 step-150 checkpoint；Sokoban 使用 step-200 checkpoint。
- [ ] 恢复训练 run ID、推理 run IDs 和 checkpoint 路径。
- [ ] 恢复训练使用的 commit。
- [ ] 保存或恢复 resolved config。
- [ ] 冻结 validation/checkpoint-selection rule。
- [ ] 确认 prompts、data split、decoding 和 rollout budget。
- [ ] 将最近错误 runs 单独登记为 `EXCLUDED`。

### 基线 provenance

| Field | Value |
|---|---|
| Repository | `ShawFeng99/RewardFlow` |
| Branch | `latest` |
| Inspected base commit | `78a3d90667b8d06715bd26bd321cc77c50a853da` |
| Submitted training seed | `0` |
| Submitted inference seeds | `0,1,2` |
| Submitted run IDs | TBD |
| Checkpoints | ALFWorld/WebShop：step 150；Sokoban：step 200 |
| Validation rule | 固定对应 benchmark checkpoint 后进行 seeds 0,1,2 inference |
| ALFWorld reference launcher | `examples/rewardflow_trainer/run_alfworld_rewardflow_3B.sh` |
| Repository/ref | `ShawFeng99/RewardFlow-Dev@latest` |
| Config source | reference launcher + resolved config，待归档 |

### 验收

- [ ] E1 matched GiGPO 与投稿 GiGPO 使用同一训练/评估协议；E2/E3 若引用投稿 Full
  RewardFlow，则先通过 instruction 中的 default-path 与 provenance gate。
- [ ] 无法恢复的字段已经在 rebuttal 内部记录风险。
- [ ] 没有为了“补齐基线”而启动新的 Full RewardFlow 训练。

---

## 4. E1 — GiGPO matched RewardFlow preprocessing

**优先级：P0，最高实验优先级**  
**回答：R4**  
**执行规格：`JQtu_W4_Q5/instruction_gigpo_matched_preprocessing.md`**

### 实验变量与边界

- [ ] 从产生投稿 Table 14 GiGPO `75.2 ± 1.6` 的准确 launcher/config/run/commit 开始。
- [ ] 保持 GiGPO rollout、prompt、optimizer、episode advantage、训练与评估协议不变。
- [ ] 只给 GiGPO anchor-state grouping 加入 RewardFlow state normalization。
- [ ] 只在 GiGPO micro/step-advantage grouping 中加入 RewardFlow invalid/no-op filtering。
- [ ] 被排除 step 的 micro advantage 显式为 `0`；episode advantage 与 token mask 保留。
- [ ] 不加入 RewardFlow graph、跨路径组合、BFS/PPR、potential 或 dense shaping。
- [ ] 若无法恢复投稿 GiGPO provenance，正式训练 hard stop；不得用 RewardFlow launcher 推断。

### 运行协议

| Stage | Training seed | Inference seeds | GPU | Steps/checkpoint | Status |
|---|---:|---|---|---|---|
| Five-step smoke | 0 | — | A800 6,7 | 5 | NOT STARTED |
| Formal training | 0 | 0,1,2 after training | A800 6,7 | 150 / step 150 | NOT STARTED |

### 结果汇总

| Method | RewardFlow normalization/filtering | RewardFlow graph estimator | Training runs | Inference seeds | Success rate |
|---|---:|---:|---:|---|---:|
| Submitted GiGPO | No | No | 1 | 0,1,2 | 75.2 ± 1.6 |
| GiGPO + matched preprocessing | Yes | No | 1 | 0,1,2 | TBD |
| Submitted RewardFlow | Yes | Yes | 1 | 0,1,2 | 82.8 ± 0.7 |

`±` 必须明确为 inference-seed variation。第一段差值只称 normalization/filtering 的 observed
combined effect；第二段只称与 RewardFlow graph-based estimator 整体相关的 residual difference，
不得称为 topology、graph construction 或 BFS 的独立因果效应。

### 验收

- [ ] Default regression 与 canonical/distinct-state grouping tests 通过。
- [ ] Invalid step、single-preprocess-call、projection/mask parity tests 通过。
- [ ] 明确验证 RewardFlow graph/BFS path 未被调用。
- [ ] Smoke 后才启动一个 training-seed-0 formal run。
- [ ] step-150 checkpoint 的 inference seeds `0,1,2` 全部完成。
- [ ] resolved config diff 与 provenance 完整，结果标记为 `NEW VERIFIED`。

---

## 5. E2 — False-merge sensitivity

**优先级：P0**  
**回答：R2、R3、R11**  
**目的：量化不同真实状态被错误合并时，图结构、reward signal 和任务表现的变化。**

### 实验约束

- [ ] 只修改 per-occurrence equivalence labels。
- [ ] 不修改 raw/normalized observations。
- [ ] 不修改 actions、trajectory rewards 或 success labels。
- [ ] 不跨 prompt/UID 合并。
- [ ] positive terminal success classes 不参与合并。
- [ ] 使用本地 `numpy.random.Generator(PCG64(seed))`。
- [ ] class ordering 使用稳定 serialization/digest，不使用 Python `hash()`。

### 离线诊断

| Rate | Rollout source | Corruption seed | Status | Realized rate | Nodes | Edges | Reachable % | Nonzero reward % | Notes |
|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| 0% | TBD | TBD | NOT STARTED | TBD | TBD | TBD | TBD | TBD | |
| 5% | TBD | TBD | NOT STARTED | TBD | TBD | TBD | TBD | TBD | |
| 10% | TBD | TBD | NOT STARTED | TBD | TBD | TBD | TBD | TBD | |
| 20% | TBD | TBD | NOT STARTED | TBD | TBD | TBD | TBD | TBD | |

### Formal training and inference

| Training run ID | Commit | Training seed | Corruption seed | Rate | GPU | Status | Checkpoint |
|---|---|---:|---:|---:|---|---|---|
| TBD | TBD | 0 | TBD | 10% | A800 2,3 | NOT STARTED | step 150 |

| Training run ID | Inference seed list | Status | Mean ± std across inference seeds | Artifact path |
|---|---|---|---:|---|
| TBD | 0,1,2 | NOT STARTED | TBD | TBD |

### 必须记录的 diagnostics

- [ ] requested/realized rate。
- [ ] eligible class count。
- [ ] affected class count。
- [ ] node/edge count。
- [ ] success-node count。
- [ ] reachable-node fraction。
- [ ] nonzero shaped-reward fraction。
- [ ] mean absolute shaped reward。

### 验收

- [ ] `none, rate=0` 精确匹配默认 grouping。
- [ ] 同 seed 输出完全一致。
- [ ] 不同 corruption seed 在足够大 fixture 上改变选择。
- [ ] 无跨 prompt/UID 合并。
- [ ] success terminal 未被错误合并。
- [ ] aggregate node count 随 rate 增加整体非增。
- [ ] 无 NaN、projection 缺失或 success-label leakage。
- [ ] mean ± std 只来自明确记录的 multi-seed inference，不解释为 training-seed robustness。

---

## 6. E3 — False-split sensitivity

**优先级：P0**  
**回答：R2、R3、R11**  
**目的：量化等价状态被错误拆分时，跨轨迹状态复用和 reward propagation 的退化。**

### 实验约束

- [ ] 只修改 per-occurrence equivalence labels。
- [ ] 只从至少出现两次的非终止 class 中选择 occurrence。
- [ ] 被选 occurrence 变为 singleton label。
- [ ] 不跨 prompt/UID。
- [ ] 不修改 raw/normalized state、action、reward 或 trajectory。
- [ ] 使用与 E2 相同的 RNG 和稳定排序规则。

### 离线诊断

| Rate | Rollout source | Corruption seed | Status | Realized rate | Nodes | Edges | Reachable % | Nonzero reward % | Notes |
|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| 0% | TBD | TBD | NOT STARTED | TBD | TBD | TBD | TBD | TBD | |
| 5% | TBD | TBD | NOT STARTED | TBD | TBD | TBD | TBD | TBD | |
| 10% | TBD | TBD | NOT STARTED | TBD | TBD | TBD | TBD | TBD | |
| 20% | TBD | TBD | NOT STARTED | TBD | TBD | TBD | TBD | TBD | |

### Formal training and inference

| Training run ID | Commit | Training seed | Corruption seed | Rate | GPU | Status | Checkpoint |
|---|---|---:|---:|---:|---|---|---|
| TBD | TBD | 0 | TBD | 10% | A800 2,3 | NOT STARTED | step 150 |

| Training run ID | Inference seed list | Status | Mean ± std across inference seeds | Artifact path |
|---|---|---|---:|---|
| TBD | 0,1,2 | NOT STARTED | TBD | TBD |

### 验收

- [ ] 只拆分 repeated nonterminal classes。
- [ ] 同 seed 输出完全一致。
- [ ] aggregate node count 随 rate 增加整体非减。
- [ ] repeated-state sharing 随 rate 增加整体下降。
- [ ] raw state/action/reward 对象保持不变。
- [ ] 无 NaN 或 projection 缺失。
- [ ] E2/E3 使用同一 shared infrastructure 和比较协议。

### E2/E3 Reviewer-facing 汇总

| Equivalence condition | Rate | Training runs | Inference seeds | Nodes/edges | Reachable states | Dense rewards | Success rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| No corruption | 0% | 1 | 0,1,2 | TBD | TBD | TBD | 82.8 ± 0.7 |
| False merge | 10% | 1 | 0,1,2 | TBD | TBD | TBD | TBD |
| False split | 10% | 1 | 0,1,2 | TBD | TBD | TBD | TBD |

---

## 7. E4 — No-success 专门实验（DROPPED）

不执行专门实验。没有任何 successful/reward-bearing trajectory 时，RewardFlow 没有 success
signal 可沿 graph 分配；GRPO 和 GiGPO 同样没有 reward variation 可用于相对优势学习。这是共同的
sparse-reward exploration 前提，不是能够区分方法的实验轴。

Reviewer-facing 回复只需：

- 明确 RewardFlow 至少需要一条 observed reward-bearing path；
- 引用 Table 12 的 rollout-budget 证据；
- 将 no-success 写成 RewardFlow、GRPO、GiGPO 共享的 exploration limitation；
- 不声称 graph 能在完全没有 reward signal 时创造监督。
- [ ] episode reward、trajectory length、step/token masks 不被改变。
- [ ] reviewer 回复中准确说明退化到的学习信号。

---

## 8. E5 — Submitted-environment state-equivalence 实现事实

**优先级：P1**  
**回答：CXkL Q1、R9**  
**训练：不需要，必须从实际代码核对。**

| Environment | Raw state input | State key/equivalence | Invalid transition rule | Tunable parameter | Fallback | Verified |
|---|---|---|---|---|---|---:|
| ALFWorld | TBD | observation + object-state properties | 删除 “Nothing happens”等 invalid states | TBD | TBD | [ ] |
| WebShop | TBD | 必须从实现核对 | 核对 self-loop/invalid behavior | TBD | TBD | [ ] |
| Sokoban | TBD | structured board exact equality | self-loop 由图传播自然处理或按实现核对 | 无/待核对 | exact state | [ ] |
| DeepResearch | TBD | embedding cosine clustering | 待核对 | threshold=0.9 | raw/cluster representative | [ ] |

### 每个环境的确定性样例

- [ ] 一个“应合并”的 state pair。
- [ ] 一个“不应合并”的 state pair。
- [ ] 一个 invalid/self-loop transition。
- [ ] preprocessing 前后 state key。
- [ ] 明确 equivalence 与 invalid-action filtering 是两个独立接口。

本项只披露投稿环境的实际实现，不统计代码行数、开发时间或主观“工程量”。JQtu Q6 的
新领域可迁移性由 E13 Math-TIR + frozen general-LLM normalizer 直接回答。

---

## 9. E6–E8 — 投稿已有证据整理

### E6 DeepResearch

**回答：R2、R7、R11**

- [ ] Table 2：恢复 3B/7B、ID/OOD 的准确结果。
- [ ] Figure 10：恢复 cosine threshold sensitivity 数值。
- [ ] Table 8：恢复 graph node/edge 规模。
- [ ] Figure 11：恢复 per-step overhead。
- [ ] 明确 DeepResearch 是 empirical evidence，不是 stochastic guarantee。
- [ ] 不回避其增益小于结构化环境。
- [ ] 若已有 rollouts，复用 E2/E3 做离线 corruption diagnostics。

### E7 Shortest-hop 与替代传播

**回答：R6、R7**

- [ ] Table 10：恢复 minimum-distance vs mean-distance 的准确数值。
- [ ] Table 13：核对 ALFWorld BFS 65.6 vs PPR 52.3。
- [ ] Table 13：核对 Sokoban BFS 49.2 vs PPR 35.2。
- [ ] 将 PPR 描述为已经测试的 soft propagation alternative。
- [ ] 明确 success-probability 和 transition-frequency 未测试。
- [ ] 不声称 shortest-hop 在 stochastic setting 普遍最优。

### E8 Poor exploration / rollout budget

**回答：R10、R11**

- [ ] Table 12：核对 4/6/8 rollouts 的完整数值。
- [ ] 核对对应 graph nodes/edges。
- [ ] 明确低 rollout 是 limited-sampling evidence。
- [ ] 明确 topology propagation 需要至少一条 observed success path。
- [ ] 将 no-success 写成 RewardFlow/GRPO/GiGPO 共同的 sparse-reward exploration limitation。

---

## 10. E9 — Default-path 与复现性 regression

**优先级：P0**  
**回答：R9**

### Regression checklist

- [ ] 默认 flags 与原 RewardFlow path 完全一致。
- [ ] 默认 step rewards 精确或数值容差内一致。
- [ ] preprocessing 只调用一次。
- [ ] normalized observations 一致。
- [ ] pruning 前后 transition/node/edge 一致。
- [ ] node potential 到 trajectory step 的 projection 一致。
- [ ] step reward 数量、顺序和 masks 一致。
- [ ] step-to-token reward mapping 一致。
- [ ] episode/action advantage weights 和 normalization 一致。
- [ ] all-failure 和 single-action groups 有限。
- [ ] 不激活或修复无关 dormant flags。

### 正式 run 必备 artifacts

- [ ] `manifest.json`
- [ ] `command.sh`
- [ ] `resolved_config.yaml`
- [ ] `git_status.txt`
- [ ] `train.log`
- [ ] `metrics.jsonl` 或 W&B export
- [ ] `graph_stats.jsonl`
- [ ] `checkpoint_pointer.txt`
- [ ] `result_summary.json`

---

## 11. P2/P3 条件性实验

### E10 Occurrence/no-merge graph

**状态：DROPPED。**

该早期方案会同时移除跨轨迹与轨迹内 repeated-state sharing，并改变 RewardFlow 核心
step-level estimator，无法形成干净的 component attribution。当前不实现、不 smoke、不训练；
A800 `6,7` 专用于 E1 GiGPO matched preprocessing。

### E11a/E11b Public agentic-PRM evaluations

**优先级：P1；两张 h20-v2 单卡并行。**

- [x] AgentPRM 存在官方代码、公开 ALFWorld policy 和 PRM checkpoint。
- [x] Web-Shepherd 存在官方代码、公开 3B/8B text-only PRM 和 WebRewardBench。
- [ ] E11a 在原 ALFWorld PRM-table pipeline 中训练 AgentPRM-PRM arm。
- [ ] E11b 在原 WebShop PRM-table pipeline 中训练 Web-Shepherd-PRM arm。
- [ ] 两组训练 seed `0`、150 steps、checkpoint 150、inference seeds `0,1,2`。
- [ ] 两组仅 downstream policy-training protocol matched；PRM 预训练监督来源不同。
- [ ] SPA-RL 无公开 ready checkpoint、iStar 尚未发布代码/权重的状态写入方法矩阵。

详细规格：

- `JQtu_W3_Q4/instruction_agentprm_process_reward_training.md`
- `JQtu_W3_Q4/instruction_webshepherd_process_reward_training.md`

### E12 DeepResearch controlled equivalence-noise analysis

**优先级：P1；只利用投稿协议的固定 logs/rollouts，不重训。**

- [ ] 恢复投稿 rollout、semantic encoder、baseline cluster labels、\(\tau\) 与 terminal contract。
- [ ] 在每个 query/UID 内注入 additional merge/split 5%、10%、20%，corruption seeds 0–4。
- [ ] 固定 trajectories、embeddings、terminal outcomes、propagation 与 advantage estimator。
- [ ] 报告 node/edge、reachable fraction、dense-reward coverage、reward false-positive 与 advantage
  correlation。
- [ ] 统计单位为 query group；组内先平均 corruption seeds，再跨 query paired bootstrap。
- [ ] 只称 controlled additional merge/split relative to baseline clustering，不称真实语义错误。

详细规格：

- `JQtu_W2_Q2_Q6/instruction_deepresearch_equivalence_noise_offline.md`

### E13 AlphaApollo Math-TIR + general-LLM normalization

**优先级：P1；当前 A800 P0 jobs 完成后启动。**

- [ ] Protocol anchor：AlphaApollo `examples/rl/run_rl_informal_math_tool.sh`。
- [ ] 三个 matched arms：AlphaApollo-GRPO、RewardFlow-Raw、RewardFlow-LLMNorm。
- [ ] Policy：`Qwen/Qwen2.5-3B-Instruct`；train：`MATH-lighteval`；formal eval：
  `MATH-500`、`AIME24`、`AIME25`、`AIME26`。
- [ ] Train batch/group size `8/8`，max environment steps `4`，history `4`，Python timeout `30s`。
- [ ] Training seed `0`；formal eval 只用 inference seed `0`；每题独立采样 8 条。
- [ ] 每个完整测试集分别报告 `mean@8`、`pass@8`、`maj@8`，不报 inference-seed
  mean/std；8 条采样不能当成 seed，也不以跨数据集平均替代逐数据集结果。
- [ ] 冻结四个数据集的 revision/split/schema/checksum，以及 answer checker、sampling-seed
  derivation 和 `maj@8` tie/invalid-answer 规则。
- [ ] LLM normalizer 不得读取答案、terminal reward、future state 或 rollout outcome。
- [ ] Math-TIR 只支持 open-ended tool-state/normalization claim，不支持 stochastic-transition claim。

详细规格：

- `gegM_W2_W3/instruction_math_tir_llm_state_normalization.md`

---

## 12. Run 启动门

每个正式 run 启动前逐项确认：

- [ ] 实验规格已经冻结。
- [ ] 当前 repository clean。
- [ ] commit 已记录。
- [ ] 所有相关 tests 通过。
- [ ] 五步 smoke 通过。
- [ ] output directory 不存在且不会覆盖旧结果。
- [ ] `trainer.resume_mode=disable`。
- [ ] resolved config diff 只包含允许的 arm differences。
- [ ] paired arms 的 initial checkpoint checksum 一致。
- [ ] 所有 seed fields 已显式设置并记录。
- [ ] GPU IDs 和硬件型号已记录。
- [ ] ETA 早于新证据截止。
- [ ] 不是最近已知错误配置的延续 run。

### 停止条件

- [ ] 调试超过 30 分钟且没有明确的一处修复时，停止并记录。
- [ ] 需要修改 normalization、pruning、rollout collection 或 advantage logic 时，停止 E1。
- [ ] paired arms 无法使用相同协议时，停止正式比较。
- [ ] ETA 晚于证据截止时，降级为 diagnostic only。
- [ ] provenance 无法恢复时，结果标为 `EXCLUDED`。

---

## 13. Run 总账

| Run ID | Experiment | Evidence class | Commit | Seed | Machine/GPU | Config path | Checkpoint | Status | Result | Notes |
|---|---|---|---|---:|---|---|---|---|---:|---|
| TBD | E1 GiGPO matched-preprocessing smoke | DIAGNOSTIC ONLY | TBD | 0 | A800 6,7 | TBD | TBD | NOT STARTED | TBD | requires submitted GiGPO provenance |
| TBD | E1 GiGPO matched-preprocessing formal | NEW VERIFIED/TBD | TBD | 0 | A800 6,7 | TBD | step 150 | NOT STARTED | TBD | inference seeds 0,1,2 follow |
| TBD | E2 merge 10% | NEW VERIFIED/TBD | TBD | TBD | A800 2,3 | TBD | TBD | NOT STARTED | TBD | |
| TBD | E3 split 10% | NEW VERIFIED/TBD | TBD | TBD | A800 2,3 | TBD | TBD | NOT STARTED | TBD | |
| TBD | E11a AgentPRM-PRM | NEW VERIFIED/TBD | TBD | 0 | h20-v2 GPU 0 preferred | TBD | step 150 | NOT STARTED | TBD | ALFWorld only |
| TBD | E11b Web-Shepherd-PRM | NEW VERIFIED/TBD | TBD | 0 | h20-v2 GPU 1 preferred | TBD | step 150 | NOT STARTED | TBD | WebShop only |
| TBD | E13 Math-TIR normalizer feasibility | DIAGNOSTIC ONLY | TBD | 0 | A800 2,3 + 6,7 after P0 | TBD | initial policy | NOT STARTED | TBD | normalizer model hard gate |
| TBD | E13 AlphaApollo-GRPO | NEW VERIFIED/TBD | TBD | 0 | A800 one pair | TBD | shared final rule | NOT STARTED | TBD | inference seed 0; full-set @8 |
| TBD | E13 RewardFlow-Raw | NEW VERIFIED/TBD | TBD | 0 | A800 one pair | TBD | shared final rule | NOT STARTED | TBD | matched with GRPO |
| TBD | E13 RewardFlow-LLMNorm | NEW VERIFIED/TBD | TBD | 0 | A800 2,3 policy + 6,7 normalizer | TBD | shared final rule | NOT STARTED | TBD | only after gate |

---

## 14. 阻塞与决策日志

| Date/time | Experiment | Blocker/decision | Impact | Owner | Next action | Deadline | Status |
|---|---|---|---|---|---|---|---|
| TBD | TBD | TBD | TBD | TBD | TBD | TBD | OPEN |

需要明确记录的决策：

- [ ] 是否恢复到投稿的单个 training seed 和完整 inference seed list。
- [ ] DeepResearch corruption 是离线诊断、正式训练，还是明确不做。
- [ ] E2/E3 是否能各完成一次训练和完整 multi-seed inference。
- [ ] E10 是否进入 GPU 队列。
- [x] E11 决策：在原文 PRM table pipeline 中运行两个公开 PRM 的 matched downstream-training arms。

---

## 15. Evidence ledger

### Submission evidence

| Evidence | Source | Claim allowed | Verified |
|---|---|---|---:|
| Full RewardFlow 82.8 ± 0.7 | Table 14 | 150-step ALFWorld 3B matched baseline；inference seeds 0,1,2 | [x] |
| GiGPO 75.2 ± 1.6 | Table 14 | 150-step protocol/budget-matched background comparison | [x] |
| Min vs mean distance | Table 10 | tested propagation-distance design | [ ] |
| BFS vs PPR | Table 13 | tested hard/soft propagation comparison | [ ] |
| Rollout-budget ablation | Table 12 | limited-sampling evidence | [ ] |
| Normalization/pruning ablation | Table 11 | preprocessing component evidence | [ ] |
| DeepResearch threshold sensitivity | Figure 10 | semantic threshold sensitivity | [ ] |
| Graph size | Table 8 | observed graph scalability | [ ] |
| Runtime breakdown | Figure 11 | observed overhead | [ ] |
| PRM-style comparisons | Figure 7 / App. F.3 | comparison with tested PRM-style methods | [ ] |

### New verified rebuttal evidence

| Evidence | Run IDs | Claim allowed | Verification owner | Verified |
|---|---|---|---|---:|
| E1 GiGPO matched preprocessing | TBD | preprocessing/filtering 的联合影响及 graph-based estimator 的 residual difference | TBD | [ ] |
| E2 false merge | TBD | controlled merge sensitivity | TBD | [ ] |
| E3 false split | TBD | controlled split sensitivity | TBD | [ ] |
| E11a AgentPRM-PRM | TBD | matched-pipeline ALFWorld process-reward baseline | TBD | [ ] |
| E11b Web-Shepherd-PRM | TBD | matched-pipeline WebShop process-reward baseline | TBD | [ ] |
| E12 DeepResearch equivalence noise | TBD | fixed-rollout graph/reward/advantage sensitivity to controlled additional merges/splits | TBD | [ ] |
| E13 Math-TIR LLM normalization | TBD | open-ended tool-state performance and general-LLM normalization sensitivity | TBD | [ ] |

### Excluded evidence

| Run/evidence | Exclusion reason | Must not claim |
|---|---|---|
| Recent misconfigured runs | 配置或实现错误 | 任何性能或鲁棒性结论 |
| ICML Pick2 aliasing diagnostic | 暴露具体 normalization failure，且不属于当前 NeurIPS 证据链 | NeurIPS state-equivalence robustness |
| Incomplete inference seed subsets | 不能形成与投稿协议一致的评估 | mean ± std 或推理稳定性 |

---

## 16. Reviewer 覆盖验收

只有对应行全部满足，才能认为该问题已被正面回答。

| 问题 | 实验证据 | 文字/公式证据 | 完成 |
|---|---|---|---:|
| R1 新颖性边界 | 投稿方法/ablation 证据 | 承认 shaping form 非创新；贡献是 on-policy graph-based potential construction | [ ] |
| R2 state equivalence/新领域迁移 | E2/E3、E6、E12、E13 | 用 Math-TIR 通用 LLM normalizer 回答迁移性，并承认 noisy equivalence limitation | [ ] |
| R3 merge/split 敏感性 | E2/E3、E12 | 清楚定义 corruption 和适用范围 | [ ] |
| R4 component attribution | E0 + E1 | GiGPO/RewardFlow 方法差异表；不声称单独识别 topology/BFS | [ ] |
| R5 agentic PRM baseline | E11a AgentPRM + E11b Web-Shepherd | 监督来源/额外 RM/on-policy/topology/协议差异矩阵 | [ ] |
| R6 shortest-hop alternatives | E7 | 承认未测试 probability/frequency；不声称普遍最优 | [ ] |
| R7 stochastic/open-ended | E6/E7/E12/E13 | theorem 限定 deterministic fully observed；DeepResearch/Math-TIR 为 empirical；不把 Python diversity 写成 stochastic transition | [ ] |
| R8 数学定义 | 无新增实验 | 逐项定义 terminal reward、potential、projection、shaped reward、advantages，并承诺 revision 中澄清 | [ ] |
| R9 实现与复现 | E5/E9 | 汇总 environment contract 和 run provenance | [ ] |
| R10 poor exploration/no success | E8 | 说明至少一条 reward-bearing path 条件及与 GRPO/GiGPO 共享的 limitation | [ ] |
| R11 open-ended graph quality | E6/E12/E13 | 不回避 DeepResearch 较小增益，用 Math-TIR 检验通用 LLM state interface，限制外推范围 | [ ] |

---

## 17. 最终数字准入检查

任何新数字写入 `rebuttal.md` 前：

- [ ] run ID 已知。
- [ ] commit 已知。
- [ ] resolved config 已保存。
- [ ] training、inference 和 corruption seeds 已知且角色分开记录。
- [ ] hardware 和 GPU IDs 已知。
- [ ] checkpoint 已知。
- [ ] validation rule 与 paired arm 一致。
- [ ] metrics 有限。
- [ ] graph diagnostics 与实验语义一致。
- [ ] 完成计划中的全部 inference seeds；每个 arm 只有一个训练 run。
- [ ] mean ± std 明确标注为 inference-seed statistics。
- [ ] 没有使用最近错误 runs。
- [ ] 已由另一位成员或独立检查流程复核。
- [ ] reviewer-facing claim 不超过实验设计能支持的范围。
- [ ] 输出形式是紧凑表格或文字，不是新增文件/figure。

---

## 18. 每日推进记录

### 2026-07-24

- [ ] 冻结 E0 provenance。
- [ ] 确认代码仓库、branch 和 clean base commit。
- [ ] 分配 E1/E2/E3/E11a/E11b/E13 owners。
- [ ] E1 恢复投稿 GiGPO provenance 后开始实现和 CPU tests。
- [ ] E5–E8 开始整理投稿已有证据。

### 2026-07-25

- [ ] E1 CPU tests 全部通过。
- [ ] E1 5-step smoke 通过。
- [ ] 启动 E1 一个正式训练 run；E10 不执行。
- [ ] E2/E3 corruption helper 与单元测试完成。
- [ ] 完成 R10 no-success 共同 exploration limitation 的文字。
- [ ] E11a/E11b scorer contract 与单卡显存 smoke 完成。
- [ ] E13 恢复 AlphaApollo resolved protocol，并冻结 normalizer candidate/deployment。

### 2026-07-26

- [ ] 完成 E1 multi-seed inference。
- [ ] E2/E3 离线 0/5/10/20% diagnostics 完成。
- [ ] E2 merge 10% smoke + formal。
- [ ] E3 split 10% offline analysis；formal 仅在 Stage A/B 验证且时间允许时启动。
- [ ] E11a/E11b 正式训练与 multi-seed inference；若单卡 OOM，按 instruction 双卡顺序运行。
- [ ] 当前 A800 P0 jobs 完成后执行 E13 feasibility；只有 gate 通过且 ETA 合格才启动 formal arms。
- [ ] 中午后原则上不再启动新的长任务。

### 2026-07-27

- [ ] 12:00 HKT 前冻结所有可用新证据。
- [ ] 所有 candidate results 完成 verification。
- [ ] 更新 reviewer-specific tables。
- [ ] 不完整结果降级为 diagnostic 或 excluded。
- [ ] 完成 R1–R11 覆盖验收。

### 2026-07-28

- [ ] 只做文字压缩、数值复核和最终一致性检查。
- [ ] 删除所有 internal drafting notes。
- [ ] 每位 reviewer 回复自包含且少于 10,000 characters。
- [ ] 最终提交前核对无链接、无身份信息、无禁用证据。
