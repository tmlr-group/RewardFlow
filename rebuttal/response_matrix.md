# RewardFlow Rebuttal 回复矩阵

> 来源：`24565_RewardFlow_Topology_Awar.pdf`、`Review_RewardFlow.pdf`  
> 覆盖：Meta-review、Reviewer JQtu、Reviewer gegM、Reviewer CXkL  
> 当前状态：**第一执行优先级**；分诊第一版；截止时间：2026-07-27 23:59 AoE，即香港时间 2026-07-28 19:59  
> Owner：Xiao（默认）；涉及重跑时需补实验执行人  
> 证据边界：**draft 中报告的实验结果有效，可以正常作为 rebuttal 证据。** 最近一轮配置/实现有误的实验不属于 draft 结果，不能混入 rebuttal。任何新 rebuttal 实验仍需单独核对配置、seed、run ID 和结果来源。初始 rebuttal 不允许上传新增文件或图片；新增证据必须整理为紧凑表格或文字统计。
> 调度规则：RewardFlow 始终优先处理；如果下一步依赖补实验、GPU、结果或协作者而暂时无法继续，就立即切换到 CoLe，待阻塞解除后再回到 RewardFlow。

## 1. 总体分诊

| 优先级 | 主题 | AC 是否点名 | 当前覆盖 | 建议处理 |
|---|---|---:|---|---|
| P0 | state normalization / equivalence 的鲁棒性与任务工程量 | 是 | 部分覆盖 | 文字澄清 + 错误注入或匹配消融 |
| P0 | topology 的独立贡献与相对 GiGPO 的归因 | 是 | 未充分覆盖 | clean matched topology-isolating ablation |
| P0 | 数学定义、符号和确定性假设的适用边界 | 是 | 部分覆盖 | 重写定义 + 收窄理论 claim |
| P1 | 新 rebuttal 实验的配置与来源核对 | 间接相关 | draft 结果有效；最近错误实验需排除 | 新结果逐项标明配置、seed 和 run ID |
| P1 | 与 PBRS / reward machines / trajectory propagation 的新颖性边界 | 是 | 附录覆盖较好 | 主文重述，明确不把 potential difference 本身当创新 |
| P1 | agentic PRM / step-level baseline 覆盖 | 是 | 部分覆盖 | 增加直接相关工作对照；可行时补 matched baseline |
| P1 | shortest-hop 选择及替代传播方式 | 是 | 部分覆盖 | 使用已有 mean-distance / PPR 消融；避免泛化到未测方法 |
| P1 | stochastic / open-ended setting 与失败情形 | 是 | 部分覆盖 | 明确适用条件、失败模式和 no-success 行为 |
| P2 | 实现细节与复现性 | 是 | 分散在附录 | 汇总 environment-by-environment contract |

## 2. Reviewer-comment 回复矩阵

| ID | Reviewer / 来源 | 核心质疑 | 严重度 | 稿件中已有证据 | 仍缺什么 | 最小动作 / 验收证据 | 回复方式 | Owner / Waiting on |
|---|---|---|---|---|---|---|---|---|
| RF-REV-01 | JQtu Q1/W1；AC | RewardFlow 与 potential-based reward shaping、reward machines、trajectory propagation 的准确新颖性边界是什么？ | P1 | App. F.1 明确承认 potential difference 形式并非新颖；Table 4 对比 state representation、structure source、task knowledge、LLM action space、per-batch rebuild | 这些澄清主要藏在附录；主文仍容易让人认为 shaping form 是主要创新 | 在摘要、引言和方法开头统一写成：创新在于从 on-policy rollout-induced cross-trajectory state graph 自动构造动态 potential，而不是 `Phi(s')-Phi(s)` 形式本身；列出与 PBRS/RM 的两项可验证差异 | 承认边界 + 主文重写；不需要新实验 | Xiao |
| RF-REV-02 | JQtu W2/Q6；gegM W2；CXkL W1/Q1；AC | 方法依赖 state representation/equivalence，且似乎需要 task-specific canonicalization | P0 | Sec. 3.2；App. E.1/E.2 给出 normalization 与 invalid-action filtering；DeepResearch 使用 embedding aggregation；Fig. 10 有 threshold sensitivity；Table 11 有移除 normalization/pruning 的消融 | 缺少每个环境的输入字段、等价判定、invalid transition contract 的紧凑总表；尚未量化“新环境需要多少工程” | 新增 environment × state key × equivalence rule × invalid-action rule × tunable parameter × fallback 的表；区分通用 pipeline 与环境适配层 | 现有证据 + 复现细节补充 | Xiao；等待修复版实现与测试位置 |
| RF-REV-03 | JQtu Q2；AC | 错误合并不同状态、错误拆分等价状态时有多敏感？ | P0 | Fig. 10 只测试 DeepResearch cosine threshold；Table 11 只测试完全去掉 normalization | 未直接测试 false merge / false split 噪声；threshold stability 不能替代 equivalence-error sensitivity | 在固定修复版上注入分级 merge/split noise；用一张紧凑表报告任务指标、图节点/边数、reachable-state 比例与 reward density；至少 1 个结构化环境 + DeepResearch；同 seeds/budget | 最小补实验 | 实验 Owner `TBD`；clean commit、seeds、prompt split |
| RF-REV-04 | JQtu W4/Q5；AC | 相对 GiGPO 同时改变 preprocessing、filtering、graph、BFS、shaping 和 advantage combination，无法隔离 cross-trajectory topology | P0 | Fig. 8 / Table 6 仅拆 action/trajectory weights；Table 11 拆 normalization/pruning；Table 14 提供 GiGPO-matched training settings，且 draft 结果有效 | 缺少同 preprocessing/invalid filtering 下的 GiGPO、trajectory-only propagation、no-merge、graph-free dense shaping | 优先复用 draft 中可直接回答的 matched 与 component evidence；如补实验，用一张 matched-ablation 表报告最小 topology-isolating controls，并保持相同 seeds、prompt split 和 budget | 核心补实验或现有证据重组 | Xiao 定规格；实验 Owner `TBD` |
| RF-REV-05 | JQtu W3/Q4；AC | 缺少 SPA-RL、OPRLiStar、AgentPRM、Web-Shepherd 等直接 step-level / agentic PRM 比较 | P1 | Sec. 5.3、Fig. 7、App. F.3 已比较 LLM-as-PRM、ArmoRM、Selene，并在 related work 讨论 SPA-RL、AgentPRM、Web-Shepherd | 现有 baseline 不等于 reviewer 点名方法的 matched implementation；跨论文数字可能协议不一致 | 先补“监督来源、是否需标注/额外 RM、是否 on-policy、是否跨轨迹拓扑、适用环境”的相关工作矩阵；只在代码/协议可严格匹配时补至少一个直接 baseline，否则说明不可直接横比的具体原因 | 文字澄清 + 条件性补实验 | Xiao；baseline 可复现性 `UNKNOWN` |
| RF-REV-06 | JQtu Q3 | 为什么用 shortest-path？是否试过 success probability、transition frequency 或 soft value propagation？ | P1 | App. G.4：min distance 优于 mean distance；Table 13：BFS 优于 PPR；Sec. 4.1 给出 deterministic-MDP motivation | 未测试 success-probability / transition-frequency；现有理论不能证明 stochastic setting 下 shortest-hop 最优 | 直接回答已比较 mean-distance 与 PPR，并报告对应结果；将 shortest-hop 定位为简单、action-cost-aligned 的设计选择而非普遍最优；若时间允许增加一个 frequency-weighted soft propagation，否则列为后续工作 | 现有证据 + 收窄 claim | Xiao |
| RF-REV-07 | CXkL W2/Q2；gegM W3；AC | deterministic MDP、partial observability、irreversible actions、stochastic/open-ended setting 下 shortest-hop 未必对应 value | P0 | Remark 4.1 / Prop. 4.2 明确限定 deterministic MDP；DeepResearch 是经验性 stochastic evaluation；App. E.1 描述 embedding aggregation | 主文把经验适用性和理论保证靠得过近；没有 stochastic guarantee，也没有系统失败案例 | 把 theorem claim 限定为 deterministic fully observed setting；把 DeepResearch 结果表述为 empirical evidence；新增 limitations：aliasing、stochastic transitions、irreversibility、semantic cluster errors；若有资源，用紧凑表格补 graph-quality/reward-quality correlation statistics | 承认限制 + 理论表述修订 | Xiao |
| RF-REV-08 | gegM W1；AC | Sec. 4.1–4.2 符号不自包含，`R` 被用于 terminal reward、node reward 和 trajectory-mapped reward；`d_G(s)`、`d*(s)`、`S_succ` 等定义不清 | P0 | 方法直觉与公式已经存在，但符号确实复用 | 需要一套一一对应且可实现的符号；必须与最终代码规格一致 | 分开定义 `r_term`、node potential `Phi_G`、trajectory projection `phi_t`、shaped reward `r_t^shape`、success set、unreachable convention、inverse/projection map；在 Sec. 4.2 补 tensor granularity 与 normalization | 文字/公式修订 | Xiao；Waiting on step-only vs episode+step 唯一规格 |
| RF-REV-09 | CXkL W3；AC | state normalization、invalid filtering、graph construction 的实现细节不足，复现困难 | P1 | Sec. 3.2、App. E.1/E.2、Table 7 给出分散细节 | 缺少实际 dispatch、grouping、success/terminal contract、step-to-token/mask、distributed regroup、reward scale 的端到端证据 | 追加 implementation contract：伪代码 + environment-specific table + deterministic examples；给出代码位置、resolved config、run ID、graph/node/step/token/mask 中间值 | 复现材料补充 | Xiao；Waiting on repair commit/tests 归档 |
| RF-REV-10 | CXkL limitations；AC | poor exploration、batch 无成功轨迹、错误聚合等失败情形未充分讨论 | P1 | App. F.2 说明至少需要一个 successful rollout；Table 12 测 rollout 数；Eq. 2 对 unreachable state 置零 | no-success batch 的具体算法与代码行为未在主文清楚写出；缺少 deterministic regression evidence | 明确：`S_succ = empty` 时不产生伪 dense reward，并说明退化到何种 trajectory-level signal；加入 all-failure、terminal-only、no-op/rejected-action 测试输出 | 文字澄清 + 小测试 | Xiao；repair tests |
| RF-REV-11 | gegM W3；CXkL W1/W2；AC | DeepResearch 上增益较小，开放环境的可扩展性和图可靠性存疑 | P1 | Table 2 显示 DeepResearch 3B/7B 小幅领先；Fig. 10 threshold sensitivity；Table 8 有图规模；Fig. 11 有时间分解 | 没有把“较小增益”与 state ambiguity 联系起来做可证伪分析；无更开放环境 | 不回避增益较小；用一张紧凑表报告 DeepResearch cluster/graph statistics、threshold robustness 和额外开销，并把外推范围限定为可获得稳定 state key/semantic grouping 的环境 | 限制说明 + 诊断 | Xiao |
| RF-REV-12 | Meta-review；内部核对 | 哪些结果可以进入 rebuttal？ | P1 | Draft Tables 1–3/14、Figs. 6–11 均为有效投稿结果，可正常引用 | 最近一轮配置/实现有误的实验必须与 draft 结果隔离；新结果需避免误用错误 run | 建立简单 evidence ledger：`submission evidence` / `new verified rebuttal result` / `excluded recent run`；最终回复只引用前两类 | 证据治理 | Xiao |

## 3. 建议的回复顺序

1. **先校准贡献边界**：明确承认 potential-difference shaping 形式不是创新，贡献是 on-policy、cross-trajectory graph 导出的动态 potential。
2. **再回答可信度最高的现有证据**：环境 normalization 细节、threshold sensitivity、mean-distance/PPR、poor-exploration 和 PRM-style 对照。
3. **主动承认缺口**：false merge/split、topology-isolating controls、stochastic guarantee 和点名 agentic-PRM baseline 尚未被现稿完全覆盖。
4. **最后给最小补证据承诺**：只承诺能在修复版、clean provenance、matched seeds 下完成的实验。

## 4. P0 回复骨架

### P0-A：Topology attribution

**Direct answer.** We agree that the current component ablations do not fully isolate cross-trajectory topology from preprocessing and reward integration.  
**What the draft already shows.** The draft separately studies normalization/pruning and action/trajectory advantage weights, but these do not constitute a matched topology isolation.  
**Action.** We will compare matched GiGPO, trajectory-only propagation, graph construction without state merging, and full RewardFlow under the same repaired implementation, seeds, prompts, and budget.  
**Boundary.** Results reported in the submitted draft are valid evidence. Any new rebuttal result will be checked separately, and the recent misconfigured runs will be excluded.

### P0-B：State-equivalence robustness

**Direct answer.** RewardFlow requires a state-equivalence interface; the graph pipeline is shared, while the state key or semantic aggregation layer is environment dependent.  
**Existing evidence.** The draft provides per-environment preprocessing, removal ablations, and DeepResearch threshold sensitivity.  
**Missing evidence.** These results do not directly measure false merges and false splits.  
**Action.** We will report controlled merge/split perturbations together with graph statistics and task performance.

### P0-C：Theory and notation

**Direct answer.** The value-approximation statement is limited to deterministic, fully observed settings; results on DeepResearch are empirical rather than a stochastic-MDP guarantee.  
**Revision.** We will separate terminal reward, graph potential, trajectory-projected potential, and shaped action reward, define the unreachable/no-success conventions, and expand the limitations for stochasticity, aliasing, and irreversible actions.

## 5. 实验启动门

- [ ] 冻结 step-only 或 episode+step 的唯一算法规格。
- [ ] 对任何新 rebuttal 实验记录 commit、resolved config、seed 和 run ID；draft 结果不受最近错误实验影响。
- [ ] 所有新对比使用相同 prompt split、decoding、budget 和显式 seeds。
- [ ] 输出 run ID、日志、checkpoint hash 与 graph/node/step/token/mask 中间证据。
- [ ] draft 主表和附录结果可以正常引用；最近错误实验不得混入回复。
- [ ] 面向 reviewer 的新增结果只使用紧凑表格或文字统计，不计划或上传新增图片。
