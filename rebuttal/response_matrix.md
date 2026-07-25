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
| P0 | state normalization / equivalence 的鲁棒性与跨领域可迁移性 | 是 | 部分覆盖 | 新领域通用 normalization 实验 + 错误注入 |
| P0 | RewardFlow 与 GiGPO 的 component attribution | 是 | 未充分覆盖 | GiGPO matched normalization/filtering + 方法差异表 |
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
| RF-REV-02 | JQtu W2/Q6；gegM W2；CXkL W1/Q1；AC | 方法依赖 state representation/equivalence，且似乎难以迁移到新领域 | P0 | Sec. 3.2；App. E.1/E.2 给出 normalization/filtering；DeepResearch 使用 embedding aggregation；Fig. 10 有 threshold sensitivity；Table 11 有 removal ablation | 缺少在新领域使用通用 normalization/建图接口的直接证据；WebShop/DeepResearch 的实际 equivalence 定义需如实说明 | 在 AlphaApollo Math-TIR 新领域比较 GRPO、RewardFlow-Raw、RewardFlow-LLMNorm；normalizer 使用冻结通用 prompt 且不读取答案/reward/outcome。另从代码准确披露各投稿环境的 state key，不统计代码量或主观工程量 | 新领域实验 + 实现事实披露 | Xiao；规格见 `experiments/gegM_W2_W3/` |
| RF-REV-03 | JQtu Q2；AC | 错误合并不同状态、错误拆分等价状态时有多敏感？ | P0 | Fig. 10 测 DeepResearch cosine threshold；Table 11 测完全去掉 normalization | threshold stability 不能直接量化 equivalence-label error 如何改变 graph/reward/advantage | ALFWorld 做 5/10/20% paired corruption diagnostics + 10% false-merge formal；DeepResearch 在固定投稿 rollouts/baseline clustering 上做 controlled additional merge/split 离线分析，不重训 | 结构化端到端证据 + 开放环境机制证据 | 实验 Owner `TBD`；规格见 `experiments/JQtu_Q2/` 与 `experiments/JQtu_W2_Q2_Q6/` |
| RF-REV-04 | JQtu W4/Q5；AC | 相对 GiGPO 的 component accounting 不清楚，preprocessing/filtering 与 graph-based estimator 的影响混在一起 | P0 | GiGPO 与 RewardFlow 已共享跨轨迹 repeated-state grouping、step-level relative advantage 和 episode/step integration；Table 11 拆 normalization/pruning；Table 14 匹配训练协议和预算 | 缺少 reviewer 点名的 GiGPO + same preprocessing/filtering control | 在产生 Table 14 GiGPO 的准确训练路径上只加入 RewardFlow normalization 与 invalid filtering；不加入 graph/BFS/potential。第一段差值只称 preprocessing/filtering observed combined effect，剩余差值只称 graph-based estimator 整体相关 residual difference | 核心补实验 + 方法差异表 | Xiao 定规格；A800 6,7；规格见 `experiments/JQtu_W4_Q5/` |
| RF-REV-05 | JQtu W3/Q4；AC | 缺少 SPA-RL、iStar、AgentPRM、Web-Shepherd 等直接 step-level / agentic PRM 比较 | P1 | Sec. 5.3、Fig. 7、App. F.3 已比较 LLM-as-PRM、ArmoRM、Selene，并在 related work 讨论 SPA-RL、AgentPRM、Web-Shepherd | 现有 baseline 未包含审稿人点名的公开 PRM | 在原 PRM table 的同一 policy/RL/eval pipeline 中仅替换 process-reward source：ALFWorld 跑 AgentPRM-PRM，WebShop 跑 Web-Shepherd-PRM；训练 seed 0、150 steps、checkpoint 150、推理 seeds 0/1/2。明确比较固定 PRM reward source，不声称复现两者完整算法 | 两个 matched downstream-training baseline | Xiao；h20-v2 GPU0/1 preferred；规格见 `experiments/JQtu_W3_Q4/` |
| RF-REV-06 | JQtu Q3 | 为什么用 shortest-path？是否试过 success probability、transition frequency 或 soft value propagation？ | P1 | App. G.4：min distance 优于 mean distance；Table 13：BFS 优于 PPR；Sec. 4.1 给出 deterministic-MDP motivation | 未测试 success-probability / transition-frequency；现有理论不能证明 stochastic setting 下 shortest-hop 最优 | 直接回答已比较 mean-distance 与 PPR，并报告对应结果；将 shortest-hop 定位为简单、action-cost-aligned 的设计选择而非普遍最优；若时间允许增加一个 frequency-weighted soft propagation，否则列为后续工作 | 现有证据 + 收窄 claim | Xiao |
| RF-REV-07 | CXkL W2/Q2；gegM W3；AC | deterministic MDP、partial observability、irreversible actions、stochastic/open-ended setting 下 shortest-hop 未必对应 value | P0 | Remark 4.1 / Prop. 4.2 限定 deterministic MDP；DeepResearch 是经验性 evaluation | 主文把经验适用性和理论保证靠得过近；没有 stochastic guarantee，开放状态证据有限 | 限定 theorem；用 DeepResearch controlled merge/split 量化 semantic-state noise；用 AlphaApollo Math-TIR 检验开放 Python/tool state 与通用 LLM normalization。明确 Python diversity 不等于 stochastic transition | 承认限制 + 理论修订 + 两类开放状态证据 | Xiao；规格见 `experiments/JQtu_W2_Q2_Q6/`、`experiments/gegM_W2_W3/` |
| RF-REV-08 | gegM W1；AC | Sec. 4.1–4.2 符号不自包含，`R` 被用于 terminal reward、node reward 和 trajectory-mapped reward；`d_G(s)`、`d*(s)`、`S_succ` 等定义不清 | P0 | 方法直觉与公式已经存在，但符号确实复用 | 需要一套一一对应且可实现的符号；必须与最终代码规格一致 | 分开定义 `r_term`、node potential `Phi_G`、trajectory projection `phi_t`、shaped reward `r_t^shape`、success set、unreachable convention、inverse/projection map；在 Sec. 4.2 补 tensor granularity 与 normalization | 文字/公式修订 | Xiao；Waiting on step-only vs episode+step 唯一规格 |
| RF-REV-09 | CXkL W3；AC | state normalization、invalid filtering、graph construction 的实现细节不足，复现困难 | P1 | Sec. 3.2、App. E.1/E.2、Table 7 给出分散细节 | 缺少实际 dispatch、grouping、success/terminal contract、step-to-token/mask、distributed regroup、reward scale 的端到端证据 | 追加 implementation contract：伪代码 + environment-specific table + deterministic examples；给出代码位置、resolved config、run ID、graph/node/step/token/mask 中间值 | 复现材料补充 | Xiao；Waiting on repair commit/tests 归档 |
| RF-REV-10 | CXkL limitations；AC | poor exploration、batch 无成功轨迹、错误聚合等失败情形未充分讨论 | P1 | App. F.2 说明至少需要一个 successful/reward-bearing rollout；Table 12 测 rollout 数；Eq. 2 对 unreachable state 置零 | 需要在主文明确共同探索前提 | 直接说明：没有任何 reward variation 时 RewardFlow 无 success signal 可传播，GRPO/GiGPO 同样无法从该 batch 学习；将其写成共同 sparse-reward exploration limitation，不做无区分度的专门实验 | 文字澄清 | Xiao |
| RF-REV-11 | gegM W3；CXkL W1/W2；AC | DeepResearch 上增益较小，开放环境的可扩展性和图可靠性存疑 | P1 | Table 2、Fig. 10、Table 8、Fig. 11 | 缺少 state-equivalence noise 机制分析和第二个开放状态任务 | 加入 DeepResearch fixed-rollout corruption，并在 AlphaApollo Math-TIR 上用 frozen general LLM normalizer 代替 problem-specific canonicalization；报告 accuracy、state sharing、false merge/split 与开销 | 限制说明 + 离线诊断 + 新任务 | Xiao；规格见两个 reviewer-scoped instruction |
| RF-REV-12 | Meta-review；内部核对 | 哪些结果可以进入 rebuttal？ | P1 | Draft Tables 1–3/14、Figs. 6–11 均为有效投稿结果，可正常引用 | 最近一轮配置/实现有误的实验必须与 draft 结果隔离；新结果需避免误用错误 run | 建立简单 evidence ledger：`submission evidence` / `new verified rebuttal result` / `excluded recent run`；最终回复只引用前两类 | 证据治理 | Xiao |

## 3. 建议的回复顺序

1. **先校准贡献边界**：明确承认 potential-difference shaping 形式不是创新，贡献是 on-policy、cross-trajectory graph 导出的动态 potential。
2. **再回答可信度最高的现有证据**：环境 normalization 细节、threshold sensitivity、mean-distance/PPR、poor-exploration 和 PRM-style 对照。
3. **主动承认缺口**：false merge/split、GiGPO component attribution、stochastic guarantee 和点名 agentic-PRM baseline 尚未被现稿完全覆盖。
4. **最后给最小补证据承诺**：只承诺能在修复版、clean provenance、相同单一 training seed 和相同 multi-seed inference 下完成的实验。

## 4. P0 回复骨架

### P0-A：Topology attribution

**Direct answer.** GiGPO and RewardFlow already share cross-trajectory repeated-state grouping, step-level relative advantages, and episode/step advantage integration; the additional RewardFlow components are normalization/filtering and the graph-derived step-score estimator.  
**What the draft already shows.** The draft studies normalization/pruning, advantage weights, distance/propagation choices, and a protocol/budget-matched GiGPO comparison.  
**Action.** Recover the exact submitted GiGPO path and add the reviewer-requested GiGPO + matched normalization/filtering arm. Do not add RewardFlow graph/BFS/potentials to this control. Interpret the remaining difference only as associated with the graph-based estimator as a whole, not as an isolated topology/BFS causal effect.  
**Boundary.** Results reported in the submitted draft are valid evidence. Any new rebuttal result will be checked separately, and the recent misconfigured runs will be excluded.

### Evidence exclusion guardrail

- Do not cite or summarize the ICML Pick2 aliasing diagnostic in the NeurIPS rebuttal. It would foreground a known state-normalization failure and weaken the response to the central state-equivalence concern.
- Do not describe Table 14 as `topology-matched`, `preprocessing-matched`, or a direct answer to JQtu W4/Q5. Its valid scope is training-protocol/budget matching only.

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
- [ ] 所有新对比使用相同 prompt split、decoding、budget、单一 training seed 和 multi-seed inference list。
- [ ] 输出 run ID、日志、checkpoint hash 与 graph/node/step/token/mask 中间证据。
- [ ] draft 主表和附录结果可以正常引用；最近错误实验不得混入回复。
- [ ] 面向 reviewer 的新增结果只使用紧凑表格或文字统计，不计划或上传新增图片。
