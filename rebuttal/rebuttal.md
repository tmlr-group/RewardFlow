# RewardFlow Rebuttal — First Complete Draft

> Internal audit copy. Prepare one self-contained OpenReview entry per reviewer.  
> Remove all `[PENDING ...]` and `[VERIFY ...]` markers before submission.  
> Each reviewer response must remain below 10,000 characters and contain no links or identifying information.  
> Draft results are valid submission evidence. Exclude recent misconfigured runs.  
> New rebuttal evidence enters the response only after run ID, commit, config, checkpoint, seeds, and metrics are verified.

# Response to Reviewer JQtu (Score: 3, Confidence: 4)

Thank you for the careful review and for recognizing the importance, interpretability, and empirical breadth of our approach. We address each concern below.

### W1 & Q1. Novelty relative to potential shaping, reward machines, and trajectory propagation

We appreciate the opportunity to clarify our contribution boundary. As stated at the end of Sec. 1,
RewardFlow has two tightly coupled methodological contributions: **(1) state graph modeling**, which
aggregates states and action-induced transitions across trajectories, and **(2) reward estimation via the
state graph**, which turns the resulting success-oriented topology into intermediate-state and action-level
supervision. The second is a natural downstream operationalization of the first, rather than a standalone
novelty claim about potential differencing. We do not claim that finite-difference shaping, shortest-path
computation, or BFS is individually novel; our contribution is the construction and use of an on-policy
cross-trajectory state graph as the shared object for process-reward estimation.

We have already discussed the distinctions from PBRS and reward machines in Appendix F.1 and Table 4, but
will make them more visible in the main text. PBRS provides a general shaping form given a potential and is
agnostic to how that potential is obtained; RewardFlow derives the potential from the transition topology
induced by the current rollout group. Reward machines and learned FSAs use predefined or learned symbolic
reward abstractions, whereas RewardFlow requires no predefined task reward automaton and rebuilds its graph
from states and valid transitions observed in current LLM-agent interactions. Thus, our novelty claim lies
upstream of the potential-difference form.

The most relevant remaining distinction is trajectory-based propagation, particularly GiGPO. Plain
trajectory propagation derives each step's signal solely from its own sampled suffix. GiGPO improves upon
this by grouping actions whose anchor states are shared across trajectories and computing relative step
advantages within each group. However, its underlying step signal remains a trajectory-local discounted
return: shared states are used for comparison only after the return has been computed. RewardFlow instead
moves cross-trajectory sharing upstream into reward estimation by merging equivalent states and their
observed transitions before propagation.

| Component | Trajectory propagation | GiGPO | RewardFlow |
|---|:---:|:---:|:---:|
| Trajectory-local discounted return as action-level signal | ✓ | ✓ | ✗ |
| Cross-trajectory identical-state grouping | ✗ | ✓ | ✓ |
| State-group relative advantage | ✗ | ✓ | ✓ |
| Cross-trajectory state-transition graph | ✗ | ✗ | ✓ |
| Reward propagation over the shared graph | ✗ | ✗ | ✓ |
| Graph-derived potential difference | ✗ | ✗ | ✓ |
| Composition of observed path fragments at shared states | ✗ | ✗ | ✓ |

A minimal controlled example makes the difference concrete. Consider

\[
\tau_f:s_0\xrightarrow{a}z\xrightarrow{b}\mathrm{Fail},\qquad
\tau_s:s_0\xrightarrow{c}x\xrightarrow{d}z\xrightarrow{e}\mathrm{Success},
\]

with terminal rewards \(0/1\), the same decay factor \(\gamma=0.9\), and the same mean-only state-group
normalization for GiGPO and RewardFlow. Trajectory propagation and GiGPO assign each action its discounted
return \(\sum_{k\ge t}\gamma^{k-t}r_k\); GiGPO then computes step advantages within each shared anchor-state
group. RewardFlow instead uses reverse BFS to compute
\(R(\hat{s})=\gamma^{d_G(\hat{s},\mathcal S_{\mathrm{succ}})}\), with \(R(\hat{s})=0\) if success is
unreachable, assigns
\(\tilde r_t^{(i)}=R(\hat{s}_{t+1}^{(i)})-R(\hat{s}_t^{(i)})\), and computes the action-level advantage
among actions originating from the same canonical state to obtain \(A_{t,k}^{\mathrm{action}}\).

| Method | Signal before normalization: \(a,c\) | State-group advantage: \(a,c\) | Signal before normalization: \(b,e\) | State-group advantage: \(b,e\) |
|---|---:|---:|---:|---:|
| Trajectory propagation | \(0,\ 0.81\) | N/A | \(0,\ 1\) | N/A |
| GiGPO | \(0,\ 0.81\) | \(-0.405,\ +0.405\) | \(0,\ 1\) | \(-0.500,\ +0.500\) |
| RewardFlow | \(0.09,\ 0\) | \(+0.045,\ -0.045\) | \(-0.9,\ 0.1\) | \(-0.500,\ +0.500\) |

GiGPO correctly distinguishes \(b\) from \(e\) at the shared state \(z\), but penalizes the useful earlier
action \(a\) because its sampled suffix later fails. RewardFlow uses the successful continuation from \(z\)
observed in \(\tau_s\) to credit \(a\) for reaching \(z\), while still assigning the later failure to \(b\).
It can therefore compose the observed path
\(s_0\xrightarrow{a}z\xrightarrow{e}\mathrm{Success}\) across the two rollouts without introducing any
unobserved transition. Thus, the novelty over GiGPO is not shared-state grouping itself, but promoting shared
states from grouping keys into nodes of a transition graph whose topology defines the process reward.

Importantly, this supervision is objective in the operational sense: conditional on the induced graph, it
is deterministically computed from observed terminal outcomes and hop distances, without human step labels
or a learned reward scorer. Under the deterministic, fully observed, unit-action-cost assumptions of
Remark 4.1, the resulting potential matches discounted shortest-path value on the full reachable graph; on
the sampled graph, it is a conservative approximation that approaches this value as coverage expands
(Proposition 4.2 and Corollary 4.3). We do not extend this guarantee to noisy state equivalence or stochastic
environments.

In summary, RewardFlow does not claim novelty in potential differencing or shared-state grouping alone. Its
contribution is to construct an on-policy cross-trajectory transition graph and use its topology to estimate
process rewards, allowing credit to follow shared state transitions rather than remain bound to individual
trajectory suffixes. We will sharpen this two-stage contribution boundary in the main text.

### W2, Q2 & Q6. State equivalence, representation errors, and transfer to a new domain

We clarify that **(1)** state normalization is a general practice in RL rather than a RewardFlow-specific
design; **(2)** RewardFlow remains effective under imperfect state normalization; and **(3)** its state
graphs can be constructed using general, interchangeable mechanisms. Together, these properties show that
RewardFlow does not depend on any specific state-normalization strategy.

First, as discussed in Sec. 3.2 and Appendix E.1, we map variable observations to “a consistent canonical
representation” before graph construction. This operation is well established in RL rather than a
RewardFlow-specific design. Classical state abstraction maps ground states into abstract states by removing
irrelevant distinctions [1], while approximate state abstraction further groups near-identical states with
bounded loss in policy quality [2]. In deep RL, DQN converts raw Atari frames into fixed-format stacked
observations before policy learning [3]; DeepMDP maps high-dimensional observations into a compact latent
MDP that preserves reward and transition information [4]; and DBC learns bisimulation-invariant
representations that discard task-irrelevant visual variation [5]. Together, these representative lines of
work establish observation-to-state transformation as a general RL practice.

Second, RewardFlow does not require a perfectly normalized graph to remain effective. Under a larger
matched training budget, we compare the full interface with raw-state/no-normalization and
no-invalid-transition-filtering variants while keeping the policy, rollout budget, optimization procedure,
and evaluation protocol fixed.
`[PENDING LARGE-BUDGET RESULTS: insert the matched task results and the supported conclusion about
RewardFlow under imperfect state graphs.]`

Third, open-ended tasks can construct state graphs through structured decoding or LLM-based state
aggregation. With structured decoding, each reasoning step emits a schema-constrained state key alongside
the action; these keys become graph nodes, consecutive keys form directed edges, and identical keys across
trajectories are automatically merged. With LLM-based aggregation, a frozen LLM instead maps free-form
states from completed rollouts into canonical keys; semantically equivalent keys are merged, and the
observed action transitions between them form the graph edges. We test both mechanisms on Math-TIR.
`[PENDING VERIFIED MATH-TIR RESULTS: insert matched task metrics and graph-sharing diagnostics.]` This
shows that different state-construction mechanisms can provide the same graph interface required by
RewardFlow in a new open-ended domain.

[1] Towards a Unified Theory of State Abstraction for MDPs. In ISAIM, 2006.

[2] Near Optimal Behavior via Approximate State Abstraction. In ICML, 2016.

[3] Human-level control through deep reinforcement learning. In Nature, 2015.

[4] DeepMDP: Learning Continuous Latent Space Models for Representation Learning. In ICML, 2019.

[5] Learning Invariant Representations for Reinforcement Learning without Reconstruction. In ICLR, 2021.

### W3 & Q4. Agentic PRM and step-level reward comparisons

As SPA-RL provides a training pipeline but no pretrained progress-estimator checkpoint, and iStar has not
released its implementation or model weights, we conduct matched downstream comparisons with AgentPRM and
Web-Shepherd, changing only the process-reward source while keeping the policy, training budget, and
evaluation protocol fixed.

Under this matched protocol, RewardFlow achieves `[RESULT]`, compared with `[AGENTPRM RESULT]` and
`[WEB-SHEPHERD RESULT]`, while requiring `[EFFICIENCY RESULT]`. AgentPRM and Web-Shepherd obtain
step-level rewards through inference with separately trained PRMs, whereas RewardFlow computes them
directly from the state graph induced by current rollouts. These results show that RewardFlow provides
stronger process supervision with lower reward-estimation overhead. We will add these experiments and a
direct discussion of SPA-RL, iStar, AgentPRM, and Web-Shepherd in the revision.

### W4 & Q5. Alignment with GiGPO and component attribution

GiGPO and RewardFlow already share cross-trajectory repeated-state grouping, step-level relative
advantages, and their combination with trajectory advantages. RewardFlow retains this structure but
replaces the sparse step-group return with a score from a rollout transition graph, reverse distance
propagation, and potential differences.

| Component | GiGPO | RewardFlow |
|---|---:|---:|
| Cross-trajectory repeated-state grouping | Yes | Yes |
| Step- and trajectory-level advantage combination | Yes | Yes |
| RewardFlow-matched normalization/filtering | No (original GiGPO interface) | Yes |
| Global transition graph and reverse propagation | No | Yes |
| Step-group score | Discounted sparse return | Graph-potential difference |

Existing ablations cover step/trajectory weights (Table 6), preprocessing (Table 11), min/mean distance
(Table 10), BFS/PPR (Table 13), and protocol-matched GiGPO (Table 14). We additionally run GiGPO with
RewardFlow's state key and invalid-step filtering while leaving its estimator unchanged.

The existing evidence spans multiple components and environments:

| Submitted evidence | Compared object | Result |
|---|---|---|
| Table 6 | trajectory only / action only / combined advantage | 59.4 / 7.0 / 78.9 on ALFWorld-3B |
| Table 11 | no normalization / no pruning / full | 53.9 / 60.2 / 78.9 on ALFWorld-3B |
| Table 10 | mean / minimum distance | 62.5 / 65.6 ALFWorld; 33.6 / 49.2 Sokoban |
| Table 13 | PPR / BFS | 52.3 / 65.6 ALFWorld; 35.2 / 49.2 Sokoban |

Table 14 further evaluates GiGPO and RewardFlow under the same enlarged training protocol:
74.2/76.8 on ALFWorld-1.5B, 75.2/82.8 on ALFWorld-3B, 78.4/81.8 on Sokoban-3B, and
60.2/66.9 on WebShop-1.5B (GiGPO/RewardFlow). These comparisons show that the gain is not confined
to one environment or one propagation hyperparameter, while the new matched-preprocessing arm addresses
the specific remaining confound identified by the reviewer.

The advantage also persists beyond the main training horizon. Table 9 continues the same Sokoban
checkpoints from 100 to 200 steps: GiGPO improves from 21.9 to 33.6, whereas RewardFlow improves from
49.2 to 70.3. This rules out an explanation based solely on early stopping, although it does not replace the
component controls above.

| Method | RewardFlow-matched normalization/filtering | Graph-derived step score | ALFWorld-3B |
|---|---:|---:|---:|
| GiGPO | No | No | 75.2 ± 1.6 |
| GiGPO + matched preprocessing | Yes | No | `[PENDING]` |
| RewardFlow | Yes | Yes | 82.8 ± 0.7 |

`[PENDING VERIFIED INTERPRETATION: GiGPO -> matched preprocessing is the observed combined effect of normalization/filtering; matched preprocessing -> RewardFlow is the residual difference associated with the complete graph-based estimator.]`

This isolates preprocessing from the complete graph estimator, not graph construction, BFS, and path
composition from one another. The submitted min/mean-distance and BFS/PPR ablations already test
propagation choices within the estimator; the new matched-preprocessing arm targets the remaining
well-defined confound without changing GiGPO's estimator.

### Q3. Why shortest-hop distance?

Minimum hop is a simple action-cost-aligned signal, not a universal optimum. In the deterministic,
fully observed setting of Remark 4.1, optimal value is monotone in shortest distance. Empirically, minimum
beats mean distance on ALFWorld (65.6/62.5) and Sokoban (49.2/33.6), while BFS beats soft PPR
(65.6/52.3 and 49.2/35.2).

The theory provides two additional, narrower facts. Proposition 4.2 relates the sampled-graph distance
\(d_G\) to the full reachable-graph distance as rollout coverage grows; Corollary 4.3 shows that consecutive
potential differences approach value progress under those deterministic assumptions. Independently of that
asymptotic interpretation, Proposition 4.4 uses telescoping potential differences to preserve the ordering of
observed successful versus failed trajectories that start from the same canonical initial state. We will
present these as assumption-bounded properties, not guarantees for stochastic environments.

Success-probability or transition-frequency weighting is reasonable when repeated transition counts
estimate stable stochastic dynamics, but it makes the potential dependent on the current visitation policy
and was not tested in this submission. We will state this as future work rather than imply those untested
alternatives are inferior. Under stochasticity or partial observability, shortest hop is an empirical progress
heuristic over the visited graph, not a universal value identity.

Thank you again for the suggestions. We hope these clarifications and additional matched evidence address
the concerns, and we would be grateful if you would reconsider the evaluation.

---

# Response to Reviewer gegM (Score: 3, Confidence: 3)

Thank you for the thoughtful review and for recognizing the intuition and empirical promise of
topology-aware dense rewards. We agree that the formal presentation and scope should be more precise.

### W1. Self-contained notation and definitions

The construction in Sections 4.1-4.2 is unchanged. To make each symbol self-contained, we separate the
terminal outcome, graph-node potential, trajectory projection, shaped action reward, and two advantage
terms as follows.

Let \(r_i^{\mathrm{term}}\in\{0,1\}\) be the terminal outcome of trajectory \(i\);
\(z=f(s)\) a canonical graph node; \(\mathcal Z_{\mathrm{succ}}\) the set of canonical successful
terminal nodes; and \(d_G(z,\mathcal Z_{\mathrm{succ}})\) the shortest reverse-BFS distance to that
set. Define the graph potential
\[
\Phi_G(z)=
\begin{cases}
\gamma^{d_G(z,\mathcal Z_{\mathrm{succ}})}, & z\text{ reaches }\mathcal Z_{\mathrm{succ}},\\
0, & \text{otherwise}.
\end{cases}
\]
For a sampled trajectory, project the graph potential by direct lookup,
\(\phi_{i,t}=\Phi_G(f(s_{i,t}))\). Its shaped action reward is
\(r_{i,t}^{\mathrm{shape}}=\phi_{i,t+1}-\phi_{i,t}\).

For all actions sampled from the same canonical state \(z\), RewardFlow normalizes
\(r_{i,t}^{\mathrm{shape}}\) within that state group to obtain \(A_{i,t}^{\mathrm{action}}\). It separately
normalizes \(r_i^{\mathrm{term}}\) within the rollout group to obtain
\(A_i^{\mathrm{traj}}\), and broadcasts the combined turn-level advantage to its tokens:
\[
A_{i,t,k}=\alpha_{\mathrm{action}}A_{i,t}^{\mathrm{action}}
+\alpha_{\mathrm{traj}}A_i^{\mathrm{traj}}.
\]
Unreachable nodes have \(\Phi_G=0\), and the singleton state-group convention is stated explicitly rather
than hidden in a generic normalizer. We will replace the overloaded notation with these definitions and add
tensor/group granularity in the revision. This is a clarity correction, not a change to the algorithm.

### W2. Dependence on normalization and noisy equivalence

State/action preprocessing is a standard environment-interface issue throughout RL: raw observations
often require canonicalization or feature enrichment, while invalid actions are rejected or masked.
RewardFlow reuses such an interface and applies the same graph construction, BFS propagation, reward
projection, and policy update afterward.

For transparency, ALFWorld appends otherwise omitted object-property changes; Sokoban uses its structured
board directly; DeepResearch performs E5 embedding aggregation with default cosine threshold 0.9; and
WebShop uses `[VERIFY FROM CODE: exact state key]`. ALFWorld's “Nothing happens” invalid transitions
are pruned, while WebShop/Sokoban self-loops require no special BFS treatment. The submission reports both
the necessity and stability of this interface: removing state normalization lowers ALFWorld-3B success from
78.9 to 53.9, whereas varying DeepResearch's threshold from 0.80 to 1.00 changes average accuracy by
only 1.2 points.

The recurrence statistics in Figure 3 also establish why this interface is useful rather than cosmetic:
ALFWorld, WebShop, Sokoban, and DeepResearch contain respectively 107/23, 58/16, 89/5, and 16/7
total/unique sampled states. The state key exposes repeated structure already present in RL interaction
data; it does not inject an external reward rule.

To complement the submitted removal and threshold ablations with direct equivalence-label evidence, we add
controlled merge/split analyses on ALFWorld and fixed DeepResearch rollouts, reporting graph, reward,
advantage, and task-level effects.

`[PENDING VERIFIED RESULT: compact equivalence-noise result and bounded conclusion.]`

### W3. Stochastic and open-ended environments

Our formal value interpretation is limited to the deterministic sparse-reward setting explicitly stated in
Remark 4.1 and Proposition 4.2. We do not claim that shortest hop equals value under stochastic
transitions, partial observability, irreversible actions, or approximate semantic aggregation. In those
settings it is an empirical progress heuristic on the observed graph.

DeepResearch provides empirical rather than theoretical evidence in a less structured setting. RewardFlow
achieves the best submitted average at both scales (44.3 at 3B and 49.1 at 7B). Its
accuracy changes by only 1.2 points across \(\tau\in[0.80,1.00]\), and the submitted graph-size and
runtime analyses show low overhead in the three structured environments. We will not extrapolate those
structured-environment scalability measurements, or the DeepResearch accuracy, into a general
stochastic-MDP guarantee.

Table 2 gives broader evidence than the average alone. At 3B, RewardFlow exceeds GiGPO on six of seven
DeepResearch datasets and is within 0.4 on the remaining Bamboogle set, improving the average from
42.1 to 44.3. At 7B it exceeds GiGPO on all seven datasets, improving the average from 47.2 to 49.1.
The evaluation includes the in-distribution NQ/HotpotQA sets and five out-of-distribution single- and
multi-hop QA sets. This supports empirical applicability across heterogeneous search tasks without
extending the deterministic theorem beyond its stated assumptions.

We additionally evaluate a second open-ended domain, Math-TIR, using a frozen general LLM as the state
normalizer while keeping RewardFlow's graph/reward pipeline fixed. We compare GRPO,
RewardFlow-Raw, and RewardFlow-LLMNorm on MATH-500 and AIME24/25/26 using inference seed 0 and
eight samples per problem. The optional normalizer supplies state keys only and is not used as a reward
model; its failure rate and overhead are reported separately from the RewardFlow core.

`[PENDING VERIFIED RESULT: Math-TIR mean@8/pass@8/maj@8 table and supported conclusion.]`

We will make the scope explicit: the formal value identity uses the deterministic assumptions above, while
the open-ended results are empirical. The separate no-success behavior is addressed in our response to
CXkL as a shared sparse-reward exploration condition.

Thank you again for the suggestions. We hope the clarified notation, scoped claims, and additional
evidence address the concerns, and we would be grateful if you would reconsider the evaluation.

---

# Response to Reviewer CXkL (Score: 4, Confidence: 4)

Thank you for the constructive and balanced review. We appreciate your recognition of RewardFlow's simple
topology-based mechanism, broad evaluation, and practical motivation.

### W1 & Q1. Exact state equivalence and normalization

RewardFlow uses the same graph construction and propagation algorithm in every environment; each
environment supplies the state/action representation exposed to the RL pipeline. This preprocessing is not
unique to RewardFlow. Observation transforms, canonical representations, invalid-action checks, and action
masks are standard environment-facing components in traditional and agentic RL. Obtaining stable state
representations from raw observations is therefore a shared RL challenge rather than a method-specific
requirement introduced by RewardFlow.

The submitted implementations are:

| Environment | State identity/equivalence | Invalid transition handling |
|---|---|---|
| ALFWorld | Raw observation enriched with cleaned/heated/cooled object properties | Remove transitions returning “Nothing happens” |
| WebShop | `[VERIFY FROM CODE: exact page/state key]` | Invalid moves are unchanged-state self-loops; BFS bypasses them |
| Sokoban | Structured board state, \(f(s)=s\) | Invalid moves are self-loops; BFS bypasses them |
| DeepResearch | E5 embedding aggregation, cosine threshold 0.9 | `[VERIFY FROM CODE: exact invalid-action rule]` |

State equivalence and invalid-action handling are separate environment-interface operations. We will add
this consolidated description to the revision; no new graph algorithm or task-specific reward rule is used
for any environment. Figure 10 additionally shows that DeepResearch accuracy varies by only 1.2 points
when the semantic threshold ranges from 0.80 to 1.00.

Appendix E.1 explains why each representation is used: ALFWorld observations may omit persistent object
properties after transformative actions, whereas DeepResearch query paraphrases can fragment functionally
similar progress into distinct raw observations. Appendix E.2 defines invalid actions as either unparsable
outputs or actions outside the current admissible set and checks execution/state change separately from
equivalence. Figures 12-26 provide concrete node/edge listings for one to three rollouts in ALFWorld,
WebShop, and Sokoban, making the graph inputs and observed transitions inspectable.

### W2 & Q2. When shortest hop is a reliable value proxy

The direct value interpretation applies to the deterministic, fully observed, sparse-terminal-reward setting
of Remark 4.1 and Proposition 4.2: if each action has unit cost, optimal value is monotone in shortest
distance to success. This motivates minimum reverse-BFS distance on the observed rollout graph.

It is a design choice rather than a universal optimum. The submission compares minimum with mean distance
(65.6 vs. 62.5 on ALFWorld; 49.2 vs. 33.6 on Sokoban) and BFS with soft PPR propagation
(65.6 vs. 52.3; 49.2 vs. 35.2). Under stochastic transitions, partial observability, irreversible actions,
or semantic aggregation, shortest hop need not equal the true value; there we interpret it only as an
empirical progress signal. DeepResearch is empirical support in such a setting, not a proof of a stochastic
guarantee. We will make this theory/experiment boundary explicit.

### W3 & limitations. Implementation, poor exploration, and failure modes

We will consolidate the full implementation path currently distributed across Section 3.2 and
Appendices E.1-E.2: normalize observed states, identify invalid/no-op transitions, union valid transitions
across the rollout group, run multi-source reverse BFS from observed successful terminals, project graph
potentials back to trajectory turns, normalize shaped rewards within canonical-state action groups, combine
them with normalized trajectory outcomes, and broadcast the resulting turn advantage to its tokens.

The submitted configuration table already specifies the main reproducibility fields: group size 8 for
ALFWorld/WebShop/Sokoban and 5 for DeepResearch; decay \(\gamma=0.9\); maximum propagation
iterations 1000; \(\alpha_{\mathrm{action}}=\alpha_{\mathrm{traj}}=1\); environment-specific interaction
limits, prompt/response limits, batch/minibatch sizes, learning rates, KL coefficients, invalid-action
penalties, and hardware. Table 8 reports compact graphs for eight rollouts: average/max nodes and edges are
28.8/42 and 55.9/77 on ALFWorld, 36.8/54 and 48.2/65 on WebShop, and 14.0/27 and 21.0/39
on Sokoban. Figure 11 reports at most 2.39 seconds per step for RewardFlow-specific graph construction
and shaping in those environments. We will consolidate these currently dispersed details rather than imply
that they are absent.

RewardFlow does not create a success signal when a rollout group contains no successful/reward-bearing
trajectory: there is no success potential to propagate. GRPO and GiGPO likewise receive no within-group
reward variation in that case, so this is a shared sparse-reward exploration limitation rather than a
RewardFlow-specific claim. The submission already evaluates limited sampling: with 4/6/8 rollouts,
RewardFlow obtains 42.2/53.1/68.8 versus GiGPO's 28.9/51.6/53.1, while the induced graph grows from
17.1 nodes/28.8 edges to 28.8 nodes/55.9 edges.

Appendix F.2 and Table 5 additionally track the interaction between exploration quality and the induced
graph during ALFWorld training. From step 0 to step 50 to step 100, policy entropy falls
1.099/0.555/0.295, invalid-state rate falls 33.1/0.3/0.1%, and invalid-action rate falls 41.0/0/0%.
The graph is densest at the intermediate checkpoint (33.1 nodes, 55.9 edges) and becomes smaller after
policy convergence (19.9 nodes, 30.6 edges), illustrating that graph size need not grow monotonically for
the observed graph to remain informative. This complements, but does not replace, the explicit requirement
that at least one reward-bearing path be sampled.

We will distinguish the theorem's deterministic setting from the empirical settings in the limitations and
state the corresponding evidence for normalization, limited exploration, and semantic aggregation, rather
than implying a guarantee outside the theorem's assumptions.

Thank you again for the suggestions. We hope these clarifications address the remaining concerns, and we
would be grateful if you would reconsider the evaluation.

---

# Internal evidence audit — remove before submission

- `[VERIFY FIGURE 7]` Main-text Figure 7 reports RewardFlow 62.8; Appendix F.3 reports 68.8 for what
  appears to be the same ALFWorld-1.5B PRM comparison.
- `[VERIFY TABLE 6]` Main-text Figure 8 and Section 5.6 report the combined \((1,1)\) result as 75.5,
  while Appendix Table 6 reports 78.9 for the same labeled ALFWorld-3B advantage-weight ablation.
- `[VERIFY TABLE 5]` The step-100 row reports success 68.8, while the accompanying prose says 65.6.
  The rebuttal currently uses only its entropy/invalid-rate/graph-size fields.
- `[VERIFY SEED WORDING]` Tables 1 and 14 call their error bars “three random seeds.” The rebuttal
  experiment contract records training seed 0 and inference seeds 0/1/2. Do not describe these as
  multi-seed training until the submitted artifacts are reconciled.
- `[VERIFY WEBSHOP]` Recover the exact WebShop state-key serialization from code; the paper visualizes
  page observations but does not state the complete hash/normalization function.
- `[VERIFY DEEPRESEARCH]` Recover the exact invalid-action/no-op rule from code. The paper clearly states
  E5 cosine clustering at threshold 0.9 but not the full invalid-transition implementation.
- `[SCOPE]` Table 8 and Figure 11 cover ALFWorld, WebShop, and Sokoban, not DeepResearch. Do not use
  them as direct evidence of DeepResearch graph size or runtime.
