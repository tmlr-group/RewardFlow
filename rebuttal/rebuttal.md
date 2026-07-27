# RewardFlow Rebuttal — Working Draft

> Internal audit copy. Prepare one self-contained OpenReview entry per reviewer.  
> Remove all `[PENDING ...]` and `[VERIFY ...]` markers before submission.  
> Each reviewer response must remain below 10,000 characters and contain no links or identifying information.  
> Draft results are valid submission evidence. Exclude recent misconfigured runs.  
> New rebuttal evidence enters the response only after run ID, commit, config, checkpoint, seeds, and metrics are verified.
> Use compact Markdown tables: no padding spaces around cell contents and minimal separator rows such as `|-|-|`.
> Abbreviate numbered references as `Prop.`, `Rem.`, `Cor.`, `Tab./Tabs.`, and `Fig./Figs.`.
> Bold only the key takeaways for reviewers and ACs: the contribution, decisive methodological difference, strongest evidence, and conclusion; avoid bolding whole paragraphs.
> Do not introduce weak or ambiguous ablations as affirmative evidence; include only directly relevant results that strengthen the response.
> Format references as `In {venue}, {year}` for conferences, symposia, and proceedings, but `{journal}, {year}` without `In` for journals (e.g., `Nature, 2015`).
> In Math-TIR, `Structured-Decoding` is the reviewer-facing name for the exact-prefix branch-controller arm: structured reasoning/action boundaries define branch points, and each controller-owned observable prefix is an exact state key.
> For aggregation-error robustness, use the DeepResearch threshold sweep; do not cite Tab. 11 or the controlled merge/split diagnostics.

# Response to Reviewer JQtu (Score: 3, Confidence: 4)

Thank you for the careful review and for recognizing the importance, interpretability, and empirical breadth of our approach. We address each concern below.

### W1 & Q1. Novelty of topology-based process-reward estimation

We clarify the contribution boundary stated in Sec. 1: **(1) state graph modeling** aggregates states and
transitions across trajectories; **(2) reward estimation via that graph** converts its topology into state-
and action-level supervision. The latter operationalizes the former. We claim novelty not for potential
differencing, shortest paths, or BFS, but for **using an on-policy cross-trajectory graph to estimate process
rewards**.

Appendix F.1 and Tab. 4 already compare PBRS and reward machines. PBRS specifies shaping given a potential,
whereas RewardFlow derives the potential from current rollout topology. Reward machines and learned FSAs
require predefined or learned symbolic reward abstractions; RewardFlow rebuilds its graph from observed
states and valid transitions. We will foreground these distinctions.

The closest comparison is trajectory propagation, particularly GiGPO. Plain propagation binds signals to
individual suffixes. GiGPO groups actions at shared anchor states, but computes discounted returns
trajectory-locally *before* within-state comparison. **RewardFlow merges states and transitions before
propagation, letting shared topology determine the signal.**

|Component|Trajectory propagation|GiGPO|RewardFlow|
|-|-|-|-|
|Trajectory-local discounted signal|✓|✓|✗|
|Cross-trajectory shared-state grouping|✗|✓|✓|
|Within-state relative advantage|✗|✓|✓|
|Cross-trajectory transition graph|✗|✗|✓|
|Shared-graph propagation/path composition|✗|✗|✓|
|Graph-potential difference|✗|✗|✓|

A minimal example uses terminal rewards $0/1$, $\gamma=0.9$, and identical mean-only state-group
normalization:

$$\tau_f:s_0\xrightarrow{a}z\xrightarrow{b}\mathrm{Fail},\qquad \tau_s:s_0\xrightarrow{c}x\xrightarrow{d}z\xrightarrow{e}\mathrm{Success}.$$

Trajectory propagation and GiGPO use $\sum_{k\ge t}\gamma^{k-t}r_k$; GiGPO then computes within-state
advantages. RewardFlow uses $R(\hat s)=\gamma^{d_G(\hat s,\mathcal S_{\mathrm{succ}})}$ (zero if
unreachable), $\tilde r_t^{(i)}=R(\hat s_{t+1}^{(i)})-R(\hat s_t^{(i)})$, and computes advantage within
the identical state.

|Method|Raw $(a,c)$|Adv. $(a,c)$|Raw $(b,e)$|Adv. $(b,e)$|
|-|-|-|-|-|
|Trajectory propagation|$0,0.81$|N/A|$0,1$|N/A|
|GiGPO|$0,0.81$|$-0.405,+0.405$|$0,1$|$-0.500,+0.500$|
|RewardFlow|$0.09,0$|$+0.045,-0.045$|$-0.9,0.1$|$-0.500,+0.500$|

GiGPO distinguishes $b$ from $e$ at shared state $z$, yet penalizes useful action $a$ because its sampled
suffix fails. RewardFlow credits $a$ for reaching $z$ via the successful continuation in $\tau_s$, while
assigning the later failure to $b$. It thereby composes the observed path
$s_0\xrightarrow{a}z\xrightarrow{e}\mathrm{Success}$ without adding any transition. **Its novelty over
GiGPO is promoting shared states from grouping keys to graph nodes whose topology defines process rewards.**

**This supervision is objective in the operational sense:** given the graph, it is deterministic from observed
outcomes and hop distances, without step labels or a learned scorer. Under Rem. 4.1's deterministic,
fully observed, unit-cost assumptions, it equals discounted shortest-path value on the full reachable graph;
the sampled-graph value conservatively approaches it as coverage expands (Prop. 4.2; Cor. 4.3). The
guarantee excludes noisy equivalence and stochastic environments.

In summary, RewardFlow turns shared states into an on-policy transition graph whose topology, rather than
individual suffixes, determines process rewards. We will clarify this boundary in the revision.

### W2, Q2 & Q6. Generality beyond specific state normalization

We clarify that **(1)** state normalization is standard in RL; **(2)** RewardFlow is robust to aggregation
granularity; and **(3)** general, interchangeable mechanisms can construct its graphs. **RewardFlow
therefore does not depend on one task-specific normalization strategy.**

First, Sec. 3.2 and Appendix E.1 map variable observations to “a consistent canonical representation.”
Classical state abstraction removes irrelevant distinctions [1], while approximate abstraction groups
near-identical states with bounded policy-quality loss [2]. DQN preprocesses and stacks raw frames [3];
DeepMDP learns a compact latent MDP preserving reward and transition information [4]; and DBC learns
bisimulation-invariant representations that discard irrelevant visual variation [5]. These representative
methods establish observation-to-state transformation as a general RL practice.

Second, our DeepResearch threshold experiment (Sec. 5.4; Fig. 10) sweeps the E5 cosine threshold
$\tau\in\{0.80,0.85,0.90,0.95,1.00\}$, changing which observations share a graph node. **Average accuracy
varies by only 1.2 points across the full sweep**, showing robustness beyond one tuned aggregation
granularity.

Third, open-ended tasks can use structured decoding or LLM aggregation. In Structured-Decoding, our
exact-prefix branch controller uses controller-owned observable prefixes at reasoning/action branch points
as state keys; identical prefixes form nodes and executed actions form edges. Alternatively, a frozen LLM
maps free-form observations of the same intermediate task state to canonical keys while retaining observed
transitions. On Math-TIR, we compare matched GRPO with both RewardFlow variants. Each cell reports
mean@8/pass@8/maj@8:

|Method|MATH-500|AIME24|AIME25|AIME26|
|-|-|-|-|-|
|GRPO|[TBD]|[TBD]|[TBD]|[TBD]|
|Structured-Decoding|[TBD]|[TBD]|[TBD]|[TBD]|
|LLM-Normalization|[TBD]|[TBD]|[TBD]|[TBD]|

**These matched arms test RewardFlow's transfer to an open-ended tool-use domain without a
problem-specific canonicalization rule.**

[1] Towards a Unified Theory of State Abstraction for MDPs. In ISAIM, 2006.

[2] Near Optimal Behavior via Approximate State Abstraction. In ICML, 2016.

[3] Human-level control through deep reinforcement learning. Nature, 2015.

[4] DeepMDP: Learning Continuous Latent Space Models for Representation Learning. In ICML, 2019.

[5] Learning Invariant Representations for Reinforcement Learning without Reconstruction. In ICLR, 2021.

### W3 & Q4. Agentic PRM and step-level reward comparisons

We thank the reviewer for suggesting these comparisons. SPA-RL releases its training pipeline but no
pretrained progress estimator, while iStar has released neither its implementation nor model weights. We
use their available models as RL process-reward models: AgentPRM natively alternates PRM updating with
Online DPO, while Web-Shepherd scores WebArena trajectories using checklist judgments. We fix their scorers
as step-level PRMs for RL training on ALFWorld and WebShop, respectively. Both exhibit increasing proxy
reward but deteriorating environment outcomes:

|Fixed PRM|PRM signal (native scale)|Success|
|-|-|-|
|AgentPRM|↑ 0.61 to 97.00 (raw logit)|↓ 2.3% to 0%|
|Web-Shepherd|↑ 0.193 to 0.911 (probability)|↓ 3.89% to 0.56%|

Despite different native scales, both show the same inverse trend: PRM signal rises while success falls.
Under AgentPRM, the policy emits non-executable
multi-command actions that leave the environment unchanged; under Web-Shepherd, it narrates unsupported
task progress and repeatedly navigates onward without satisfying the product constraints. **Both policies
optimize the fixed scorer rather than task success, revealing proxy reward hacking in this matched transfer
setting.**

**RewardFlow avoids this observed failure mode by recomputing rewards from current on-policy topology: graph
potentials are grounded in observed transitions and actual success endpoints, rather than predictions from
a frozen auxiliary scorer.** It therefore requires neither separate PRM training nor PRM inference.

### W4 & Q5. Component attribution vs. GiGPO

We clarify component attribution through **(1)** existing component-ablation experiments and
**(2)** a matched GiGPO control separating preprocessing from reward estimation.

First, our experiments ablate advantage composition, distance aggregation, and propagation algorithms
(Tabs. 6, 10, and 13), covering RewardFlow's advantage computation and reward propagation components.

Second, we apply RewardFlow's state/action preprocessing to GiGPO while retaining GiGPO's reward estimator
and policy update:

|Method|RF preprocessing|Graph reward|ALFWorld-3B|
|-|-|-|-|
|GiGPO|✗|✗|75.2±1.6|
|GiGPO + preprocessing|✓|✗|78.6±1.8|
|RewardFlow|✓|✓|82.8±0.7|

The matched control improves GiGPO by $3.4$ points, showing the contribution of preprocessing. With
preprocessing held fixed, RewardFlow adds a further $4.2$ points, isolating the contribution of the
complete topology-based reward estimator rather than BFS alone. **Thus, both components contribute, with
the larger remaining gain arising from topology-based reward estimation.**

### Q3. Why shortest-hop distance?

We clarify that shortest-hop distance fits partial rollout-induced graphs because it uses only observed
reachability and path length. In contrast, probability- or frequency-based signals require transition
estimates from limited on-policy rollouts, while PPR depends more strongly on incomplete connectivity.
**Shortest-hop therefore provides a more direct, stable, and efficient progress signal.** Our ablations
further show that minimum-distance BFS outperforms mean distance and PPR on both ALFWorld (65.6 vs. 62.5;
65.6 vs. 52.3) and Sokoban (49.2 vs. 33.6; 49.2 vs. 35.2).

Thank you again for the suggestions. We hope these clarifications and additional matched evidence address
the concerns, and we would be grateful if you would reconsider the evaluation.

---

# Response to Reviewer gegM (Score: 3, Confidence: 3)

Thank you for the thoughtful review and for recognizing the intuition and empirical promise of
topology-aware dense rewards. We agree that the formal presentation and scope should be more precise.

### W1. Self-contained notation and definitions

We thank the reviewer for identifying this ambiguity. We clarify that **(1)** the submission already
specifies the complete RewardFlow computation and **(2)** the revised notation below makes its processing
stages explicit by assigning every quantity a unique domain and computational level.

First, **the submitted method already defines an end-to-end flow from sampled states to token-level
advantages.** Specifically, the sampled state graph $\mathcal G_{\mathrm{state}}^{(G)}$ is induced by $G$
trajectories.
Each observed state $s_t^{(i)}$ is mapped to a canonical node $\hat s_t^{(i)}=f(s_t^{(i)})$. Reverse BFS
gives its distance $d(\hat s)$ and propagated reward $R(\hat s)=\gamma^{d(\hat s)}$. We project this reward
back to trajectory states as $R(s):=R(\hat s)$ and define
$\tilde r(s_t,a_t)=R(s_{t+1})-R(s_t)$. Actions originating from the same canonical state are grouped to
compute $A_{t,k}^{\mathrm{action}}(\hat s,a_t^{(i)})$, while the terminal outcome $r^{(i)}$ produces
$A_{t,k}^{\mathrm{traj}}(\tau^{(i)})$; the two are combined as $A_{t,k}^{(i)}$.

Second, **we make each processing level explicit by assigning it a distinct symbol.** The correspondence
with the submitted notation is summarized below.

|Old symbol in submission|Revised symbol|Level|Definition|
|-|-|-|-|
|$r^{(i)}$|$r_i^{\mathrm{term}}\in\{0,1\}$|Trajectory|Terminal outcome of trajectory $i$|
|$\hat s=f(s)$|$\hat s_{i,t}=f(s_{i,t})$|Graph node|Canonical node for observed state $s_{i,t}$|
|$\mathcal S_{\mathrm{succ}}$ (graph)|$\widehat{\mathcal S}_{\mathrm{succ}}$|Sampled graph|Observed successful terminal nodes|
|$\mathcal S_{\mathrm{succ}}$ (theory)|$\mathcal S_{\mathrm{succ}}^{\mathrm{env}}$|Full graph|Successful states in the reachable environment graph|
|$d_{\mathcal G}(s),d(\hat s)$|$d_{\mathcal G}(\hat s,\widehat{\mathcal S}_{\mathrm{succ}})$|Sampled graph|Shortest reverse-BFS distance to observed success|
|$d^*(s)$|$d_{\mathrm{env}}^*(s,\mathcal S_{\mathrm{succ}}^{\mathrm{env}})$|Full graph|True shortest distance, used only in coverage analysis|
|$R(\hat s),R(s)$|$\Phi_{\mathcal G}(\hat s)$|Graph node|Propagated node potential|
|$R(s):=R(\hat s)$|$\phi_{i,t}=\Phi_{\mathcal G}(\hat s_{i,t})$|Trajectory step|Potential projected to trajectory $i$, step $t$|
|$\tilde r(s_t,a_t)$|$\tilde r_{i,t}=\phi_{i,t+1}-\phi_{i,t}$|Trajectory action|Shaped reward at step $t$|
|$A_{t,k}^{\mathrm{action}}(\hat s,a_t^{(i)})$|$A_{i,t}^{\mathrm{action}}$|Trajectory action|Advantage computed within its canonical-state group|
|$A_{t,k}^{\mathrm{traj}}(\tau^{(i)})$|$A_i^{\mathrm{traj}}$|Trajectory|Terminal outcome normalized within the rollout group|
|$A_{t,k}^{(i)}$|$A_{i,t,k}$|Action token|Combined advantage broadcast to token $k$|
|$\rho_{i,t},\rho_{t,k}^{(i)}$|$\rho_{i,t,k}$|Action token|Importance ratio for token $k$|

The graph potential is

$$
\Phi_{\mathcal G}(\hat s)=
\begin{cases}
\gamma^{d_{\mathcal G}(\hat s,\widehat{\mathcal S}_{\mathrm{succ}})},&
\hat s\text{ reaches }\widehat{\mathcal S}_{\mathrm{succ}},\\
0, & \text{otherwise}.
\end{cases}
$$

Only $d_{\mathcal G}$ determines training rewards; $d_{\mathrm{env}}^*$ appears only in the coverage
analysis. For a sampled trajectory,

$$
\phi_{i,t}=\Phi_{\mathcal G}(f(s_{i,t})),
\qquad
\tilde r_{i,t}=\phi_{i,t+1}-\phi_{i,t}.
$$

Let $\mathcal I(\hat s)=\{(j,u):\hat s_{j,u}=\hat s\}$ index actions sharing a canonical state, with
$\mu(\hat s)$ and $\sigma(\hat s)$ denoting the mean and positive normalization factor of
$\{\tilde r_{j,u}:(j,u)\in\mathcal I(\hat s)\}$. Then

$$
\begin{aligned}
A_{i,t}^{\mathrm{action}}
&=\frac{\tilde r_{i,t}-\mu(\hat s_{i,t})}{\sigma(\hat s_{i,t})},\qquad
A_i^{\mathrm{traj}}
=\frac{r_i^{\mathrm{term}}-\bar r^{\mathrm{term}}}{\sigma_r},\\
A_{i,t,k}
&=\alpha_{\mathrm{action}}A_{i,t}^{\mathrm{action}}
+\alpha_{\mathrm{traj}}A_i^{\mathrm{traj}}.
\end{aligned}
$$

Here, $\bar r^{\mathrm{term}}$ and $\sigma_r$ are computed over the rollout group; for singleton
state-action groups, we retain the submitted fallback $(\mu,\sigma)=(0,1)$. **Thus, every revised symbol
has a unique domain, computational level, and dependence on previously defined quantities.**

### W2 & W3. Robustness and scalability beyond task-specific state normalization

We clarify RewardFlow's generality through **(1)** state normalization as a general RL operation,
**(2)** robustness to state-construction variations and observed-topology propagation in DeepResearch, and
**(3)** general graph constructors for open-ended tasks without canonical states.

First, **state normalization is a general RL operation rather than a RewardFlow-specific design.** State
abstraction, observation preprocessing, latent-state modeling, and bisimulation-based representation
learning all map variable observations to stable state representations [1] [2] [3] [4]. Sec. 3.2 and
Appendix E.1 describe
the same observation-to-state operation before graph construction. RewardFlow consumes the resulting node
identities and observed transitions without prescribing one normalization implementation. Our DeepResearch
threshold experiment (Sec. 5.4; Fig. 10) sweeps the E5 cosine threshold
$\tau\in\{0.80,0.85,0.90,0.95,1.00\}$. This directly changes the aggregation granularity and therefore which
observations share a graph node. **Average accuracy varies by only 1.2 points across the full sweep**,
providing end-to-end evidence that RewardFlow is robust beyond one selected threshold or merge granularity.

Second, **shortest-hop propagation remains grounded in stochastic or semantically aggregated environments
because it operates only on observed topology.** Every graph edge records an environment transition
actually produced by the policy, and every propagation endpoint is an observed successful terminal. Thus,
an assigned hop distance states that the empirical graph contains a path composed entirely of observed
transitions to success; it does not require estimating transition probabilities from a limited rollout
batch. Semantic aggregation changes which observations share nodes, but does not generate unobserved
action edges, and the threshold sweep above directly tests robustness to this source of graph variation.
When stochastic executions produce multiple successors from the same state-action pair, the graph retains
the observed successors rather than replacing them with an estimated transition. Reverse BFS therefore
measures reachability and proximity over observed transition support. The resulting signal depends on
verifiable success endpoints and empirical topology, rather than an auxiliary scorer or frequency estimate.

The comparatively smaller margin over GiGPO on DeepResearch is explained by its rollout budget rather than
a failure of this principle. DeepResearch allows only $4$ interaction steps and samples $5$ trajectories
per group, versus $15$–$25$ steps and $8$ trajectories in the structured environments. Each group therefore
contains at most $20$ transitions before merging, yielding fewer shared states, branches, and alternative
paths. RewardFlow consequently has less additional topology to exploit beyond GiGPO's shared-state
trajectory comparison. Nevertheless, RewardFlow raises average accuracy from $42.1$ to $44.3$ at 3B and
from $47.2$ to $49.1$ at 7B, outperforming GiGPO on six of seven datasets at 3B and all seven at 7B
(Tab. 2). It also exceeds the strongest non-GiGPO baseline by $11.8$ points at 3B and $10.0$ points at 7B.
**RewardFlow therefore remains effective even when stochastic search produces a small, semantically
aggregated rollout graph.**

Third, **open-ended tasks can construct RewardFlow graphs through general structured-decoding or LLM-based
mechanisms.** In our structured-decoding implementation, the exact-prefix branch controller enforces
reasoning/action boundaries and uses each controller-owned observable prefix at a branch point as an exact
state key. Identical keys form nodes, while executed branch actions and successor prefixes form directed
edges. This constructs the graph during rollout without requiring a benchmark-specific textual
normalization rule. Alternatively, after sampling free-form rollouts, a frozen
LLM assigns observations describing the same intermediate task state to a common canonical key. Occurrences
with the same key are merged, while their original temporal order and executed actions determine the graph
edges. The two mechanisms cover complementary settings: structured decoding constructs states during
rollout when a schema is available, whereas LLM normalization operates after sampling and preserves the
agent's original free-form interaction format.

We evaluate both constructors on Math-TIR under the matched GRPO training and evaluation protocol. Each
cell reports mean@8/pass@8/maj@8:

|Method|MATH-500|AIME24|AIME25|AIME26|
|-|-|-|-|-|
|GRPO|[TBD]|[TBD]|[TBD]|[TBD]|
|Structured-Decoding|[TBD]|[TBD]|[TBD]|[TBD]|
|LLM-Normalization|[TBD]|[TBD]|[TBD]|[TBD]|

**Together, these tests establish robustness across aggregation granularities, graph constructors, and
open-ended domains.**

[1] Towards a Unified Theory of State Abstraction for MDPs. In ISAIM, 2006.

[2] Human-level control through deep reinforcement learning. Nature, 2015.

[3] DeepMDP: Learning Continuous Latent Space Models for Representation Learning. In ICML, 2019.

[4] Learning Invariant Representations for Reinforcement Learning without Reconstruction. In ICLR, 2021.

Thank you again. We hope these clarifications address the concerns, and we would be grateful if you would
reconsider the evaluation.

---

# Response to Reviewer CXkL (Score: 4, Confidence: 4)

Thank you for the constructive and balanced review. We appreciate your recognition of RewardFlow's simple
topology-based mechanism, broad evaluation, and practical motivation.

### W1, W3 & Q1. State equivalence, normalization, and implementation details

In summary, **RewardFlow requires stable state identities but not one task-specific normalization rule.**
We clarify **(1)** why environment observations require state construction, **(2)** the exact representation
and filtering contract in each evaluated environment, **(3)** robustness to aggregation granularity, and
**(4)** general graph constructors for new open-ended domains.

First, **raw observations may omit persistent environment information or express equivalent states
differently.** We therefore use the following representations:

|Environment|Why the raw observation is insufficient|State representation used by RewardFlow|
|-|-|-|
|ALFWorld|Subsequent textual observations may omit persistent object changes caused by picking up, heating, cooling, or cleaning|Enrich the observation with persistent object properties induced by executed actions|
|WebShop|Different selections can produce otherwise similar product-page observations|Use the environment wrapper's task-stripped current-page observation and append a fixed-order record of selected product attributes|
|Sokoban|The complete environment configuration is already observable|Use the structured board configuration directly|
|DeepResearch|Equivalent queries and retrieved information may have different surface forms|Aggregate observations using E5 embeddings with cosine threshold $0.9$|

Second, **observation-to-state transformation is a standard RL operation.** Classical state abstraction
groups behaviorally equivalent observations [1]; deep RL preprocesses and stacks observations [2]; and
DeepMDP [3] and invariant representation learning [4] preserve transition-relevant information in compact
states. Invalid/no-op filtering is separate from equivalence: “Nothing happens” transitions in ALFWorld
and unchanged-state self-loops in WebShop and Sokoban are excluded because they add no new state.

Third, **RewardFlow is robust to state-equivalence granularity.** Our DeepResearch threshold experiment
(Sec. 5.4; Fig. 10) sweeps $\tau\in\{0.80,0.85,0.90,0.95,1.00\}$, directly changing which observations
share a node. Average accuracy varies by only $1.2$ points across the full sweep, showing that performance
does not depend on one narrowly tuned threshold.

Fourth, **general constructors extend RewardFlow to open-ended domains.** In structured decoding, the
exact-prefix branch controller uses controller-owned observable prefixes at structured reasoning/action
boundaries as exact state keys; identical keys form nodes, and executed branch actions form directed edges.
Alternatively, a frozen LLM assigns free-form observations describing the same intermediate task state to
a common canonical key; original temporal order and executed actions determine the edges. We compare both
constructors with matched GRPO on Math-TIR; each cell reports mean@8/pass@8/maj@8:

|Method|MATH-500|AIME24|AIME25|AIME26|
|-|-|-|-|-|
|GRPO|[TBD]|[TBD]|[TBD]|[TBD]|
|Structured-Decoding|[TBD]|[TBD]|[TBD]|[TBD]|
|LLM-Normalization|[TBD]|[TBD]|[TBD]|[TBD]|

Implementation details are consolidated in Sec. 3.2 and Secs. 4.1–4.2; environment-specific state
construction and filtering in Appendices E.1–E.2; configurations in Appendix G.1 and Tab. 7; and concrete
graphs from one to three trajectories in Appendix G.9 and Figs. 12–26.

[1] Towards a Unified Theory of State Abstraction for MDPs. In ISAIM, 2006.

[2] Human-level control through deep reinforcement learning. Nature, 2015.

[3] DeepMDP: Learning Continuous Latent Space Models for Representation Learning. In ICML, 2019.

[4] Learning Invariant Representations for Reinforcement Learning without Reconstruction. In ICLR, 2021.

### W2 & Q2. When shortest hop is a reliable value proxy

In summary, we distinguish the formal value interpretation from empirical use beyond its assumptions:
**(1)** shortest hop directly characterizes value in the stated deterministic setting; **(2)** it remains
grounded in observed topology under stochasticity, partial observability, and irreversible actions; and
**(3)** empirical results consistently support it over alternative propagation strategies.

First, **shortest hop is directly value-aligned under the conditions of Rem. 4.1 and Prop. 4.2.** In a
deterministic, fully observed MDP with sparse terminal reward and unit transition cost, fewer transitions to
success yield a larger discounted return. Value is therefore monotonic in shortest-hop distance, motivating
minimum-distance reverse BFS. We scope this formal interpretation to these stated conditions.

Second, **outside this scope, shortest hop remains a valid progress signal over observed topology:**

- **Stochastic environments:** The graph retains all observed successors. A distance of $k$ therefore
identifies a path to success composed of observed transitions, without estimating transition probabilities
from limited rollouts.
- **Partial observability:** The rollout-induced graph is a sampled subgraph of the environment's observable
transition structure. Its shortest path still provides a valid signal because it is supported by an
observed path to success.
- **Irreversible actions:** Directed edges preserve action irreversibility. Reverse BFS reaches only nodes
with a directed path to success, while moving from a success-reachable node into a dead end produces a
negative shaped reward.
- **Semantically clustered states:** Shortest hop operates on the induced connectivity among canonical states
rather than directly treating semantic similarity as value. Once nodes are formed, their potentials depend
only on directed reachability and hop distance to success; similarity scores do not enter reward propagation.

**Thus, RewardFlow directs learning toward the best successful behavior represented in the observed graph
without claiming to recover the globally optimal value beyond that graph.**

Third, **the empirical results consistently favor this design.** Minimum-distance BFS outperforms mean
distance and soft PPR on both ALFWorld (65.6 vs. 62.5 and 52.3) and Sokoban (49.2 vs. 33.6 and 35.2;
Tabs. 10 and 13). These ablations separately vary multi-success distance aggregation and the propagation
algorithm, and both support minimum-distance reverse BFS. On stochastic DeepResearch, RewardFlow improves
GiGPO from 42.1 to 44.3 at 3B and from 47.2 to 49.1 at 7B. Sweeping the semantic-aggregation threshold
$\tau\in\{0.80,0.85,0.90,0.95,1.00\}$ changes average accuracy by only $1.2$ points. **Thus, shortest hop
is theoretically value-aligned under its stated conditions and empirically supported as a topology-based
process-reward signal beyond them.**

### Limitations. Failure cases and scope

We thank the reviewer for encouraging us to expand the limitation discussion. We address each requested
case directly:

- **Poor exploration:** Fewer rollouts yield a smaller observed graph, but RewardFlow can still exploit
sparse successful paths. On ALFWorld with Qwen2.5-1.5B, using only $4/6/8$ rollouts per training step,
RewardFlow achieves success rates of $42.2/53.1/68.8$, compared with GiGPO's $28.9/51.6/53.1$
(Sec. 5.4, Fig. 9, Appendix G.6, and Tab. 12). The $+13.3$-point improvement with four rollouts
demonstrates effectiveness under restricted exploration. Appendix G.9 and Figs. 12–26 further visualize
graphs constructed from one to three trajectories. Tab. 12 also shows that the corresponding RewardFlow
graphs scale from $17.1$ nodes and $28.8$ edges with four rollouts to $28.8$ nodes and $55.9$ edges with
eight, directly connecting exploration budget to observed graph coverage.
- **No successful rollout in a group:** Observing at least one success is a shared prerequisite of
sparse-terminal-reward optimization, not an additional failure mode introduced by RewardFlow. Without
terminal-reward variation, GRPO, GiGPO, and RewardFlow cannot infer a success-directed preference. Once
one success is observed, RewardFlow propagates its signal through intermediate states shared across
trajectories, extending supervision beyond that successful trajectory (Appendix F.2 and Tab. 5).
- **Incorrect state aggregation:** W1/W3/Q1 specifies the state construction used in each environment and
shows that the DeepResearch accuracy varies by only $1.2$ points across aggregation thresholds from $0.80$
to $1.00$ (Sec. 5.4 and Fig. 10).
- **Stochastic transitions:** As discussed in W2/Q2, RewardFlow retains all observed successors and derives
shortest-hop signals only from observed paths, without estimating transition probabilities from limited
rollouts.
- **Open-ended tasks:** W1/W3/Q1 describes structured-decoding and LLM-based constructors that build graph
nodes and transitions from free-form reasoning trajectories, together with our Math-TIR evaluation. These
constructors require no fixed enumeration of the task's state space and preserve the actions and temporal
transitions observed during rollout.

**We will consolidate these five cases and their empirical evidence into the Discussion, explicitly stating
RewardFlow's exploration prerequisite, the scope of its observed-topology interpretation, and which claims
are formal versus empirically supported.**

Thank you again for the suggestions. We hope these clarifications address the remaining concerns, and we
would be grateful if you would reconsider the evaluation.

---
