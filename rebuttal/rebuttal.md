# RewardFlow Rebuttal — First Complete Draft

> Internal audit copy. Prepare one self-contained OpenReview entry per reviewer.  
> Remove all `[PENDING ...]` and `[VERIFY ...]` markers before submission.  
> Each reviewer response must remain below 10,000 characters and contain no links or identifying information.  
> Draft results are valid submission evidence. Exclude recent misconfigured runs.  
> New rebuttal evidence enters the response only after run ID, commit, config, checkpoint, seeds, and metrics are verified.

# Response to Reviewer JQtu (Score: 3, Confidence: 4)

Thank you for the careful review and for recognizing the importance, interpretability, and empirical breadth
of our approach. We address each concern below.

### W1 & Q1. Novelty relative to potential shaping, reward machines, and trajectory propagation

We agree that the finite-difference shaping form is not itself new. **The main novelty of RewardFlow is the
rollout-induced state-transition graph for LLM agentic RL:** it transforms a group of on-policy interaction
trajectories into one unified graph by merging equivalent states across trajectories and consolidating their
observed valid transitions. To our knowledge, RewardFlow is the first to introduce this cross-trajectory
state-transition graph as a shared optimization object for augmenting existing LLM agentic RL algorithms.

Once this graph is available, RewardFlow provides a self-contained reward-estimation pipeline: terminal
success is propagated backward over the graph, the resulting success-oriented topology defines state
potentials, and consecutive potential differences yield dense action rewards for the existing group-based
policy update. We view graph propagation, potential differencing, and advantage integration as the
downstream logic that operationalizes the state-transition graph, rather than claiming that any one of these
standard operations is independently novel.

Classical PBRS begins with an expert-provided potential; reward machines and learned FSAs begin with
predefined or learned symbolic reward abstractions. RewardFlow instead begins by constructing the
cross-trajectory state-transition graph directly from current LLM-agent interactions and rebuilds it as the
policy changes. Appendix F.1 already states that the shaping form is not the contribution, and Table 4
compares the source of representation and structure across these paradigms. We will make the
state-transition graph the primary novelty statement in the main text.

The submission also gives direct motivation for cross-trajectory graph construction. Figure 3 shows that
state visits substantially exceed unique states in every benchmark (107 vs. 23 in ALFWorld, 58 vs. 16 in
WebShop, 89 vs. 5 in Sokoban, and 16 vs. 7 in DeepResearch), so aggregating the rollout group exposes
shared routes and transitions across trajectories that independent propagation does not represent. Remark 3.1 further specifies that the
induced graph contains only transitions actually observed in the current rollout group and expands with
coverage; RewardFlow does not hallucinate a global environment model.

### W2, Q2 & Q6. State equivalence, representation errors, and transfer to a new domain

State/action preprocessing is standard environment-interface practice in RL: pipelines routinely transform
raw observations into stable representations and reject or mask invalid actions. RewardFlow consumes this
interface while keeping its graph/reward algorithm unchanged. Stable state representation is therefore a
shared RL challenge, not a requirement introduced specifically by RewardFlow.

In the submitted environments, ALFWorld enriches observations with otherwise hidden transformative
properties such as cleaned/heated/cooled; Sokoban uses the structured board directly
(\(f(s)=s\)); DeepResearch clusters semantically similar search states using E5 embeddings and cosine
threshold \(\tau=0.9\); and WebShop uses `[VERIFY FROM CODE: exact state key]`. Invalid ALFWorld
transitions returning “Nothing happens” are removed, whereas invalid WebShop and Sokoban moves produce
self-loops that reverse BFS naturally bypasses. These are localized environment-interface choices; the
downstream RewardFlow algorithm is identical.

Appendix E.1 explicitly frames \(f(\cdot)\) as a modular observation adaptation analogous to standard RL
preprocessing such as frame stacking. It also distinguishes two operations that should not be conflated:
state representation \(f(s)\) determines node identity, whereas the VALID predicate in Appendix E.2 checks
whether an action was parsed, admissible, executed, and produced a genuine state change. The latter removes
spurious transitions rather than redefining state equivalence.

Removing state normalization reduces ALFWorld-3B success from 78.9 to 53.9, while DeepResearch accuracy
varies by only 1.2 points over \(\tau\in[0.80,1.00]\). The former shows that informative states matter;
the latter shows little threshold tuning. To measure equivalence-label errors more directly than a threshold
sweep, we add the controlled merge/split analysis below.

Table 11 also independently removes noisy-transition pruning: performance is 60.2 without pruning,
53.9 without state normalization, and 78.9 with both. Thus, the submission already separates the two
environment-interface components from one another; the new corruption analysis targets the remaining
question of graded equivalence error.

As complementary generalization evidence, Table 3 evaluates entirely novel ALFWorld layouts and
furniture configurations. RewardFlow obtains 66.4/75.0/78.9 overall success at 1.5B/3B/7B versus
GiGPO's 45.3/45.3/71.9. This shows that the submitted preprocessing generalizes beyond the training
layouts; the Math-TIR experiment directly tests the stronger cross-domain question.

We therefore add controlled false-merge/split perturbations on ALFWorld and fixed submitted DeepResearch
rollouts, reporting graph, reward, advantage, and task effects while holding all other inputs fixed.

`[PENDING VERIFIED RESULT: compact ALFWorld and DeepResearch merge/split result and supported conclusion.]`

To answer Q6 behaviorally, we also test a new Math-TIR domain under AlphaApollo's fixed Python-tool
protocol: GRPO, RewardFlow-Raw, and RewardFlow with one frozen general-LLM normalizer. It receives no
answer, reward, future state, or outcome; only the state-key provider changes. We evaluate MATH-500 and
AIME24/25/26 with inference seed 0 and eight samples per problem, reporting mean@8/pass@8/maj@8.
This normalizer is an optional environment adapter used to test a generic interface, not a reward model or
a new component required by the submitted environments; its accuracy, failures, latency, and overhead are
reported separately.

`[PENDING VERIFIED RESULT: Math-TIR table and conclusion about new-domain use of the general interface.]`

### W3 & Q4. Agentic PRM and step-level reward comparisons

Figure 7 already compares an LLM-as-PRM, ArmoRM-8B, and Selene-8B in matched downstream RL;
RewardFlow exceeds the strongest submitted PRM baseline without an auxiliary reward model. Static PRMs
use externally trained scorers, whereas RewardFlow updates its reward structure from current rollouts.

The main-text Figure 7 reports GRPO 50.0, LLM-as-PRM 31.3, ArmoRM 43.8, Selene 48.4, and
RewardFlow 62.8 on ALFWorld-1.5B. This means that the submitted comparison already includes a larger
LLM judge and two 8B reward models while RewardFlow uses no separately trained scorer. We retain this
evidence but do not treat it as a substitute for the reviewer-requested agentic PRMs.

We additionally insert released AgentPRM and Web-Shepherd PRMs into the submitted downstream protocol
on ALFWorld and WebShop, changing only the reward source. These fixed-PRM comparisons are not
reproductions of AgentPRM's iterative Online-DPO or Web-Shepherd's complete WebArena system.

`[VERIFY SUBMISSION: Figure 7 reports RewardFlow 62.8, whereas Appendix F.3 reports 68.8; resolve before quoting.]`

`[PENDING VERIFIED RESULT: AgentPRM-PRM ALFWorld and Web-Shepherd-PRM WebShop rows.]`

We will distinguish supervision, external RM requirements, on-policy adaptation, topology, and environment
in the related-work comparison.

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
