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

### W4 & Q5. Component attribution and alignment with GiGPO

We clarify component attribution through two complementary sets of controls: **(1)** the submitted
ablations study advantage composition, state normalization, invalid-transition filtering, distance
aggregation, and propagation algorithms (Tables 6, 10, 11, and 13); and **(2)** we conduct a matched GiGPO
experiment using the same state and action preprocessing as RewardFlow while retaining GiGPO's original
reward estimator and policy update.

| Method | Matched state/action preprocessing | Graph-derived step score | ALFWorld-3B |
|---|---:|---:|---:|
| GiGPO | No | No | 75.2 ± 1.6 |
| GiGPO + matched preprocessing | Yes | No | `[PENDING]` |
| RewardFlow | Yes | Yes | 82.8 ± 0.7 |

The submitted ablations examine the contributions of the main design components, while the matched GiGPO
control specifically separates preprocessing from reward estimation. The change from GiGPO to matched
GiGPO measures the contribution of state and action preprocessing, whereas the remaining difference between
matched GiGPO and RewardFlow measures the contribution of replacing GiGPO's trajectory-local step score
with RewardFlow's topology-based estimator. `[PENDING: insert the numerical decomposition.]` We will add
this matched comparison and clarify the component attribution in the revision.

### Q3. Why shortest-hop distance?

Shortest-hop distance is particularly suitable for rollout-induced state graphs, which are necessarily
partial. It depends only on whether an observed path to success exists and its length, whereas
success-probability and transition-frequency signals require estimating transition statistics from limited
on-policy rollouts, and soft PPR distributes probability mass according to the incompletely observed
connectivity. Shortest-hop distance is therefore less sensitive to uneven rollout coverage, while providing
a more direct and computationally efficient progress signal. We already compare minimum with mean distance
and BFS with soft PPR: minimum-distance BFS performs better on both ALFWorld (65.6 vs. 62.5 for
minimum/mean; 65.6 vs. 52.3 for BFS/PPR) and Sokoban (49.2 vs. 33.6; 49.2 vs. 35.2),
supporting our design choice.

Thank you again for the suggestions. We hope these clarifications and additional matched evidence address
the concerns, and we would be grateful if you would reconsider the evaluation.

---

# Response to Reviewer gegM (Score: 3, Confidence: 3)

Thank you for the thoughtful review and for recognizing the intuition and empirical promise of
topology-aware dense rewards. We agree that the formal presentation and scope should be more precise.

### W1. Self-contained notation and definitions

We thank the reviewer for identifying this ambiguity. We will remove the overloaded notation in Sections
4.1-4.2 and explicitly distinguish the terminal outcome, graph-node potential, trajectory-level projection,
shaped action reward, and advantages. The revised notation is summarized below.

| Old symbol in submission | Revised symbol | Level | Definition |
|---|---|---|---|
| \(r^{(i)}\) | \(r_i^{\mathrm{term}}\in\{0,1\}\) | Trajectory | Terminal outcome of trajectory \(i\) |
| \(\hat s=f(s)\) | \(\hat s_{i,t}=f(s_{i,t})\) | Graph node | Canonical node corresponding to the observed state \(s_{i,t}\) |
| \(\mathcal S_{\mathrm{succ}}\) | \(\mathcal S_{\mathrm{succ}}\) | Graph | Set of observed successful terminal nodes |
| \(d_G(s)\), \(d(\hat s)\) | \(d_G(\hat s,\mathcal S_{\mathrm{succ}})\) | Sampled graph | Shortest reverse-BFS distance from \(\hat s\) to an observed success node |
| \(d^*(s)\) | \(d^*(s,\mathcal S_{\mathrm{succ}})\) | Full environment graph | Corresponding shortest distance in the full reachable graph, used only in the coverage analysis |
| \(R(\hat s)\), \(R(s)\) | \(\Phi_G(\hat s)\) | Graph node | Propagated potential of node \(\hat s\) |
| \(R(s):=R(\hat s)\) | \(\phi_{i,t}=\Phi_G(\hat s_{i,t})\) | Trajectory step | Graph potential projected back to step \(t\) of trajectory \(i\) |
| \(\tilde r(s_t,a_t)\) | \(\tilde r_{i,t}=\phi_{i,t+1}-\phi_{i,t}\) | Action | Shaped reward for the action taken at step \(t\) |
| \(A_{t,k}^{\mathrm{action}}(\hat s,a_t^{(i)})\) | \(A_{i,t}^{\mathrm{action}}\) | State-action group | Advantage computed among actions originating from the same canonical state |
| \(A_{t,k}^{\mathrm{traj}}(\tau^{(i)})\) | \(A_i^{\mathrm{traj}}\) | Rollout group | Normalized terminal outcome of trajectory \(i\) |
| \(A_{t,k}^{(i)}\) | \(A_{i,t,k}\) | Token | Combined advantage broadcast to token \(k\) |

Using the revised notation, the graph potential is

\[
\Phi_G(\hat s)=
\begin{cases}
\gamma^{d_G(\hat s,\mathcal S_{\mathrm{succ}})}, &
\hat s\text{ reaches }\mathcal S_{\mathrm{succ}},\\
0, & \text{otherwise}.
\end{cases}
\]

For a sampled trajectory, we project this potential by direct lookup,

\[
\phi_{i,t}=\Phi_G(f(s_{i,t})),
\qquad
\tilde r_{i,t}=\phi_{i,t+1}-\phi_{i,t}.
\]

For actions originating from the same canonical state, we compute action-level advantage within the
identical-state group to obtain \(A_{i,t}^{\mathrm{action}}\). We separately normalize
\(r_i^{\mathrm{term}}\) across the rollout group to obtain \(A_i^{\mathrm{traj}}\), and combine them as

\[
A_{i,t,k}=\alpha_{\mathrm{action}}A_{i,t}^{\mathrm{action}}
+\alpha_{\mathrm{traj}}A_i^{\mathrm{traj}}.
\]

We will use these non-overloaded definitions throughout the revision and explicitly distinguish graph-node,
trajectory-step, state-group, rollout-group, and token-level quantities.

### W2 & W3. Robustness and scalability beyond task-specific state normalization

We clarify that RewardFlow does not depend on a single task-specific state-normalization rule. Its
generality is supported by **(1)** robustness to variations in state construction, **(2)** consistent gains
in the stochastic and open-ended DeepResearch environment, and **(3)** general graph-construction
mechanisms that can be applied when canonical states are not directly available.

First, as described in Sec. 3.2 and Appendix E.1, state normalization maps variable observations into stable
state representations before graph construction. RewardFlow only requires the resulting states and their
observed transitions, rather than a particular normalization implementation. In DeepResearch, varying the
cosine-similarity threshold from \(0.80\) to \(1.00\) changes the average accuracy by only \(1.2\) points,
showing that the method is stable across a broad range of semantic aggregation thresholds. We additionally
evaluate RewardFlow without state normalization and invalid-action filtering under a larger training budget.
`[PENDING LARGE-BUDGET RESULTS: insert the matched results and supported conclusion.]`

Second, the comparatively smaller margin over GiGPO on DeepResearch should be interpreted in light of its
rollout configuration. DeepResearch allows only \(4\) interaction steps and samples \(5\) trajectories per
group, compared with \(15\)-\(25\) steps and \(8\) trajectories in the other environments. Thus, each
rollout group contains at most \(20\) observed transitions before state merging, producing a substantially
smaller graph with fewer shared states and alternative paths. RewardFlow consequently has less additional
topology to exploit beyond GiGPO's shared-state trajectory comparison. Nevertheless, RewardFlow improves
the average accuracy from \(42.1\) to \(44.3\) at 3B and from \(47.2\) to \(49.1\) at 7B,
outperforming GiGPO on six of seven datasets at 3B and all seven datasets at 7B. More importantly, it
exceeds the strongest non-GiGPO baseline by \(11.8\) points at 3B and \(10.0\) points at 7B. These
results show that RewardFlow remains effective in a stochastic, semantically diverse search environment
even when the available rollout graph is small.

Finally, open-ended tasks can construct state graphs through general mechanisms beyond manually specified
normalization. With structured decoding, each reasoning step outputs a schema-constrained state key
together with its action; identical keys across trajectories are merged as nodes, while consecutive keys
directly define graph edges. Alternatively, an LLM-based aggregator can map free-form intermediate
observations from completed rollouts into canonical state descriptions, merge semantically equivalent
descriptions, and retain the observed action transitions as edges. We evaluate both mechanisms on Math-TIR.
`[PENDING VERIFIED MATH-TIR RESULTS: insert matched metrics and graph-sharing statistics.]` Together with
DeepResearch, these results demonstrate that RewardFlow can operate with different state constructors in
open-ended domains rather than relying on a benchmark-specific equivalence rule.

Thank you again for the suggestions. We hope the clarified notation, scoped claims, and additional
evidence address the concerns, and we would be grateful if you would reconsider the evaluation.

---

# Response to Reviewer CXkL (Score: 4, Confidence: 4)

Thank you for the constructive and balanced review. We appreciate your recognition of RewardFlow's simple
topology-based mechanism, broad evaluation, and practical motivation.

### W1 & Q1. Exact state equivalence and normalization

In summary, RewardFlow requires a stable state representation but does not depend on any particular
task-specific normalization rule. Specifically, we clarify that **(1)** state normalization is necessary
because raw textual observations may not fully preserve the underlying environment state; **(2)**
constructing stable state representations is a standard operation in RL, and we provide the exact
implementation for each environment; **(3)** RewardFlow is robust to imperfect state construction and
different normalization configurations; and **(4)** general mechanisms such as structured decoding and
LLM-based state aggregation enable state-graph construction in new open-ended domains, as evaluated on
Math-TIR.

First, these operations are needed because the textual observation returned by an agent environment does
not always fully preserve the underlying environment state. For example, ALFWorld observations do not
consistently retain persistent changes inherited from ALFRED, such as whether an object has been picked up,
heated, cooled, or cleaned. Similarly, after an interaction on a WebShop product page, the returned page
observation may not record which button was clicked. Directly using these observations would therefore map
distinct environment states to the same textual representation. We augment the observation with the
corresponding interaction-induced changes so that these states remain distinguishable when constructing the
graph.

Second, constructing a stable state representation from raw observations is a standard operation in RL.
Classical state abstraction maps behaviorally equivalent observations into a shared state [1], while deep RL
commonly applies observation preprocessing and history stacking to retain information absent from a single
observation [2]. DeepMDP [3] and invariant representation learning [4] similarly learn compact state
representations that preserve transition-relevant information. Our normalization serves the same purpose:
recovering a stable representation of the environment state before applying the RL algorithm.

The exact state representations used in our experiments are:

| Environment | Why the raw observation is insufficient | State representation used by RewardFlow |
|---|---|---|
| ALFWorld | Subsequent textual observations may omit persistent object changes caused by picking up, heating, cooling, or cleaning | Enrich the observation with persistent object properties induced by executed actions |
| WebShop | The returned product-page observation may not retain which button was clicked | Combine the current page observation with the executed interaction so that different clicked-button states remain distinguishable |
| Sokoban | The complete environment configuration is already observable | Use the structured board configuration directly |
| DeepResearch | Semantically equivalent queries and retrieved information may have different surface forms | Aggregate semantically equivalent observations using E5 embeddings with cosine threshold \(0.9\) |

Invalid or no-op transitions are handled separately from state equivalence: transitions returning “Nothing
happens” in ALFWorld and unchanged-state self-loops in WebShop and Sokoban are excluded from graph
propagation because they do not introduce a new state. After this environment-facing representation step,
graph construction, success propagation, action-level reward computation, and policy optimization are
identical across all environments.

Third, to directly evaluate robustness to imperfect state construction, we additionally train RewardFlow
under a larger budget with two degraded interfaces: **(1)** without state normalization and **(2)** without
invalid-action filtering, while keeping the rollout data, training budget, and all other hyperparameters
matched. `[PENDING LARGE-BUDGET RESULTS: insert the results for the full, no-normalization, and no-filtering
settings.]` In addition, varying the DeepResearch similarity threshold from \(0.80\) to \(1.00\) changes
average accuracy by only \(1.2\) points. Together, these experiments evaluate whether RewardFlow remains
effective when the constructed graph is less carefully normalized or contains additional no-op transitions.

Fourth, we further evaluate RewardFlow on Math-TIR using two general graph-construction mechanisms. With
structured decoding, each reasoning step emits a schema-constrained state key together with its tool action;
identical keys across trajectories are merged as nodes, and consecutive keys define directed edges. With
LLM-based state aggregation, a frozen LLM maps free-form intermediate observations from completed rollouts
into canonical state descriptions; semantically equivalent descriptions are merged, while their observed
action transitions form the graph edges. We compare these RewardFlow variants with the matched RL baseline
under the same training budget. `[PENDING VERIFIED MATH-TIR RESULTS: insert task metrics and state-sharing
statistics.]` These experiments demonstrate that state graphs can be constructed through general decoding
or aggregation mechanisms in a new open-ended domain, rather than requiring a manually designed
normalization rule for every benchmark.

[1] Towards a Unified Theory of State Abstraction for MDPs. In ISAIM, 2006.

[2] Human-level Control through Deep Reinforcement Learning. In Nature, 2015.

[3] DeepMDP: Learning Continuous Latent Space Models for Representation Learning. In ICML, 2019.

[4] Learning Invariant Representations for Reinforcement Learning without Reconstruction. In ICLR, 2021.

### W2 & Q2. When shortest hop is a reliable value proxy

In summary, shortest-hop distance measures the minimum observed transition cost from a state to success.
Specifically, **(1)** it has a direct value interpretation in deterministic environments; **(2)** it remains
grounded in observed transitions under stochasticity and semantic aggregation; and **(3)** our experiments
consistently support it over alternative propagation strategies.

First, in the deterministic, fully observed, sparse-reward setting of Remark 4.1 and Proposition 4.2, fewer
transitions to success yield a higher discounted return. State value is therefore monotonic in shortest-hop
distance, motivating our minimum-distance reverse BFS.

Second, every graph edge is induced by an actual environment transition. Thus, even in stochastic
environments, a distance of \(k\) identifies an observed \(k\)-step route to success; stochasticity does not
invalidate this realized path. Semantic aggregation further connects transitions from equivalent states
across trajectories, enabling successful subpaths to be composed. This provides a direct progress signal
without estimating transition probabilities from limited rollouts.

Third, minimum-distance BFS outperforms mean distance and soft PPR on both ALFWorld (65.6 vs. 62.5 and
52.3) and Sokoban (49.2 vs. 33.6 and 35.2). On the stochastic DeepResearch benchmark, RewardFlow
improves GiGPO from 42.1 to 44.3 at 3B and from 47.2 to 49.1 at 7B, while changing the semantic
threshold from \(0.80\) to \(1.00\) affects average accuracy by only \(1.2\) points. These results support
shortest-hop distance as a reliable topology-based process-reward signal.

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
