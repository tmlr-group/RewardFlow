# RewardFlow Rebuttal Strategic Audit

> Purpose: verify that every reviewer concern receives a direct answer supported by admissible evidence,
> without volunteering avoidable weaknesses or making claims stronger than the evidence.
>
> Status meanings:
> - `READY`: the response can stand using submitted evidence and precise wording.
> - `CONDITIONAL`: the response is structurally complete but a planned result must be verified before the
>   corresponding new claim is inserted.
> - `VERIFY`: an implementation fact or paper inconsistency must be resolved before submission.

## 1. Audit criteria

A reviewer response is strategically complete only if it:

1. answers the exact question in the first paragraph rather than beginning with background;
2. distinguishes submitted evidence from new rebuttal evidence;
3. gives the strongest relevant quantitative evidence already in the paper;
4. acknowledges only the boundary necessary to answer the question;
5. does not convert a shared RL assumption into a RewardFlow-specific weakness;
6. does not call an unmatched or partial reproduction a complete reproduction;
7. does not infer a stochastic guarantee from empirical open-ended results;
8. does not insert any new number before provenance and configuration verification.

## 2. Concern-by-concern audit

| Reviewer concern | Direct answer in current draft | Evidence used | Status | Remaining gate / risk |
|---|---|---|---|---|
| JQtu W1/Q1: novelty vs. PBRS, reward machines, trajectory propagation | Primary novelty is the rollout-induced cross-trajectory state-transition graph as a shared optimization object for LLM agentic RL; reward propagation and shaping are its downstream estimator | Sec. 3.2, Fig. 2/3, Remark 3.1, App. F.1, Table 4 | READY | Keep graph construction primary; do not present potential difference, BFS, or preprocessing as independent headline novelties |
| JQtu W2/Q6: dependence on state normalization and transfer to new environments | State/action preprocessing is a shared RL environment interface; the graph/reward algorithm remains fixed; Math-TIR tests a new domain with a general normalizer | App. E.1/E.2, Table 3, Table 11, Fig. 10, E13 | CONDITIONAL | Math-TIR result must show a meaningful graph/state-sharing signal, not only final math accuracy |
| JQtu Q2: incorrect merge/split sensitivity | Threshold and removal ablations are complemented by direct controlled corruption | Table 11, Fig. 10, E2/E3/E12 | CONDITIONAL | Report corruption definition and graph/reward/advantage effects even if task result is weak |
| JQtu W3/Q4: missing AgentPRM/Web-Shepherd | Submitted static-PRM evidence is retained; released PRMs are inserted as fixed reward sources under matched downstream training | Fig. 7, App. F.3, E11a/E11b | CONDITIONAL | Label as `AgentPRM-PRM`/`Web-Shepherd-PRM`; never claim complete method reproduction |
| JQtu W4/Q5: component attribution vs. GiGPO | Correct the premise: repeated-state grouping and two-level advantages are shared; matched preprocessing isolates the auxiliary interface from the complete graph estimator | Tables 6/10/11/13/14, E1 | CONDITIONAL | This is the highest-risk result dependency; do not claim graph/BFS individually isolated |
| JQtu Q3: shortest path vs. probability/frequency/soft propagation | Shortest hop is action-cost aligned under stated deterministic assumptions; mean distance and PPR were tested; probability/frequency remain untested alternatives | Remark 4.1, Prop. 4.2, Cor. 4.3, Prop. 4.4, Tables 10/13 | READY | Do not say probability/frequency are inferior |
| gegM W1: notation not self-contained | Define one symbol for terminal outcome, graph potential, trajectory projection, shaped reward, local advantage, global advantage, and token broadcast | Secs. 4.1-4.2 | READY | Present as clarification, not an algorithmic correction or newly discovered flaw |
| gegM W2: noisy equivalence | State preprocessing is a shared RL interface; submitted removal/threshold evidence plus controlled corruption address reliability | App. E.1/E.2, Table 11, Fig. 10, E2/E3/E12 | CONDITIONAL | Do not repeat “RewardFlow is more sensitive”; focus on measured robustness |
| gegM W3: stochastic/open-ended scalability | Separate deterministic theorem scope from empirical scope; give detailed DeepResearch ID/OOD evidence and add Math-TIR | Table 2, Fig. 10, E12/E13 | CONDITIONAL | Do not use Table 8/Fig. 11 as DeepResearch evidence; they cover structured environments |
| CXkL Q1: exact equivalence per environment | State keys and invalid-action rules are listed separately and framed as standard RL environment interfaces | App. E.1/E.2, Figs. 12-26 | VERIFY | Exact WebShop state serialization and DeepResearch invalid-transition rule still require code verification |
| CXkL Q2: when shortest hop is reliable | State the deterministic/unit-action-cost condition, submitted alternatives, and empirical interpretation outside it | Remark 4.1, Prop. 4.2, Tables 10/13, Table 2 | READY | Avoid any stochastic value guarantee |
| CXkL W3/limitations: implementation, poor exploration, no-success groups | Consolidate the pipeline and configs; no-success is a shared sparse-reward exploration condition; give limited-rollout evidence | Table 5, Table 7, Table 8, Table 12, Fig. 11, App. F.2 | READY with verification | Verify exact default implementation behavior; avoid implying topology creates reward without a success path |
| Meta-review: normalization, attribution, rigor | E13 addresses transfer; E1 attribution; notation rewrite and scoped theory address rigor; E2/E12 address equivalence noise | All above | CONDITIONAL | Overall rebuttal remains conditional on E1 and at least one convincing equivalence/generalization result |

## 3. Self-exposure audit

### Removed or reframed

- Removed the statement that RewardFlow is *more sensitive* to equivalence errors. Stable observation/state
  interfaces are framed as a shared RL challenge.
- Removed language that described \(f^{-1}\) as a newly discovered mathematical defect. The response now
  directly defines projection by lookup.
- Removed proactive emphasis that DeepResearch gains are “smaller” or “modest.” The response reports the
  seven-dataset evidence and keeps only the necessary theorem boundary.
- Removed a broad list of failure modes from the gegM response. Those details belong only in the CXkL
  limitations answer, where they were explicitly requested.
- Replaced the claim that graph-free shaping would be “arbitrary” with a positive account of the clean
  controls actually supplied: matched preprocessing, min/mean distance, and BFS/PPR.
- Replaced “no task-semantic knowledge” with the narrower defensible claim: no expert-provided reward
  potential or symbolic reward machine.

### Necessary admissions that should remain

- The potential-difference form itself is not the novelty. This directly neutralizes the novelty criticism and
  is already stated in Appendix F.1.
- Success-probability and transition-frequency propagation were not tested. The answer immediately pairs
  this with tested mean-distance and PPR alternatives.
- The deterministic theorem is not a stochastic guarantee. DeepResearch and Math-TIR are empirical
  evidence, not proof.
- AgentPRM-PRM and Web-Shepherd-PRM are fixed-reward-source comparisons, not full reproductions.
- A no-success rollout group contains no success signal to propagate. This is framed as shared with
  GRPO/GiGPO rather than unique to RewardFlow.

### Claims intentionally not reused from the paper

- Do not foreground the Appendix F.1 phrase “policy invariance guarantee” in the rebuttal unless the
  discount convention and shaping equation have been re-audited against the exact PBRS theorem. The
  current reply uses only the narrower telescoping/trajectory-ordering statement.
- The internal chronology supports treating the rollout-induced cross-trajectory state-transition graph as
  RewardFlow's primary novelty. Do not mention the prior ICLR submission or private submission chronology
  in the rebuttal. Use “to our knowledge” and define the object precisely: a unified graph constructed by
  merging equivalent states and consolidating valid transitions across a group of on-policy LLM-agent
  trajectories, used to augment existing agentic RL optimization.
- Treat reverse BFS, success-oriented potentials, potential differences, and advantage integration as the
  self-consistent downstream reward-estimation logic enabled by the graph, not as four separate novelty
  claims.
- Do not call the sampled graph a complete or ground-truth environment graph. Remark 3.1 supports an
  observed valid subgraph, with approximate node aggregation in DeepResearch.
- Do not use the structured-environment graph-size/runtime tables as evidence of DeepResearch or Math-TIR
  scalability.

## 4. Evidence admission gates

No new result may enter the reviewer-facing text unless all boxes are checked:

- [ ] exact run ID and machine/GPU allocation;
- [ ] repository commit and dirty-status record;
- [ ] resolved training/evaluation config;
- [ ] training seed and inference/sample seed roles;
- [ ] selected checkpoint and selection rule;
- [ ] matched baseline protocol verified;
- [ ] metric calculation independently checked;
- [ ] graph/state diagnostics consistent with the claimed mechanism;
- [ ] claim wording does not exceed what the experiment isolates;
- [ ] result is not one of the excluded misconfigured runs.

## 5. Experiment-specific self-exposure gates

| Experiment | Strategic value | Self-exposure risk | Safe admission rule |
|---|---|---|---|
| E1 GiGPO + matched preprocessing | Directly answers the AC/JQtu attribution concern | If preprocessing closes the entire gap, the graph-estimator claim is weakened | Admit only after technical verification, regardless of sign; describe exactly the preprocessing effect and residual estimator difference without decomposing BFS/topology further |
| E2/E3 ALFWorld corruption | Direct false-merge/split sensitivity | Extreme synthetic corruption can be mistaken for natural error rates | Always say “controlled injected” and report requested/realized rates; never call them observed semantic errors |
| E12 DeepResearch corruption | Adds mechanism evidence in an open semantic environment | Could be misread as end-to-end stochastic robustness | Keep trajectories/outcomes fixed and claim only reward/advantage distortion under additional label noise |
| E11a AgentPRM-PRM | Adds a named agentic PRM reward source | A nonfunctional adapter or out-of-domain scorer would look like a strawman baseline | Require official scorer-path sanity, finite/nondegenerate score distribution, and correct direction before reviewer admission; label as fixed-PRM downstream training |
| E11b Web-Shepherd-PRM | Adds a named web PRM | Domain-transfer/checklist failure may dominate the comparison | Require native WebRewardBench gate plus computable held-out WebShop preference behavior; disclose checklist/domain-transfer failures and never claim full Web-Shepherd reproduction |
| E13 Math-TIR LLMNorm | Tests a new domain and generic state-key interface | A large normalizer could appear to contradict RewardFlow's lightweight/no-auxiliary-model motivation | Present it as an optional state adapter, never as the RewardFlow core or a reward model; report latency/failures separately; require nontrivial sharing and low false merges before using the portability claim |

Result direction is not an acceptance criterion. “Admission” means that the implementation and metric are
valid enough to discuss; an unfavorable but valid result must not be converted into a favorable claim.

## 6. Current decision

The reply plan covers every reviewer concern, but it is not yet fully submission-ready:

1. `E1 GiGPO + matched preprocessing` is the critical evidence for component attribution.
2. `E2/E12` must provide direct equivalence-error evidence beyond threshold sensitivity.
3. `E13 Math-TIR` must demonstrate the general state-key/graph interface, not merely add a math benchmark.
4. `E11a/E11b` strengthen the PRM response but can fall back to submitted Figure 7 plus an explicit scope
   statement if the new runs are not verified.
5. WebShop and DeepResearch implementation facts and the paper's internal numeric inconsistencies must be
   resolved before removing audit markers.
