# RewardFlow Rebuttal

> Internal drafting file. Prepare one self-contained OpenReview entry per reviewer.  
> Text marked **Internal drafting note** must be removed before submission.  
> Each reviewer response must remain below 10,000 characters and contain no links or identifying information.  
> Draft results are valid submission evidence. Exclude the recent misconfigured runs from all responses.
> New figures or files cannot be uploaded during rebuttal; present new evidence as compact reviewer-specific tables or text.

# Response to Reviewer JQtu (Score: 3, Confidence: 4)

Thank you for the careful and constructive review. We appreciate that the reviewer recognizes the importance of sparse-reward credit assignment, the interpretability of the state-graph construction, and the breadth of the evaluation. We address the concerns and questions point by point below.

### W1 & Q1. Novelty relative to potential-based reward shaping, reward machines, and trajectory propagation

Thank you for asking us to sharpen the novelty boundary. **The potential-difference form itself is not our claimed novelty; RewardFlow's contribution is the automatic construction of an on-policy, cross-trajectory potential from rollout-induced state topology without a hand-designed potential, symbolic reward machine, or auxiliary reward model.**

**Internal drafting note - how to answer.**

- Lead by agreeing with the distinction instead of defending the finite-difference form as new.
- Explain the pipeline: merge states across current on-policy rollouts, remove invalid transitions, construct the visited state graph, compute a success-oriented potential, and map its differences back to actions.
- Contrast the source of the potential: expert-designed in classical PBRS, symbolic/automaton-based in reward machines, and reconstructed from current raw agent observations in RewardFlow.
- State that the main text will be revised to make this boundary explicit.

**Submission evidence.**

- Appendix F.1 explicitly states that the contribution is upstream of the shaping form.
- Table 4 compares RewardFlow with PBRS, reward machines, and learned FSAs.
- Section 3.2 and Figure 2 describe the rollout-induced cross-trajectory graph.

**Experiment plan.** No new experiment is required for this point. Spend characters on the conceptual distinction and precise submission references.

### W2, Q2 & Q6. State equivalence, representation errors, and task-specific engineering

Thank you for highlighting this central assumption. **RewardFlow uses a shared graph-and-propagation pipeline with an environment-facing state-equivalence interface; the amount of environment-specific work lies in defining a stable state key or semantic aggregation rule, not in redesigning the reward algorithm.**

**Internal drafting note - how to answer.**

- Give one compact environment-by-environment description:
  - ALFWorld: canonical observation plus object-state attributes; invalid actions are removed.
  - WebShop: normalized page/state representation; self-loop or invalid transitions are filtered.
  - Sokoban: structured visual/game state with natural equality.
  - DeepResearch: embedding-based semantic aggregation with a cosine threshold.
- Be explicit that noisy equivalence can cause false merges or false splits and is a genuine limitation.
- Explain what is reusable and what must be adapted for a new environment.
- Avoid claiming that Figure 10 fully answers false-merge/false-split sensitivity.

**Submission evidence.**

- Section 3.2 and Appendices E.1-E.2 specify normalization and invalid-transition filtering.
- Figure 10 reports DeepResearch threshold sensitivity.
- Table 11 removes state normalization and noisy-transition pruning.

**Optional rebuttal experiment.**

- Controlled false-merge / false-split perturbation on one structured environment and, if feasible, DeepResearch.
- Report task metric, node/edge count, reachable-state fraction, and dense-reward coverage in one compact table.
- Use only if the result is verified by the experiment acceptance cutoff; otherwise answer with submission evidence and acknowledge the remaining limitation.

### W3 & Q4. Direct comparison with agentic PRM and step-level reward methods

Thank you for identifying the need for a more precise baseline discussion. **RewardFlow is distinguished from static PRM supervision by deriving dense rewards from current on-policy topology, while the submitted paper already includes both PRM-style empirical comparisons and discussion of directly related agentic methods.**

**Internal drafting note - how to answer.**

- Cite the submitted LLM-as-PRM, ArmoRM, and Selene comparison before discussing missing methods.
- Explain why cross-paper numbers for SPA-RL, OPRLiStar, AgentPRM, or Web-Shepherd are not necessarily matched in environment, model, rollout protocol, or supervision.
- Add a compact conceptual comparison: supervision source, external annotations/RM, on-policy adaptation, cross-trajectory topology, and supported environment.
- Do not imply that citing a method is equivalent to running it.

**Submission evidence.**

- Section 5.3, Figure 7, and Appendix F.3 provide PRM-style comparisons.
- The related-work section discusses SPA-RL, AgentPRM, and Web-Shepherd.

**Optional experiment.** Add a reviewer-named baseline only if its official implementation can be matched without consuming the critical path. Otherwise provide a rigorous comparison of assumptions and explicitly avoid an unmatched numerical claim.

### W4 & Q5. Isolating cross-trajectory topology from preprocessing and reward integration

Thank you for this important attribution question. **The submission separately validates normalization/pruning, propagation choices, action/trajectory reward integration, and GiGPO-matched training, but we agree that these controls do not fully isolate cross-trajectory topology in a single matched experiment.**

**Internal drafting note - how to answer.**

- Start with the claim above; do not overstate the existing ablations.
- Organize existing evidence into four layers:
  1. action vs. trajectory advantage weights;
  2. state normalization and transition pruning;
  3. BFS vs. alternative propagation;
  4. GiGPO-matched training settings.
- Then state the precise missing control: same preprocessing and filtering, but trajectory-only/no-cross-trajectory topology.
- If no new result is available, acknowledge the gap and state the exact camera-ready clarification rather than promising a large experimental program.

**Submission evidence.**

- Figure 8 / Table 6: action- and trajectory-level advantage weights.
- Table 11: state normalization and noisy-transition pruning.
- Tables 10 and 13: propagation alternatives.
- Table 14: GiGPO-matched training settings.

**Priority experiment.**

- Minimum useful arms: matched GiGPO with the same preprocessing/filtering; trajectory-only propagation; full cross-trajectory RewardFlow.
- Add no-merge or graph-free shaping only if the first three arms are already stable.
- Freeze seed, prompt split, decoding, interaction budget, training steps, and checkpoint-selection rule.
- Deliver the verified arms as one compact matched-ablation table; do not plan a new rebuttal figure.

### Q3. Why shortest-hop distance, and what about success probability, transition frequency, or soft propagation?

Thank you for suggesting alternative propagation signals. **Shortest-hop distance is a simple action-cost-aligned design choice rather than a claim of universal optimality, and the submission already compares it with mean-distance and Personalized PageRank propagation.**

**Internal drafting note - how to answer.**

- Explain the deterministic-MDP motivation and immediately state its scope.
- Report that minimum hop distance outperforms mean distance and BFS outperforms PPR in the submitted ablations.
- Explain that success-probability or frequency-weighted propagation is reasonable in stochastic environments but introduces visitation-policy dependence.
- Do not say these untested alternatives fail.

**Submission evidence.**

- Section 4.1 gives the deterministic shortest-distance motivation.
- Table 10 compares minimum and mean distance.
- Table 13 compares BFS and PPR.

**Experiment plan.** No new experiment is required unless a frequency-weighted variant is already implemented and can be verified quickly.

Thank you again for the suggestions. If our responses resolve the concerns, we would be grateful if the reviewer would reconsider the evaluation.

---

# Response to Reviewer gegM (Score: 3, Confidence: 3)

Thank you for the thoughtful review and for recognizing the intuition and empirical promise of topology-aware dense rewards. We agree that the formal presentation and scope can be made more precise, and we address each concern below.

### W1. Self-contained notation and definitions in Sections 4.1-4.2

Thank you for identifying the overloaded notation. **We will separate terminal reward, graph-node potential, trajectory-projected potential, and shaped action reward so that every mathematical object has one role and a direct implementation counterpart.**

**Internal drafting note - how to answer.**

- Explicitly define:
  - terminal outcome reward $r^{\mathrm{term}}$;
  - success-node set $\mathcal S_{\mathrm{succ}}$;
  - graph distance $d_G(s,\mathcal S_{\mathrm{succ}})$;
  - graph potential $\Phi_G(s)$;
  - projected trajectory potential $\phi_t$;
  - shaped action reward $r_t^{\mathrm{shape}}=\phi_{t+1}-\phi_t$.
- Define the unreachable-state and no-success-group conventions.
- Explain the action-level and trajectory-level advantages without reusing $R$.
- Keep the response focused on corrected definitions rather than reproducing the entire method section.

**Submission evidence.** Sections 3.2, 4.1, and 4.2 already contain the construction and equations; the rebuttal should clarify the symbol mapping and state that the presentation will be revised.

**Experiment plan.** None. This is a formal-clarity issue.

### W2. Dependence on state normalization and noisy equivalence

Thank you for emphasizing the difficulty of semantic state identity. **RewardFlow does depend on a meaningful equivalence interface, and the submission evaluates both the necessity of normalization and the sensitivity of semantic aggregation, while noisy false merges/splits remain an explicit limitation.**

**Internal drafting note - how to answer.**

- Reuse the compact four-environment state-equivalence description from the JQtu response, but make this reply self-contained.
- Cite both removal ablation and threshold sensitivity.
- State that structured environments provide exact or near-exact keys, whereas DeepResearch requires approximate aggregation.
- Do not claim robustness to arbitrary semantic aliasing.

**Submission evidence.** Section 3.2, Appendices E.1-E.2, Figure 10, and Table 11.

**Optional analysis.** Use the same controlled false-merge/false-split perturbation as JQtu if available; do not create a separate experiment.

### W3. Scalability to stochastic and open-ended environments

Thank you for raising the scope question. **Our value-approximation statement is restricted to deterministic settings; the DeepResearch results provide empirical evidence under semantic and stochastic observations, not a general stochastic-MDP guarantee.**

**Internal drafting note - how to answer.**

- Separate theorem scope from empirical scope in the first two sentences.
- Acknowledge that DeepResearch gains are smaller than on structured environments.
- Explain the submitted evidence: two model scales, ID/OOD datasets, threshold sensitivity, graph-size statistics, and per-step overhead.
- State the applicability condition: a stable exact or approximate state key and at least one observed success path.
- Add failure modes: partial observability, irreversible transitions, poor exploration, state aliasing, and no-success groups.

**Submission evidence.**

- Table 2: DeepResearch results at 3B/7B.
- Figure 10: semantic-clustering threshold sensitivity.
- Table 8: graph sizes.
- Figure 11: time breakdown.
- Remark 4.1 / Proposition 4.2: deterministic assumption.

**Experiment plan.** Prefer a compact table of diagnostic graph statistics or the shared merge/split analysis over a new open-ended benchmark, which is unlikely to finish within the rebuttal window.

Thank you again for the suggestions. If our responses resolve the concerns, we would be grateful if the reviewer would reconsider the evaluation.

---

# Response to Reviewer CXkL (Score: 4, Confidence: 4)

Thank you for the constructive and balanced review. We appreciate the recognition of RewardFlow's simple topology-based mechanism, broad empirical evaluation, and practical motivation. We address the remaining questions and limitations below.

### W1 & Q1. Exact state equivalence and normalization in each environment

Thank you for requesting environment-specific details. **RewardFlow shares the same graph construction and propagation algorithm across environments, while each environment supplies a state key or semantic aggregation rule appropriate to its observation structure.**

**Internal drafting note - how to answer.**

- Provide the same concise four-environment mapping used above.
- Explain invalid/self-loop filtering separately from state equivalence.
- Emphasize that DeepResearch uses approximate embedding aggregation and report the submitted threshold sensitivity.
- State how a new environment would implement the interface.

**Submission evidence.** Section 3.2, Appendices E.1-E.2, Figure 10, and Table 11.

**Experiment plan.** Reuse the shared merge/split perturbation if completed; otherwise no reviewer-specific run is needed.

### W2 & Q2. When shortest-hop distance is a reliable proxy for value

Thank you for asking us to delimit the theoretical claim. **Shortest-hop potential has a direct value interpretation in the deterministic sparse-reward setting stated in the paper; under stochasticity or partial observability, it should be understood as an empirical progress heuristic over the visited graph.**

**Internal drafting note - how to answer.**

- State the deterministic, fully observed assumptions first.
- Explain why shortest hop aligns with action cost in that setting.
- Mention submitted mean-distance and PPR comparisons.
- Acknowledge that stochastic transition probability and irreversible actions can break the value interpretation.
- Describe DeepResearch as empirical evidence, not proof.

**Submission evidence.** Remark 4.1, Proposition 4.2, Table 10, Table 13, and Table 2.

**Experiment plan.** No new experiment is necessary for the theoretical-scope clarification.

### W3 & limitations. Reproducibility, poor exploration, no-success groups, and failure modes

Thank you for identifying the implementation and limitation details that should be easier to locate. **RewardFlow has explicit behaviors for invalid transitions, unreachable states, and sparse exploration, and we will consolidate these contracts and expand the limitations rather than implying universal graph reliability.**

**Internal drafting note - how to answer.**

- Summarize normalization, invalid-action filtering, graph construction, reverse BFS, projection, and action/trajectory advantage integration.
- State the exact no-success behavior only after checking the final implementation contract; it must not create pseudo-success rewards.
- Cite the rollout-budget robustness result and acknowledge the requirement for at least one success path for topology-based dense propagation.
- List partial observability, wrong aggregation, stochasticity, irreversible actions, and open-ended state spaces as limitations.
- Avoid code links; cite only submitted sections and appendices.

**Submission evidence.**

- Appendices E.1-E.2 and Table 7: implementation details.
- Appendix F.2 and Table 12: exploration behavior.
- Section 4.1: unreachable-state convention.

**Optional validation.** A deterministic all-failure/no-success test can support the explanation if already verified; it should not displace the main writing tasks.
