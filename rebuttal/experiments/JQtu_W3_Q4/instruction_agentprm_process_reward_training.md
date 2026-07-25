# Remote Codex Instruction — AgentPRM as a Fixed Process-Reward Model

> Reviewer mapping: JQtu W3/Q4; AC baseline concern  
> Target table: the submitted PRM comparison table in Sec. 5.3 / Fig. 7 / App. F.3  
> Result file: `result_agentprm_process_reward_training.md`  
> Diagnostics file: `diagnostics_agentprm_process_reward_training.json`  
> Handoff record: `handoff_agentprm_process_reward_training.md`

## Mission

Add the released AgentPRM reward model as a new fixed process-reward source in the exact training and
evaluation pipeline used by the submitted PRM baselines. Train the same RewardFlow-paper policy under
this reward source and report ALFWorld task performance.

This experiment compares **reward estimators under one policy-training protocol**. It does not
reproduce AgentPRM's complete iterative rollout → PRM training → Online-DPO algorithm and must be
labeled `AgentPRM-PRM`, `AgentPRM as PRM`, or equivalent.

## Reviewer question

> The empirical comparison to recent agentic PRM and step-level reward methods, including AgentPRM,
> is limited.

## Assigned machine and GPU

- Machine: `h20-v2`
- Preferred visible physical GPU: `0`
- Preferred GPUs per job: `1`
- h20-v2 GPU `1` is assigned to the concurrent Web-Shepherd-PRM experiment.
- Do not use the A800 machine; A800 GPUs `2,3` are reassigned to equivalence corruption,
  `4,5` are reserved for CoLe, and `6,7` are assigned to GiGPO matched preprocessing.

First test whether the submitted 3B PRM-baseline configuration fits on one H20. If it does not,
report the measured peak allocation and failure point; do not silently take GPU `1`. The fallback is
to run the two PRM baselines sequentially on h20-v2 physical GPUs `0,1` after explicit scheduling.

Process isolation for the preferred concurrent run:

- launch this arm with only physical GPU `0` visible;
- reserve TCP port `31000` for the AgentPRM scorer;
- do not allow Ray, vLLM, SGLang, or a child process to discover/use GPU `1`;
- use an AgentPRM-specific run/output directory;
- record peak memory separately for policy training, rollout inference, and PRM scoring;
- shared Hugging Face downloads may be read from a common cache, but this arm must not mutate another
  arm's model revision or output files.

## Sources and launcher

- RewardFlow repository: `ShawFeng99/RewardFlow-Dev`
- Base branch: `latest`
- AgentPRM repository: `https://github.com/sanjibanc/agent_prm`
- Fixed PRM checkpoint:
  `rl-llm-agent/Llama-3.2-3B-Instruct-reward-alfworld-iter2-70k`
- Do **not** use the released AgentPRM policy checkpoint for this experiment.
- Rebuttal launcher:

```text
exp/neurips_2026_rebuttal/JQtu/W3_Q4_agentprm_process_reward_training.sh
```

Record RewardFlow and AgentPRM Git commits plus the immutable Hugging Face revision. Do not push
unless separately authorized.

## Matched-comparison contract

Use the submitted ALFWorld 3B PRM-baseline arm as the sole reference implementation. Before editing,
locate and report the exact launcher/config/code path used for LLM-as-PRM, ArmoRM, and Selene.

Keep unchanged:

- policy model: `Qwen/Qwen2.5-3B-Instruct`;
- policy initialization;
- ALFWorld prompt, split, action parser, and maximum interaction steps;
- rollout group size and sampling parameters;
- policy optimizer and advantage estimator;
- trajectory-level outcome reward and trajectory-level advantage;
- process-reward-to-step/token projection;
- process reward normalization, clipping, coefficient, and aggregation;
- training seed, steps, checkpoint selection, and evaluation procedure.

Change only:

- the fixed process-reward scorer and the minimum input adapter required by AgentPRM.

Do not add RewardFlow graph construction, state propagation, BFS potentials, state normalization, or
invalid-action filtering unless these are already part of every submitted PRM-baseline arm.

## AgentPRM scorer semantics

AgentPRM is trained to estimate a turn-level state-action value/process score from the interaction
history and current response. Do not invent a new dense-reward transformation.

1. Inspect the official AgentPRM inference/training code and determine:
   - exact prompt/template;
   - whether the model outputs a scalar reward head, token score, or designated-token probability;
   - expected history/action boundary;
   - score range and direction;
   - truncation behavior.
2. Use the official AgentPRM critic input contract. Each scored record must contain:
   - task instruction;
   - current observation;
   - ordered observation/action history;
   - the current policy reason and action;
   - the environment-provided admissible `candidate_actions`.
3. Obtain `candidate_actions` from the same ALFWorld environment state before executing the current
   action. Do not use an empty list, future state, model-generated candidates, or terminal outcome.
   If the submitted rollout path does not expose admissible actions without changing environment
   semantics, stop and report the incompatibility.
4. Use the official AgentPRM prompt template and its custom SGLang-compatible classification path.
   The released implementation sends the rendered conversation to `/classify` and reads the scalar
   from `embedding[0]`; do not replace this with generative log-probabilities or a generic
   `AutoModelForCausalLM` score.
5. Pin the official AgentPRM SGLang fork/commit required to serve the reward-head checkpoint and
   verify one official-format request before RewardFlow integration.
6. Map that official scalar score into the existing submitted PRM-baseline interface.
7. Apply the **same downstream normalization and advantage construction** already used by the
   submitted PRM baselines.
8. If the existing table uses per-step scores directly, use AgentPRM's official per-turn score
   directly. If it uses score differences, apply the same documented transformation to every PRM
   arm. Do not special-case AgentPRM after observing performance.
9. Keep raw AgentPRM scores in diagnostics.

If the official checkpoint cannot produce a well-defined score for the submitted baseline interface,
stop and report the mismatch rather than calling a custom heuristic “AgentPRM”.

## Mandatory tests

1. Existing PRM baselines remain bitwise/numerically unchanged when AgentPRM is not selected.
2. The scorer receives exactly one task/history/current-action record per active environment step.
3. Every request contains the environment-provided candidate-action list from the same pre-action
   state, and a test fails on a missing/empty list where admissible actions should exist.
4. No terminal outcome label or future observation leaks into the scorer input.
5. Batched and single-example AgentPRM scores agree within tolerance.
6. The official `/classify` response and `embedding[0]` extraction are exercised in an integration
   test; generic generation is not used as a fallback.
7. Score direction is verified using official examples or a deterministic synthetic case.
8. Step ordering, masks, trajectory boundaries, and token projection remain unchanged.
9. All-failure and invalid-output cases produce no NaN/Inf.
10. Raw scores, normalized scores, and final process advantages are separately logged.
11. RewardFlow graph/BFS paths are not called.

## Formal protocol

- Environment: ALFWorld
- Policy: `Qwen/Qwen2.5-3B-Instruct`
- Fixed process RM: released AgentPRM 3B ALFWorld reward checkpoint
- Training seed: `0`
- Training steps: `150`
- Selected checkpoint: step `150`
- Inference seeds: `0,1,2`
- All remaining hyperparameters: exactly the submitted ALFWorld 3B PRM-table protocol
- Resume: disabled

Do not substitute the AgentPRM paper's Llama policy, Online-DPO optimizer, 400-step iterations, or
Best-of-N evaluation.

## Execution sequence

### Phase 0 — Existing-table audit

Report:

- exact submitted PRM baseline launcher/config;
- scorer interface and reward tensor shape;
- normalization/coefficient/advantage integration;
- repository status and commits;
- one-GPU memory estimate;
- proposed AgentPRM input/output adapter.

### Phase 1 — Scorer and integration smoke

- Reproduce a small official AgentPRM scoring example or 5–20 official-format ALFWorld turns.
- Run focused tests.
- Run a 2-rollout scoring-only pass through the RewardFlow PRM baseline interface.
- Run a 5-step training smoke on h20-v2 physical GPU `0`.
- Verify finite losses and record peak GPU memory.

### Phase 2 — Formal training and evaluation

- Formal training is blocked until the official prompt, candidate-action source, reward-head serving
  path, scalar extraction, normalization, and one-GPU memory layout are frozen in the resolved config.
- One training run with training seed `0`.
- Train to step `150`; select step `150`.
- Evaluate inference seeds `0,1,2`.
- Report every seed plus mean/std explicitly as inference-seed variation.

Required diagnostics:

- raw/normalized PRM score distribution;
- nonzero process-reward coverage;
- score/outcome correlation on training rollouts;
- invalid/parse/truncation rates;
- PRM inference latency and total training overhead;
- task success and action count.

## Allowed and forbidden claims

Allowed:

> Under the same policy-training and evaluation pipeline used for our submitted PRM baselines,
> replacing the process-reward source with the released AgentPRM reward model yields X.

Forbidden:

- “We reproduced the complete AgentPRM algorithm.”
- “This is AgentPRM's official policy result.”
- “AgentPRM and RewardFlow use identical supervision or compute.”
- treating inference seeds as independent training seeds.
- filling AgentPRM cells for WebShop/Sokoban or averaging this ALFWorld-only result across unsupported
  environments.

## Handoff

Use the `experiment-handoff` packer and inspect:

```text
agentprm_process_reward_training.handoff.zip
```

Package only configs, raw metrics, compact figures/tables, bounded logs, adapter provenance, and
diagnostics. Exclude checkpoints, model caches, credentials, `.env`, and whole run directories.
