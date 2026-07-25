# Remote Codex Instruction — Web-Shepherd as a Fixed Process-Reward Model

> Reviewer mapping: JQtu W3/Q4; AC baseline concern  
> Target table: the submitted PRM comparison table in Sec. 5.3 / Fig. 7 / App. F.3  
> Result file: `result_webshepherd_process_reward_training.md`  
> Diagnostics file: `diagnostics_webshepherd_process_reward_training.json`  
> Handoff record: `handoff_webshepherd_process_reward_training.md`

## Mission

Add the released text-only Web-Shepherd model as a fixed process-reward source in the exact WebShop
policy-training pipeline used by the submitted PRM baselines. Train the same policy under this reward
source and report WebShop task performance.

This is a matched **fixed-PRM reward-source comparison**, not a reproduction of Web-Shepherd's
WebArena-lite verifier/search system. Label the arm `Web-Shepherd-PRM` or `Web-Shepherd as PRM`.

## Reviewer question

> The empirical comparison to recent agentic PRM and step-level reward methods, including
> Web-Shepherd, is limited.

## Assigned machine and GPU

- Machine: `h20-v2`
- Preferred visible physical GPU: `1`
- Preferred GPUs per job: `1`
- h20-v2 GPU `0` is assigned to the concurrent AgentPRM-PRM experiment.
- Do not use the A800 machine; A800 GPUs `2,3` are reassigned to equivalence corruption,
  `4,5` are reserved for CoLe, and `6,7` are assigned to GiGPO matched preprocessing.

First test whether the submitted 3B PRM-baseline configuration plus Web-Shepherd fits on one H20.
If it does not, report the measured peak allocation and failure point; do not silently take GPU `0`.
The fallback is sequential execution on h20-v2 physical GPUs `0,1` after explicit scheduling.

Process isolation for the preferred concurrent run:

- launch this arm with only physical GPU `1` visible;
- reserve TCP port `32000` for the Web-Shepherd scorer;
- do not allow Ray, vLLM, SGLang, or a child process to discover/use GPU `0`;
- use a Web-Shepherd-specific run/output directory and checklist cache;
- record peak memory separately for policy training, rollout inference, and PRM scoring;
- shared Hugging Face downloads may be read from a common cache, but this arm must not mutate another
  arm's model revision or output files.

## Sources and launcher

- RewardFlow repository: `ShawFeng99/RewardFlow-Dev`
- Base branch: `latest`
- Web-Shepherd repository: `https://github.com/kyle8581/Web-Shepherd`
- Primary fixed PRM: the official released 3B text-only checkpoint resolved by the repository,
  currently `WebShepherd/WebShepherd_3B` or its official alias.
- Do not use an 8B checkpoint unless the 3B release is unavailable and the user approves the change.
- Rebuttal launcher:

```text
exp/neurips_2026_rebuttal/JQtu/W3_Q4_webshepherd_process_reward_training.sh
```

Record both Git commits and immutable Hugging Face model/dataset revisions.

## Matched-comparison contract

Use the submitted WebShop 3B PRM-baseline arm as the sole reference. Before editing, locate and
report the exact launcher/config/code used for LLM-as-PRM, ArmoRM, and Selene.

Keep unchanged:

- policy model and initialization;
- WebShop prompt, split, action parser, and maximum interaction steps;
- rollout group size and decoding;
- optimizer and advantage estimator;
- trajectory-level WebShop outcome reward/score and trajectory-level advantage;
- process-reward projection, normalization, clipping, coefficient, and aggregation;
- training seed, training steps, checkpoint selection, and evaluation;
- all environment-facing observations and actions.

Change only:

- the fixed process-reward scorer;
- the minimum deterministic Web-Shepherd input/checklist adapter.

Do not add RewardFlow graph/BFS rewards to this arm.

## Web-Shepherd scorer semantics

Web-Shepherd judges web-agent progress using a task checklist and interaction trajectory.

1. Use the official `text_only` input path.
2. Use the official score/log-probability extraction used by
   `src/evaluate_web_reward_bench.py`.
3. WebShop has no WebRewardBench ground-truth checklist. Use official checklist generation once per
   unique WebShop task/instruction, cache it, and reuse it for every rollout and training step of
   that task.
4. Checklist generation must not see:
   - terminal success;
   - final WebShop score;
   - future observations/actions;
   - RewardFlow rewards.
5. Freeze checklist-generation decoding and cache before formal training. Never regenerate
   checklists based on policy performance.
6. Map the official per-step Web-Shepherd score into the existing submitted PRM-baseline interface,
   then reuse the table's identical normalization/advantage integration.
7. Preserve raw scores, generated checklist IDs, parse failures, and truncation flags.
8. Freeze the WebShop-to-Web-Shepherd input mapping as:
   - `intent`: the immutable WebShop task instruction;
   - `text_observation`: the exact current model-visible WebShop observation;
   - `thought_history` / `action_history`: parsed prior policy turns in original order;
   - current `thought` / `action`: the current policy turn;
   - history context: the official most recent 10 prior steps;
   - `current_url` / `start_url`: the actual environment-exposed URL/page identifier when available;
     otherwise the empty string only if the official prompt supports omission. Do not fabricate
     semantic URL content.
9. Freeze official checklist generation at `temperature=0`, `num_generate=1`, once per task.
10. Freeze formal judgment at `input_type=text_only`, `use_log_probs=true`,
    `num_generate=5`, and `temperature=1.0`, matching the official launcher.
11. Fix the scorer decoding seed to `0` and deterministic request ordering when the serving stack
    supports it. If the API does not expose a seed, record that limitation and cache all raw
    judgments used during training.
12. Aggregate the five judgments using the official `judge_probs`/evaluation aggregation logic.
    Do not select, average, or threshold responses with a new rule after observing policy results.
13. Parse/score failures must use the exact fallback already defined for every submitted PRM-table
    arm. If no common fallback exists, stop before formal training rather than silently assigning
    zero or dropping the step.

If Web-Shepherd cannot score WebShop steps through its official text-only interface without a
substantially new prompt or heuristic, stop and report the domain/interface mismatch.

## Mandatory tests

1. Existing PRM arms are unchanged when Web-Shepherd is not selected.
2. Checklist generation is once per task and cached deterministically.
3. No future or terminal outcome information leaks into checklist/scorer inputs.
4. Same task always uses the same checklist across rollouts and seeds.
5. Batched and single-example scores agree within tolerance.
6. A schema test checks all official fields, the last-10-step history boundary, and actual/empty URL
   behavior.
7. Formal scorer settings are exactly `text_only/log_probs/num_generate=5/temperature=1.0`.
8. The official five-judgment aggregation is exercised in an integration test.
9. Step/trajectory/token ordering and masks remain unchanged.
10. Parse failures and all-failure groups produce no NaN/Inf.
11. Raw score, normalized score, and final process advantage are logged separately.
12. RewardFlow graph/BFS paths are not called.

## Formal protocol

- Environment: WebShop
- Policy/model initialization: exactly the submitted WebShop 3B PRM-table arm
- Fixed process RM: official Web-Shepherd 3B text-only checkpoint
- Training seed: `0`
- Training steps: `150`
- Selected checkpoint: step `150`
- Inference seeds: `0,1,2`
- All other hyperparameters: exactly the submitted WebShop 3B PRM-table protocol
- Resume: disabled

## Execution sequence

### Phase 0 — Existing-table and memory audit

Report:

- submitted WebShop PRM baseline launcher/config;
- scorer interface, normalization, coefficient, and advantage integration;
- Web-Shepherd official score extraction;
- checklist cache design and leakage audit;
- Git/model revisions;
- one-GPU memory estimate and expected scoring latency.

### Phase 1 — Native scorer gate

- Load the 3B checkpoint.
- Run 5–20 official WebRewardBench text-only examples using the official evaluator.
- Confirm score direction, parsing, and log-probability extraction.
- This is a scorer-acceptance gate, not the rebuttal result.

### Phase 2 — WebShop integration and smoke

- Generate/cache checklists for a deterministic small task subset.
- Score fixed successful and failed WebShop trajectories from the same tasks.
- Confirm preference accuracy is computable and inspect failures without tuning prompts.
- Run focused tests and a 5-step training smoke on h20-v2 physical GPU `1`.
- Record peak memory and wall-clock overhead.

### Phase 3 — Formal training and evaluation

- Freeze the complete checklist cache/config before training.
- Formal training is blocked until the exact input mapping, last-10-step context, checklist cache,
  judgment settings/seed, official aggregation, failure fallback, and one-GPU memory layout are
  frozen in the resolved config.
- One training run with training seed `0`.
- Train to step `150`; select step `150`.
- Evaluate inference seeds `0,1,2`.
- Report every seed plus inference-seed mean/std.

Required diagnostics:

- native scorer sanity metric;
- checklist generation/parse/truncation rates;
- raw/normalized PRM score distributions;
- nonzero process-reward coverage;
- score/outcome and score/WebShop-score correlations;
- high/positive reward leakage onto failed trajectories;
- PRM latency and training overhead;
- final WebShop task score/success under the submitted evaluation metric.

## Allowed and forbidden claims

Allowed:

> Under the same WebShop policy-training pipeline used for our submitted PRM baselines,
> Web-Shepherd-PRM yields X, compared with RewardFlow's submitted Y.

Forbidden:

- “We reproduced Web-Shepherd's WebArena agent.”
- “This is Web-Shepherd's official WebShop result.”
- hiding generated-checklist or domain-transfer failures;
- treating inference seeds as training seeds.
- filling Web-Shepherd cells for ALFWorld/Sokoban or averaging this WebShop-only result across
  unsupported environments.

## Handoff

Use the `experiment-handoff` packer and inspect:

```text
webshepherd_process_reward_training.handoff.zip
```

Package configs, checklist-cache manifest/checksums, raw metrics, compact tables, bounded logs, and
diagnostics. Exclude weights, model caches, credentials, `.env`, and whole run directories.
