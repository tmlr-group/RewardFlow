# Remote Codex Instruction — GiGPO with Matched RewardFlow Preprocessing

> Reviewer mapping: JQtu W4/Q5  
> Result file when available: `result_gigpo_matched_preprocessing.md`  
> Diagnostics file when available: `diagnostics_gigpo_matched_preprocessing.json`  
> Handoff record when available: `handoff_gigpo_matched_preprocessing.md`

## Mission

Implement and run the reviewer-requested control:

> GiGPO with the same state normalization and invalid-action filtering as RewardFlow.

This experiment answers whether RewardFlow's gain over GiGPO can be explained by auxiliary
state preprocessing and invalid-transition handling.

## Assigned machine and GPUs

- Machine: `A800`
- Visible physical GPUs: `6,7`
- GPUs per job: `2`
- Tensor parallel size: `2`
- Do not use A800 GPUs `2,3,4,5`.
- A800 GPUs `4,5` are reserved for CoLe.
- Do not use `h20-v2`.

## Repository and branch

- Repository: `ShawFeng99/RewardFlow-Dev`
- Base branch: `latest`
- Submitted GiGPO launcher/config: `UNKNOWN` until recovered from the run that produced the submitted
  Table 14 GiGPO result (`75.2 ± 1.6`). Locate and record the exact launcher, resolved config, run ID,
  checkpoint, and commit before implementation.
- The RewardFlow launcher
  `examples/rewardflow_trainer/run_alfworld_rewardflow_3B.sh` may be used only to verify the shared
  ALFWorld evaluation protocol; it must not be used as the base training launcher for this arm.
- Rebuttal experiment launcher:
  `exp/neurips_2026_rebuttal/JQtu/W4_Q5_gigpo_matched_preprocessing.sh`
- Do not require a specially named Git branch. Record the actual working branch and commit. If code
  isolation requires a new local branch, use a branch name without the `.sh` suffix and report it
  before editing.
- Record the exact base commit before editing.
- Do not push unless the user separately authorizes a push.

## Scientific question

GiGPO and RewardFlow already share:

- repeated-state grouping across trajectories;
- step-level relative advantage estimation;
- trajectory-level relative advantage estimation;
- additive step/trajectory advantage integration.

The new control must change only:

1. the state key used by GiGPO anchor-state grouping, so that it uses RewardFlow's normalized state;
2. invalid/no-op transition handling inside the step-level grouping/reward-estimation path.

It must not add:

- a state-transition graph;
- cross-trajectory path composition;
- BFS/PPR propagation;
- RewardFlow potentials;
- potential-difference step rewards.

## Required interpretation of matched preprocessing

### State normalization

- Keep the GiGPO rollout-collection mechanism, prompt, environment, sampling parameters, seed, and
  budget unchanged. Do not require identical realized trajectories after policy updates.
- Do not change model-visible observations, prompts, actions, environment transitions, or outcome rewards.
- After rollout collection, use the same environment-facing normalization function as RewardFlow to
  compute the canonical state key used by GiGPO's anchor-state grouping.
- In ALFWorld, `envs.state_preprocess(...)` may mutate `anchor_obs`; call it exactly once per rollout
  batch.
- Keep raw observations separately available for provenance and regression checks.

### Invalid-action filtering

- Reuse the same RewardFlow validity predicate/rule for identifying invalid or no-op transitions.
- Filtering applies only to construction of GiGPO's step-level/micro-advantage groups.
- Do not delete rollout records, change trajectory lengths, change terminal rewards, or recompute
  episode-level outcomes.
- Invalid steps must not contribute a misleading micro/step advantage group.
- Assign every invalid/excluded step an explicit micro/step advantage of exactly `0`.
- Preserve its episode-level advantage contribution and token mask; the final token advantage for
  that step may contain the unchanged episode-level component but no micro component.
- Never leave excluded-step micro advantages uninitialized, stale, or inherited from another group.
- Preserve the original GiGPO episode-level advantage behavior for the collected trajectory.
- If the existing implementation cannot express this without changing rollout collection or
  episode-level rewards, stop and report the exact conflict before proceeding.

## Configuration contract

Additive flags must default to the original GiGPO behavior. Exact config names may follow the
repository's conventions, but keep the two controls independently visible, for example:

```yaml
algorithm:
  gigpo:
    matched_state_preprocessing: false
    matched_invalid_filtering: false
```

The formal arm enables both flags:

```text
algorithm.gigpo.matched_state_preprocessing=true
algorithm.gigpo.matched_invalid_filtering=true
```

Do not activate unrelated dormant flags or refactor the original GiGPO path.

## Allowed code changes

Prefer additive changes in:

- GiGPO advantage/grouping dispatch;
- a small pure helper for canonical grouping keys and invalid-step masks;
- configuration defaults and validation;
- new rebuttal-only launcher;
- focused unit/regression tests.

Add the launcher at:

```text
exp/neurips_2026_rebuttal/JQtu/W4_Q5_gigpo_matched_preprocessing.sh
```

Do not edit or delete the existing launchers under:

```text
examples/rewardflow_trainer/
examples/gigpo_trainer/
```

## Mandatory tests

1. **Default regression**
   - Both new flags disabled must reproduce the original GiGPO grouping and advantages.

2. **Canonical-state grouping**
   - Two ALFWorld observations that RewardFlow normalizes to the same state must enter the same
     GiGPO anchor-state group when matched preprocessing is enabled.

3. **Distinct-state preservation**
   - States that remain distinct under RewardFlow normalization must not be merged.

4. **Invalid transition**
   - An invalid/no-op transition must be excluded from the micro-advantage group.
   - Its rollout record, trajectory length, terminal reward, and episode-level advantage contract
     must remain unchanged.

5. **Single preprocessing call**
   - Assert that `envs.state_preprocess(...)` is called exactly once per rollout batch.

6. **No RewardFlow graph path**
   - Assert that graph construction, BFS/PPR propagation, and potential differencing are not called.

7. **Projection/mask parity**
   - The number and ordering of active rollout steps and token masks must remain consistent.

8. **All-failure/no-eligible-group**
   - No NaN/Inf and no synthetic success reward.

## Formal experiment protocol

- Environment: ALFWorld
- Model: `Qwen/Qwen2.5-3B-Instruct`
- Training seed: `0`
- Training steps: `150`
- Selected checkpoint: step `150`
- Inference seeds: `0,1,2`
- Rollout group size: `8`
- Maximum interaction steps: `50`
- Maximum prompt length: `2048`
- Maximum response length: `512`
- Learning rate: `1e-6`
- Test frequency: `5`
- GPUs: A800 physical `6,7`
- Tensor parallel size: `2`
- Resume mode: disabled

Use the same prompt split, decoding parameters, data split, rollout budget, and checkpoint evaluation
procedure as the submitted 150-step ALFWorld 3B comparison.

## Execution sequence

### Phase 0 — Pre-edit report

Before editing, report:

- absolute repository path;
- current branch and commit;
- `git status --short`;
- exact GiGPO grouping/advantage functions;
- exact RewardFlow normalization and validity/filtering functions to reuse;
- the proposed meaning of the invalid-step mask.
- the exact submitted GiGPO launcher/config/run/commit that produced `75.2 ± 1.6`.

Do not proceed if the invalid filtering semantics would change rollout outcomes or episode-level
advantages.
Do not proceed if the submitted GiGPO training launcher/config cannot be recovered with sufficient
provenance. Do not infer it from the RewardFlow launcher.

### Phase 1 — CPU implementation and tests

- Implement the two additive flags.
- Run the focused tests.
- Run existing GiGPO and RewardFlow tests relevant to grouping and advantages.
- Record complete commands and outputs.

### Phase 2 — Five-step smoke

Run one five-step smoke on A800 GPUs `6,7`.

Suggested run ID:

```text
gigpo-alf3b-matched-preproc-smoke-s0-a800-20260724
```

Check:

- both matched flags are enabled in the resolved config;
- no RewardFlow graph/BFS path is active;
- canonical grouping keys are used;
- invalid-step counts are finite and plausible;
- losses and advantages are finite;
- output directory is new;
- no resume occurred.

### Phase 3 — Formal training

Only after the smoke passes, run one 150-step training job.

Suggested run ID:

```text
gigpo-alf3b-matched-preproc-s0-a800-20260724
```

Do not rerun original GiGPO or Full RewardFlow.

### Phase 4 — Multi-seed inference

Evaluate the step-150 checkpoint with inference seeds:

```text
0,1,2
```

Report:

- each inference-seed success rate;
- mean and standard deviation across inference seeds;
- exact evaluation command;
- checkpoint path and checksum.

The standard deviation must be labeled **inference-seed variation**, not training-seed variation.

## Submitted reference values

Use only as references:

| Method | ALFWorld 3B, 150 steps |
|---|---:|
| GiGPO | 75.2 ± 1.6 |
| RewardFlow | 82.8 ± 0.7 |

Do not overwrite, recompute, or mix these submission results with the new run artifacts.

## Required diagnostics

Record per rollout batch where feasible:

- number of raw anchor states;
- number of normalized unique states;
- number of GiGPO step groups;
- group-size distribution;
- invalid/no-op transition count;
- number of steps excluded from micro groups;
- fraction of steps receiving micro advantages;
- mean/std/max absolute micro advantage;
- mean/std episode advantage;
- finite-value checks.

## Artifact contract

The run directory must contain:

```text
manifest.json
command.sh
resolved_config.yaml
git_status.txt
train.log
metrics.jsonl or exported W&B history
preprocessing_stats.jsonl
checkpoint_pointer.txt
result_summary.json
```

`manifest.json` must record:

- repository, branch, commit;
- dirty/clean status;
- machine and visible physical GPU IDs;
- training seed;
- inference seeds;
- model and environment;
- prompt/data split;
- decoding and rollout parameters;
- start/end time;
- run ID;
- smoke/formal status.

Do not package model weights or checkpoints in the handoff archive. Include only a checkpoint pointer
and checksum.

## Result interpretation

The allowed comparison is:

```text
Original GiGPO
    -> GiGPO + matched preprocessing
    = observed combined effect of normalization/filtering
      under the submitted single-training-run protocol

GiGPO + matched preprocessing
    -> Full RewardFlow
    = residual difference associated with replacing the matched GiGPO
      reward estimator by RewardFlow's graph-based estimator as a whole
```

Do not claim that the second difference isolates cross-trajectory topology, graph construction, or BFS
individually.
Do not describe either difference as a training-seed-averaged causal effect. Both comparisons use the
submission's single-training-run convention, and normalization plus filtering are enabled jointly.

## Completion report and handoff

At completion, return:

1. commit hash and changed files;
2. test commands and results;
3. smoke run ID and artifact path;
4. formal run ID and artifact path;
5. checkpoint pointer/checksum;
6. per-inference-seed results and aggregate;
7. resolved config diff versus original GiGPO;
8. preprocessing diagnostics;
9. blockers, deviations, and limitations;
10. one reviewer-safe conclusion sentence.

Use the `experiment-handoff` skill to create and inspect a portable `.handoff.zip`. Package only the
allowlisted report, metrics, config, selected bounded log excerpts, diagnostics, and checkpoint
pointer/checksum. Return the absolute bundle path and inspection result.
