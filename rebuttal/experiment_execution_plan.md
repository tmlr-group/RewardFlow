# RewardFlow Rebuttal Experiment Execution Plan

> Date: 2026-07-24 (HKT)  
> Deadline: 2026-07-28 19:59 HKT  
> Base repository: `ShawFeng99/RewardFlow`, branch `latest`  
> Inspected base commit: `78a3d90667b8d06715bd26bd321cc77c50a853da`  
> Target environment/model: ALFWorld + Qwen2.5-3B-Instruct  
> Hardware: A800 machine (`GPU 2,3,6,7` for RewardFlow; `GPU 4,5` reserved for CoLe) and H20 machine (`GPU 0,1`)

> **Execution notice (2026-07-24):** this file contains the earlier topology-ablation design and is
> retained only as planning history. Do not launch experiments from its trajectory-only,
> occurrence/no-merge, branch-name, launcher-path, or GPU instructions. The executable specifications
> are the reviewer-scoped `experiments/**/instruction_*.md` files. The current queue is:
> A800 `2,3` equivalence corruption; A800 `6,7` GiGPO matched preprocessing; h20-v2 `0`
> AgentPRM-PRM; h20-v2 `1` Web-Shepherd-PRM. A800 `4,5` are reserved for CoLe.
> After the current A800 P0 jobs finish, A800 `2,3,6,7` are also queued for the reviewer-scoped
> AlphaApollo Math-TIR experiment in `experiments/gegM_W2_W3/`; it must not preempt the current queue.

## 1. Scientific scope

Only two new-evidence questions are on the critical path:

1. Does cross-trajectory topology help when preprocessing, pruning, propagation, advantage integration, prompts, the single training seed, inference seeds, and budget are held fixed?
2. How sensitive is RewardFlow to controlled false merges and false splits in the state-equivalence layer?

The submitted draft results remain valid. New runs are supplementary rebuttal evidence and must never overwrite or be mixed with submitted-run artifacts.

The minimum topology table should contain:

| Arm | Purpose | Required |
|---|---|---:|
| Full RewardFlow | Use the valid submitted reference; do not rerun | Yes, submission evidence |
| Trajectory-only propagation | Removes cross-trajectory topology while preserving the RewardFlow pipeline | Yes |
| Protocol-matched GiGPO | Table 14 is training-protocol/budget matched, not topology matched; use only as background | Context only |
| No-merge occurrence graph | Stronger removal of state sharing | Optional; run only after the first three arms are stable |

The equivalence-sensitivity table should contain:

| Arm | Training evidence | Offline graph diagnostics |
|---|---:|---:|
| No corruption | Use the valid submitted Full RewardFlow result; do not rerun | Yes, recompute from captured rollouts if available |
| False merge, 10% | Yes if ETA allows | Yes |
| False split, 10% | Yes if ETA allows | Yes |
| False merge/split, 5% and 20% | Optional | Yes |

Do not implement a “graph-free dense shaping” arm during the initial pass. Its precise reward definition is currently underspecified, so it risks changing more than topology and producing an uninterpretable control.

## 2. Non-negotiable code-safety rules

1. Do not edit or delete the existing launcher scripts in `examples/rewardflow_trainer/` or `examples/gigpo_trainer/`.
2. Add rebuttal launchers under `examples/rebuttal_rewardflow/`.
3. Every new algorithm option must default to the current behavior.
4. With all new flags at their defaults, the existing RewardFlow path must be byte-for-byte or numerically equivalent on the regression fixture.
5. Do not refactor the current full-graph branch merely to make the ablation implementation prettier. New ablation branches may call new helpers; the default path should remain intact.
6. Call `envs.state_preprocess(...)` exactly once per rollout batch. In ALFWorld it mutates `anchor_obs`; calling it twice can silently corrupt the state representation.
7. Do not change `envs.clean_trajectory(...)`, state normalization, invalid-action pruning, advantage weights, or reward propagation while implementing topology controls.
8. Do not activate or “fix” unrelated dormant options. In particular, `algorithm.rewardflow.difference` is currently not used to select another path; leave that behavior unchanged for rebuttal experiments.
9. Use a separate output directory for every arm and seed. Set `trainer.resume_mode=disable` for fresh runs.
10. A dirty worktree, missing resolved config, or an output directory that already exists is a hard launch failure.

## 3. Shared configuration contract

All formal arms use the same values unless the arm definition explicitly changes one ablation flag:

```text
model                         Qwen/Qwen2.5-3B-Instruct
environment                   alfworld/AlfredTWEnv
train data size               16
validation data size          128
rollout group size            8
maximum interaction steps     50
maximum prompt length         2048
maximum response length       512
learning rate                 1e-6
gamma                         0.95
episode advantage weight      1.0
step advantage weight         1.0
propagation                   decay
training steps                150
test frequency                5
GPUs per job                  2
tensor parallel size          2
```

Use `trainer.total_training_steps=150` explicitly and evaluate the step-150 checkpoint.
The benchmark-wide rebuttal checkpoint policy is: ALFWorld and WebShop use step 150; Sokoban uses
step 200. The current topology and equivalence-sensitivity queue is ALFWorld-only, so its formal runs
use 150 steps.

The submitted RewardFlow protocol uses one training run and multi-seed inference evaluation. Rebuttal
experiments must follow that same evidence unit: **one fixed training seed per arm, followed by the same
multi-seed inference evaluation for every arm**. Do not launch multiple training seeds merely to create a
training-seed mean and standard deviation.

For the fixed training seed `S_train`, set and record at least:

```text
PYTHONHASHSEED=S_train
env.seed=S_train
+data.seed=S_train
+actor_rollout_ref.rollout.seed=S_train
```

For all rebuttal arms, freeze `S_train=0`. Evaluate each step-150 checkpoint with inference seeds
`0,1,2`, using the ALFWorld entry script
`examples/rewardflow_trainer/run_alfworld_rewardflow_3B.sh` from
`ShawFeng99/RewardFlow-Dev@latest` as the reference launcher.

The `+` is required for Hydra keys that are not declared in the base YAML. These settings improve matching but do not justify claiming bitwise determinism. Never describe inference-seed variation as training-seed variation.

Each run ID should follow:

```text
rf-alf3b-<arm>-s<seed>-<machine>-20260724
```

Each artifact directory must contain:

```text
manifest.json
command.sh
resolved_config.yaml
git_status.txt
train.log
metrics.jsonl or exported W&B history
graph_stats.jsonl
checkpoint_pointer.txt
result_summary.json
```

`manifest.json` records commit, branch, machine, visible GPU IDs, GPU model, seed fields, model, prompt split, batch/group sizes, decoding settings, training budget, start/end time, run ID, and whether the run is `smoke` or `formal`.

## 4. Shared additive configuration

The A800 Codex should add the following defaults to `algorithm.rewardflow` in `verl/trainer/config/ppo_trainer.yaml`:

```yaml
    graph_scope: cross_trajectory  # cross_trajectory | trajectory
    state_grouping: exact          # exact | occurrence
    diagnostics:
      enabled: false
      output_dir: null
    corruption:
      kind: none                   # none | false_merge | false_split
      rate: 0.0
      seed: 0
```

Validation rules:

- `graph_scope=trajectory` is valid only for the RewardFlow estimator.
- `state_grouping=occurrence` is initially valid only in the new ablation branch.
- `corruption.kind=none` requires `rate=0.0`.
- corruption rate must be in `[0,1)`.
- all unsupported combinations fail early with a clear error rather than silently falling back.

## 5. Evidence E0 — Submitted Full RewardFlow reference

### Claim delivered

Provides the reference point for all new matched controls. The valid submitted result is the reference; no Full RewardFlow training or GPU smoke is required.

For the 150-step ALFWorld 3B protocol, Table 14 reports Full RewardFlow at `82.8 ± 0.7` and GiGPO at `75.2 ± 1.6`. Per the experiment owner, these statistics come from inference seeds `0,1,2` after one training run with seed `0`, not three independent training runs. This is the matched submitted reference for new rebuttal controls. The run ID/checkpoint and resolved configuration should be entered into the evidence ledger before interpreting a new topology arm.

### GPU

None.

### Required work

1. Recover and record the submitted Full RewardFlow run provenance.
2. Freeze the submitted validation/checkpoint selection rule and apply exactly that rule to every new arm.
3. Recover the submitted single training seed and inference seed list; reuse both roles without conflating them.
4. Add a CPU regression proving that the new flags at their defaults leave the existing Full RewardFlow output unchanged.
5. Do not launch Full RewardFlow on either A800 or H20.

## 6. Experiment E1 — Trajectory-only propagation

### Claim delivered

When all RewardFlow preprocessing, transition pruning, reward propagation, reward differencing, and advantage integration are held fixed, removing cross-trajectory graph connectivity changes performance. This is the cleanest topology-isolating control.

### GPU

- A800 `GPU 2,3` and `GPU 6,7`.
- After one five-step smoke passes, use the two partitions for two submitted-seed-matched trajectory-only runs concurrently.

### Code changes

Files:

```text
verl/trainer/config/ppo_trainer.yaml
rewardflow/core_rewardflow.py
rewardflow/ablation_graph.py          # new
tests/rewardflow/test_graph_scope.py  # new
```

Implementation requirements:

1. Keep the existing `cross_trajectory` branch in `apply_rewardflow_propagation(...)` unchanged.
2. Add a `graph_scope=trajectory` branch after the single call to `envs.state_preprocess(...)`.
3. For each rollout trajectory:
   - build an exact-state map using only that trajectory;
   - call the existing `build_trajectory(...)`;
   - call the same environment `clean_trajectory(...)`;
   - call the same `unique_trajectory(...)`;
   - call the same propagation function and parameters;
   - map node potentials back to that same trajectory;
   - compute the same adjacent potential difference.
4. Use an explicit `trajectory_index -> graph_bundle` mapping. Do not reuse the current arithmetic `batch_idx` shortcut for this new branch.
5. Do not change `compute_rewardflow_outcome_advantage(...)`. Step-level advantage groups should retain the existing normalized `anchor_obs` behavior; this arm changes propagation topology only.
6. Preserve the no-success convention produced by the existing propagation implementation.

### Required tests

1. **Default regression:** no new flags produces exactly the existing expected step rewards.
2. **Shared-state synthetic case:** create two trajectories sharing an intermediate state, with success reachable only through the second trajectory. Full cross-trajectory propagation may transfer reachability through the shared state; trajectory-only propagation must not transfer it into the failed trajectory.
3. **Single-trajectory equivalence:** with one trajectory in a group, full and trajectory-only modes must produce identical rewards.
4. **Pruning parity:** a mocked invalid/self-loop transition is pruned in both modes.
5. **No-success case:** no NaN, no pseudo-success reward.
6. **Projection parity:** number and ordering of returned `step_rewards` match the active rollout steps.

### Execution

1. CPU unit tests.
2. One five-step A800 trajectory-only smoke using a submitted reference seed.
3. On a deterministic CPU fixture, compare full versus trajectory-only:
   - same episode rewards and trajectory lengths;
   - same normalized state observations before graph scoping;
   - only graph connectivity/potentials/step rewards may differ.
4. Launch one 150-step trajectory-only training run after the smoke passes.
5. Evaluate the selected checkpoint using the same multi-seed inference protocol as the submitted baseline.

### Stop condition

If trajectory-only requires changing environment normalization, filtering, rollout collection, or advantage computation, stop. That would no longer be a topology-only ablation.

## 7. Evidence E2 — Submitted protocol-matched GiGPO

### Claim delivered

Provides background evidence under the same model size, prompts, rollout budget, decoding configuration, and training steps. It does not provide the preprocessing/topology isolation requested by JQtu.

It must be called **protocol-matched GiGPO**, not “identical preprocessing GiGPO.” The current GiGPO implementation does not call RewardFlow’s graph preprocessing/pruning path, and forcing it through that path would create a modified method whose semantics are unclear.

Topology attribution must rely on the submitted 150-step E0 versus the new matched E1 arm. Table 14 is protocol/budget-matched evidence; the direct topology answer comes from E0 versus E1, not GiGPO versus RewardFlow.

### GPU

None by default.

### Required work

1. Record the submitted Table 14 result and provenance in the evidence ledger.
2. Do not add RewardFlow graph preprocessing to GiGPO during the rebuttal window.
3. If a reviewer-facing sentence needs an exactly preprocessing-matched control, use E1 for the causal topology comparison and describe E2 accurately as protocol-matched.
4. Rerun GiGPO only if the submitted evidence provenance cannot be recovered; otherwise it receives no GPU allocation.

### Evidence exclusion

Do not use the ICML Pick2 aliasing analysis in the NeurIPS rebuttal or experiment table. It demonstrates a concrete normalization failure and creates more risk than explanatory value for the current state-equivalence concern.

## 8. Experiment E3 — No-merge occurrence graph

### Priority

Optional. Implement only after E0, E1, and their regression tests are stable.

### Claim delivered

Tests whether benefits require merging repeated/equivalent state visits into shared graph nodes.

### GPU

- A800, only after all planned trajectory-only submitted-seed-matched runs finish.

### Code changes

Use `state_grouping=occurrence`. Do not mutate or append identifiers to the raw environment state.

In `rewardflow/ablation_graph.py`:

1. assign every state occurrence a node key `(trajectory_position, step_position)`;
2. preserve a separate `node_id -> original_normalized_state` map for `envs.clean_trajectory(...)`;
3. build edges from occurrence IDs;
4. project node values back using the stored occurrence IDs, not a `state_hash -> node_id` dictionary;
5. retain the same propagation and adjacent differencing code.

This mode intentionally prevents both cross-trajectory and within-trajectory repeated-state merging. Name it `occurrence`, not `no_merge`, in the code so the semantics are explicit.

### Required tests

1. Two identical observations at distinct steps receive different node IDs.
2. The returned number/order of step rewards remains correct.
3. Environment pruning still sees the original normalized states.
4. Default `state_grouping=exact` remains unchanged.
5. A one-trajectory loop illustrates the expected difference between exact grouping and occurrence grouping.

### Interpretation boundary

This arm changes state sharing more aggressively than E1. It is supporting evidence, not the primary topology isolation. Do not replace E1 with E3.

## 9. Experiment E4 — False-merge / false-split sensitivity

### Claim delivered

Quantifies how controlled errors in the state-equivalence labels affect graph structure, propagated reward density, and task performance.

### GPU

- A800 `GPU 2,3`, one two-GPU job at a time.
- Offline corruption/graph diagnostics may run on CPU before formal training.

### Integration sequence

The corruption Codex on A800 GPU 2,3 must not independently rewrite the topology builder while the
GiGPO/RewardFlow Codex on A800 GPU 6,7 is editing shared code.

1. The shared-code owner completes and records the topology infrastructure commit.
2. The corruption workspace uses that exact commit.
3. It adds only the corruption module, tests, and minimal dispatch hook.
4. It runs a five-step corruption-arm smoke; it does not run a Full/no-corruption training baseline.
5. All formal corruption runs use the same final commit and the submitted Full RewardFlow result remains the reference.

### Code changes

Files:

```text
rewardflow/state_corruption.py             # new pure helper
rewardflow/ablation_graph.py               # consume equivalence labels
rewardflow/core_rewardflow.py              # minimal non-default dispatch
tests/rewardflow/test_state_corruption.py  # new
```

Do not corrupt `anchor_obs`, actions, rewards, raw trajectories, or environment state. Corrupt only the per-occurrence equivalence labels used to assign graph node IDs.

#### False split

1. Start from exact normalized-state equivalence classes within each prompt/UID group.
2. Eligible classes are nonterminal classes with at least two occurrences.
3. Deterministically select a fraction `rate` of eligible repeated occurrences using a local RNG.
4. Move selected occurrences into singleton node labels.
5. Never split or merge across prompt/UID groups.

#### False merge

1. Start from exact normalized-state equivalence classes within each prompt/UID group.
2. Exclude positive-reward terminal classes from corruption so the test measures state-equivalence noise rather than destruction of the success label.
3. Deterministically select and pair distinct eligible classes.
4. Assign each selected pair one merged label.
5. Define `rate` as the fraction of eligible original equivalence classes participating in a forced merge.

#### Determinism

Use a local `numpy.random.Generator(numpy.random.PCG64(seed))`. Do not call global `numpy.random.seed`, Python `random.seed`, or Torch seed functions inside the corruption helper.

Stable ordering must not depend on Python’s process-randomized `hash()`. Sort equivalence classes with a stable serialization/digest.

### Diagnostics

For every prompt/UID graph, record:

```text
run_id
training_step or rollout_batch_index
prompt_uid_digest
corruption_kind
requested_rate
realized_rate
eligible_class_count
affected_class_or_occurrence_count
node_count
edge_count
success_node_count
reachable_node_fraction
nonzero_shaped_reward_fraction
mean_abs_shaped_reward
```

Aggregate these into the reviewer table as mean and standard deviation across rollout batches. Do not upload a diagnostic figure; the initial rebuttal allows only text/tables.

### Required tests

1. `kind=none, rate=0` exactly matches the default grouping.
2. Same inputs and corruption seed produce identical labels.
3. Different corruption seed changes selected labels on a sufficiently large fixture.
4. False merge never crosses prompt/UID boundaries.
5. False split only affects repeated nonterminal classes.
6. Positive-reward terminals are excluded from false merge.
7. Requested and realized rates are reported correctly, including small groups with no eligible classes.
8. No corruption mode changes raw state/action/reward objects.
9. No-success and all-unique-state fixtures remain finite.

### Three-stage execution

#### Stage A — offline go/no-go

On captured rollout batches, evaluate `none`, false merge, and false split at `5%, 10%, 20%`.

Proceed to formal training only if:

- corruption is deterministic;
- realized rates match the definition;
- graph statistics change monotonically in the expected direction on aggregate;
- no NaN, missing state projection, or success-label leakage occurs.

#### Stage B — mandatory false-merge formal run

Run on the same commit and H20 machine:

1. `false_merge=0.10`, training seed 0, 150 steps.

Evaluate the selected checkpoint with inference seeds `0,1,2`. Do not add 5%/20% formal training
runs during the initial rebuttal pass.

#### Stage C — conditional false-split formal run

Run `false_split=0.10`, training seed 0, 150 steps only if Stage A/B evidence is verified, the
h20-v2 queue is clear, and its ETA is before the evidence cutoff. Otherwise report false-split only as
paired offline reward/advantage sensitivity, not end-to-end policy robustness.

Offline diagnostics must cover `none` and all three corruption rates for both error types without
retraining Full RewardFlow.

### Interpretation boundary

One training run per arm supports a controlled sensitivity observation under the submitted protocol,
not a training-seed robustness claim. Mean and standard deviation may be reported only across the
explicit multi-seed inference evaluations and must be labeled as such.

## 10. Machine queues

### A800 machine

| Order | GPU 2,3 | GPU 6,7 |
|---:|---|---|
| 0 | Corruption unit/offline tests and false-merge smoke | GiGPO matched-preprocessing smoke |
| 1 | False-merge 10% formal training | GiGPO matched-preprocessing formal training |
| 2 | False-merge multi-seed inference | GiGPO matched-preprocessing multi-seed inference |
| 3 | Conditional false-split 10% formal/inference | rerun reserve / free |

E1 takes precedence over the optional occurrence graph if implementation is not stable. E0 and E2
are read from valid submission evidence and consume no GPU.

### H20 machine

| Order | GPU 0 | GPU 1 |
|---:|---|---|
| 0 | AgentPRM-PRM scorer/integration smoke | Web-Shepherd-PRM scorer/integration smoke |
| 1 | AgentPRM-PRM 150-step formal | Web-Shepherd-PRM 150-step formal |
| 2 | AgentPRM-PRM inference 0/1/2 | Web-Shepherd-PRM inference 0/1/2 |

If either PRM arm does not fit on one H20, record measured peak memory and run the two arms
sequentially on H20 GPU 0,1; do not change models or silently move them to A800.

## 11. Go/no-go and stopping rules

Before every formal run:

- repository is clean and commit is recorded;
- tests pass;
- five-step smoke passes;
- output path is new;
- resolved config diff contains only allowed arm differences;
- initial checkpoint checksum matches paired arms;
- all seed fields and GPU IDs are recorded;
- ETA is before 2026-07-27 12:00 HKT.

Stop or downgrade an experiment to offline-only when:

- debugging exceeds 30 minutes without a clear one-change fix;
- implementing the control requires altering shared normalization/pruning/advantage logic;
- paired arms cannot use the same protocol;
- a job’s ETA misses the evidence cutoff;
- a result lacks provenance or comes from the known recent misconfigured runs.

Do not start a new long training job after 2026-07-26 12:00 HKT.

## 12. Result acceptance checklist

A new number may enter `rebuttal.md` only if:

- run ID, commit, resolved config, training seed, inference seed list, hardware, and checkpoint are known;
- it belongs to a complete interpretable comparison;
- metrics are finite and validation uses the shared rule;
- raw logs and graph diagnostics agree with the stated arm;
- it is labeled `new verified rebuttal result`;
- recent misconfigured results remain in the excluded ledger;
- the final reviewer-facing evidence is a compact table or text statistic, not a new figure or file upload.

## 13. Historical remote Codex handoff prompts — DO NOT EXECUTE

The prompts below predate the reviewer-scoped instruction files and are retained only to explain the
design history. They are superseded by:

- `experiments/JQtu_W4_Q5/instruction_gigpo_matched_preprocessing.md`;
- `experiments/JQtu_Q2/instruction_alfworld_equivalence_corruption.md`;
- `experiments/JQtu_W3_Q4/instruction_agentprm_process_reward_training.md`;
- `experiments/JQtu_W3_Q4/instruction_webshepherd_process_reward_training.md`.

In particular, do not create the historical branches below, do not add launchers under
`examples/rebuttal_rewardflow/`, and do not launch trajectory-only or occurrence/no-merge training.

### A800 Codex

```text
Work from RewardFlow branch latest at the recorded clean base. Create branch
exp/rf-topology-controls. Do not modify existing launcher scripts. Implement the
additive graph_scope and state_grouping configuration described in
experiment_execution_plan.md. Keep the default cross_trajectory/exact path
unchanged. Add the new rebuttal launcher, graph-scope regression tests, and
diagnostics. Use the valid submitted Full RewardFlow and GiGPO results as E0/E2;
do not rerun either. First make E1 pass unit tests and one five-step smoke. Commit
and push the shared infrastructure before launching one formal 150-step E1
training run on A800 GPU 2,3. Use A800 GPU 6,7 for the occurrence/no-merge arm
only after its tests pass. Evaluate each selected checkpoint with the same
multi-seed inference list used by the submission. Record the training seed and
inference seeds separately, plus the commit hash, run IDs, ETA, and artifact
paths. Do not implement unrelated fixes.
```

### Corruption Codex — A800 GPU 2,3

```text
Work from RewardFlow branch latest. Create branch
exp/rf-equivalence-sensitivity. Do not run a Full/no-corruption training baseline
and do not independently refactor core_rewardflow.py. Wait for and cherry-pick the
A800 shared topology infrastructure commit. Then implement state_corruption.py as
a pure deterministic equivalence-label transformation with default
kind=none/rate=0. Add all corruption tests and offline diagnostics. Run one
complete paired offline reward/advantage diagnostics for false merge and false
split at 5/10/20%, then run one formal false-merge 10% training job on A800 GPU
2,3. The false-split 10% formal job is conditional on verified Stage A/B evidence
and remaining time. Use training seed 0 and inference seeds 0,1,2. The valid
submitted Full RewardFlow result is the reference.
Record training and inference seeds separately, provenance, run IDs, ETA, and
artifact paths. Do not alter raw states, rewards, normalization, pruning, or
advantage logic.
```
