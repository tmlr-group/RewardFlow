# Remote Codex Instruction — ALFWorld Equivalence-Corruption Sensitivity

> Reviewer mapping: JQtu Q2; shared evidence for gegM W2, CXkL W1/Q1, and the meta-review  
> Result file when available: `result_alfworld_equivalence_corruption.md`  
> Diagnostics file when available: `diagnostics_alfworld_equivalence_corruption.json`  
> Handoff record when available: `handoff_alfworld_equivalence_corruption.md`

## Mission

Measure how controlled state-equivalence errors alter RewardFlow's graph topology, propagated step
rewards, action-level advantages, and final ALFWorld performance.

The experiment has three stages:

1. mandatory paired offline analysis for false merge and false split at 5%, 10%, and 20%;
2. mandatory one-run formal training for false merge at 10%;
3. conditional formal training for false split at 10%, only if time remains.

## Assigned machine and GPUs

- Machine: `A800`
- Visible physical GPUs: `2,3`
- GPUs per formal job: `2`
- Tensor parallel size: `2`
- Do not use h20-v2; its GPUs `0,1` are assigned to the two public-PRM baselines.
- Do not use A800 GPUs `4,5,6,7`.
- A800 GPUs `4,5` are reserved for CoLe and `6,7` are assigned to GiGPO matched preprocessing.
- Run only one formal A800 `2,3` job at a time.

## Repository and launcher

- Repository: `ShawFeng99/RewardFlow-Dev`
- Base branch: `latest`
- Record the actual working branch, base commit, and `git status --short`.
- Rebuttal launcher:

```text
exp/neurips_2026_rebuttal/JQtu/Q2_alfworld_equivalence_corruption.sh
```

- Do not edit or delete existing RewardFlow or GiGPO launchers.
- Do not push unless the user separately authorizes a push.

## Scientific intervention

Corrupt only the equivalence labels that map state occurrences to graph node IDs.

Do not modify:

- raw observations;
- normalized state content;
- actions;
- rollout order or trajectory length;
- terminal/outcome rewards;
- success labels;
- prompt/UID membership;
- invalid-transition filtering;
- propagation parameters;
- advantage weights;
- step-to-token projection.

Call `envs.state_preprocess(...)` exactly once per rollout batch. Apply corruption after normalization
and before graph node assignment.

## Configuration

Additive defaults must preserve original RewardFlow exactly:

```yaml
algorithm:
  rewardflow:
    corruption:
      kind: none       # none | false_merge | false_split
      rate: 0.0
      seed: 0
```

Validation:

- `kind=none` requires `rate=0.0`;
- `kind=false_merge|false_split` requires `0.0 < rate < 1.0`;
- unsupported combinations fail early;
- corruption uses a local RNG and never modifies global Python/NumPy/Torch RNG state.

## False-merge definition

Within each prompt/UID group:

1. start from exact normalized-state equivalence classes;
2. exclude positive-reward terminal classes;
3. select distinct eligible nonterminal classes deterministically;
4. pair selected classes and assign each pair one merged label;
5. never merge across prompt/UID groups;
6. define `rate` as the fraction of eligible original classes participating in a forced merge.

Use stable serialization/digests for class ordering. Do not use Python's randomized `hash()`.

## False-split definition

Within each prompt/UID group:

1. start from exact normalized-state equivalence classes;
2. eligible classes are nonterminal classes with at least two occurrences;
3. deterministically select the requested fraction of eligible repeated occurrences;
4. assign each selected occurrence a singleton label;
5. never split or move occurrences across prompt/UID groups;
6. define `rate` as the fraction of eligible repeated occurrences assigned singleton labels.

## Corruption RNG

Use:

```python
numpy.random.Generator(numpy.random.PCG64(seed))
```

Mandatory offline corruption seeds:

```text
0,1,2,3,4
```

These are corruption RNG seeds, not training or inference seeds.

## Mandatory unit tests

1. `kind=none, rate=0` exactly matches the original grouping, graph, rewards, and advantages.
2. Same inputs and corruption seed produce identical labels and diagnostics.
3. Different corruption seeds change selected labels on a sufficiently large fixture.
4. False merge never crosses prompt/UID boundaries.
5. Positive-reward terminal classes are never false-merged.
6. False split affects only repeated nonterminal classes.
7. Raw state/action/reward objects and trajectory lengths remain unchanged.
8. Requested and realized rates are both reported, including groups with no eligible classes.
9. All-failure, all-unique-state, and no-eligible-class fixtures remain finite.
10. Step reward ordering and step-to-token masks remain unchanged in length and alignment.
11. `envs.state_preprocess(...)` is called exactly once per rollout batch.
12. Global NumPy/Python/Torch RNG states are not modified by the corruption helper.

## Stage A — Mandatory paired offline analysis

### Data source

Use captured rollout batches from the valid submitted Full RewardFlow protocol when available.

If captured batches are unavailable, collect fixed evaluation rollouts from the valid step-150
RewardFlow checkpoint using the same prompt split and inference seeds `0,1,2`. Do not retrain Full
RewardFlow merely to obtain offline batches.

Record:

- checkpoint pointer and checksum;
- prompt split;
- inference seed;
- number of rollout batches;
- number of prompt/UID groups;
- number of trajectories and active steps.

### Paired conditions

For every fixed rollout batch, run:

```text
none:        0%
false_merge: 5%, 10%, 20%
false_split: 5%, 10%, 20%
```

For each nonzero condition, repeat corruption seeds `0,1,2,3,4`.

Clean and corrupted conditions must consume the exact same normalized states, transitions, actions,
terminal rewards, success labels, and propagation settings.

### Graph diagnostics

For every prompt/UID graph record:

- eligible class/occurrence count;
- requested and realized corruption rate;
- affected class/occurrence count;
- node count and edge count;
- success-node count;
- reachable-node fraction;
- newly reachable node fraction relative to clean;
- newly unreachable node fraction relative to clean;
- shortest-distance change on nodes shared with clean;
- number/fraction of failed trajectories connected to a success node after corruption.

### Step-reward diagnostics

Compare clean reward `r` and corrupted reward `r'` on paired active steps:

- Pearson correlation;
- Spearman correlation;
- mean absolute error and RMSE;
- sign-flip rate;
- clean `r <= 0` but corrupted `r' > 0` false-positive rate;
- clean `r > 0` but corrupted `r' <= 0` false-negative rate;
- nonzero shaped-reward fraction;
- mean and maximum absolute reward change.

The primary false-merge mechanism metric is:

```text
false-positive positive reward rate
```

because it measures success-signal leakage into steps that were not positive in the clean graph.

### Advantage diagnostics

Pass each corrupted step-reward tensor through the unchanged RewardFlow advantage estimator. Compare
clean and corrupted action-level advantages:

- Pearson/Spearman correlation;
- mean absolute difference;
- sign-flip rate;
- fraction of active steps receiving nonzero action advantage;
- token-weighted advantage difference after step-to-token projection;
- finite-value checks.

Do not modify episode-level advantages.

### Statistical unit

- The statistical unit is the prompt/UID rollout group, not an individual step.
- Aggregate step-level metrics within each group first.
- For each prompt/UID group and corruption rate, first aggregate the metric across corruption seeds
  `0,1,2,3,4`.
- Use those per-group seed-averaged metrics for paired bootstrap confidence intervals across
  prompt/UID groups.
- Separately report the range or standard deviation across the five corruption seeds as corruption
  sensitivity; do not add the five seed replicates to the bootstrap sample size.
- Report mean and 95% confidence intervals.
- Do not claim five corruption RNG seeds are five training seeds.
- Report groups with and without observed success separately where sample sizes permit.

### Stage-A go/no-go

Proceed to formal training only if:

- corruption is deterministic;
- requested/realized rates follow the documented definitions;
- graph diagnostics satisfy the mechanical invariants implied by the corruption definition (for
  example, false merge does not increase node count and false split does not decrease node count);
- no success terminal is corrupted;
- no NaN/Inf or projection mismatch occurs;
- the 10% false-merge condition produces an interpretable paired reward-noise measurement.

## Stage B — Mandatory false-merge formal run

### Protocol

- Environment: ALFWorld
- Model: `Qwen/Qwen2.5-3B-Instruct`
- Training seed: `0`
- Corruption kind: `false_merge`
- Corruption rate: `0.10`
- Corruption seed: `0` (fixed a priori; reuse for smoke and formal training)
- Training steps: `150`
- Selected checkpoint: step `150`
- Inference seeds: `0,1,2`
- Rollout group size: `8`
- Maximum interaction steps: `50`
- Maximum prompt length: `2048`
- Maximum response length: `512`
- Learning rate: `1e-6`
- Gamma: `0.95`
- Episode/action advantage weights: `1.0/1.0`
- Test frequency: `5`
- GPUs: A800 physical `2,3`
- Tensor parallel size: `2`
- Resume mode: disabled

Use the submitted prompt split, decoding configuration, rollout budget, and checkpoint evaluation rule.

### Smoke

Run one five-step smoke before formal training.

Suggested run ID:

```text
rf-alf3b-fmerge10-smoke-train0-a800-20260724
```

Verify:

- resolved config contains exactly the intended corruption;
- realized rates and affected classes are nonzero on eligible batches;
- success terminals are untouched;
- losses, rewards, and advantages are finite;
- output directory is new;
- no resume occurred.

### Formal training

Suggested run ID:

```text
rf-alf3b-fmerge10-train0-a800-20260724
```

Evaluate the step-150 checkpoint with inference seeds `0,1,2`. Report each success rate and the mean
and standard deviation across inference seeds. Label the standard deviation as inference-seed
variation, not training-seed variation.

Use the valid submitted Full RewardFlow result `82.8 ± 0.7` as the no-corruption reference. Do not
rerun or overwrite it.

The submitted clean result may be presented as a matched reference only if all of the following pass:

- `corruption.kind=none, rate=0` is exactly equal to the unmodified RewardFlow reward/advantage path
  on fixed captured submission-protocol rollouts;
- policy initialization, prompt split, rollout/evaluation budget, RewardFlow hyperparameters, and
  checkpoint-selection rule match the submitted run;
- unrelated fixes on the current commit do not alter default training semantics;
- the submitted clean run's commit/config/checkpoint provenance is recovered.

If any item cannot be established, label `82.8 ± 0.7` only as the **submitted protocol reference**,
not as a strict one-variable matched control, and state the provenance limitation.

## Stage C — Conditional false-split formal run

Run only if:

- Stages A and B are verified;
- sufficient time remains before the evidence cutoff;
- A800 physical GPUs `2,3` are available;
- no higher-priority failed run needs the machine.

Protocol matches Stage B except:

```text
corruption.kind=false_split
corruption.rate=0.10
```

Suggested run ID:

```text
rf-alf3b-fsplit10-train0-a800-20260724
```

If Stage C is not run, report false-split results only as direct reward/advantage sensitivity, not as
end-to-end policy robustness.

## Reviewer-facing evidence table

Offline table:

| Corruption | Rate | Reward corr. | Sign flip | False-positive reward | Reachable-node delta | Advantage corr. |
|---|---:|---:|---:|---:|---:|---:|
| None | 0% | 1.00 | 0% | 0% | 0 | 1.00 |
| False merge | 5% | TBD | TBD | TBD | TBD | TBD |
| False merge | 10% | TBD | TBD | TBD | TBD | TBD |
| False merge | 20% | TBD | TBD | TBD | TBD | TBD |
| False split | 5% | TBD | TBD | TBD | TBD | TBD |
| False split | 10% | TBD | TBD | TBD | TBD | TBD |
| False split | 20% | TBD | TBD | TBD | TBD | TBD |

End-to-end table:

| Method | Training runs | Inference seeds | Success rate |
|---|---:|---|---:|
| Full RewardFlow | 1 submitted | 0,1,2 | 82.8 ± 0.7 |
| False merge 10% | 1 new | 0,1,2 | TBD |
| False split 10% | 1 new, conditional | 0,1,2 | TBD |

## Artifact contract

The offline analysis directory must contain:

```text
manifest.json
command.sh
resolved_config.yaml
git_status.txt
offline_corruption_metrics.jsonl
offline_group_summary.csv
offline_aggregate_summary.json
checkpoint_pointer.txt
```

Each formal run directory must contain:

```text
manifest.json
command.sh
resolved_config.yaml
git_status.txt
train.log
metrics.jsonl or exported W&B history
graph_stats.jsonl
corruption_stats.jsonl
checkpoint_pointer.txt
result_summary.json
```

Do not package checkpoint weights. Store only the absolute checkpoint pointer and checksum.

## Result interpretation

Allowed claims:

- paired offline analysis directly measures how controlled equivalence errors distort RewardFlow's
  graph rewards and optimization signals;
- a verified false-merge 10% formal run provides one end-to-end performance observation under the
  submitted single-training-run protocol;
- monotonic offline degradation can be described only for measured graph/reward/advantage metrics.

Disallowed claims:

- training-seed robustness;
- arbitrary semantic-aliasing robustness;
- end-to-end false-split robustness without Stage C;
- statistical independence of individual steps;
- generalization from ALFWorld to all open-ended environments.

## Completion report and handoff

Return:

1. commit hash and changed files;
2. unit-test commands and results;
3. exact rollout source and checkpoint checksum;
4. number of batches/groups/trajectories/steps in Stage A;
5. raw and aggregate offline metrics;
6. paired-bootstrap method and confidence intervals;
7. smoke/formal run IDs and artifact paths;
8. per-inference-seed formal results;
9. deviations, blockers, and limitations;
10. one reviewer-safe conclusion sentence.

Use the `experiment-handoff` skill to create and inspect one allowlisted `.handoff.zip`. Include the
report, raw structured metrics, summaries, resolved configs, selected bounded log excerpts,
diagnostics, and checkpoint pointer/checksum. Exclude model weights, checkpoints, credentials,
private keys, `.env` files, caches, symlinks, and nested archives. Return the absolute bundle path,
bundle size, included evidence, skipped files, and inspection result.
