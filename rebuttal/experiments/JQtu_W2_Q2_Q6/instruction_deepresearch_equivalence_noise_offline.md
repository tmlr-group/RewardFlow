# Remote Codex Instruction — DeepResearch Controlled Equivalence-Noise Analysis

> Reviewer mapping: JQtu W2/Q2/Q6; shared evidence for gegM W2/W3 and CXkL W1/Q1  
> Result file when available: `result_deepresearch_equivalence_noise_offline.md`  
> Diagnostics file when available: `diagnostics_deepresearch_equivalence_noise_offline.json`  
> Handoff record when available: `handoff_deepresearch_equivalence_noise_offline.md`

## Mission

On fixed DeepResearch rollout groups from the submitted RewardFlow protocol, inject controlled
additional merges and splits into the post-clustering state-equivalence labels and measure the
resulting changes in graph topology, propagated step rewards, and action-level advantages.

This experiment complements rather than repeats Figure 10:

- Figure 10 measures end-to-end task performance when the natural semantic-clustering threshold
  \(\tau\) changes.
- This analysis holds the rollouts and baseline \(\tau\) fixed and measures the mechanism-level reward
  noise caused by controlled equivalence-label errors.

Do not train or fine-tune a policy in this experiment.

## Resource assignment

- Preferred resource: CPU using cached rollout observations, embeddings, cluster labels, transitions,
  terminal outcomes, and RewardFlow inputs.
- GPU training allocation: none.
- Do not interrupt or share a visible GPU with the two h20-v2 PRM formal jobs.
- If required embeddings or fixed rollouts cannot be recovered and must be regenerated, stop and report
  the exact missing artifacts, expected GPU memory/time, and proposed command. Use one idle H20 only
  after explicit scheduling; do not silently use A800 `2,3,4,5,6,7`.

## Repository and launcher

- Repository: `ShawFeng99/RewardFlow-Dev`
- Base branch: `latest`
- Record the actual working branch, commit, and `git status --short`.
- Rebuttal launcher:

```text
exp/neurips_2026_rebuttal/JQtu/W2_Q2_Q6_deepresearch_equivalence_noise_offline.sh
```

- Do not edit or delete existing RewardFlow launchers.
- Do not push unless the user separately authorizes a push.

## Scientific question

The analysis answers:

> Given the exact same sampled DeepResearch trajectories and baseline semantic clustering, how much do
> controlled additional state merges or splits distort RewardFlow's graph connectivity, dense rewards,
> and optimization signal?

It does not answer:

- which baseline clusters are truly semantically equivalent;
- the natural false-merge/false-split rate of the embedding model;
- policy performance after training with corrupted labels;
- robustness to arbitrary state aliasing or partial observability.

Use the reviewer-safe terms **controlled additional merge/split relative to the baseline clustering**
in result files. Do not describe an injected label change as a verified real-world semantic error.

## Data-source gate

Use fixed rollout groups from the valid submitted DeepResearch RewardFlow protocol.

Preferred source order:

1. captured training/evaluation rollout batches with the exact embeddings, baseline cluster labels,
   transitions, terminal outcomes, and step-to-token mapping;
2. fixed rollouts from the submitted DeepResearch checkpoint, only if the checkpoint, commit, resolved
   config, split, prompts, decoding parameters, inference seeds, and baseline \(\tau\) are recovered.

Do not retrain RewardFlow to obtain data.

Before implementation, record:

- rollout artifact paths and checksums;
- checkpoint pointer/checksum if rollout regeneration is required;
- submitted run ID, commit, and resolved config;
- model, task split, prompt and decoding settings;
- baseline semantic encoder, immutable revision, pooling/normalization rule, and \(\tau\);
- exact query/UID grouping key;
- terminal outcome/success convention;
- number of query groups, trajectories, active steps, embeddings, and baseline clusters.

If the submitted baseline clustering or its provenance cannot be reconstructed, stop. Do not choose a
new \(\tau\), encoder, clustering implementation, or terminal-success threshold for this analysis.

## Intervention boundary

Start from the exact baseline semantic-cluster label assigned to every state occurrence.

Change only the occurrence-to-cluster label used to assign graph node IDs. Keep fixed:

- raw observations and embeddings;
- baseline \(\tau\) and baseline cluster construction;
- query/UID and rollout membership;
- actions, transition order, trajectory lengths, and terminal flags;
- terminal outcome rewards and success labels;
- invalid/no-op transition filtering;
- graph direction and edge construction;
- propagation algorithm and hyperparameters;
- potential differencing;
- episode/action advantage weights;
- step-to-token projection.

Never merge or split across query/UID groups. Do not alter terminal outcome/success nodes. Call any
state preprocessing or semantic encoder exactly as in the captured baseline path and never twice on
the same batch.

## Conditions

Run the following paired conditions on every eligible fixed rollout group:

```text
baseline:         0%
additional_merge: 5%, 10%, 20%
additional_split: 5%, 10%, 20%
```

For every nonzero condition, use corruption RNG seeds:

```text
0,1,2,3,4
```

These are label-corruption seeds, not training or inference seeds.

Use a local RNG:

```python
numpy.random.Generator(numpy.random.PCG64(seed))
```

Do not modify global Python, NumPy, or Torch RNG state. Use stable serialization/digests rather than
Python's randomized `hash()` for deterministic ordering.

## Additional-merge definition

Within each query/UID group:

1. start from distinct baseline nonterminal semantic clusters;
2. exclude terminal outcome/success clusters and clusters lacking valid active occurrences;
3. select distinct eligible clusters deterministically under the local corruption seed;
4. pair selected clusters and assign each pair one injected merged label;
5. define the requested rate as the fraction of eligible baseline clusters participating in an
   injected pair;
6. report both requested and realized rates.

Primary analysis uses seed-randomized pairing among eligible baseline-distinct clusters. Also report
the original centroid cosine similarity of each injected pair and stratify the aggregate result by
similarity tertile when sample size permits. This records corruption severity without selecting pairs
after observing reward changes.

## Additional-split definition

Within each query/UID group:

1. eligible baseline clusters are nonterminal clusters containing at least two active occurrences;
2. select the requested fraction of eligible repeated occurrences deterministically;
3. assign each selected occurrence a singleton injected label;
4. define the requested rate as the fraction of eligible repeated occurrences made singleton;
5. report both requested and realized rates.

Do not modify the original embedding or manufacture unique observation text.

## Mandatory tests

1. `baseline, rate=0` exactly reproduces captured baseline node labels, graph, step rewards, and
   action-level advantages.
2. Same input and corruption seed produce identical injected labels and diagnostics.
3. Different corruption seeds alter the selected labels on a sufficiently large fixture.
4. No injected merge/split crosses query/UID boundaries.
5. Terminal outcome/success nodes and labels remain unchanged.
6. Additional merge does not increase node count; additional split does not decrease node count.
7. Raw observations, embeddings, actions, transitions, terminal rewards, and trajectory lengths remain
   unchanged.
8. Requested and realized rates are reported, including groups with no eligible clusters.
9. Step ordering, active masks, trajectory boundaries, and step-to-token projection remain aligned.
10. All-failure, all-unique, single-cluster, and no-eligible-group fixtures remain finite.
11. The corruption helper does not modify global RNG state.
12. No training/optimizer path is called.

## Required diagnostics

### Graph topology

For every query/UID group and condition, record:

- eligible and affected cluster/occurrence counts;
- requested and realized corruption rate;
- node and edge counts;
- terminal success/outcome node count;
- reachable-node fraction;
- newly reachable and newly unreachable fractions relative to baseline;
- shortest-distance changes on nodes shared with baseline;
- failed-trajectory steps newly connected to a success/outcome-bearing path;
- injected-pair centroid cosine similarity for additional merges.

### Step rewards

On paired active steps, compare baseline reward \(r\) and corrupted reward \(r'\):

- Pearson and Spearman correlation;
- mean absolute error and RMSE;
- sign-flip rate;
- baseline \(r \le 0\) but corrupted \(r' > 0\) false-positive positive-reward rate;
- baseline \(r > 0\) but corrupted \(r' \le 0\) false-negative rate;
- nonzero dense-reward coverage;
- mean and maximum absolute reward change.

The primary additional-merge mechanism metric is the false-positive positive-reward rate, because it
directly measures success-signal leakage relative to the baseline graph.

### Action-level advantages

Pass every corrupted reward tensor through the unchanged submitted RewardFlow advantage path. Record:

- Pearson/Spearman correlation with baseline action advantage;
- mean absolute difference;
- sign-flip rate;
- nonzero action-advantage coverage;
- token-weighted difference after projection;
- finite-value checks.

Do not modify episode-level rewards or episode-level advantages.

## Statistical protocol

- Statistical unit: DeepResearch query/UID rollout group, not an individual state or step.
- Aggregate step-level metrics within each query group first.
- Within each query group/rate, average across corruption seeds `0,1,2,3,4`.
- Compute paired bootstrap 95% confidence intervals across query groups using the resulting
  seed-averaged group metrics.
- Report corruption-seed range or standard deviation separately; do not treat the five corruption
  seeds as five independent query groups or training runs.
- Report query groups with and without an observed positive terminal outcome separately when sample
  sizes permit.
- Do not select a rate, seed, or similarity stratum after observing which produces the strongest
  effect.

## Reviewer-facing table

Use one compact table:

| Condition | Rate | Node delta | Reachable delta | Reward corr. | False-positive reward | Advantage corr. |
|---|---:|---:|---:|---:|---:|---:|
| Baseline clustering | 0% | 0 | 0 | 1.00 | 0% | 1.00 |
| Additional merge | 5% | TBD | TBD | TBD | TBD | TBD |
| Additional merge | 10% | TBD | TBD | TBD | TBD | TBD |
| Additional merge | 20% | TBD | TBD | TBD | TBD | TBD |
| Additional split | 5% | TBD | TBD | TBD | TBD | TBD |
| Additional split | 10% | TBD | TBD | TBD | TBD | TBD |
| Additional split | 20% | TBD | TBD | TBD | TBD | TBD |

If character budget is tight, retain the 10% rows in the rebuttal and summarize 5%/20% as a range or
trend. Keep the full table in the internal result file.

## Acceptance and interpretation

The result may enter the rebuttal only if:

- the submitted rollout/clustering provenance is recovered;
- the baseline path exactly reproduces the captured baseline outputs;
- intervention invariants and mandatory tests pass;
- all paired metrics and confidence intervals are finite;
- no condition changes raw rollouts, terminal outcomes, baseline \(\tau\), or propagation settings.

Allowed claim:

> On fixed DeepResearch rollout groups and a fixed submitted semantic clustering, controlled additional
> merges/splits produce the measured changes in graph connectivity and RewardFlow's reward/advantage
> signals. Together with Figure 10's end-to-end threshold study, this characterizes both task-level
> threshold sensitivity and mechanism-level sensitivity to equivalence-label noise.

Disallowed claims:

- the injected errors are naturally occurring or ground-truth semantic mistakes;
- robustness to arbitrary semantic aliasing;
- end-to-end policy robustness under corrupted training;
- training-seed robustness;
- a general stochastic-MDP guarantee;
- superiority of one \(\tau\) based on this fixed-rollout analysis.

## Artifact contract

The analysis directory must contain:

```text
manifest.json
command.sh
resolved_config.yaml
git_status.txt
rollout_source.json
baseline_reproduction.json
equivalence_noise_metrics.jsonl
query_group_summary.csv
aggregate_summary.json
diagnostics_deepresearch_equivalence_noise_offline.json
```

`manifest.json` must record repository/commit, dirty status, rollout and checkpoint provenance, model
and split, semantic encoder revision, baseline \(\tau\), query-group counts, corruption seeds, start/end
time, and whether any GPU was used.

Do not package model weights, embedding caches, full rollout corpora, credentials, or unrestricted
logs. Record external artifact pointers and checksums.

## Completion report and handoff

Return:

1. repository commit and changed files;
2. provenance and baseline-reproduction evidence;
3. unit/integration test commands and results;
4. exact number of query groups, trajectories, steps, clusters, and eligible groups;
5. raw and aggregate paired metrics with bootstrap confidence intervals;
6. corruption-seed sensitivity;
7. artifact paths and checksums;
8. blockers, deviations, and limitations;
9. one reviewer-safe conclusion sentence.

Use the `experiment-handoff` skill to create and inspect:

```text
deepresearch_equivalence_noise_offline.handoff.zip
```

Package only the allowlisted manifest, configs, compact metrics, bounded log evidence, provenance,
diagnostics, and artifact pointers.
