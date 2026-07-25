# Remote Codex Instruction — Math-TIR with General-LLM State Normalization

> Reviewer mapping: gegM W2/W3; shared evidence for CXkL W1/Q1 and the meta-review  
> Result file when available: `result_math_tir_llm_state_normalization.md`  
> Diagnostics file when available: `diagnostics_math_tir_llm_state_normalization.json`  
> Handoff record when available: `handoff_math_tir_llm_state_normalization.md`

## Mission

Evaluate RewardFlow on AlphaApollo's multi-turn informal-math Python-tool environment and test whether
a single frozen general LLM can replace task-specific state canonicalization.

Run three matched policy-training arms:

1. AlphaApollo GRPO;
2. RewardFlow using exact raw observable-state identity (`RewardFlow-Raw`);
3. RewardFlow using a frozen general-LLM canonical state key (`RewardFlow-LLMNorm`).

This experiment answers open-ended tool-state and normalization-sensitivity concerns. It does not
establish robustness to stochastic environment transitions.

## Assigned machine and queue

- Machine: `A800`
- RewardFlow-available physical GPUs: `2,3,6,7`
- Never use physical GPUs `4,5`; they are reserved for CoLe.
- This experiment is queued after the current A800 P0 jobs:
  - GPU `2,3`: ALFWorld equivalence corruption;
  - GPU `6,7`: GiGPO matched preprocessing.
- Do not preempt either P0 job.

Preferred schedule after both A800 groups are released:

| Phase | A800 2,3 | A800 6,7 |
|---|---|---|
| Feasibility | RewardFlow-LLMNorm policy smoke | frozen normalizer service |
| Formal A | AlphaApollo-GRPO | RewardFlow-Raw |
| Formal B | RewardFlow-LLMNorm | frozen normalizer service |
| Evaluation | selected checkpoint evaluation | normalizer service only when required |

Do not run two arms in one output directory or let Ray/vLLM/SGLang workers discover GPUs assigned to
the other arm.

## Source repositories and launcher

- RewardFlow repository: `ShawFeng99/RewardFlow-Dev`
- AlphaApollo repository: `tmlr-group/AlphaApollo`
- Protocol anchor:
  `examples/rl/run_rl_informal_math_tool.sh`
- Pin and record immutable commits for both repositories before implementation.
- Rebuttal launcher:

```text
exp/neurips_2026_rebuttal/gegM/W2_W3_math_tir_llm_state_normalization.sh
```

- Do not edit or delete the AlphaApollo protocol-anchor launcher.
- Create rebuttal-only launchers/configs additively.
- Do not push unless separately authorized.

## AlphaApollo protocol contract

Start from the resolved behavior of:

```text
examples/rl/run_rl_informal_math_tool.sh
```

The inspected launcher specifies:

| Field | Value |
|---|---|
| Train data | `DigitalLearningGmbH/MATH-lighteval` |
| In-training validation data | `HuggingFaceH4/MATH-500`, split `test` |
| Policy | `Qwen/Qwen2.5-3B-Instruct` |
| Train/validation batch | `8 / 128` |
| Rollout group size | `8` |
| Prompt/response limits | `4096 / 1024` |
| Learning rate | `1e-6` |
| PPO mini batch | `64` |
| KL loss coefficient/type | `0.01 / low_var_kl` |
| Rollout validation temperature | `0.4` with sampling |
| Environment | `informal_math_training` |
| Max environment steps | `4` |
| History length | `4` |
| Memory | `simple` |
| Python execution | enabled |
| Python timeout | `30` seconds |
| Local RAG | disabled |
| AlphaApollo baseline estimator | `grpo` |
| GPUs | `2` |
| Training duration | `trainer.total_epochs=1` |

Before coding, recover and record:

- the exact resolved config at the pinned AlphaApollo commit;
- the actual value/source of `num_cpus_per_env_worker`;
- all implicit defaults affecting optimizer steps, answer scoring, tool parsing, invalid-action handling,
  final checkpoint saving, and validation;
- the actual optimizer-step count produced by one epoch;
- whether the framework saves a final checkpoint when `save_freq=500` is not reached.

The formal rebuttal evaluation suite is larger than the in-training validation set:

| Dataset | Hugging Face source | Split |
|---|---|---|
| MATH-500 | `HuggingFaceH4/MATH-500` | `test` |
| AIME24 | `math-ai/aime24` | recover and freeze before launch |
| AIME25 | `math-ai/aime25` | recover and freeze before launch |
| AIME26 | `math-ai/aime26` | recover and freeze before launch |

Pin the immutable dataset revision, split, row count, problem/answer fields, and local checksum for
all four datasets. Dataset resolution is a hard gate: do not silently substitute a similarly named
AIME dataset or a mutable latest revision.

Do not replace one epoch with an arbitrary step budget. All three formal arms use the same resolved
one-epoch data order and checkpoint-selection rule.

## Seed contract

- Training seed: `0`
- Inference seed: `0`
- Freeze and record Python hash, Python/NumPy/Torch, environment, data-order, rollout-sampling, and
  executor RNG fields where supported.
- Use identical seed roles and data ordering for all three arms.
- Do not run inference seeds `1,2`; formal evaluation covers each full test set once.
- For every dataset, generate exactly `K=8` independently sampled completions per
  problem. Sample index `0..7` is not an additional inference seed.

If Python code explicitly invokes randomness, capture the executor RNG state/seed in diagnostics and
do not merge states whose future execution distribution differs because of hidden RNG state.

## Matched comparison

Keep identical across all arms:

- policy initialization/checksum;
- train and validation datasets/splits;
- prompt/chat template;
- rollout group size and decoding;
- Python executor, timeout, sandbox, memory semantics, and tool parser;
- maximum environment/history lengths;
- answer extraction and terminal correctness reward;
- optimizer, KL configuration, minibatching, epoch count, and checkpoint selection;
- invalid-action penalty;
- validation protocol.

Allowed differences:

| Arm | Advantage/reward estimator | State normalization |
|---|---|---|
| AlphaApollo-GRPO | original GRPO | none |
| RewardFlow-Raw | RewardFlow graph-derived step reward + unchanged trajectory component | exact raw observable-state serialization |
| RewardFlow-LLMNorm | same RewardFlow estimator as Raw | frozen general-LLM canonical key |

Do not add a PRM, mathematical verifier, process score, search, best-of-N selection, reference
solution, or correctness classifier.

## RewardFlow state boundary

A graph is built only within the eight rollouts for one math problem. Never merge states across
different problems or UIDs.

Define one state occurrence at the same post-interaction boundary used by AlphaApollo's environment:
after an assistant/tool turn has produced the next observable `simple` memory state.

The raw normalizer input must be derived mechanically from the exact AlphaApollo observable state and
include, as available:

- problem/UID as the hard graph-grouping key;
- the original problem text, if it is part of AlphaApollo's model-visible state, passed unchanged as
  normalizer context without any reference answer or correctness annotation;
- bounded observable interaction history;
- current assistant reasoning/tool action;
- executed Python code;
- stdout/stderr/tool status;
- executor-visible persistent memory or namespace representation.

Do not invent math-topic-specific fields or handcrafted algebra/canonicalization rules. Phase 0 must
inspect whether AlphaApollo's Python executor is stateless or persistent. If persistent future-relevant
namespace/RNG state is not observable to the normalizer, stop and report the Markov-state mismatch.

### RewardFlow-Raw key

- Use a stable, lossless serialization of the observable AlphaApollo state.
- Normalize only transport-level details required for deterministic serialization, such as stable
  dictionary ordering and explicit type tags.
- Do not remove whitespace, rename variables, simplify expressions, or semantically edit content.

### RewardFlow-LLMNorm key

Pass the same observable state through one frozen general-LLM canonicalizer. The canonicalizer must:

- use one task-agnostic prompt for all math problems;
- run at temperature `0` with constrained JSON or canonical-text output;
- preserve all future-relevant observable information;
- avoid solving the problem or judging correctness/progress;
- output no reward, value, probability, preference, or success label;
- be frozen before any formal policy result is observed;
- cache responses by an exact raw-state digest;
- store raw request/response and canonical-key checksums for audit.

The canonicalizer must never receive:

- reference/ground-truth answers;
- terminal correctness rewards;
- final success/failure labels;
- future turns;
- other rollouts' outcomes;
- RewardFlow potentials, distances, or advantages.

Assign terminal success/outcome states according to the unchanged AlphaApollo terminal reward
contract, not according to the normalizer's text.

## Normalizer model hard gate

The exact normalizer model, immutable revision, precision/quantization, serving engine, tensor
parallelism, prompt, schema, maximum length, and truncation rule must be frozen before the formal
LLMNorm run.

Recommended A800-compatible default:

```text
Qwen/Qwen2.5-32B-Instruct
```

served on physical GPUs `6,7` without quantization, subject to a measured memory/latency smoke.

`Qwen/Qwen2.5-72B-Instruct` may be used only if its exact deployment fits the assigned A800 pair
without an unplanned precision/quantization change. Do not silently substitute AWQ/GPTQ/FP8, another
model, an API model, or extra GPUs. Report the proposed change and wait for approval.

Formal training is blocked while the model field is unresolved.

## Normalization feasibility gate

Before any formal policy training:

1. use 20–50 fixed training problems;
2. collect eight AlphaApollo-format rollouts per problem using the frozen initial policy;
3. compute Raw and LLMNorm keys without using outcomes in normalization;
4. report:
   - raw and normalized unique-state counts;
   - cross-trajectory merge coverage;
   - group-size distribution;
   - fraction of problem groups with at least one terminal success;
   - dense-reward coverage under Raw and LLMNorm;
   - normalizer latency, cache-hit rate, parse/truncation/failure rates;
   - selected examples of merges with outcomes hidden from the normalizer.

Proceed only if:

- the normalizer service is stable and fits the assigned GPUs;
- canonical outputs are deterministic under repeated identical requests;
- LLMNorm creates nontrivial cross-trajectory state sharing beyond Raw;
- an automatic audit shows acceptably low false merging;
- no answer/outcome/future leakage is present;
- RewardFlow rewards/advantages are finite and aligned to active steps;
- projected training ETA meets the evidence cutoff.

Do not tune the normalizer prompt after observing downstream policy accuracy.

## Automatic normalization audit

Construct state pairs without using model correctness labels.

Semantic-preserving pairs should remain equivalent:

- stable reordering of dictionary/set serialization;
- equivalent numeric formatting;
- harmless stdout whitespace/formatting changes;
- variable renaming with consistent code and namespace substitution;
- automatically verified equivalent symbolic/code transformations where available.

Semantic-changing pairs should remain distinct:

- changed numeric constants or signs;
- removed constraints;
- changed persistent variable values;
- identical stdout with different future-relevant namespace state;
- changed tool error/success status;
- different executor RNG state when it changes future behavior.

Report pair-level precision, recall, false-merge rate, false-split rate, and repeated-call consistency.
Automatically generated labels are audit fixtures, not training supervision.

## Mandatory tests

1. AlphaApollo-GRPO is unchanged when RewardFlow is not selected.
2. All three arms consume identical problem order, prompts, rollout budgets, tool semantics, and
   terminal rewards.
3. Raw serialization is stable and lossless on supported observable fields.
4. Same LLM-normalizer request produces the same canonical key.
5. No reward, answer, future state, or cross-rollout outcome enters a normalizer request.
6. States never merge across problem/UID boundaries.
7. Terminal success labels come only from AlphaApollo's answer checker.
8. Step ordering, active masks, trajectory boundaries, and token projection remain aligned.
9. All-failure, invalid-code, timeout, empty-output, and parse-failure groups remain finite.
10. A normalizer failure follows a frozen fallback defined before formal training; do not silently drop
    the state or assign a reward.
11. Graph construction/BFS is not called in AlphaApollo-GRPO.
12. RewardFlow-Raw and RewardFlow-LLMNorm differ only in the state-key function and normalizer service.

## Formal execution

### Phase 0 — Protocol and state audit

Report:

- both repository commits/status;
- complete resolved AlphaApollo config;
- exact environment state/memory/tool/reward code paths;
- stateless/persistent executor behavior;
- proposed raw serialization;
- proposed normalizer model/deployment/prompt/schema;
- one-epoch optimizer-step and checkpoint behavior.

### Phase 1 — Feasibility and five-step smoke

- Run the normalization feasibility gate.
- Run focused unit/integration tests.
- Run one five-optimizer-step RewardFlow-LLMNorm smoke with policy on A800 `2,3` and normalizer on
  A800 `6,7`.
- Measure policy and normalizer peak memory separately.

### Phase 2 — Formal matched arms

Run exactly one training run per arm with training seed `0`:

1. AlphaApollo-GRPO on one A800 pair;
2. RewardFlow-Raw on the other A800 pair;
3. RewardFlow-LLMNorm with policy and normalizer on separate A800 pairs.

GRPO and Raw may run concurrently. LLMNorm runs after both pairs are available.

Select checkpoints using one frozen rule shared by all arms. Evaluate each selected checkpoint on
MATH-500, AIME24, AIME25, and AIME26 with inference seed `0`.

### Frozen `@8` evaluation contract

For each method and dataset, sample exactly eight completions per problem using the
same frozen prompt, chat template, tool environment, maximum lengths/steps, temperature, and answer
checker. Use deterministic sampling seeds derived from `(dataset revision, problem ID, inference
seed, sample index)` and the same derivation across methods.

For problem \(i\) and sample \(j\), let \(c_{ij}=1\) iff the frozen answer checker marks the sampled
answer correct. Report:

- `mean@8`: \(\frac{1}{N}\sum_i\frac{1}{8}\sum_{j=1}^{8}c_{ij}\);
- `pass@8`: fraction of problems for which at least one of the eight samples is correct;
- `maj@8`: accuracy of the modal normalized answer among the eight samples.

For `maj@8`, freeze these rules before inspecting results:

1. extract and canonicalize each valid final answer with the same answer normalizer used for scoring;
2. invalid or unparseable answers are incorrect and cast no vote;
3. if no valid answer exists, score the problem incorrect;
4. resolve a tie among modal valid answers by the lowest sample index whose answer is tied, never by
   oracle correctness.

Compute all three metrics once on the full test set with inference seed `0`. Do not report an
inference-seed standard deviation, treat the eight samples as seeds, or replace per-dataset results
with a cross-dataset average.
The suite requires `8 × (500 + 30 + 30 + 30) = 4,720` sampled problem completions per selected
checkpoint if the pinned AIME revisions each contain 30 problems; verify row counts before launch.

## Required diagnostics

- full-test-set `mean@8`, `pass@8`, and `maj@8` with inference seed `0`, separately on MATH-500,
  AIME24, AIME25, and AIME26; no inference-seed error bar;
- exact evaluation dataset revisions/checksums, row counts, decoding configuration, answer-checker
  version, and sample-seed derivation;
- actual optimizer steps and selected checkpoint;
- raw/normalized unique states and compression ratio;
- cross-trajectory merge coverage and group-size distribution;
- graph node/edge counts and reachable fraction;
- nonzero shaped-reward/action-advantage coverage;
- normalizer latency, throughput, cache-hit, parse, failure, and truncation rates;
- normalizer audit precision/recall/false-merge/false-split rates;
- policy-training wall time and added normalizer overhead;
- Python timeout/invalid-code/empty-output rates.

## Reviewer-facing tables

Mechanism and audit table:

| Method | State normalization | Cross-trajectory sharing | Normalizer audit false merge/split |
|---|---|---:|---:|
| AlphaApollo-GRPO | N/A | N/A | N/A |
| RewardFlow-Raw | Exact raw state | TBD | N/A |
| RewardFlow-LLMNorm | Frozen general LLM | TBD | TBD |

Evaluation table (one row per dataset and method; every cell is computed on the full test set with
inference seed `0`):

| Dataset | Method | mean@8 | pass@8 | maj@8 |
|---|---|---:|---:|---:|
| MATH-500 | AlphaApollo-GRPO / RewardFlow-Raw / RewardFlow-LLMNorm | TBD | TBD | TBD |
| AIME24 | AlphaApollo-GRPO / RewardFlow-Raw / RewardFlow-LLMNorm | TBD | TBD | TBD |
| AIME25 | AlphaApollo-GRPO / RewardFlow-Raw / RewardFlow-LLMNorm | TBD | TBD | TBD |
| AIME26 | AlphaApollo-GRPO / RewardFlow-Raw / RewardFlow-LLMNorm | TBD | TBD | TBD |

Interpret:

- `GRPO -> RewardFlow-Raw` as the observed effect of RewardFlow under exact raw state identity in this
  matched Math-TIR protocol;
- `RewardFlow-Raw -> RewardFlow-LLMNorm` as the observed effect associated with the frozen general-LLM
  normalization interface.

Do not describe either difference as training-seed-averaged.

## Allowed and forbidden claims

Allowed:

> On AlphaApollo's open-ended multi-turn Math-TIR environment, RewardFlow can use one frozen,
> task-agnostic LLM state-normalization interface instead of a problem-specific canonicalization rule.

Only use this claim if the audit and formal result are verified.

Forbidden:

- robustness to stochastic environment transitions;
- no task/environment adaptation at all;
- the normalizer is free or lightweight;
- the normalizer is not an auxiliary model;
- arbitrary semantic-equivalence correctness;
- a stochastic-MDP guarantee;
- training-seed robustness;
- calling the normalizer a reward model or PRM;
- hiding normalizer failure, latency, or false-merge statistics.

## Artifact contract

Each run must contain:

```text
manifest.json
command.sh
resolved_config.yaml
git_status_rewardflow.txt
git_status_alphaapollo.txt
train.log
metrics.jsonl or exported W&B history
eval_dataset_manifest.json
eval_generation_manifest.json
eval_metrics_by_seed.json
state_grouping_stats.jsonl
normalizer_manifest.json
normalizer_audit.json
checkpoint_pointer.txt
result_summary.json
```

Do not package checkpoints, model caches, full raw datasets, credentials, or unrestricted normalizer
transcripts. Include bounded redacted examples and pointers/checksums.

## Completion report and handoff

Return:

1. repository commits and changed files;
2. resolved protocol and all seed fields;
3. normalizer model/revision/precision/prompt/schema/deployment;
4. tests and feasibility-gate result;
5. smoke/formal run IDs and artifact paths;
6. selected checkpoints/checksums;
7. full-test-set `mean@8`, `pass@8`, and `maj@8` with inference seed `0` on each of MATH-500,
   AIME24, AIME25, and AIME26;
8. graph/state-normalization diagnostics and audit;
9. memory, latency, and wall-clock overhead;
10. blockers, deviations, limitations, and one reviewer-safe conclusion.

Use the `experiment-handoff` skill to create and inspect:

```text
math_tir_llm_state_normalization.handoff.zip
```

Package only allowlisted configs, metrics, bounded logs/examples, diagnostics, provenance, and
checkpoint pointers.
