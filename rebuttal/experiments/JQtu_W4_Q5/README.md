# JQtu W4/Q5 — Component Attribution

## Reviewer concern

RewardFlow and GiGPO differ in preprocessing and graph-derived reward construction, so the current
comparison does not cleanly attribute the improvement.

## Current experiment

| Experiment | Priority | Machine | GPUs | Status | Instruction | Result |
|---|---:|---|---|---|---|---|
| GiGPO + matched RewardFlow preprocessing | P0 | A800 | 6,7 | SPEC READY | `instruction_gigpo_matched_preprocessing.md` | `result_gigpo_matched_preprocessing.md`（待生成） |

## Frozen protocol

- Training seed: `0`
- Training steps: `150`
- Selected checkpoint: step `150`
- Inference seeds: `0,1,2`
- Submitted GiGPO reference: `75.2 ± 1.6`
- Submitted RewardFlow reference: `82.8 ± 0.7`

## Result admission

Do not create a positive-result claim until the following are available:

- exact commit and clean/dirty status;
- resolved config;
- smoke and formal run IDs;
- checkpoint pointer and checksum;
- inference results for seeds `0,1,2`;
- diagnostics confirming matched normalization/filtering and no RewardFlow graph/BFS path;
- a verified experiment handoff record.
