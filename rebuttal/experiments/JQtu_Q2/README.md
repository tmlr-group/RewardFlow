# JQtu Q2 — State-Equivalence Error Sensitivity

## Reviewer question

> How sensitive is RewardFlow to state representation errors? What happens when different states are
> incorrectly merged or equivalent states are split?

## Experiment status

| Experiment | Priority | Machine | GPUs | Status | Instruction | Result |
|---|---:|---|---|---|---|---|
| Paired offline false-merge/false-split reward-noise analysis | P0 | A800 | 2,3 | SPEC READY | `instruction_alfworld_equivalence_corruption.md` | `result_alfworld_equivalence_corruption.md`（待生成） |
| False merge 10% formal training | P0 | A800 | 2,3 | SPEC READY | same instruction | same result file |
| False split 10% formal training | P1, conditional | A800 | 2,3 | NOT STARTED | same instruction | same result file |

## Frozen protocol

- Environment: ALFWorld
- Model: Qwen2.5-3B-Instruct
- Training seed: `0`
- Training steps: `150`
- Selected checkpoint: step `150`
- Inference seeds: `0,1,2`
- Corruption rates for offline analysis: `0%,5%,10%,20%`
- Corruption RNG seeds: `0,1,2,3,4`

## Evidence boundary

- Offline paired statistics support claims about direct reward/advantage sensitivity.
- The false-merge 10% formal run supports one end-to-end policy-performance observation.
- False-split offline statistics do not support an end-to-end training robustness claim unless its
  conditional formal run is also completed.
