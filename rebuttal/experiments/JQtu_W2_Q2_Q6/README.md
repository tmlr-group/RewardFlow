# JQtu W2/Q2/Q6 — DeepResearch Equivalence-Noise Analysis

## Reviewer concern

> How sensitive is RewardFlow to representation errors or incorrect state equivalence, including false
> merges and false splits, especially in an open-ended environment using approximate semantic
> aggregation?

## Experiment status

| Experiment | Priority | Resource | Status | Result boundary |
|---|---:|---|---|---|
| DeepResearch controlled equivalence-noise analysis | P1 | CPU preferred; one idle H20 only if embedding/rollout recovery requires it | SPEC READY | Offline graph/reward/advantage sensitivity; no retraining claim |

## Instruction

- `instruction_deepresearch_equivalence_noise_offline.md`

## Evidence boundary

- The intervention creates **controlled additional merges/splits relative to the submitted baseline
  clustering**. It does not identify naturally occurring semantic mistakes or establish ground-truth
  equivalence.
- The analysis uses fixed rollout groups and therefore measures graph/reward/advantage sensitivity, not
  end-to-end policy robustness under corrupted training.
- Figure 10 remains the end-to-end evidence for changing the natural semantic-clustering threshold
  \(\tau\); this experiment supplies the missing mechanism-level evidence.
- No DeepResearch policy retraining is authorized by this instruction.
