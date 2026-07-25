# gegM W2/W3 — Math-TIR General LLM State Normalization

## Reviewer concern

> RewardFlow depends on benchmark-specific state normalization, and its scalability to more complex,
> open-ended environments with diverse intermediate states remains uncertain.

Shared evidence for CXkL W1/Q1 and the meta-review.

## Experiment status

| Experiment | Priority | Machine | GPUs | Status | Result boundary |
|---|---:|---|---|---|---|
| AlphaApollo Math-TIR: GRPO vs RewardFlow-Raw vs RewardFlow-LLMNorm | P1 | A800 | 2,3,6,7 after current P0 jobs | SPEC READY WITH MODEL GATE | Eval MATH-500/AIME24/25/26; per seed 8 samples and mean/pass/maj@8 |

## Instruction

- `instruction_math_tir_llm_state_normalization.md`

## Evidence boundary

- AlphaApollo's informal-math setting, data, Python tool, terminal answer reward, and evaluation protocol
  are the common experimental base.
- `RewardFlow-Raw -> RewardFlow-LLMNorm` measures the observed effect of replacing exact raw-state
  identity with one frozen general-LLM normalization interface.
- The normalizer produces state identities only. It is not a PRM, verifier, progress scorer, or reward
  model and must not receive answers, outcomes, rewards, or future states.
- Diverse Python/tool outputs support an open-ended state-representation claim. Python execution is
  normally deterministic, so this experiment must not be presented as evidence for stochastic
  transition dynamics.
