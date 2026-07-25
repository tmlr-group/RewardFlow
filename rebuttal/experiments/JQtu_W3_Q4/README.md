# JQtu W3/Q4 — Direct Agentic-PRM Baselines

## Reviewer concern

> The empirical comparison to recent agentic PRM and step-level reward methods, including SPA-RL,
> iStar, AgentPRM, and Web-Shepherd, is limited.

## Experiment status

| Experiment | Priority | Machine | Physical GPU | Status | Result boundary |
|---|---:|---|---:|---|---|
| AgentPRM-PRM matched ALFWorld policy training | P1 | h20-v2 | 0 preferred | SPEC READY | Same PRM-table pipeline; 150-step policy result |
| Web-Shepherd-PRM matched WebShop policy training | P1 | h20-v2 | 1 preferred | SPEC READY | Same PRM-table pipeline; 150-step policy result |

## Instructions

- `instruction_agentprm_process_reward_training.md`
- `instruction_webshepherd_process_reward_training.md`

## Evidence boundary

- Both experiments keep the submitted PRM-table policy/RL/evaluation protocol fixed and replace only
  the process-reward source plus its minimum input adapter.
- The arms are `AgentPRM as PRM` and `Web-Shepherd as PRM`; they do not reproduce either paper's
  complete policy-training or test-time method.
- Native official evaluations are scorer-acceptance smoke tests, not the main comparison.
- In the final PRM table, unsupported environment cells must be `N/A`: AgentPRM-PRM is ALFWorld-only
  and Web-Shepherd-PRM is WebShop-only. Do not compute a cross-environment average from these
  complementary cells.
- Cross-paper published numbers may be quoted only with their original protocol clearly identified.
