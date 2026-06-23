"""Dimension C integration smoke for Phase 2 bfs_ppr.

Drives the REAL rewardflow.core_rewardflow.apply_rewardflow_propagation through the new
`bfs_ppr` dispatch branch (plus decay/pagerank regression) with a synthetic sokoban-like
batch and a faithful fake `envs`. Verifies step_rewards / step_rewards_abs are populated
and finite (no NaN/inf) — i.e. V(s)=gamma^d+lam*PPR node values flow into the existing
cur-prev differencing pipeline end-to-end.

Run: python3 tests/rewardflow/smoke_apply_rewardflow_bfs_ppr.py
"""
import copy
import math

from omegaconf import OmegaConf

from rewardflow.core_rewardflow import apply_rewardflow_propagation


class FakeEnvs:
    """Mimics the two env-manager hooks apply_rewardflow_propagation calls."""

    def state_preprocess(self, total_batch_list, tokenizer):
        raw_state_list, raw_action_list = [], []
        for traj in total_batch_list:
            states = [{"state": step["anchor_obs"], "reward": step["rewards"]} for step in traj]
            actions = [f"a{j}" for j in range(len(traj) - 1)]
            raw_state_list.append(states)
            raw_action_list.append(actions)
        return raw_state_list, raw_action_list

    def clean_trajectory(self, trajectory, idx_to_state):
        # matches general_clean_trajectory (identity)
        return trajectory


def make_step(uid, obs, reward, active=True):
    return {"uid": uid, "anchor_obs": obs, "rewards": float(reward),
            "active_masks": active}


def build_batch():
    """4 rollouts of one prompt (uid g0). States are string tokens; anchor_obs == state.

        traj0 (success): S0 -> S1 -> S2(reward 1)
        traj1 (success): S0 -> S3 -> S2(reward 1)   (different mid-state, shared success)
        traj2 (fail):    S0 -> S1 -> S4
        traj3 (fail):    S0 -> S5                    (short, no success)
    """
    uid = "g0"
    return [
        [make_step(uid, "S0", 0.0), make_step(uid, "S1", 0.0), make_step(uid, "S2", 1.0)],
        [make_step(uid, "S0", 0.0), make_step(uid, "S3", 0.0), make_step(uid, "S2", 1.0)],
        [make_step(uid, "S0", 0.0), make_step(uid, "S1", 0.0), make_step(uid, "S4", 0.0)],
        [make_step(uid, "S0", 0.0), make_step(uid, "S5", 0.0)],
    ]


def make_config(propagate, lam=1.0):
    return OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "propagate": propagate,
                "alpha": 0.35,
                "lambda": lam,
                "max_iter": 1000,
                "enable_similarity": False,
                "similarity_thresh": 0.95,
            },
        }
    })


def is_finite(x):
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def run_mode(propagate, lam=1.0):
    batch = build_batch()
    cfg = make_config(propagate, lam)
    out = apply_rewardflow_propagation(batch, cfg, tokenizer=None, envs=FakeEnvs())

    n_steps = 0
    for traj in out:
        for step in traj:
            assert "step_rewards" in step, f"[{propagate}] missing step_rewards"
            assert "step_rewards_abs" in step, f"[{propagate}] missing step_rewards_abs"
            assert is_finite(step["step_rewards"]), f"[{propagate}] non-finite step_rewards: {step['step_rewards']}"
            assert is_finite(step["step_rewards_abs"]), f"[{propagate}] non-finite step_rewards_abs: {step['step_rewards_abs']}"
            n_steps += 1
    # show traj0 (success path) step rewards
    sr0 = [round(s["step_rewards"], 4) for s in out[0]]
    abs0 = [round(s["step_rewards_abs"], 4) for s in out[0]]
    print(f"  [{propagate:8s} lam={lam}] OK — {n_steps} steps populated, all finite | "
          f"traj0 step_rewards={sr0} step_rewards_abs={abs0}")
    return out


if __name__ == "__main__":
    print("=== Dimension C smoke: apply_rewardflow_propagation end-to-end ===")
    run_mode("bfs_ppr", lam=1.0)
    run_mode("bfs_ppr", lam=0.1)
    print("--- regression: existing modes still run through the same pipeline ---")
    run_mode("decay")
    run_mode("pagerank")
    print("=== SMOKE PASSED ===")
