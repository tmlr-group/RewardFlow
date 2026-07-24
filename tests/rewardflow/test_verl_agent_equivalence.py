"""Differential tests against the user-designated verl-agent working tree."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from agent_system.multi_turn_rollout import utils as rollout_utils
from agent_system.multi_turn_rollout.utils import adjust_batch
from agent_system.environments.env_manager import (
    AlfWorldEnvironmentManager as DevAlfWorldEnvironmentManager,
)
from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from rewardflow import core_rewardflow as dev_core
from rewardflow import propagation as dev_propagation
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.ray_trainer import compute_response_mask


REFERENCE_ROOT = Path(__file__).resolve().parents[3] / "verl-agent"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def reference_propagation():
    return _load_module(
        "reference_rewardflow_propagation",
        REFERENCE_ROOT / "agent_system/multi_turn_rollout/propogation.py",
    )


@pytest.fixture(scope="module")
def reference_core():
    return _load_module(
        "reference_rewardflow_core",
        REFERENCE_ROOT / "rewardflow/core_rewardflow.py",
    )


@pytest.fixture(scope="module")
def reference_env_manager():
    return _load_module(
        "reference_rewardflow_env_manager",
        REFERENCE_ROOT / "agent_system/environments/env_manager.py",
    )


def _assert_value_dict_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key] == pytest.approx(expected[key])


@pytest.mark.parametrize("propagate_mode", ["max", "mean"])
def test_decay_matches_reference(reference_propagation, propagate_mode):
    trajectory = [
        (0, "a", 1, 0.0, 0.0),
        (1, "b", 2, 0.0, 0.5),
        (0, "c", 3, 0.0, 0.0),
        # The repeated node reward verifies max aggregation, not first-write-wins.
        (4, "d", 2, 0.0, 1.0),
    ]
    dev_graph, dev_values = dev_propagation.propagate_reward_decay(
        trajectory, gamma=0.95, max_iter=30, propagate_mode=propagate_mode
    )
    ref_graph, ref_values = reference_propagation.propagate_reward_decay(
        trajectory, gamma=0.95, max_iter=30, propagate_mode=propagate_mode
    )
    assert list(dev_graph.edges(data=True)) == list(ref_graph.edges(data=True))
    _assert_value_dict_equal(dev_values, ref_values)


def test_pagerank_and_personalization_match_reference(reference_propagation):
    nested_trajectory = [[
        (0, "a", 1, 0.0, 0.0),
        (1, "b", 2, 0.0, 1.0),
    ], [
        (0, "c", 3, 0.0, 0.0),
        (3, "d", 4, 0.0, 0.0),
    ]]
    flat = [transition for trajectory in nested_trajectory for transition in trajectory]
    dev_personalization = dev_propagation.get_personalization(nested_trajectory)
    ref_personalization = reference_propagation.get_personalization(nested_trajectory)
    _assert_value_dict_equal(dev_personalization, ref_personalization)

    _, dev_values = dev_propagation.propagate_reward_pagerank(
        flat, alpha=0.35, personalization=dev_personalization, max_iter=1000
    )
    _, ref_values = reference_propagation.propagate_reward_pagerank(
        flat, alpha=0.35, personalization=ref_personalization, max_iter=1000
    )
    _assert_value_dict_equal(dev_values, ref_values)


def test_dcppr_matches_reference(reference_propagation):
    nested_trajectory = [[
        (0, "a", 1, 0.0, 0.0),
        (1, "b", 2, 0.0, 1.0),
    ], [
        (0, "c", 3, 0.0, 0.0),
        (3, "d", 4, 0.0, 0.0),
    ]]
    flat = [transition for trajectory in nested_trajectory for transition in trajectory]
    succ_nodes = dev_propagation.find_nodes_from_success_trajectory(nested_trajectory)
    _, dev_values = dev_propagation.propagate_reward_dcppr(
        flat, succ_nodes=succ_nodes, alpha=0.35, gamma=0.95, max_iter=1000
    )
    _, ref_values = reference_propagation.propagate_reward_dcppr(
        flat, succ_nodes=succ_nodes, alpha=0.35, gamma=0.95, max_iter=1000
    )
    _assert_value_dict_equal(dev_values, ref_values)


@pytest.mark.parametrize("propagate", ["decay", "pagerank", "dcppr"])
@pytest.mark.parametrize("mode", ["mean_norm", "mean_std_norm"])
def test_advantage_uses_episode_plus_weighted_reference_step(
    reference_core, propagate, mode
):
    token_rewards = torch.tensor([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0],
    ])
    step_rewards = torch.tensor([0.2, -0.1, 0.4])
    response_mask = torch.tensor([
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
    ])
    anchor_obs = np.array(["shared", "shared", "other"], dtype=object)
    uid = np.array(["prompt", "prompt", "prompt"], dtype=object)
    traj_uid = np.array(["t0", "t1", "t2"], dtype=object)

    step_advantage_w = 0.4
    dev_advantages, dev_returns = dev_core.compute_rewardflow_outcome_advantage(
        token_rewards,
        step_rewards,
        response_mask,
        anchor_obs,
        uid,
        traj_uid,
        mode=mode,
        step_advantage_w=step_advantage_w,
        propagate=propagate,
    )
    ref_step_advantages, _ = reference_core.compute_rewardflow_outcome_advantage(
        token_rewards,
        step_rewards,
        response_mask,
        anchor_obs,
        uid,
        traj_uid,
        mode=mode,
        propagate=propagate,
    )
    episode_advantages = reference_core.episode_norm_reward(
        token_rewards,
        response_mask,
        uid,
        traj_uid,
        remove_std=(mode == "mean_norm"),
    )
    if mode == "mean_std_norm":
        # The reference implementation produces NaN for the singleton "other"
        # step group. RewardFlow-Dev intentionally defines its centered
        # singleton step advantage as zero.
        ref_step_advantages[2] = 0
    expected = episode_advantages + step_advantage_w * ref_step_advantages
    assert torch.allclose(dev_advantages, expected)
    assert torch.allclose(dev_returns, expected)
    assert torch.isfinite(dev_advantages).all()


@pytest.mark.parametrize("propagate", ["decay", "pagerank", "dcppr"])
def test_singleton_step_group_mean_std_is_zero_and_finite(propagate):
    step_advantages = dev_core.step_norm_reward(
        step_rewards=torch.tensor([3.0, 999.0]),
        response_mask=torch.tensor([[1.0, 1.0], [0.0, 0.0]]),
        index=np.array(["single", "single"], dtype=object),
        remove_std=False,
        propagate=propagate,
    )

    assert torch.equal(step_advantages, torch.zeros_like(step_advantages))
    assert torch.isfinite(step_advantages).all()


class _FakeEnvs:
    def state_preprocess(self, total_batch_list, tokenizer):
        states = []
        actions = []
        for trajectory in total_batch_list:
            states.append([
                {"state": step["anchor_obs"], "reward": step["rewards"]}
                for step in trajectory
            ])
            actions.append([step["action"] for step in trajectory[:-1]])
        return states, actions

    general_state_preprocess = state_preprocess

    def clean_trajectory(self, trajectory, idx_to_state):
        return trajectory


def _make_step(uid, state, reward, action="", active=True):
    return {
        "uid": uid,
        "anchor_obs": state,
        "rewards": float(reward),
        "action": action,
        "active_masks": active,
    }


@pytest.mark.parametrize("propagate", ["decay", "pagerank", "dcppr"])
def test_end_to_end_propagation_matches_reference(
    monkeypatch, reference_core, reference_propagation, propagate
):
    # The reference core imports this historical misspelled module lazily.
    monkeypatch.setitem(
        sys.modules,
        "agent_system.multi_turn_rollout.propogation",
        reference_propagation,
    )
    batch = [
        [
            _make_step("q", "S0", 0, "a"),
            _make_step("q", "S1", 0, "b"),
            _make_step("q", "S2", 1, active=False),
        ],
        [
            _make_step("q", "S0", 0, "c"),
            _make_step("q", "S3", 0, "d"),
            _make_step("q", "S4", 0, active=False),
        ],
    ]
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "propagate": propagate,
                "propagate_mode": "max",
                "alpha": 0.35,
            },
        },
    })
    dev_result = dev_core.apply_rewardflow_propagation(
        copy.deepcopy(batch), config, tokenizer=None, envs=_FakeEnvs()
    )
    ref_result = reference_core.apply_rewardflow_propagation(
        copy.deepcopy(batch), config, tokenizer=None, envs=_FakeEnvs()
    )
    for dev_trajectory, ref_trajectory in zip(dev_result, ref_result):
        assert [step["step_rewards"] for step in dev_trajectory] == pytest.approx(
            [step["step_rewards"] for step in ref_trajectory]
        )
        assert [step["step_rewards_abs"] for step in dev_trajectory] == pytest.approx(
            [step["step_rewards_abs"] for step in ref_trajectory]
        )


def test_pagerank_without_success_falls_back_to_zero_decay(
    monkeypatch, reference_core, reference_propagation
):
    monkeypatch.setitem(
        sys.modules,
        "agent_system.multi_turn_rollout.propogation",
        reference_propagation,
    )
    batch = [[
        _make_step("q", "S0", 0, "a"),
        _make_step("q", "S1", 0, "b"),
        _make_step("q", "S2", 0, active=False),
    ]]
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "propagate": "pagerank",
                "propagate_mode": "max",
                "alpha": 0.3,
            },
        },
    })

    dev_result = dev_core.apply_rewardflow_propagation(
        copy.deepcopy(batch), config, tokenizer=None, envs=_FakeEnvs()
    )
    ref_result = reference_core.apply_rewardflow_propagation(
        copy.deepcopy(batch), config, tokenizer=None, envs=_FakeEnvs()
    )
    assert dev_result == ref_result
    assert [step["step_rewards"] for step in dev_result[0]] == pytest.approx(
        [0.0, 0.0, 0.0]
    )


class _FakeTokenizer:
    @staticmethod
    def batch_decode(responses):
        return list(responses)

    @staticmethod
    def decode(response):
        return response


class _FakeAlfEnvs:
    get_admissible_commands = []


def _projection(responses, action_pool=None):
    return list(responses), [True] * len(responses)


def _make_alf_manager(manager_class):
    manager = manager_class.__new__(manager_class)
    manager.projection_f = _projection
    manager.envs = _FakeAlfEnvs()
    return manager


def _alf_step(
    state,
    inventory,
    response,
    reward=0.0,
    active=True,
    gamefile="",
    won=False,
):
    return {
        "anchor_obs": state,
        "inventory_state": inventory,
        "responses": response,
        "rewards": reward,
        "active_masks": active,
        "infos": {"extra.gamefile": gamefile, "won": won},
    }


def _alf_preprocess_batch():
    heat_gamefile = (
        "/tmp/pick_heat_then_place_in_recep-Mug-CoffeeMachine-None/trial/game.tw-pddl"
    )
    pick_two_gamefile = (
        "/tmp/pick_two_obj_and_place-Mug-CoffeeMachine-None/trial/game.tw-pddl"
    )
    return [
        [
            _alf_step("start", "nothing", "heat", gamefile=heat_gamefile),
            _alf_step(
                "You heat the mug 1 using the microwave 1.",
                "a mug 1",
                "move",
                gamefile=heat_gamefile,
            ),
            _alf_step(
                "You arrive at the counter.",
                "a mug 1",
                "finish",
                reward=1.0,
                gamefile=heat_gamefile,
                won=True,
            ),
            _alf_step(
                "terminal",
                "nothing",
                "",
                active=False,
                gamefile=heat_gamefile,
            ),
        ],
        [
            _alf_step("start", "nothing", "place first", gamefile=pick_two_gamefile),
            _alf_step(
                "You move the mug 1 to the coffeemachine 1.",
                "nothing",
                "get second",
                gamefile=pick_two_gamefile,
            ),
            _alf_step(
                "You pick up the mug 2.",
                "a mug 2",
                "place second",
                reward=1.0,
                gamefile=pick_two_gamefile,
                won=True,
            ),
            _alf_step(
                "terminal",
                "nothing",
                "",
                active=False,
                gamefile=pick_two_gamefile,
            ),
        ],
    ]


def test_alfworld_state_preprocess_matches_reference(reference_env_manager):
    dev_manager = _make_alf_manager(DevAlfWorldEnvironmentManager)
    ref_manager = _make_alf_manager(reference_env_manager.AlfWorldEnvironmentManager)
    dev_batch = _alf_preprocess_batch()
    ref_batch = copy.deepcopy(dev_batch)

    dev_states, dev_actions = dev_manager.state_preprocess(dev_batch, _FakeTokenizer())
    ref_states, ref_actions = ref_manager.state_preprocess(ref_batch, _FakeTokenizer())

    assert dev_states == ref_states
    assert dev_actions == ref_actions
    assert [
        [step["anchor_obs"] for step in trajectory] for trajectory in dev_batch
    ] == [
        [step["anchor_obs"] for step in trajectory] for trajectory in ref_batch
    ]
    # These assertions make the two RewardFlow-critical state semantics explicit.
    assert "mug 1 (heated)" in dev_states[0][2]["state"]
    assert "[mug 1 is in the coffeemachine 1]" in dev_states[1][2]["state"]


def test_alfworld_general_state_preprocess_matches_reference(reference_env_manager):
    dev_manager = _make_alf_manager(DevAlfWorldEnvironmentManager)
    ref_manager = _make_alf_manager(reference_env_manager.AlfWorldEnvironmentManager)
    batch = [[
        _alf_step("S0", "nothing", "a"),
        _alf_step("S1", "nothing", "b"),
        _alf_step("S2", "nothing", "", active=False),
    ]]

    dev_result = dev_manager.general_state_preprocess(
        copy.deepcopy(batch), _FakeTokenizer()
    )
    ref_result = ref_manager.general_state_preprocess(
        copy.deepcopy(batch), _FakeTokenizer()
    )
    assert dev_result == ref_result


def test_rollout_captures_pre_action_inventory_and_clamps_rewards():
    source = (
        Path(__file__).resolve().parents[2]
        / "agent_system/multi_turn_rollout/rollout_loop.py"
    ).read_text()
    inventory_query = 'envs.step(["inventory" for _ in range(batch_size)])'
    action_step = "next_obs, rewards, dones, infos = envs.step(text_actions)"
    clamp = "np.where(rewards < 0, 0, rewards)"

    assert source.index(inventory_query) < source.index(action_step)
    assert source.index(action_step) < source.index(clamp)


def test_behavioral_rewardflow_defaults_match_reference():
    dev_config = OmegaConf.load(
        Path(__file__).resolve().parents[2] / "verl/trainer/config/ppo_trainer.yaml"
    )
    ref_config = OmegaConf.load(
        REFERENCE_ROOT / "verl/trainer/config/ppo_trainer.yaml"
    )
    behavioral_keys = (
        "difference",
        "propagate",
        "alpha",
        "state_preprocess",
        "clean_trajectory",
        "propagate_mode",
    )

    for key in behavioral_keys:
        assert dev_config.algorithm.rewardflow[key] == ref_config.algorithm.rewardflow[key]


class _TransitionEnv:
    def state_preprocess(self, total_batch_list, tokenizer):
        states = []
        actions = []
        for trajectory in total_batch_list:
            state_sequence = [{
                "state": trajectory[0]["anchor_obs"],
                "reward": 0,
                "active_masks": trajectory[0]["active_masks"],
            }]
            action_sequence = []
            for step_idx in range(1, len(trajectory)):
                state_sequence.append({
                    "state": trajectory[step_idx]["anchor_obs"],
                    "reward": trajectory[step_idx - 1]["rewards"],
                    "active_masks": trajectory[step_idx - 1]["active_masks"],
                })
                action_sequence.append(trajectory[step_idx - 1]["action"])
                if not trajectory[step_idx]["active_masks"]:
                    break
            states.append(state_sequence)
            actions.append(action_sequence)
        return states, actions

    general_state_preprocess = state_preprocess

    def clean_trajectory(self, trajectory, idx_to_state):
        return trajectory


class _AlfCleanupTransitionEnv(_TransitionEnv):
    def clean_trajectory(self, trajectory, idx_to_state):
        return DevAlfWorldEnvironmentManager.clean_trajectory(
            self, trajectory, idx_to_state
        )


class _EmptyCleanupTransitionEnv(_TransitionEnv):
    def clean_trajectory(self, trajectory, idx_to_state):
        return [[] for _ in trajectory]


class _PartiallyEmptyCleanupTransitionEnv(_TransitionEnv):
    def clean_trajectory(self, trajectory, idx_to_state):
        return [[], *trajectory[1:]]


def test_terminal_boundary_preserves_last_success_for_propagation():
    batch = [[
        _make_step("q", "S0", 0, "a"),
        _make_step("q", "S1", 1, "finish"),
    ]]
    TrajectoryCollector._append_terminal_boundary_rows(
        batch, {"anchor": ["You Won!"]}
    )
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "propagate": "decay",
                "propagate_mode": "max",
                "alpha": 0.3,
            },
        },
    })

    result = dev_core.apply_rewardflow_propagation(
        batch, config, tokenizer=None, envs=_TransitionEnv()
    )
    assert [step["step_rewards"] for step in result[0]] == pytest.approx(
        [0.0475, 0.05, 0.0]
    )


def test_terminal_boundary_is_added_for_done_and_max_step_trajectories():
    batch = [
        [_make_step("q0", "S0", 1, "finish")],
        [_make_step("q1", "T0", 0, "timeout")],
    ]
    TrajectoryCollector._append_terminal_boundary_rows(
        batch, {"anchor": ["You Won!", "Time limit reached"]}
    )

    assert [len(trajectory) for trajectory in batch] == [2, 2]
    assert batch[0][-1]["anchor_obs"] == "You Won!"
    assert batch[1][-1]["anchor_obs"] == "Time limit reached"
    assert not batch[0][-1]["active_masks"]
    assert not batch[1][-1]["active_masks"]
    assert batch[0][-1]["is_rewardflow_terminal_boundary"]
    assert batch[1][-1]["is_rewardflow_terminal_boundary"]


def test_cleanup_assigns_zero_to_removed_action_and_credit_to_valid_action():
    batch = [[
        _make_step("q", "S0", 0, "invalid"),
        _make_step("q", "Nothing happens.", 0, "take apple"),
        _make_step("q", "S1", 1, "finish"),
        _make_step("q", "You Won!", 0, active=False),
    ]]
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "propagate": "decay",
                "propagate_mode": "max",
                "alpha": 0.3,
            },
        },
    })

    result = dev_core.apply_rewardflow_propagation(
        batch, config, tokenizer=None, envs=_AlfCleanupTransitionEnv()
    )

    assert [step["step_rewards"] for step in result[0]] == pytest.approx(
        [0.0, 0.0475, 0.05, 0.0]
    )
    assert [step["step_rewards_abs"] for step in result[0]] == pytest.approx(
        [0.9025, 0.95, 1.0, 0.0]
    )


def test_difference_false_uses_absolute_next_state_values():
    batch = [[
        _make_step("q", "S0", 0, "a"),
        _make_step("q", "S1", 1, "finish"),
    ]]
    TrajectoryCollector._append_terminal_boundary_rows(
        batch, {"anchor": ["You Won!"]}
    )
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "clean_trajectory": True,
                "difference": False,
                "propagate": "decay",
                "propagate_mode": "max",
                "alpha": 0.3,
            },
        },
    })

    result = dev_core.apply_rewardflow_propagation(
        batch, config, tokenizer=None, envs=_TransitionEnv()
    )

    assert [step["step_rewards"] for step in result[0]] == pytest.approx(
        [0.95, 1.0, 0.0]
    )
    assert [step["step_rewards_abs"] for step in result[0]] == pytest.approx(
        [0.95, 1.0, 0.0]
    )


def test_clean_trajectory_false_preserves_rejected_transition():
    batch = [[
        _make_step("q", "S0", 0, "invalid"),
        _make_step("q", "Nothing happens.", 0, "take apple"),
        _make_step("q", "S1", 1, "finish"),
        _make_step("q", "You Won!", 0, active=False),
    ]]
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "clean_trajectory": False,
                "difference": True,
                "propagate": "decay",
                "propagate_mode": "max",
                "alpha": 0.3,
            },
        },
    })

    result = dev_core.apply_rewardflow_propagation(
        batch, config, tokenizer=None, envs=_AlfCleanupTransitionEnv()
    )

    assert [step["step_rewards"] for step in result[0]] == pytest.approx(
        [0.045125, 0.0475, 0.05, 0.0]
    )


@pytest.mark.parametrize("propagate", ["decay", "pagerank", "dcppr"])
def test_fully_cleaned_group_returns_zero_flow(propagate):
    batch = [[
        _make_step("q", "S0", 0, "noop"),
        _make_step("q", "S1", 0, active=False),
    ]]
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "clean_trajectory": True,
                "difference": True,
                "propagate": propagate,
                "propagate_mode": "max",
                "alpha": 0.3,
            },
        },
    })

    result = dev_core.apply_rewardflow_propagation(
        batch, config, tokenizer=None, envs=_EmptyCleanupTransitionEnv()
    )

    assert [step["step_rewards"] for step in result[0]] == pytest.approx(
        [0.0, 0.0]
    )
    assert [step["step_rewards_abs"] for step in result[0]] == pytest.approx(
        [0.0, 0.0]
    )


@pytest.mark.parametrize("propagate", ["pagerank", "dcppr"])
def test_empty_trajectory_does_not_hide_other_successful_trajectory(propagate):
    batch = [
        [
            _make_step("q", "E0", 0, "noop"),
            _make_step("q", "E1", 0, active=False),
        ],
        [
            _make_step("q", "S0", 1, "finish"),
            _make_step("q", "S1", 0, active=False),
        ],
    ]
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "clean_trajectory": True,
                "difference": True,
                "propagate": propagate,
                "propagate_mode": "max",
                "alpha": 0.3,
            },
        },
    })

    result = dev_core.apply_rewardflow_propagation(
        batch,
        config,
        tokenizer=None,
        envs=_PartiallyEmptyCleanupTransitionEnv(),
    )

    assert result[0][0]["step_rewards"] == pytest.approx(0.0)
    assert result[1][0]["step_rewards"] > 0


def test_noncontiguous_uid_trajectories_share_one_propagation_graph():
    batch = [
        [
            _make_step("q-a", "A0", 0, "succeed"),
            _make_step("q-a", "A1", 1, active=False),
        ],
        [
            _make_step("q-b", "B0", 0, "fail"),
            _make_step("q-b", "B1", 0, active=False),
        ],
        [
            _make_step("q-a", "A0", 0, "fail"),
            _make_step("q-a", "A2", 0, active=False),
        ],
    ]
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "propagate": "decay",
                "propagate_mode": "max",
                "alpha": 0.3,
            },
        },
    })

    result = dev_core.apply_rewardflow_propagation(
        batch, config, tokenizer=None, envs=_FakeEnvs()
    )

    # Both q-a trajectories must see the same graph:
    # V(A0)=.95, V(A1)=1, V(A2)=0.
    assert result[0][0]["step_rewards"] == pytest.approx(0.05)
    assert result[2][0]["step_rewards"] == pytest.approx(-0.95)
    assert result[1][0]["step_rewards"] == pytest.approx(0.0)


def test_similarity_grouping_merges_near_duplicate_states():
    batch = [
        [
            _make_step("q", "shared state version A", 1, "finish"),
            _make_step("q", "goal", 0, active=False),
        ],
        [
            _make_step("q", "shared state version B", 0, "fail"),
            _make_step("q", "dead", 0, active=False),
        ],
    ]

    def run(enable_similarity):
        config = OmegaConf.create({
            "algorithm": {
                "gamma": 0.95,
                "rewardflow": {
                    "state_preprocess": True,
                    "clean_trajectory": True,
                    "difference": True,
                    "propagate": "decay",
                    "propagate_mode": "max",
                    "alpha": 0.3,
                    "enable_similarity": enable_similarity,
                    "similarity_thresh": 0.9,
                },
            },
        })
        return dev_core.apply_rewardflow_propagation(
            copy.deepcopy(batch),
            config,
            tokenizer=None,
            envs=_TransitionEnv(),
        )

    exact_result = run(False)
    similarity_result = run(True)

    assert exact_result[1][0]["step_rewards"] == pytest.approx(0.0)
    assert similarity_result[0][0]["step_rewards"] == pytest.approx(0.05)
    assert similarity_result[1][0]["step_rewards"] == pytest.approx(-0.95)


def test_similarity_threshold_must_be_in_unit_interval():
    state_list = [[{"state": "S", "reward": 0}]]

    with pytest.raises(ValueError, match="within"):
        rollout_utils.extract_unique_states(
            state_list, use_similarity=True, similarity_threshold=1.1
        )


def test_similarity_clustering_is_permutation_invariant():
    def cluster(order):
        state_list = [[{"state": state, "reward": 0} for state in order]]
        _, state_to_idx, idx_to_state = rollout_utils.extract_unique_states(
            state_list,
            use_similarity=True,
            similarity_threshold=0.8,
        )
        return state_to_idx, idx_to_state

    # a~b and b~c, while a!~c. A first-representative algorithm changes
    # output depending on whether b arrives first; connected components do not.
    first_mapping, first_clusters = cluster(["aaaabb", "aaaaab", "aaabbb"])
    second_mapping, second_clusters = cluster(["aaaaab", "aaabbb", "aaaabb"])

    assert first_mapping == second_mapping
    assert first_clusters == second_clusters
    assert len(first_clusters) == 1
    assert len(set(first_mapping.values())) == 1


def test_alf_cleanup_checks_every_similarity_cluster_member():
    trajectory = [[
        (0, "invalid", 1, 0.0, 0.0),
        (1, "take apple", 2, 0.0, 1.0),
    ]]
    idx_to_state = {
        0: ["S0"],
        1: ["Nothing happens after invalid action", "near duplicate"],
        2: ["S1"],
    }
    env = object.__new__(DevAlfWorldEnvironmentManager)

    cleaned = env.clean_trajectory(trajectory, idx_to_state)

    assert cleaned == [[(0, "take apple", 2, 0.0, 1.0)]]


def test_rewardflow_max_iter_controls_decay_iterations():
    batch = [[
        _make_step("q", "S0", 0, "a"),
        _make_step("q", "S1", 1, "finish"),
        _make_step("q", "S2", 0, active=False),
    ]]
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "clean_trajectory": True,
                "difference": True,
                "propagate": "decay",
                "propagate_mode": "max",
                "alpha": 0.3,
                "max_iter": 1,
            },
        },
    })

    result = dev_core.apply_rewardflow_propagation(
        batch, config, tokenizer=None, envs=_TransitionEnv()
    )

    assert [step["step_rewards"] for step in result[0]] == pytest.approx(
        [0.95, 0.05, 0.0]
    )


@pytest.mark.parametrize(
    ("config_values", "message"),
    [
        ({"episode_advantage_w": 0.5}, "episode advantage coefficient"),
        ({"lambda": 0.5}, "removed bfs_ppr"),
        ({"max_iter": 0}, "positive integer"),
        ({"max_iter": 1.5}, "positive integer"),
        ({"max_iter": True}, "positive integer"),
    ],
)
def test_rewardflow_compatibility_config_fails_fast(config_values, message):
    config = OmegaConf.create(config_values)

    with pytest.raises(ValueError, match=message):
        dev_core.validate_rewardflow_runtime_config(config)


def test_rewardflow_rejects_mixed_uids_inside_one_trajectory():
    batch = [[
        _make_step("q-a", "S0", 0, "a"),
        _make_step("q-b", "S1", 0, active=False),
    ]]

    with pytest.raises(ValueError, match="must share one UID"):
        dev_core.group_trajectory_indices_by_uid(batch)


@pytest.mark.parametrize("propagate", ["decay", "pagerank", "dcppr"])
def test_positive_shaped_reward_is_not_a_success_seed(propagate):
    batch = [[
        _make_step("q", "S0", 0.9, "progress"),
        _make_step("q", "S1", 0.0, "timeout"),
        _make_step("q", "S2", 0.0, active=False),
    ]]
    batch[0][0]["infos"] = {"won": False}
    batch[0][1]["infos"] = {"won": False}
    batch[0][2]["infos"] = {"won": False}
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "propagate": propagate,
                "propagate_mode": "max",
                "alpha": 0.3,
            },
        },
    })

    result = dev_core.apply_rewardflow_propagation(
        batch, config, tokenizer=None, envs=_FakeEnvs()
    )

    assert [step["step_rewards"] for step in result[0]] == pytest.approx(
        [0.0, 0.0, 0.0]
    )
    # The environment reward is intentionally preserved for the outcome path.
    assert result[0][0]["rewards"] == pytest.approx(0.9)


def test_explicit_terminal_success_still_seeds_propagation():
    batch = [[
        _make_step("q", "S0", 10.0, "finish"),
        _make_step("q", "S1", 0.0, active=False),
    ]]
    batch[0][0]["infos"] = {"won": True}
    batch[0][1]["infos"] = {"won": True}
    config = OmegaConf.create({
        "algorithm": {
            "gamma": 0.95,
            "rewardflow": {
                "state_preprocess": True,
                "propagate": "decay",
                "propagate_mode": "max",
                "alpha": 0.3,
            },
        },
    })

    result = dev_core.apply_rewardflow_propagation(
        batch, config, tokenizer=None, envs=_FakeEnvs()
    )

    assert result[0][0]["step_rewards"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("won", "reward", "terminal_observation", "expected_state"),
    [
        (True, 1.0, "environment success text", "You Won!"),
        (False, 0.0, "Time limit reached", "Time limit reached"),
    ],
)
def test_alfworld_terminal_state_distinguishes_success_from_truncation(
    won, reward, terminal_observation, expected_state
):
    manager = _make_alf_manager(DevAlfWorldEnvironmentManager)
    gamefile = (
        "/tmp/pick_heat_then_place_in_recep-Mug-CoffeeMachine-None/trial/game.tw-pddl"
    )
    batch = [[
        _alf_step(
            "S0",
            "nothing",
            "finish",
            reward=reward,
            gamefile=gamefile,
            won=won,
        ),
        _alf_step(
            terminal_observation,
            "nothing",
            "",
            active=False,
            gamefile=gamefile,
        ),
    ]]

    states, _ = manager.state_preprocess(batch, _FakeTokenizer())
    assert states[0][-1]["state"] == expected_state


def test_adjust_batch_marks_only_copied_rows_as_padding():
    data = DataProto.from_single_dict({
        "input_ids": torch.tensor([[1, 2], [3, 4], [5, 6]]),
        "responses": torch.tensor([[2], [4], [6]]),
        "attention_mask": torch.ones((3, 2), dtype=torch.long),
        "uid": np.array(["q0", "q1", "q2"], dtype=object),
    })
    config = OmegaConf.create({
        "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
        "algorithm": {"use_kl_in_reward": False},
        "actor_rollout_ref": {
            "rollout": {"log_prob_micro_batch_size_per_gpu": 4},
            "ref": {"log_prob_micro_batch_size_per_gpu": 4},
            "actor": {
                "use_kl_loss": False,
                "ppo_micro_batch_size_per_gpu": 4,
            },
        },
    })

    adjusted = adjust_batch(config, data)

    assert len(adjusted) == 4
    assert adjusted.batch["is_batch_padding"].tolist() == [
        False,
        False,
        False,
        True,
    ]
    assert compute_response_mask(adjusted).sum(dim=-1).tolist() == [1, 1, 1, 0]

    # Padding can be larger than the real batch; this previously made
    # np.random.choice(..., replace=False) fail.
    tiny = DataProto.from_single_dict({
        "input_ids": torch.tensor([[1, 2]]),
        "responses": torch.tensor([[2]]),
        "attention_mask": torch.ones((1, 2), dtype=torch.long),
        "uid": np.array(["q0"], dtype=object),
    })
    tiny_adjusted = adjust_batch(config, tiny)
    assert tiny_adjusted.batch["is_batch_padding"].tolist() == [
        False,
        True,
        True,
        True,
    ]


def test_padding_copy_does_not_change_rewardflow_group_statistics():
    original_token_rewards = torch.tensor([[0.0], [1.0]])
    original_step_rewards = torch.tensor([0.0, 1.0])
    original_mask = torch.ones((2, 1))
    original_states = np.array(["shared", "shared"], dtype=object)
    original_uid = np.array(["q", "q"], dtype=object)
    original_traj_uid = np.array(["t0", "t1"], dtype=object)

    original, _ = dev_core.compute_rewardflow_outcome_advantage(
        original_token_rewards,
        original_step_rewards,
        original_mask,
        original_states,
        original_uid,
        original_traj_uid,
        mode="mean_norm",
        step_advantage_w=1.0,
    )
    padded, _ = dev_core.compute_rewardflow_outcome_advantage(
        torch.tensor([[0.0], [1.0], [0.0]]),
        torch.tensor([0.0, 1.0, 0.0]),
        torch.tensor([[1.0], [1.0], [0.0]]),
        np.array(["shared", "shared", "shared"], dtype=object),
        np.array(["q", "q", "q"], dtype=object),
        np.array(["t0", "t1", "t0"], dtype=object),
        mode="mean_norm",
        step_advantage_w=1.0,
    )

    assert torch.equal(padded[:2], original)
    assert torch.equal(padded[2], torch.zeros_like(padded[2]))


def test_episode_baseline_turn_weighting_matches_reference(reference_core):
    # The reference intentionally counts every real turn. A three-turn success
    # and one-turn failure therefore use mean([1, 1, 1, 0]) == 0.75.
    token_rewards = torch.tensor([[1.0], [1.0], [1.0], [0.0]])
    response_mask = torch.ones((4, 1))
    uid = np.array(["q", "q", "q", "q"], dtype=object)
    traj_uid = np.array(["success", "success", "success", "fail"], dtype=object)

    actual = dev_core.episode_norm_reward(
        token_rewards,
        response_mask,
        uid,
        traj_uid,
        remove_std=True,
    )
    expected = reference_core.episode_norm_reward(
        token_rewards,
        response_mask,
        uid,
        traj_uid,
        remove_std=True,
    )

    assert torch.equal(actual, expected)
    assert actual[:, 0].tolist() == pytest.approx(
        [0.25, 0.25, 0.25, -0.75]
    )


@pytest.mark.parametrize(
    "loss_agg_mode",
    [
        "token-mean",
        "seq-mean-token-sum",
        "seq-mean-token-mean",
        "seq-mean-token-sum-norm",
    ],
)
def test_padding_copy_does_not_change_actor_loss(loss_agg_mode):
    original_loss = torch.tensor([[1.0, 3.0], [2.0, 4.0]])
    original_mask = torch.ones_like(original_loss)
    padded_loss = torch.cat(
        [original_loss, torch.tensor([[1000.0, 1000.0]])], dim=0
    )
    padded_mask = torch.cat(
        [original_mask, torch.zeros((1, 2))], dim=0
    )

    assert agg_loss(
        padded_loss, padded_mask, loss_agg_mode
    ) == pytest.approx(
        agg_loss(original_loss, original_mask, loss_agg_mode)
    )
