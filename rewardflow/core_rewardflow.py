# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (RewardFlow) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Core functions to implement RewardFlow algorithms.
The function implemented in this file should be used by trainer with different distributed strategies to implement RewardFlow
"""

import uuid
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import numpy as np
import torch
from verl import DataProto

def to_hashable(x):
    if isinstance(x, (int, float, str, bool)):
        return x
    elif isinstance(x, (np.integer, np.floating)):
        return x.item()
    elif isinstance(x, np.ndarray):
        return tuple(x.flatten())
    elif isinstance(x, (list, tuple)):
        return tuple(to_hashable(e) for e in x)
    elif isinstance(x, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in x.items()))
    else:
        raise TypeError(f"Unsupported type: {type(x)}")

def summarize_group_size(group_size: list[int]):
    """
    Summarize the dynamics of step-level group.
    Args:
        group_size: list[int]
    """
    counts = Counter(group_size)
    total = sum(counts.values())
    max_size = max(counts)

    summary = {}
    for size in range(1, max_size + 1):
        cnt = counts.get(size, 0)
        prop = cnt / total if total > 0 else 0
        summary[size] = (cnt, prop)

    print("Summary of step-level group sizes:")
    print("Size | Count | Proportion")
    print("-------------------------")
    for size, (cnt, prop) in summary.items():
        if prop:
            print(f"{size:>4} | {cnt:>5} | {prop:>9.2%}")



def are_similar(a: str, b: str, threshold: float = 0.95) -> bool:
    """
    Check whether two text observations are similar enough.

    Args:
        a, b (str): Input strings to compare.
        threshold (float): Minimum similarity ratio.

    Returns:
        bool: True if similarity >= threshold.
    """
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("Only text-based observations are supported for similarity-based GiGPO in this version.")
    return SequenceMatcher(None, a, b).ratio() >= threshold

def compute_step_returns(batch: DataProto):
    rewards = batch.non_tensor_batch['step_rewards'].astype(np.float32)
    all_returns = torch.tensor(rewards, dtype=torch.float32, device=batch.batch['input_ids'].device)

    return all_returns

def compute_rewardflow_outcome_advantage(token_level_rewards: torch.Tensor,
                                   step_rewards: torch.Tensor,
                                   response_mask: torch.Tensor,
                                   anchor_obs: np.array,
                                   index: np.array,
                                   traj_index: np.array,
                                   epsilon: float = 1e-6,
                                   step_advantage_w: float = 1.0,
                                   mode: str = "mean_norm",
                                   propagate: str = "decay",
                                   ):

    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Compute episode-level group reward
    episode_advantages = episode_norm_reward(token_level_rewards, response_mask, index, traj_index, epsilon, remove_std)

    # Compute step_group_uids
    step_group_uids = build_step_group(anchor_obs, index)

    # Compute step-level group reward
    step_advantages = step_norm_reward(step_rewards, response_mask, step_group_uids, epsilon, remove_std, propagate)

    scores = episode_advantages + step_advantage_w * step_advantages
    print(
        "use episode-level advantage + step-level advantage, "
        f"step_advantage_w: {step_advantage_w}"
    )
    return scores, scores


def episode_norm_reward(token_level_rewards: torch.Tensor,
                        response_mask: torch.Tensor,
                        index: np.array,
                        traj_index: np.array,
                        epsilon: float = 1e-6,
                        remove_std: bool = True,
                        compute_mean_std_cross_all_data: bool = True,
                        ):
    """
    Compute episode-level advantage using mean-std normalization for RewardFlow.
    (with only one scalar reward for each episode).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        index: `(np.array)`
            shape: (bs,)
        traj_index: `(np.array)`
            shape: (bs,)
        epsilon: float
            A small value to avoid division by zero.
        remove_std: bool
            If True, the standard deviation is removed from the normalization.
        compute_mean_std_cross_all_data: bool
            If True (more stable), the mean and std are computed across all data in the batch.
            If False (i.e., standard episode-level adv), the mean and std are computed across N trajectories.

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        valid_rows = response_mask.bool().any(dim=-1)
        for i in range(bsz):
            if not valid_rows[i]:
                continue
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            id2score[index[i]].append(scores[i])
            if not compute_mean_std_cross_all_data:
                seen_pairs.add((index[i], traj_index[i]))

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if not valid_rows[i]:
                scores[i] = 0
                continue
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        episode_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return episode_advantages


def build_step_group(anchor_obs: np.array, index: np.array, summarize: bool = False):
    """
    Group observations by index and then cluster identical observations within each index group.
    Assigns a unique step_group_uid (UUID) to each cluster.

    Parameters:
    -----------
    anchor_obs : np.array
        Array of observation strings
    index : np.array
        Array of episode_group_uid
    summarize : bool
        Whether to summarize the group sizes (default: False)

    Returns:
    --------
    np.array
        Array of step_group_uid values corresponding to the original anchor_obs array
    """
    step_group_uids = np.empty(len(anchor_obs), dtype=object)

    unique_indices = np.unique(index)

    group_size = []
    for idx in unique_indices:
        indices = np.where(index == idx)[0]
        obs_group = anchor_obs[indices]

        clusters = defaultdict(list)
        for i, obs in enumerate(obs_group):
            clusters[to_hashable(obs)].append(indices[i])

        for obs, original_indices in clusters.items():
            uid = str(uuid.uuid4())

            group_size.append(len(original_indices))
            for original_idx in original_indices:
                step_group_uids[original_idx] = uid

    if None in step_group_uids or np.any(step_group_uids == None):
        missing_indices = np.where(step_group_uids == None)[0]
        raise ValueError(f"Failed to assign UIDs to all observations. Missing at indices: {missing_indices}")

    if summarize:
        summarize_group_size(group_size)
    print(f"Avg size of step-level group: {np.mean(group_size)}")
    return step_group_uids


def step_norm_reward(step_rewards: torch.Tensor,
                      response_mask: torch.Tensor,
                      index: np.array,
                      epsilon: float = 1e-6,
                      remove_std: bool = True,
                      propagate: str = "decay",
                      ):
    """
    Compute step-level advantage using mean-std normalization for RewardFlow.
    Args:
        step_rewards: `(torch.Tensor)`
            shape: (bs,)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = response_mask.shape[-1]
    scores = step_rewards.clone()

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        valid_rows = response_mask.bool().any(dim=-1)
        for i in range(bsz):
            if not valid_rows[i]:
                continue
            id2score[index[i]].append(scores[i])

        for idx in id2score:
            group_scores = torch.stack(id2score[idx])
            if len(id2score[idx]) == 1:
                # A singleton has no within-group comparison. Center it to zero
                # and use a finite placeholder scale instead of unbiased std,
                # whose zero degrees of freedom would produce NaN.
                id2mean[idx] = group_scores.mean()
                id2std[idx] = torch.ones(
                    (), dtype=group_scores.dtype, device=group_scores.device
                )
            elif len(id2score[idx]) > 1:
                if propagate in ("decay", "pagerank", "dcppr"):
                    id2mean[idx] = group_scores.mean()
                    id2std[idx] = group_scores.std()
                else:
                    raise ValueError(f"Unknown propagate mode: {propagate}")
            else:
                print(f"id2score: {id2score}")
                print(f"len(id2score[idx]): {len(id2score[idx])}")
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if not valid_rows[i]:
                scores[i] = 0
                continue
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return step_advantages

def general_clean_trajectory(trajectory, idx_to_state):
    return trajectory


def map_cleaned_transitions_to_original_steps(trajectory, cleaned_trajectory):
    """Align each retained/rewired cleaned edge with its original action step.

    Environment cleaners may remove a chain of no-op transitions and reconnect
    the next valid action to the state before that chain. The cleaned edge keeps
    the valid action and destination from the original transition, so a stable
    forward scan can recover the originating step without relying on the
    rewritten source state.
    """
    if len(trajectory) != len(cleaned_trajectory):
        raise ValueError(
            "clean_trajectory must preserve trajectory count: "
            f"{len(trajectory)} != {len(cleaned_trajectory)}"
        )

    aligned_transitions = []
    for trajectory_idx, (original, cleaned) in enumerate(
        zip(trajectory, cleaned_trajectory)
    ):
        aligned = [None] * len(original)
        search_start = 0
        for cleaned_transition in cleaned:
            matched_step = None
            for step_idx in range(search_start, len(original)):
                original_transition = original[step_idx]
                if (
                    original_transition[1] == cleaned_transition[1]
                    and original_transition[2] == cleaned_transition[2]
                    and original_transition[4] == cleaned_transition[4]
                ):
                    matched_step = step_idx
                    break
            if matched_step is None:
                raise ValueError(
                    "Unable to map cleaned transition back to an original step "
                    f"for trajectory {trajectory_idx}: {cleaned_transition!r}"
                )
            aligned[matched_step] = cleaned_transition
            search_start = matched_step + 1
        aligned_transitions.append(aligned)
    return aligned_transitions


def group_trajectory_indices_by_uid(total_batch_list):
    """Group trajectory indices by prompt UID, independent of batch ordering."""
    grouped_indices = {}
    for trajectory_idx, trajectory in enumerate(total_batch_list):
        if not trajectory:
            raise ValueError(
                f"RewardFlow received an empty trajectory at index {trajectory_idx}"
            )

        uid = to_hashable(trajectory[0]["uid"])
        for step_idx, step in enumerate(trajectory[1:], start=1):
            if to_hashable(step["uid"]) != uid:
                raise ValueError(
                    "All steps in a RewardFlow trajectory must share one UID: "
                    f"trajectory {trajectory_idx}, step {step_idx}"
                )
        grouped_indices.setdefault(uid, []).append(trajectory_idx)
    return list(grouped_indices.values())


def get_rewardflow_seed_reward(step, preprocessed_reward):
    """Return the terminal-success reward used to seed graph propagation.

    RewardFlow propagates terminal rewards from successful states. Environments
    that expose ``info["won"]`` may also emit positive progress/shaped rewards;
    those must remain available to the episode reward path without becoming
    graph success seeds.
    """
    info = step.get("infos", {})
    if "won" not in info:
        # Backward-compatible contract for custom environments that expose only
        # a sparse reward and no explicit success flag. Preserve any
        # environment-specific reward alignment performed by state_preprocess.
        return float(preprocessed_reward)
    if not bool(info["won"]):
        return 0.0
    preprocessed_reward = float(preprocessed_reward)
    action_reward = float(step["rewards"])
    if preprocessed_reward > 0:
        return preprocessed_reward
    return action_reward if action_reward > 0 else 1.0


def apply_terminal_success_seed_contract(raw_state_list, total_batch_list):
    """Replace graph node rewards with explicit terminal-success seed rewards."""
    if len(raw_state_list) != len(total_batch_list):
        raise ValueError(
            "State preprocessing must preserve trajectory count: "
            f"{len(raw_state_list)} != {len(total_batch_list)}"
        )

    for trajectory_idx, (state_seq, trajectory) in enumerate(
        zip(raw_state_list, total_batch_list)
    ):
        if not state_seq:
            raise ValueError(
                f"State preprocessing returned an empty trajectory at {trajectory_idx}"
            )
        if len(state_seq) - 1 > len(trajectory):
            raise ValueError(
                "State preprocessing produced more transitions than rollout rows: "
                f"trajectory {trajectory_idx}"
            )

        state_seq[0]["reward"] = 0.0
        for state_idx in range(1, len(state_seq)):
            state_seq[state_idx]["reward"] = get_rewardflow_seed_reward(
                trajectory[state_idx - 1],
                state_seq[state_idx]["reward"],
            )


def validate_rewardflow_runtime_config(rewardflow_config):
    """Validate compatibility fields and return the propagation iteration cap."""
    episode_weight = float(rewardflow_config.get("episode_advantage_w", 1.0))
    if not np.isclose(episode_weight, 1.0):
        raise ValueError(
            "RewardFlow fixes the episode advantage coefficient at 1.0; "
            f"episode_advantage_w={episode_weight} is unsupported"
        )

    legacy_lambda = float(rewardflow_config.get("lambda", 1.0))
    if not np.isclose(legacy_lambda, 1.0):
        raise ValueError(
            "rewardflow.lambda only applied to the removed bfs_ppr mode; "
            f"lambda={legacy_lambda} is unsupported by decay/pagerank/dcppr"
        )

    max_iter = rewardflow_config.get("max_iter", 1000)
    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, (int, np.integer))
        or max_iter <= 0
    ):
        raise ValueError(
            f"rewardflow.max_iter must be a positive integer, got {max_iter!r}"
        )
    return int(max_iter)


def apply_rewardflow_propagation(total_batch_list,
                                 config,
                                 tokenizer,
                                 envs):
    """
    Main function to compute RewardFlow propagation for multi-turn trajectories.

    Args:
        total_batch_list: List of trajectory batches
        config: Configuration object with algorithm settings
        tokenizer: Tokenizer for decoding responses
        envs: Environment object with projection function

    Returns:
        total_batch_list: Updated batch list with propagated rewards
    """
    from agent_system.multi_turn_rollout.utils import (
        extract_unique_states,
        build_trajectory,
        unique_trajectory
    )
    from rewardflow.propagation import (
        propagate_reward_decay,
        propagate_reward_pagerank,
        propagate_reward_dcppr,
        get_personalization,
        find_nodes_from_success_trajectory,
    )

    max_iter = validate_rewardflow_runtime_config(
        config.algorithm.rewardflow
    )
    if config.algorithm.rewardflow.state_preprocess:
        raw_state_list, raw_action_list = envs.state_preprocess(total_batch_list, tokenizer)
    else:
        raw_state_list, raw_action_list = envs.general_state_preprocess(total_batch_list, tokenizer)
    apply_terminal_success_seed_contract(raw_state_list, total_batch_list)

    trajectory_groups = group_trajectory_indices_by_uid(total_batch_list)
    use_clean_trajectory = config.algorithm.rewardflow.get(
        "clean_trajectory", True
    )
    use_difference_reward = config.algorithm.rewardflow.get("difference", True)

    # Process each group for reward propagation
    value_dict_list = []
    idx_to_state_list = []
    state_to_idx_list = []
    flat_unique_trajectory_list = []
    group_idx_by_trajectory = [None] * len(total_batch_list)
    cleaned_transition_by_step = [None] * len(total_batch_list)
    for group_idx, trajectory_indices in enumerate(trajectory_groups):
        selected_state_list = [raw_state_list[idx] for idx in trajectory_indices]
        selected_action_list = [raw_action_list[idx] for idx in trajectory_indices]
        use_similarity = config.algorithm.rewardflow.get(
            "enable_similarity", False
        )
        similarity_threshold = config.algorithm.rewardflow.get(
            "similarity_thresh", 0.95
        )
        _, state_to_idx, idx_to_state = extract_unique_states(
            selected_state_list,
            use_similarity=use_similarity,
            similarity_threshold=similarity_threshold,
        )
        trajectory = build_trajectory(selected_state_list, selected_action_list, state_to_idx)
        if use_clean_trajectory:
            cleaned_trajectory = envs.clean_trajectory(trajectory, idx_to_state)
        else:
            cleaned_trajectory = general_clean_trajectory(trajectory, idx_to_state)
        aligned_transitions = map_cleaned_transitions_to_original_steps(
            trajectory, cleaned_trajectory
        )
        for trajectory_idx, aligned in zip(
            trajectory_indices, aligned_transitions
        ):
            group_idx_by_trajectory[trajectory_idx] = group_idx
            cleaned_transition_by_step[trajectory_idx] = aligned
        flat_unique_trajectory = unique_trajectory(cleaned_trajectory)
        flat_unique_trajectory_list.append(flat_unique_trajectory)

        if config.algorithm.rewardflow.propagate == "decay":
            G_propagate, value_dict = propagate_reward_decay(
                flat_unique_trajectory,
                gamma=config.algorithm.gamma,
                max_iter=max_iter,
                propagate_mode=config.algorithm.rewardflow.propagate_mode,
            )
        elif config.algorithm.rewardflow.propagate == "pagerank":
            personalization = get_personalization(cleaned_trajectory)
            if personalization is None:
                G_propagate, value_dict = propagate_reward_decay(
                    flat_unique_trajectory,
                    gamma=config.algorithm.gamma,
                    max_iter=max_iter,
                    propagate_mode=config.algorithm.rewardflow.propagate_mode,
                )
            else:
                G_propagate, value_dict = propagate_reward_pagerank(
                    flat_unique_trajectory,
                    alpha=config.algorithm.rewardflow.alpha,
                    personalization=personalization,
                    max_iter=max_iter,
                )
        elif config.algorithm.rewardflow.propagate == "dcppr":
            G_propagate, value_dict = propagate_reward_dcppr(
                flat_unique_trajectory,
                succ_nodes=find_nodes_from_success_trajectory(cleaned_trajectory),
                alpha=config.algorithm.rewardflow.alpha,
                gamma=config.algorithm.gamma,
                max_iter=max_iter,
            )
        else:
            raise ValueError(f"Unknown propagate method: {config.algorithm.rewardflow.propagate}")

        for idx in range(len(idx_to_state)):
            if idx not in value_dict:
                value_dict[idx] = 0.0

        value_dict_list.append(value_dict)
        idx_to_state_list.append(idx_to_state)
        state_to_idx_list.append(state_to_idx)
    new_reward_list = []
    new_reward_abs_list = []
    for i in range(len(total_batch_list)):
        batch_idx = group_idx_by_trajectory[i]
        if batch_idx is None:
            raise ValueError(f"Trajectory {i} was not assigned to a RewardFlow group")
        initial_state = to_hashable(total_batch_list[i][0]['anchor_obs'])
        new_reward = []
        new_reward_abs = []

        try:
            state_idx = state_to_idx_list[batch_idx][initial_state]
        except KeyError as e:
            print(f"KeyError: initial_state {initial_state} not found in state_to_idx_list[{batch_idx}]")
            print(f"Available keys: {list(state_to_idx_list[batch_idx].keys())}")
            raise e
        try:
            prev_reward = value_dict_list[batch_idx][state_idx]
        except KeyError as e:
            print(f"KeyError: state_idx {state_idx} not found in value_dict_list[{batch_idx}]")
            print(f"Available keys: {list(value_dict_list[batch_idx].keys())}")
            raise e

        aligned_transitions = cleaned_transition_by_step[i]
        for cleaned_transition in aligned_transitions:
            if cleaned_transition is None:
                # The action was removed by cleanup. In the cleaned MDP it does
                # not change state, so both its potential difference and its
                # absolute next-state value remain unchanged.
                new_reward.append(
                    0.0 if use_difference_reward else prev_reward
                )
                new_reward_abs.append(prev_reward)
                continue

            cleaned_from_state, _, cleaned_to_state, _, _ = cleaned_transition
            from_reward = value_dict_list[batch_idx][cleaned_from_state]
            cur_reward = value_dict_list[batch_idx][cleaned_to_state]
            if use_difference_reward:
                new_reward.append(cur_reward - from_reward)
            else:
                new_reward.append(cur_reward)
            new_reward_abs.append(cur_reward)
            prev_reward = cur_reward
        new_reward_abs_list.append(new_reward_abs)
        new_reward_list.append(new_reward)

    for i in range(len(total_batch_list)):
        for j in range(len(total_batch_list[i])):
            if j < len(new_reward_list[i]):
                total_batch_list[i][j]['step_rewards'] = new_reward_list[i][j]
                total_batch_list[i][j]['step_rewards_abs'] = new_reward_abs_list[i][j]
            else:
                total_batch_list[i][j]['step_rewards'] = total_batch_list[i][j]['rewards']
                total_batch_list[i][j]['step_rewards_abs'] = total_batch_list[i][j]['rewards']
    print("length of total_batch_list: ", len(total_batch_list))
    return total_batch_list
