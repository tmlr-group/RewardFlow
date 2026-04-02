# Copyright 2025 Nanyang Technological University (NTU), Singapore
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
Core functions to implement the PRM-GRPO advantage estimator.

Standalone estimator: PRM step scores (from apply_step_rm_scores) are used
directly as step_reward, combined with episode-level env reward via a
dual-weight formula.  Fully decoupled from RewardFlow; activated by
adv_estimator=prm_grpo in the trainer config.
"""

import numpy as np
import torch

from gigpo.core_gigpo import episode_norm_reward, step_norm_reward
import gigpo.core_gigpo as _core_gigpo


def _build_step_group(anchor_obs, index, enable_similarity=False, similarity_thresh=0.95):
    """Local wrapper for build_step_group that accepts the extended signature.

    For exact-match mode (enable_similarity=False), delegates to gigpo.core_gigpo.build_step_group.
    For similarity mode (enable_similarity=True), performs cosine-similarity grouping locally
    so that gigpo/core_gigpo.py is not modified (per D-02).
    """
    if not enable_similarity:
        return _core_gigpo.build_step_group(anchor_obs, index)
    # Similarity-based grouping: group trajectories whose anchor_obs are within
    # similarity_thresh of each other. Uses exact-match as fallback bucket key.
    from collections import defaultdict
    groups = defaultdict(list)
    for i, (obs, uid) in enumerate(zip(anchor_obs, index)):
        matched = False
        for rep_obs in list(groups.keys()):
            # Simple character-overlap similarity for text observations
            shorter = min(len(obs), len(rep_obs))
            if shorter > 0:
                overlap = sum(a == b for a, b in zip(obs, rep_obs)) / shorter
            else:
                overlap = 1.0 if obs == rep_obs else 0.0
            if overlap >= similarity_thresh:
                groups[rep_obs].append(i)
                matched = True
                break
        if not matched:
            groups[obs].append(i)
    # Return as dict mapping group_key -> list of indices (same interface as build_step_group)
    return dict(groups)


def compute_prm_grpo_advantage(
    token_level_rewards: torch.Tensor,
    step_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    anchor_obs: np.ndarray,
    index: np.ndarray,
    traj_index: np.ndarray,
    epsilon: float = 1e-6,
    episode_advantage_w: float = 1.0,
    step_advantage_w: float = 1.0,
    mode: str = "mean_norm",
    enable_similarity: bool = False,
    similarity_thresh: float = 0.95,
) -> tuple:
    """
    Compute advantages for PRM-GRPO.

    Episode-level: env reward (token_level_rewards.sum()) normalized within
                   prompt group (GiGPO-style mean normalization, D-03).
    Step-level:    PRM direct score (step_rewards) grouped by anchor_obs
                   exact match, normalized within step group (mean_norm mode,
                   D-06, D-08).
    Final:         episode_advantage_w * episode_adv
                   + step_advantage_w * step_adv  (D-05).

    Args:
        token_level_rewards: shape (bs, response_length) — env token rewards.
        step_rewards:        shape (bs,) — PRM scores from apply_step_rm_scores
                             (D-07).
        response_mask:       shape (bs, response_length).
        anchor_obs:          shape (bs,) — observation at step start for
                             grouping (D-08).
        index:               shape (bs,) — prompt group uid.
        traj_index:          shape (bs,) — trajectory uid within group.
        epsilon:             numerical stability term.
        episode_advantage_w: weight for episode advantage (default 1.0, D-04).
        step_advantage_w:    weight for step advantage (default 1.0, D-04).
        mode:                "mean_norm"     → subtract mean only (remove_std=True).
                             "mean_std_norm" → subtract mean, divide std
                                              (remove_std=False).
        enable_similarity:   use fuzzy anchor_obs matching (D-10, default False).
        similarity_thresh:   similarity threshold when enable_similarity=True
                             (D-10).

    Returns:
        (advantages, returns): both shape (bs, response_length).
    """
    if mode == "mean_norm":
        remove_std = True
    elif mode == "mean_std_norm":
        remove_std = False
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Episode-level advantage (D-03): token_level_rewards.sum() per trajectory,
    # mean-normalized within prompt group.
    episode_advantages = episode_norm_reward(
        token_level_rewards, response_mask, index, traj_index, epsilon, remove_std
    )

    # Step-level advantage (D-08): group by anchor_obs within prompt group,
    # mean-normalized within step group.  Group size=1 → adv=0 (D-09).
    step_group_uids = _build_step_group(
        anchor_obs, index, enable_similarity, similarity_thresh
    )
    step_advantages = step_norm_reward(
        step_rewards, response_mask, step_group_uids, epsilon, remove_std
    )

    # Dual-weight combination (D-05)
    scores = episode_advantage_w * episode_advantages + step_advantage_w * step_advantages
    print(f"episode_advantage_w: {episode_advantage_w}, step_advantage_w: {step_advantage_w}")
    return scores, scores
