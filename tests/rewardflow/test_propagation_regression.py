"""Dimension B: regression guard — decay & pagerank must stay byte-for-byte invariant.

Golden values captured from the pre-change implementation on `regression_traj`. If adding
bfs_ppr (or anything else) ever perturbs propagate_reward_decay / propagate_reward_pagerank,
these assertions fail.
"""

import pytest

from rewardflow.propagation import (
    propagate_reward_decay,
    propagate_reward_pagerank,
)
from agent_system.multi_turn_rollout.utils import get_personalization

# Golden values for regression_traj = [(0,'a',1,0,0),(1,'b',2,0,0),(2,'c',3,0,1.0),(1,'d',4,0,0)]
DECAY_GOLDEN = {0: 0.8573749999999999, 1: 0.9025, 2: 0.95, 3: 1.0, 4: 0.0}
PAGERANK_GOLDEN = {0: 0.0, 1: 0.0, 2: 0.0, 3: 10.0, 4: 0.0}


def test_decay_invariant(regression_traj):
    _, value_dict = propagate_reward_decay(regression_traj, gamma=0.95)
    assert set(value_dict) == set(DECAY_GOLDEN)
    for n, v in DECAY_GOLDEN.items():
        assert value_dict[n] == pytest.approx(v)


def test_pagerank_invariant(regression_traj):
    _, value_dict = propagate_reward_pagerank(
        regression_traj, alpha=0.9, personalization=get_personalization(regression_traj)
    )
    assert set(value_dict) == set(PAGERANK_GOLDEN)
    for n, v in PAGERANK_GOLDEN.items():
        assert value_dict[n] == pytest.approx(v)
