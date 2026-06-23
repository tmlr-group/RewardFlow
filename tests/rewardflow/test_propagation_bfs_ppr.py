"""Dimension A: correctness of propagate_reward_bfs_ppr.

V(node) = gamma**d(node) + lam * PPR(node)
  d(node) = multi-source reverse-BFS hops to nearest positive-reward terminal (unreachable -> 0.0 BFS term)
  PPR     = [0,10]-normalized personalized PageRank (computed live via propagate_reward_pagerank
            so the expectation can never drift from the real normalization).
"""

import pytest

from rewardflow.propagation import (
    propagate_reward_bfs_ppr,
    propagate_reward_pagerank,
)
from agent_system.multi_turn_rollout.utils import get_personalization

GAMMA = 0.95


def _expected_ppr(traj, alpha=0.9):
    """Single source of truth for PPR — reuse the exact function bfs_ppr reuses,
    with the SAME success-biased personalization that production passes
    (apply_rewardflow_propagation wires personalization=get_personalization(traj))."""
    _, ppr = propagate_reward_pagerank(
        traj, alpha=alpha, personalization=get_personalization(traj)
    )
    return ppr


def _run(traj, **kwargs):
    """Call bfs_ppr exactly as production does: success-biased personalization passed in."""
    return propagate_reward_bfs_ppr(
        traj, personalization=get_personalization(traj), **kwargs
    )


def test_linear_chain(linear_chain_traj):
    traj = linear_chain_traj
    _, value_dict = _run(traj, gamma=GAMMA, lam=1.0)
    ppr = _expected_ppr(traj)
    d = {0: 2, 1: 1, 2: 0}
    for n in (0, 1, 2):
        assert value_dict[n] == pytest.approx(GAMMA ** d[n] + 1.0 * ppr[n])


def test_multi_source_nearest_distance(multi_source_traj):
    traj = multi_source_traj
    _, value_dict = _run(traj, gamma=GAMMA, lam=1.0)
    ppr = _expected_ppr(traj)
    # nearest-source distances
    d = {0: 2, 1: 1, 2: 0, 3: 1, 4: 0}
    for n in (0, 1, 2, 3, 4):
        assert value_dict[n] == pytest.approx(GAMMA ** d[n] + 1.0 * ppr[n])


def test_unreachable_node_zero_bfs_term(unreachable_traj):
    traj = unreachable_traj
    _, value_dict = _run(traj, gamma=GAMMA, lam=1.0)
    ppr = _expected_ppr(traj)
    # nodes 2 and 3 have no path to the only success node (1): BFS term exactly 0.0
    for n in (2, 3):
        assert value_dict[n] == pytest.approx(1.0 * ppr[n])
    # reachable success-side nodes still get a positive BFS term
    assert value_dict[1] == pytest.approx(GAMMA ** 0 + 1.0 * ppr[1])
    assert value_dict[0] == pytest.approx(GAMMA ** 1 + 1.0 * ppr[0])


def test_no_success_all_ppr(no_success_traj):
    traj = no_success_traj
    _, value_dict = _run(traj, gamma=GAMMA, lam=1.0)
    # no positive reward -> no BFS sources -> value is pure lam*PPR
    assert get_personalization(traj) is None
    ppr = _expected_ppr(traj)
    for n in value_dict:
        assert value_dict[n] == pytest.approx(1.0 * ppr[n])


def test_empty_trajectory(empty_traj):
    G, value_dict = propagate_reward_bfs_ppr(empty_traj)
    assert value_dict == {}
    assert G.number_of_nodes() == 0


def test_lambda_scaling_zero(linear_chain_traj):
    traj = linear_chain_traj
    _, value_dict = _run(traj, gamma=GAMMA, lam=0.0)
    d = {0: 2, 1: 1, 2: 0}
    # lam=0 -> PPR term vanishes -> pure BFS decay
    for n in (0, 1, 2):
        assert value_dict[n] == pytest.approx(GAMMA ** d[n])
