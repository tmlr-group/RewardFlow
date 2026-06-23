"""Shared fixtures for RewardFlow propagation tests (Phase 2: bfs_ppr).

flat_unique_trajectory format: List[(src_idx, action_label, dst_idx, src_reward, dst_reward)].
src_idx/dst_idx are integer graph node IDs; rewards live on the edge endpoints.
"""

import pytest


@pytest.fixture
def linear_chain_traj():
    """0 -> 1 -> 2, positive reward only on terminal node 2.

    Reverse-BFS distances to nearest success node (2): d(2)=0, d(1)=1, d(0)=2.
    """
    return [(0, "a", 1, 0, 0.0), (1, "b", 2, 0, 1.0)]


@pytest.fixture
def multi_source_traj():
    """Two positive-reward terminals (2 and 4) on separate branches from node 0.

        0 -> 1 -> 2(reward)
        0 -> 3 -> 4(reward)

    Nearest-source distances: d(2)=0, d(4)=0, d(1)=1, d(3)=1, d(0)=2.
    """
    return [
        (0, "a", 1, 0, 0.0),
        (1, "b", 2, 0, 1.0),
        (0, "c", 3, 0, 0.0),
        (3, "d", 4, 0, 1.0),
    ]


@pytest.fixture
def unreachable_traj():
    """0 -> 1(reward) and a disconnected component 2 -> 3 with no path to any success node.

    Nodes 2 and 3 are unreachable to the only success node (1) -> BFS term must be 0.0.
    """
    return [(0, "a", 1, 0, 1.0), (2, "b", 3, 0, 0.0)]


@pytest.fixture
def no_success_traj():
    """0 -> 1 -> 2 with no positive reward anywhere -> sources == [] -> all BFS terms 0.0."""
    return [(0, "a", 1, 0, 0.0), (1, "b", 2, 0, 0.0)]


@pytest.fixture
def empty_traj():
    """Empty trajectory -> propagate functions must early-return (G, {})."""
    return []


@pytest.fixture
def regression_traj():
    """Deterministic trajectory for decay/pagerank golden-value regression (Dimension B).

        0 -> 1 -> 2 -> 3(reward)
             1 -> 4
    """
    return [
        (0, "a", 1, 0, 0.0),
        (1, "b", 2, 0, 0.0),
        (2, "c", 3, 0, 1.0),
        (1, "d", 4, 0, 0.0),
    ]
