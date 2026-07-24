import networkx as nx
from collections import deque
from typing import Dict, Set

import numpy as np

from agent_system.multi_turn_rollout.utils import unique_trajectory


def propagate_reward_decay(flat_unique_trajectory, gamma=0.95, max_iter=500, propagate_mode="max"):
    G = nx.DiGraph()
    for (src, action, dst, src_reward, dst_reward) in flat_unique_trajectory:
        G.add_edge(src, dst, action=action, label=action)

    reward_dict = {}
    for (src, action, dst, src_reward, dst_reward) in flat_unique_trajectory:
        if src not in reward_dict or reward_dict[src] < src_reward:
            reward_dict[src] = src_reward
        if dst not in reward_dict or reward_dict[dst] < dst_reward:
            reward_dict[dst] = dst_reward

    value_dict = {node: reward for node, reward in reward_dict.items()}
    for _ in range(max_iter):
        new_value_dict = value_dict.copy()
        for node in G.nodes:
            if propagate_mode == "max":
                max_value = value_dict[node]
                for _, succ in G.out_edges(node):
                    propagated = gamma * value_dict[succ]
                    if propagated > max_value:
                        max_value = propagated
                new_value_dict[node] = max_value
            elif propagate_mode == "mean":
                values = [value_dict[node]]
                for _, succ in G.out_edges(node):
                    values.append(gamma * value_dict[succ])
                new_value_dict[node] = sum(values) / len(values)
            else:
                raise ValueError(f"Unknown propagate_mode: {propagate_mode}")
        value_dict = new_value_dict
    return G, value_dict


def propagate_reward_pagerank(flat_unique_trajectory, alpha=0.9, personalization=None, max_iter=500):
    """
    Propagate reward scores with PageRank and return node values.

    flat_unique_trajectory: List[Tuple[src, action, dst, src_reward, dst_reward]]
    """
    G = nx.DiGraph()
    for (src, action, dst, src_reward, dst_reward) in flat_unique_trajectory:
        G.add_edge(src, dst, action=action, label=action)

    reward_dict = {}
    for (src, action, dst, src_reward, dst_reward) in flat_unique_trajectory:
        if src not in reward_dict:
            reward_dict[src] = src_reward
        if dst not in reward_dict:
            reward_dict[dst] = dst_reward

    # personalization: {node: weight} biasing restart toward success states.
    # None = uniform restart (used for failed trajectories with no positive reward).
    # nx.pagerank normalizes internally so values need not sum to 1.
    if G.number_of_nodes() == 0:
        return G, {}

    pagerank_dict = nx.pagerank(G, alpha=alpha, personalization=personalization, max_iter=max_iter)
    min_v = min(pagerank_dict.values())
    max_v = max(pagerank_dict.values())
    if max_v > min_v:
        pagerank_dict = {k: (v - min_v) / (max_v - min_v) * 10.0 for k, v in pagerank_dict.items()}
    else:
        pagerank_dict = {k: 10.0 for k in pagerank_dict}
    return G, pagerank_dict


def propagate_reward_dcppr(
    flat_unique_trajectory,
    succ_nodes,
    alpha: float = 0.85,
    decay_base: float = 1.0,
    gamma: float = 0.9,
    epsilon: float = 1e-6,
    max_iter: int = 1000,
):
    """Match the current verl-agent DCPPR implementation."""
    max_reward = 10

    G = nx.DiGraph()
    for (src, action, dst, src_reward, dst_reward) in flat_unique_trajectory:
        G.add_edge(src, dst, action=action, label=action)

    reward_dict = {}
    for (src, action, dst, src_reward, dst_reward) in flat_unique_trajectory:
        if src not in reward_dict:
            reward_dict[src] = src_reward
        if dst not in reward_dict:
            reward_dict[dst] = dst_reward

    success_node = None
    for transition in flat_unique_trajectory:
        if transition[-1] > 0:
            success_node = transition[2]

    if success_node is None:
        return G, reward_dict

    distances = nx.single_source_shortest_path_length(G.reverse(), success_node)
    layers: Dict[int, Set] = {}
    for node, dist in distances.items():
        layers.setdefault(dist, set()).add(node)
    max_dist = max(distances.values()) if distances else 0

    personalization = {node: 1 if node in succ_nodes else 0 for node in G.nodes()}
    try:
        ppr = nx.pagerank(G, alpha=alpha, personalization=personalization)
    except nx.PowerIterationFailedConvergence:
        ppr = nx.pagerank(G, alpha=alpha, personalization=personalization, max_iter=max_iter)

    layer_ranges = {}
    for distance in range(max_dist + 1):
        r_max = max_reward * (gamma ** distance)
        r_min = max_reward * (gamma ** (distance + 1))
        layer_ranges[distance] = (r_min, r_max)

    rewards = {}
    for distance in sorted(layers):
        nodes_in_layer = list(layers[distance])
        if not nodes_in_layer:
            continue
        ppr_values = np.array([ppr.get(node, 0.0) for node in nodes_in_layer])
        ppr_min = ppr_values.min()
        ppr_max = ppr_values.max()
        if abs(ppr_max - ppr_min) < 1e-10:
            reward_value = (layer_ranges[distance][0] + layer_ranges[distance][1]) / 2
            for node in nodes_in_layer:
                rewards[node] = reward_value
            continue
        for node in nodes_in_layer:
            norm = (ppr[node] - ppr_min) / (ppr_max - ppr_min)
            r_min, r_max = layer_ranges[distance]
            rewards[node] = r_min + (r_max - r_min) * norm

    rewards[success_node] = max_reward
    print("use dcppr to propagate reward")
    return G, rewards


def find_nodes_from_success_trajectory(trajectory):
    node_set = set()
    for single_trajectory in trajectory:
        if not single_trajectory:
            continue
        if single_trajectory[-1][-1] > 0:
            for transition in single_trajectory:
                node_set.add(transition[0])
                node_set.add(transition[2])
    return node_set


def get_succ_subgraph(trajectory):
    succ_trajectory = []
    for single_trajectory in trajectory:
        if not single_trajectory:
            continue
        if single_trajectory[-1][-1] > 0:
            succ_trajectory.append(single_trajectory)
    if not succ_trajectory:
        return []
    return unique_trajectory(succ_trajectory)


def get_personalization(trajectory):
    succ_flat_unique_trajectory = get_succ_subgraph(trajectory)
    if not succ_flat_unique_trajectory:
        return None
    _, succ_value_dict_decay = propagate_reward_decay(
        succ_flat_unique_trajectory,
        gamma=0.9,
        max_iter=1000,
    )
    return succ_value_dict_decay


def propagate_reward_bfs_ppr(flat_unique_trajectory, gamma=0.95, alpha=0.9,
                             lam=1.0, personalization=None, max_iter=500):
    """
    Hybrid propagation: V(node) = gamma**d(node) + lam * PPR(node)   (D-01..D-05)
      d(node) = multi-source REVERSE-BFS shortest distance from node to the nearest
                positive-reward terminal node. Unreachable -> BFS term = 0.0 (d=inf).
      PPR     = personalized PageRank, [0,10]-normalized, reused from
                propagate_reward_pagerank (single source of truth - do not reimplement).
    Returns (G, value_dict) matching the decay/pagerank contract.
    NOTE: returns NODE VALUES only; adjacent differencing is done downstream in
    apply_rewardflow_propagation (D-04). Never name a local 'lambda' (use lam).
    """
    G = nx.DiGraph()
    for (src, action, dst, src_reward, dst_reward) in flat_unique_trajectory:
        G.add_edge(src, dst, action=action, label=action)

    if G.number_of_nodes() == 0:
        return G, {}

    # Positive-reward terminal nodes = reverse-BFS sources (mirror get_personalization reduction)
    reward_dict = {}
    for (src, action, dst, src_reward, dst_reward) in flat_unique_trajectory:
        reward_dict[src] = max(reward_dict.get(src, 0), src_reward)
        reward_dict[dst] = max(reward_dict.get(dst, 0), dst_reward)
    sources = [n for n, r in reward_dict.items() if r > 0]

    # Multi-source reverse-BFS distance: hops from each node FORWARD to nearest success node
    # == distance from a success node BACKWARD along reversed edges.
    # networkx 3.6.1: use multi_source_dijkstra_path_length (unweighted -> BFS hop count);
    # nx.multi_source_shortest_path_length does NOT exist in 3.6.1.
    if sources:
        Grev = G.reverse(copy=False)
        dist = nx.multi_source_dijkstra_path_length(Grev, sources)  # {node: hops}; unreachable absent
    else:
        dist = {}

    # PPR component - reuse existing function (guarantees identical [0,10] normalization)
    _, ppr = propagate_reward_pagerank(
        flat_unique_trajectory, alpha=alpha,
        personalization=personalization, max_iter=max_iter,
    )

    value_dict = {}
    for node in G.nodes:
        d = dist.get(node)                       # None if unreachable to any success node
        bfs_term = (gamma ** d) if d is not None else 0.0
        value_dict[node] = bfs_term + lam * ppr.get(node, 0.0)
    return G, value_dict
