import networkx as nx
from collections import deque

def propagate_reward_decay(flat_unique_trajectory, gamma=0.95, max_iter=500):
    G = nx.DiGraph()
    for (src, action, dst, src_reward, dst_reward) in flat_unique_trajectory:
        G.add_edge(src, dst, action=action, label=action)

    if G.number_of_nodes() == 0:
        return G, {}

    reward_dict = {}
    for (src, action, dst, src_reward, dst_reward) in flat_unique_trajectory:
        if src not in reward_dict:
            reward_dict[src] = src_reward
        if dst not in reward_dict:
            reward_dict[dst] = dst_reward

    value_dict = {node: reward for node, reward in reward_dict.items()}
    for _ in range(max_iter):
        new_value_dict = value_dict.copy()
        for node in G.nodes:
            max_value = value_dict[node]
            for _, succ in G.out_edges(node):
                propagated = gamma * value_dict[succ]
                if propagated > max_value:
                    max_value = propagated
            new_value_dict[node] = max_value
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
