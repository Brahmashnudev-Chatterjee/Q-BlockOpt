"""Deterministic NetworkX peer-to-peer graph topology generation and metrics."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np

from network.config import TopologyType


def generate_topology(
    topology: TopologyType,
    num_nodes: int,
    seed: int = 42,
    avg_degree: int = 4,
    er_prob: float = 0.25,
    ws_rewire_prob: float = 0.2,
    ensure_connected: bool = True,
) -> nx.Graph:
    """Generate a reproducible undirected P2P overlay graph."""
    if num_nodes < 2:
        raise ValueError(f"num_nodes must be >= 2, got {num_nodes}")

    if topology == TopologyType.FULL_MESH:
        g = nx.complete_graph(num_nodes)
    elif topology == TopologyType.RING:
        g = nx.cycle_graph(num_nodes)
    elif topology == TopologyType.RANDOM:
        p = max(0.05, min(1.0, float(er_prob)))
        g = nx.erdos_renyi_graph(num_nodes, p=p, seed=seed)
        if ensure_connected and not nx.is_connected(g):
            # Connect isolated components deterministically using minimal bridge edges
            rng = np.random.default_rng(seed)
            comps = [sorted(c) for c in nx.connected_components(g)]
            for i in range(len(comps) - 1):
                u = int(rng.choice(comps[i]))
                v = int(rng.choice(comps[i + 1]))
                g.add_edge(u, v)
    elif topology == TopologyType.SMALL_WORLD:
        k = max(2, min(num_nodes - 1, int(avg_degree)))
        if k % 2 == 1:
            k = k - 1 if k > 2 else min(num_nodes - 1, 2)
        if num_nodes <= 3:
            g = nx.complete_graph(num_nodes)
        else:
            g = nx.connected_watts_strogatz_graph(num_nodes, k=k, p=ws_rewire_prob, seed=seed)
    elif topology == TopologyType.SCALE_FREE:
        m = max(1, min(num_nodes - 1, int(avg_degree // 2) or 1))
        g = nx.barabasi_albert_graph(num_nodes, m=m, seed=seed)
    else:
        raise ValueError(f"Unsupported topology: {topology!r}")

    if ensure_connected and not nx.is_connected(g):
        raise RuntimeError(f"Generated topology {topology.value} (n={num_nodes}) is disconnected.")
    return g


def compute_topology_metrics(graph: nx.Graph, topology_name: str = "") -> dict[str, Any]:
    """Compute structural metrics characterizing a P2P overlay topology."""
    n = graph.number_of_nodes()
    e = graph.number_of_edges()
    degrees = [d for _, d in graph.degree()]
    connected = nx.is_connected(graph) if n > 0 else False
    components = nx.number_connected_components(graph) if n > 0 else 0

    if connected and n > 1:
        avg_path = float(nx.average_shortest_path_length(graph))
        diameter = int(nx.diameter(graph))
    else:
        avg_path = None
        diameter = None

    betw = nx.betweenness_centrality(graph) if n > 2 else {i: 0.0 for i in graph.nodes()}
    return {
        "topology": topology_name,
        "node_count": n,
        "edge_count": e,
        "avg_degree": round(sum(degrees) / max(1, n), 3),
        "min_degree": min(degrees) if degrees else 0,
        "max_degree": max(degrees) if degrees else 0,
        "density": round(float(nx.density(graph)), 5),
        "avg_shortest_path_length": round(avg_path, 4) if avg_path is not None else None,
        "diameter": diameter,
        "clustering_coefficient": round(float(nx.average_clustering(graph)), 4) if n > 2 else 0.0,
        "connected_components": components,
        "is_connected": connected,
        "max_betweenness_centrality": round(max(betw.values()) if betw else 0.0, 4),
    }
