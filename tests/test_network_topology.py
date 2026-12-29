"""Tests for deterministic P2P topology generation and structural metrics."""

from __future__ import annotations

import pytest

from network.config import TopologyType
from network.topology import compute_topology_metrics, generate_topology


@pytest.mark.parametrize(
    "topo",
    (
        TopologyType.FULL_MESH,
        TopologyType.RING,
        TopologyType.RANDOM,
        TopologyType.SMALL_WORLD,
        TopologyType.SCALE_FREE,
    ),
)
def test_topology_deterministic_and_connected(topo: TopologyType) -> None:
    g1 = generate_topology(topo, num_nodes=12, seed=42, avg_degree=4)
    g2 = generate_topology(topo, num_nodes=12, seed=42, avg_degree=4)
    assert list(g1.edges()) == list(g2.edges())
    m = compute_topology_metrics(g1, topo.value)
    assert m["node_count"] == 12
    assert m["is_connected"] is True
    assert m["connected_components"] == 1
    assert m["diameter"] is not None and m["diameter"] >= 1
