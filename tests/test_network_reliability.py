"""Tests for message loss, retries, node/link outages, and disconnected graphs."""

from __future__ import annotations

import networkx as nx

from network.config import NetworkConfig, NetworkEnvironment, NetworkProtocol
from network.reliability import FailureSchedule
from network.simulator import P2PNetworkSimulator


def test_loss_retries_and_node_link_failures() -> None:
    cfg = NetworkConfig.from_environment(
        NetworkEnvironment.CONSTRAINED, nodes=8, protocol=NetworkProtocol.N0,
        loss_prob=0.5, max_retries=2, seed=42,
    )
    sim = P2PNetworkSimulator(cfg)
    sim.broadcast_payload(0, "loss-test", 1024)
    res = sim.run()
    assert res["lost_messages"] > 0
    assert res["retried_messages"] > 0

    fs = FailureSchedule(down_nodes={1: (0.0, 10.0)}, down_links={(0, 2): (0.0, 10.0)})
    cfg_clean = NetworkConfig.from_environment(NetworkEnvironment.MODERATE, nodes=6, protocol=NetworkProtocol.N0, loss_prob=0.0, seed=42)
    sim_f = P2PNetworkSimulator(cfg_clean, failure_schedule=fs)
    sim_f.broadcast_payload(0, "fail-test", 1024)
    rf = sim_f.run()
    assert rf["incomplete_payloads"] == 1
    assert rf["delivery_ratio"] < 1.0


def test_disconnected_graph_reports_partial_coverage() -> None:
    g = nx.Graph()
    g.add_nodes_from([0, 1, 2, 3])
    g.add_edges_from([(0, 1), (2, 3)])
    sim = P2PNetworkSimulator(NetworkConfig(nodes=4, protocol=NetworkProtocol.N0, seed=42), graph=g)
    sim.broadcast_payload(0, "disc", 512)
    res = sim.run()
    assert res["topo_is_connected"] is False
    assert res["delivery_ratio"] < 0.5
