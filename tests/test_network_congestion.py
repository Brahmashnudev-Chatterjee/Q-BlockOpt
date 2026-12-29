"""Tests for bounded queue overflow, congestion monitoring, and peer selection."""

from __future__ import annotations

import numpy as np

from network.config import NetworkConfig, NetworkEnvironment, NetworkProtocol, TopologyType
from network.peer_selection import select_peers_n2
from network.simulator import P2PNetworkSimulator


def test_congestion_overflow_and_causal_n2_selection() -> None:
    cfg = NetworkConfig.from_environment(
        NetworkEnvironment.CONGESTED, nodes=6,
        topology=TopologyType.FULL_MESH, protocol=NetworkProtocol.N2,
        queue_capacity=2, bandwidth_mbps=0.5, seed=42,
    )
    sim = P2PNetworkSimulator(cfg)
    for i in range(20):
        sim.broadcast_payload(0, f"c-{i}", 25_000, schedule_time_s=0.0)
    res = sim.run()
    assert res["queue_overflows"] > 0
    assert res["max_queue_size"] <= 2

    rng = np.random.default_rng(42)
    picks = select_peers_n2(sim.peers[0], sim.peers[0].peers, sim.peers, fanout=3, rng=rng)
    assert len(picks) == 3
    assert len(set(picks)) == 3
