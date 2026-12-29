"""Tests for flooding (N0), gossip (N1), N2, N3, and N4 protocol propagation."""

from __future__ import annotations

import pytest

from network.config import NetworkConfig, NetworkEnvironment, NetworkProtocol, TopologyType
from network.simulator import P2PNetworkSimulator


@pytest.mark.parametrize(
    "proto",
    (NetworkProtocol.N0, NetworkProtocol.N1, NetworkProtocol.N2, NetworkProtocol.N3, NetworkProtocol.N4),
)
def test_protocols_propagate_and_terminate_deterministically(proto: NetworkProtocol) -> None:
    cfg = NetworkConfig.from_environment(
        NetworkEnvironment.HIGH_BANDWIDTH, nodes=10,
        topology=TopologyType.SMALL_WORLD, protocol=proto,
        seed=42, fanout=3, message_batch_size=5, loss_prob=0.0,
    )
    sim1 = P2PNetworkSimulator(cfg)
    sim2 = P2PNetworkSimulator(cfg)
    for i in range(4):
        sim1.broadcast_payload(0, f"p-{i}", 2048, schedule_time_s=i * 0.01)
        sim2.broadcast_payload(0, f"p-{i}", 2048, schedule_time_s=i * 0.01)
    r1 = sim1.run(log_windows=(proto == NetworkProtocol.N4))
    r2 = sim2.run()
    assert r1["messages_generated"] == 4
    assert r1["delivery_ratio"] > 0.0
    assert r1["total_transmitted_bytes"] == r2["total_transmitted_bytes"]
    assert r1["delivery_ratio"] == r2["delivery_ratio"]
    if proto == NetworkProtocol.N4:
        # Causal feature windows logged without future labels!
        assert len(sim1.feature_windows) >= 1
        assert "future_congestion_level" not in sim1.feature_windows[0]
