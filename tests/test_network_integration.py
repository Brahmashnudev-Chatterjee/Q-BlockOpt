"""Integration tests verifying G1==G4 and G2_G3==G5 exact state equivalence."""

from __future__ import annotations

from experiments.workload_generator import generate_synthetic_workload
from network.config import NetworkConfig, NetworkEnvironment, NetworkProtocol, TopologyType
from network.integrated_blockchain import run_integrated_group


def test_g1_g4_and_g2_g3_g5_state_equivalence() -> None:
    wl = generate_synthetic_workload(100, seed=42, num_accounts=30)
    cfg_n0 = NetworkConfig.from_environment(NetworkEnvironment.MODERATE, nodes=10, topology=TopologyType.SMALL_WORLD, protocol=NetworkProtocol.N0, seed=42)
    cfg_n4 = NetworkConfig.from_environment(NetworkEnvironment.MODERATE, nodes=10, topology=TopologyType.SMALL_WORLD, protocol=NetworkProtocol.N4, seed=42)

    r1 = run_integrated_group("G1", wl, cfg_n0, capacity=50)
    r4 = run_integrated_group("G4", wl, cfg_n4, capacity=50)
    r23 = run_integrated_group("G2_G3", wl, cfg_n0, capacity=50)
    r5 = run_integrated_group("G5", wl, cfg_n4, capacity=50, log_ml_windows=True)

    assert r1["state_root"] == r4["state_root"] == r23["state_root"] == r5["state_root"]
    assert all(r["supply_conserved"] and r["integrity_ok"] for r in (r1, r4, r23, r5))
    assert r5["is_network_simulated"] is True
    assert len(r5["ml_feature_windows"]) >= 1
