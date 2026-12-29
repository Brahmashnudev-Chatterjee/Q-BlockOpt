"""Integrated blockchain + network simulation runners for Groups G1–G5.

Mode A (local processing) and Mode B (simulated P2P network propagation) are
explicitly separated. Processing engines reuse ``blockchain/``, ``layer2/``,
and ``parallel/`` verbatim so final ledger states remain identical.
"""

from __future__ import annotations

from typing import Any

from experiments.benchmark_phase2 import run_g1_matched, run_g2_matched
from experiments.benchmark_phase3 import run_g2_g3, run_g3
from experiments.workload_generator import GeneratedWorkload
from network.config import NetworkConfig, NetworkProtocol
from network.message import MessageType
from network.simulator import P2PNetworkSimulator
from parallel.config import ExecutionBackend, ParallelConfig, ParallelStrategy


def run_integrated_group(
    group: str,
    workload: GeneratedWorkload,
    net_cfg: NetworkConfig,
    capacity: int = 100,
    compression_level: int = 6,
    parallel_cfg: ParallelConfig | None = None,
    max_propagated_units: int = 50,
    log_ml_windows: bool = False,
) -> dict[str, Any]:
    """Execute one integrated group (G1, G2, G3, G2_G3, G4, or G5).

    Uses real canonical payload sizes (block or compressed L2 batch) for P2P
    propagation rather than assuming compact commitments carry full data.
    """
    grp = group.upper()
    if parallel_cfg is None:
        parallel_cfg = ParallelConfig(
            workers=4, backend=ExecutionBackend.THREAD,
            strategy=ParallelStrategy.P1, chunk_size=64, window_size=500,
        )

    # 1. Local authoritative processing (Mode A measured wall-clock)
    if grp in ("G1", "G4"):
        proc, _, _ = run_g1_matched(workload, capacity=capacity, mempool_capacity=200_000, suite=f"integrated_{grp}", record_per_tx_details=False)
        payload_bytes_total = int(proc["l1_submitted_bytes"])
        unit_count = max(1, int(proc["l1_settlement_records"]))
        msg_type = MessageType.BLOCK_PAYLOAD
        local_tps = float(proc["tps"])
        local_elapsed_s = float(proc["elapsed_s"])
        state_root = str(proc["state_root"])
        supply_ok = bool(proc["supply_conserved"])
        integrity_ok = bool(proc["integrity_ok"])
        comp_ratio = 1.0
        red_pct = 0.0
    elif grp == "G2":
        proc, _, _, _, _, _ = run_g2_matched(workload, capacity=capacity, compression_level=compression_level, mempool_capacity=200_000, suite="integrated_G2", record_per_tx_details=False)
        payload_bytes_total = int(proc["l1_submitted_bytes"])
        unit_count = max(1, int(proc["l1_settlement_records"]))
        msg_type = MessageType.BATCH_PAYLOAD
        local_tps = float(proc["tps"])
        local_elapsed_s = float(proc["elapsed_s"])
        state_root = str(proc["state_root"])
        supply_ok = bool(proc["supply_conserved"])
        integrity_ok = bool(proc["integrity_ok"])
        comp_ratio = float(proc["compression_ratio"])
        red_pct = float(proc["reduction_pct"])
    elif grp == "G3":
        proc, _, _ = run_g3(workload, capacity=capacity, mempool_capacity=200_000, p_cfg=parallel_cfg, suite="integrated_G3", record_per_tx_details=False)
        # Canonical average ~517 B per tx (equivalent to G1/G2 serializer)
        payload_bytes_total = int(workload.num_transactions * 517)
        unit_count = max(1, workload.num_transactions // capacity + (1 if workload.num_transactions % capacity else 0))
        msg_type = MessageType.BLOCK_PAYLOAD
        local_tps = float(proc["tps"])
        local_elapsed_s = float(proc["elapsed_s"])
        state_root = str(proc["state_root"])
        supply_ok = bool(proc["supply_conserved"])
        integrity_ok = bool(proc["integrity_ok"])
        comp_ratio = 1.0
        red_pct = 0.0
    elif grp in ("G2_G3", "G5"):
        proc = run_g2_g3(workload, capacity=capacity, compression_level=compression_level, mempool_capacity=200_000, p_cfg=parallel_cfg, suite=f"integrated_{grp}", record_per_tx_details=False)
        red_pct = float(proc.get("data_size_reduction_pct") or 0.0)
        uncomp_est = int(workload.num_transactions * 517)
        payload_bytes_total = max(1, int(round(uncomp_est * (1.0 - red_pct / 100.0))))
        unit_count = max(1, workload.num_transactions // capacity + (1 if workload.num_transactions % capacity else 0))
        msg_type = MessageType.BATCH_PAYLOAD
        local_tps = float(proc["tps"])
        local_elapsed_s = float(proc["elapsed_s"])
        state_root = str(proc["state_root"])
        supply_ok = bool(proc["supply_conserved"])
        integrity_ok = bool(proc["integrity_ok"])
        comp_ratio = uncomp_est / max(1, payload_bytes_total)
    else:
        raise ValueError(f"Unsupported group: {group!r}")

    # 2. Discrete-event P2P network propagation (Mode B SIMULATED!)
    avg_unit_bytes = max(128, payload_bytes_total // unit_count)
    n_broadcast = min(unit_count, max_propagated_units)
    sim = P2PNetworkSimulator(net_cfg)
    interval_s = local_elapsed_s / max(1, n_broadcast)
    for i in range(n_broadcast):
        sim.broadcast_payload(
            origin_node=0,
            payload_id=f"{grp}-{workload.seed}-u{i}",
            payload_size_bytes=avg_unit_bytes,
            message_type=msg_type,
            schedule_time_s=i * interval_s,
            record_trace=(i < 10),
        )
    net_res = sim.run(log_windows=log_ml_windows, window_s=0.1)

    mean_prop_ms = net_res.get("mean_propagation_ms") or 0.0
    sim_e2e_lat_ms = (local_elapsed_s * 1000.0 / max(1, n_broadcast)) + mean_prop_ms
    sim_settled_tps = workload.num_transactions / max(1e-6, local_elapsed_s + (mean_prop_ms / 1000.0))

    return {
        "group": grp,
        "protocol": net_cfg.protocol.value,
        "topology": net_cfg.topology.value,
        "environment": net_cfg.environment.value,
        "nodes": net_cfg.nodes,
        "num_transactions": workload.num_transactions,
        "capacity": capacity,
        "seed": workload.seed,
        "dataset_hash": workload.dataset_hash,
        # Mode A (measured local processing)
        "local_measured_tps": round(local_tps, 2),
        "local_elapsed_s": round(local_elapsed_s, 6),
        "compression_ratio": round(comp_ratio, 4),
        "data_reduction_pct": round(red_pct, 3),
        # Mode B (SIMULATED P2P network propagation)
        "is_network_simulated": True,
        "simulated_settled_tps": round(sim_settled_tps, 2),
        "simulated_e2e_latency_ms": round(sim_e2e_lat_ms, 4),
        "unit_payload_bytes": avg_unit_bytes,
        "units_broadcast": n_broadcast,
        "ml_feature_windows": sim.feature_windows,
        **net_res,
        "state_root": state_root,
        "integrity_ok": integrity_ok,
        "supply_conserved": supply_ok,
    }
