"""Integrated blockchain + network simulation runners for Groups G1–G5.

Updated in Phase 5 v2 corrections to compute **exact** serialized canonical
payload bytes across ALL six groups (G1, G2, G3, G2_G3, G4, G5), separating:
- ``uncompressed_payload_bytes`` (canonical JSON incl. full Ed25519 signatures)
- ``compressed_payload_bytes`` (lossless zlib bytes for L2 groups)
- ``commitment_header_bytes`` (compact L2 batch commitment header bytes)
- ``protocol_overhead_bytes`` (tracked separately inside P2P simulator)
"""

from __future__ import annotations

import json
from typing import Any

from blockchain.blockchain import Blockchain
from experiments.benchmark_phase2 import run_g1_matched, run_g2_matched
from experiments.benchmark_phase3 import _clone_txs, run_g2_g3, run_g3
from experiments.workload_generator import GeneratedWorkload
from layer2.compression import serialize_transactions_canonical
from network.config import NetworkConfig
from network.message import MessageType
from network.simulator import P2PNetworkSimulator
from parallel.config import ExecutionBackend, ParallelConfig, ParallelStrategy
from parallel.parallel_blockchain import ParallelBlockchain
from parallel.parallel_rollup import ParallelRollup


def _exact_block_bytes(chain_blocks: list[Any]) -> int:
    total = 0
    for blk in chain_blocks[1:]:
        total += len(serialize_transactions_canonical(blk.transactions))
    return total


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
    """Execute one integrated group (G1–G5) using exact canonical payload sizes."""
    grp = group.upper()
    if parallel_cfg is None:
        parallel_cfg = ParallelConfig(
            workers=4, backend=ExecutionBackend.THREAD,
            strategy=ParallelStrategy.P1, chunk_size=64, window_size=500,
        )

    uncompressed_bytes = 0
    compressed_bytes = 0
    commitment_header_bytes = 0
    exact_size_method = "exact_canonical_serialization"

    if grp in ("G1", "G4"):
        proc, _, _ = run_g1_matched(workload, capacity=capacity, mempool_capacity=200_000, suite=f"integrated_{grp}", record_per_tx_details=False)
        uncompressed_bytes = int(proc["uncompressed_bytes"])
        compressed_bytes = uncompressed_bytes
        commitment_header_bytes = 0
        payload_bytes_total = uncompressed_bytes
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
        uncompressed_bytes = int(proc["uncompressed_bytes"])
        compressed_bytes = int(proc["compressed_bytes"])
        payload_bytes_total = int(proc["l1_submitted_bytes"])
        commitment_header_bytes = max(0, payload_bytes_total - compressed_bytes)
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
        import time

        pchain = ParallelBlockchain(workload.initial_state, block_capacity=capacity, mempool_capacity=200_000, parallel_config=parallel_cfg, record_per_tx_details=False)
        t0 = time.perf_counter_ns()
        pchain.submit_transactions(_clone_txs(workload.transactions))
        pchain.process_mempool(flush_final=True)
        local_elapsed_s = max(1e-9, (time.perf_counter_ns() - t0) / 1e9)
        integrity_ok, _ = pchain.verify_chain_integrity()
        supply_ok = pchain.state.verify_supply_conservation()
        state_root = pchain.coordinator.finalize_state_root()
        local_tps = pchain.committed_count / local_elapsed_s
        uncompressed_bytes = _exact_block_bytes(pchain.chain)
        compressed_bytes = uncompressed_bytes
        commitment_header_bytes = 0
        payload_bytes_total = uncompressed_bytes
        unit_count = max(1, len(pchain.chain) - 1)
        msg_type = MessageType.BLOCK_PAYLOAD
        comp_ratio = 1.0
        red_pct = 0.0
    elif grp in ("G2_G3", "G5"):
        import time

        pr = ParallelRollup(workload.initial_state, batch_capacity=capacity, compression_level=compression_level, parallel_config=parallel_cfg, pool_capacity=200_000, record_per_tx_details=False)
        t0 = time.perf_counter_ns()
        pr.submit_transactions(_clone_txs(workload.transactions))
        pr.execute_and_settle_all(flush_final=True)
        local_elapsed_s = max(1e-9, (time.perf_counter_ns() - t0) / 1e9)
        integrity_ok, _ = pr.verify_integrity(run_audit=False)
        supply_ok = pr.state.verify_supply_conservation()
        state_root = pr.coordinator.finalize_state_root()
        m = pr.metrics
        local_tps = m.l1_settled_tx / local_elapsed_s
        uncompressed_bytes = int(m.total_uncompressed_bytes)
        compressed_bytes = int(m.total_compressed_bytes)
        payload_bytes_total = int(m.total_l1_submitted_bytes)
        commitment_header_bytes = max(0, payload_bytes_total - compressed_bytes)
        unit_count = max(1, len(pr.batches))
        msg_type = MessageType.BATCH_PAYLOAD
        comp_ratio = (uncompressed_bytes / max(1, compressed_bytes)) if uncompressed_bytes else 1.0
        red_pct = ((1.0 - compressed_bytes / uncompressed_bytes) * 100.0) if uncompressed_bytes else 0.0
    else:
        raise ValueError(f"Unsupported group: {group!r}")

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
        "exact_size_method": exact_size_method,
        "uncompressed_payload_bytes": uncompressed_bytes,
        "compressed_payload_bytes": compressed_bytes,
        "commitment_header_bytes": commitment_header_bytes,
        "local_measured_tps": round(local_tps, 2),
        "local_elapsed_s": round(local_elapsed_s, 6),
        "compression_ratio": round(comp_ratio, 4),
        "data_reduction_pct": round(red_pct, 3),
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
