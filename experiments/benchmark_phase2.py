"""Phase 2 paired benchmark harness: Group G1 vs Group G2 (Rollup-Inspired).

Fairness guarantees:
- Re-runs G1 freshly in the same environment, same Python process, identical
  workload files/hashes, identical ``record_per_tx_details=True``
  instrumentation, and equivalent end-to-end timing boundaries.
- Interleaves/randomises G1 and G2 execution order using a reproducible seed
  to reduce thermal and OS scheduling bias.
- Verifies exact workload hash parity AND exact final account state equality
  (balances, nonces, fee collector balance, supply, state root) on every pair.
- Clearly separates Mode A (measured wall-clock) from Mode B (SIMULATED SimPy).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import simpy
import yaml

from blockchain.account import derive_test_keypair
from blockchain.blockchain import Blockchain
from blockchain.transaction import Transaction, TransactionStatus
from experiments.benchmark import ProcessResourceMonitor, collect_system_information
from experiments.comparative_analysis import compute_paired_comparison
from experiments.statistical_analysis import summarize_series
from experiments.workload_generator import (
    GeneratedWorkload,
    _generate_arrival_times,
    generate_synthetic_workload,
    save_workload_jsonl,
    write_workload_manifest,
)
from layer2.batch import RollupBatch
from layer2.compression import compress_payload, serialize_transactions_canonical
from layer2.rollup import Layer2Rollup

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _fresh_txs(transactions: list[Transaction]) -> list[Transaction]:
    return [
        Transaction(
            tx_id=tx.tx_id,
            sender=tx.sender,
            receiver=tx.receiver,
            amount=tx.amount,
            fee=tx.fee,
            nonce=tx.nonce,
            arrival_sim_time=tx.arrival_sim_time,
            public_key_hex=tx.public_key_hex,
            signature=tx.signature,
            status=TransactionStatus.PENDING,
            validation_result="UNVALIDATED",
        )
        for tx in transactions
    ]


def run_g1_matched(
    workload: GeneratedWorkload,
    capacity: int,
    mempool_capacity: int,
    suite: str,
    sample_interval_s: float = 0.05,
    record_per_tx_details: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run G1 with matched instrumentation & timing boundaries for fair G2 pairing."""
    txs = _fresh_txs(workload.transactions)
    chain = Blockchain(
        initial_state=workload.initial_state,
        block_capacity=capacity,
        mempool_capacity=mempool_capacity,
        record_per_tx_details=record_per_tx_details,
    )
    monitor = ProcessResourceMonitor(sample_interval_s=sample_interval_s)
    monitor.start()

    t0 = time.perf_counter_ns()
    chain.submit_transactions(txs)
    chain.process_mempool(flush_final=True)
    t1 = time.perf_counter_ns()
    res = monitor.stop()

    elapsed_s = max(1e-9, (t1 - t0) / 1e9)
    integrity_ok, integrity_reason = chain.verify_chain_integrity(verify_state_replay=False)
    supply_ok = chain.state.verify_supply_conservation()
    final_root = chain.state.compute_state_root()

    # Canonical uncompressed payload size (identical serializer as G2!)
    canonical_bytes = 0
    for blk in chain.chain[1:]:
        canonical_bytes += len(serialize_transactions_canonical(blk.transactions))

    exec_lats_ms: list[float] = []
    commit_lats_ms: list[float] = []
    tx_rows: list[dict[str, Any]] = []
    run_id = f"{suite}_G1_{workload.workload_id}_cap{capacity}"
    for r in chain.tx_records:
        arr = r.get("arrival_wall_ns")
        ex = r.get("exec_end_ns")
        cm = r.get("commit_ns")
        e_ms = (max(0, int(ex) - int(arr)) / 1e6) if (arr is not None and ex is not None) else None
        c_ms = (max(0, int(cm) - int(arr)) / 1e6) if (arr is not None and cm is not None) else None
        if e_ms is not None:
            exec_lats_ms.append(e_ms)
        if c_ms is not None:
            commit_lats_ms.append(c_ms)
        tx_rows.append(
            {
                "run_id": run_id,
                "group": "G1",
                "experiment_suite": suite,
                "workload_profile": workload.profile,
                "num_transactions": workload.num_transactions,
                "capacity": capacity,
                "seed": workload.seed,
                "tx_id": r["tx_id"],
                "exec_latency_ms": round(e_ms, 6) if e_ms is not None else None,
                "settlement_latency_ms": round(c_ms, 6) if c_ms is not None else None,
                "mempool_wait_ms": round(r["mempool_wait_ns"] / 1e6, 6),
                "sig_verify_us": round(r["sig_verify_ns"] / 1e3, 3),
                "validation_us": round(r["validation_ns"] / 1e3, 3),
                "execution_us": round(r["execution_ns"] / 1e3, 3),
            }
        )

    def _pct(vals: list[float], p: float) -> float | None:
        return round(float(np.percentile(vals, p)), 6) if vals else None

    denom_tx = max(1, chain.committed_count)
    # Note: In G1 every committed block is a Layer 1 settlement record; total L1 tx-commit ops = block_count
    row: dict[str, Any] = {
        "run_id": run_id,
        "group": "G1",
        "experiment_suite": suite,
        "benchmark_mode": "offline_wall_clock",
        "instrumentation_profile": "detailed_per_tx" if record_per_tx_details else "aggregate_only",
        "workload_id": workload.workload_id,
        "workload_profile": workload.profile,
        "num_transactions": workload.num_transactions,
        "capacity": capacity,
        "compression_level": None,
        "compression_algorithm": "none",
        "seed": workload.seed,
        "dataset_hash": workload.dataset_hash,
        "submitted_tx": chain.submitted_count,
        "valid_tx": chain.valid_count,
        "rejected_tx": chain.rejected_count,
        "l2_executed_tx": chain.committed_count,
        "l1_settled_tx": chain.committed_count,
        "l1_batch_submissions": len(chain.block_records),
        "l1_settlement_records": len(chain.block_records),
        "elapsed_s": round(elapsed_s, 6),
        "l2_exec_tps": round(chain.committed_count / elapsed_s, 3),
        "tps": round(chain.committed_count / elapsed_s, 3),  # End-to-end settlement TPS
        "mean_exec_latency_ms": round(float(np.mean(exec_lats_ms)), 6) if exec_lats_ms else None,
        "median_exec_latency_ms": _pct(exec_lats_ms, 50),
        "p95_exec_latency_ms": _pct(exec_lats_ms, 95),
        "p99_exec_latency_ms": _pct(exec_lats_ms, 99),
        "mean_settlement_latency_ms": round(float(np.mean(commit_lats_ms)), 6) if commit_lats_ms else None,
        "median_settlement_latency_ms": _pct(commit_lats_ms, 50),
        "p95_settlement_latency_ms": _pct(commit_lats_ms, 95),
        "p99_settlement_latency_ms": _pct(commit_lats_ms, 99),
        "mean_batch_accum_ms": None,
        "mean_mempool_wait_ms": round((chain.total_mempool_wait_ns / denom_tx) / 1e6, 6),
        "max_queue_size": int(chain.mempool.max_observed_size),
        "total_sig_verify_ms": round(chain.total_sig_verify_ns / 1e6, 3),
        "total_validation_ms": round(chain.total_validation_ns / 1e6, 3),
        "total_execution_ms": round(chain.total_execution_ns / 1e6, 3),
        "total_batch_create_ms": round(chain.total_block_create_ns / 1e6, 3),
        "total_merkle_ms": None,
        "total_compression_ms": None,
        "total_decompression_ms": None,
        "total_commitment_ms": None,
        "total_settlement_verify_ms": None,
        "total_settlement_commit_ms": round(chain.total_block_commit_ns / 1e6, 3),
        "full_replay_audit_ms": None,
        "uncompressed_bytes": canonical_bytes,
        "compressed_bytes": canonical_bytes,
        "l1_submitted_bytes": canonical_bytes,
        "retained_da_bytes": canonical_bytes,
        "compression_ratio": 1.0,
        "reduction_pct": 0.0,
        "cpu_time_s": res["cpu_time_s"],
        "cpu_utilisation_pct": res["cpu_utilisation_pct"],
        "peak_memory_mb": res["peak_memory_mb"],
        "integrity_ok": bool(integrity_ok),
        "integrity_reason": integrity_reason,
        "supply_conserved": bool(supply_ok),
        "total_supply": int(chain.state.total_supply()),
        "fee_collector_balance": int(chain.state.get_balance(chain.state.fee_collector_address)),
        "state_root": final_root,
    }
    res_rows = [
        {"run_id": run_id, "group": "G1", "experiment_suite": suite, "num_transactions": workload.num_transactions, "capacity": capacity, "seed": workload.seed, **s}
        for s in monitor.samples
    ]
    return row, tx_rows, res_rows


def run_g2_matched(
    workload: GeneratedWorkload,
    capacity: int,
    compression_level: int | None,
    mempool_capacity: int,
    suite: str,
    sample_interval_s: float = 0.05,
    record_per_tx_details: bool = True,
    run_audit: bool = False,
    da_storage_dir: Path | None = None,
    persist_da: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run G2 rollup-inspired simulator with full end-to-end wall-clock timing."""
    txs = _fresh_txs(workload.transactions)
    rollup = Layer2Rollup(
        initial_state=workload.initial_state,
        batch_capacity=capacity,
        compression_level=compression_level,
        pool_capacity=mempool_capacity,
        da_storage_dir=da_storage_dir,
        persist_da_to_disk=persist_da,
        record_per_tx_details=record_per_tx_details,
    )
    monitor = ProcessResourceMonitor(sample_interval_s=sample_interval_s)
    monitor.start()

    # Full end-to-end measured interval: submit -> execute -> batch -> compress -> settle
    t0 = time.perf_counter_ns()
    rollup.submit_transactions(txs)
    rollup.execute_and_settle_all(flush_final=True, verify_payload_on_settle=True)
    t1 = time.perf_counter_ns()
    res = monitor.stop()

    elapsed_s = max(1e-9, (t1 - t0) / 1e9)
    # Full replay audit is timed separately OUTSIDE elapsed_s!
    integrity_ok, integrity_reason = rollup.verify_integrity(run_audit=run_audit)
    supply_ok = rollup.sequencer.state.verify_supply_conservation()
    final_root = rollup.sequencer.state.compute_state_root()
    m = rollup.sequencer.metrics

    exec_lats_ms = [ns / 1e6 for ns in rollup.execution_latencies_ns()]
    settle_lats_ms = [ns / 1e6 for ns in rollup.settlement_latencies_ns()]
    accum_ms = [b.batch_accumulation_ns / 1e6 for b in rollup.batches]

    def _pct(vals: list[float], p: float) -> float | None:
        return round(float(np.percentile(vals, p)), 6) if vals else None

    comp_tag = "none" if (compression_level is None or compression_level == 0) else f"zlib-{compression_level}"
    run_id = f"{suite}_G2_{workload.workload_id}_cap{capacity}_{comp_tag}"
    tx_rows: list[dict[str, Any]] = []
    for r in rollup.sequencer.tx_records:
        a = r.get("arrival_wall_ns")
        e = r.get("exec_end_ns")
        c = r.get("l1_committed_wall_ns")
        e_ms = (max(0, int(e) - int(a)) / 1e6) if (a is not None and e is not None) else None
        s_ms = (max(0, int(c) - int(a)) / 1e6) if (a is not None and c is not None) else None
        tx_rows.append(
            {
                "run_id": run_id,
                "group": "G2",
                "experiment_suite": suite,
                "workload_profile": workload.profile,
                "num_transactions": workload.num_transactions,
                "capacity": capacity,
                "seed": workload.seed,
                "tx_id": r["tx_id"],
                "exec_latency_ms": round(e_ms, 6) if e_ms is not None else None,
                "settlement_latency_ms": round(s_ms, 6) if s_ms is not None else None,
                "mempool_wait_ms": round(r["mempool_wait_ns"] / 1e6, 6),
                "sig_verify_us": round(r["sig_verify_ns"] / 1e3, 3),
                "validation_us": round(r["validation_ns"] / 1e3, 3),
                "execution_us": round(r["execution_ns"] / 1e3, 3),
            }
        )

    batch_rows = [
        {"run_id": run_id, "experiment_suite": suite, "workload_profile": workload.profile, "num_transactions": workload.num_transactions, "capacity": capacity, "seed": workload.seed, **b.to_summary_dict()}
        for b in rollup.batches
    ]
    settle_rows = [
        {"run_id": run_id, "experiment_suite": suite, "num_transactions": workload.num_transactions, "capacity": capacity, "seed": workload.seed, **rec.to_dict()}
        for rec in rollup.settlement.records
    ]
    res_rows = [
        {"run_id": run_id, "group": "G2", "experiment_suite": suite, "num_transactions": workload.num_transactions, "capacity": capacity, "seed": workload.seed, **s}
        for s in monitor.samples
    ]

    l2_exec_s = max(1e-9, (m.total_validation_ns + m.total_execution_ns) / 1e9)
    ratio = (m.total_uncompressed_bytes / m.total_compressed_bytes) if m.total_compressed_bytes else 1.0
    red_pct = (1.0 - (m.total_compressed_bytes / m.total_uncompressed_bytes)) * 100.0 if m.total_uncompressed_bytes else 0.0
    denom_tx = max(1, m.l2_executed_tx)

    row: dict[str, Any] = {
        "run_id": run_id,
        "group": "G2",
        "experiment_suite": suite,
        "benchmark_mode": "offline_wall_clock",
        "instrumentation_profile": "detailed_per_tx" if record_per_tx_details else "aggregate_only",
        "workload_id": workload.workload_id,
        "workload_profile": workload.profile,
        "num_transactions": workload.num_transactions,
        "capacity": capacity,
        "compression_level": 0 if compression_level is None else int(compression_level),
        "compression_algorithm": comp_tag,
        "seed": workload.seed,
        "dataset_hash": workload.dataset_hash,
        **m.to_dict(),
        "elapsed_s": round(elapsed_s, 6),
        "l2_exec_tps": round(m.l2_executed_tx / l2_exec_s, 3),
        "tps": round(m.l1_settled_tx / elapsed_s, 3),  # End-to-end settlement TPS
        "mean_exec_latency_ms": round(float(np.mean(exec_lats_ms)), 6) if exec_lats_ms else None,
        "median_exec_latency_ms": _pct(exec_lats_ms, 50),
        "p95_exec_latency_ms": _pct(exec_lats_ms, 95),
        "p99_exec_latency_ms": _pct(exec_lats_ms, 99),
        "mean_settlement_latency_ms": round(float(np.mean(settle_lats_ms)), 6) if settle_lats_ms else None,
        "median_settlement_latency_ms": _pct(settle_lats_ms, 50),
        "p95_settlement_latency_ms": _pct(settle_lats_ms, 95),
        "p99_settlement_latency_ms": _pct(settle_lats_ms, 99),
        "mean_batch_accum_ms": round(float(np.mean(accum_ms)), 6) if accum_ms else None,
        "mean_mempool_wait_ms": round((rollup.sequencer.total_mempool_wait_ns / denom_tx) / 1e6, 6),
        "max_queue_size": int(rollup.sequencer.pool.max_observed_size),
        "uncompressed_bytes": m.total_uncompressed_bytes,
        "compressed_bytes": m.total_compressed_bytes,
        "l1_submitted_bytes": m.total_l1_submitted_bytes,
        "retained_da_bytes": m.total_retained_da_bytes,
        "compression_ratio": round(ratio, 4),
        "reduction_pct": round(red_pct, 4),
        "cpu_time_s": res["cpu_time_s"],
        "cpu_utilisation_pct": res["cpu_utilisation_pct"],
        "peak_memory_mb": res["peak_memory_mb"],
        "integrity_ok": bool(integrity_ok),
        "integrity_reason": integrity_reason,
        "supply_conserved": bool(supply_ok),
        "total_supply": int(rollup.sequencer.state.total_supply()),
        "fee_collector_balance": int(rollup.sequencer.state.get_balance(rollup.sequencer.state.fee_collector_address)),
        "state_root": final_root,
    }
    return row, tx_rows, batch_rows, settle_rows, res_rows, rollup.sequencer.rejected_records


def run_mode_b_rollup_simulation(
    arrival_times: list[float],
    exec_service_time_s: float,
    l1_settlement_service_s: float,
    batch_capacity: int = 100,
    max_batch_wait_ms: float = 50.0,
    arrival_pattern: str = "constant",
    arrival_rate_tps: float = 2000.0,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deterministic SimPy discrete-event rollup queue simulation (SIMULATED metrics)."""
    env = simpy.Environment()
    l2_server = simpy.Resource(env, capacity=1)
    l1_server = simpy.Resource(env, capacity=1)
    max_wait_s = max_batch_wait_ms / 1000.0

    pending_arrivals: list[float] = []
    batch_start_t: float | None = None
    exec_lats_s: list[float] = []
    settle_lats_s: list[float] = []
    queue_trace: list[dict[str, Any]] = []
    batches_submitted = 0
    done_arrivals = 0
    total_tx = len(arrival_times)

    def submit_batch(tx_arrivals: list[float]) -> Any:
        nonlocal batches_submitted
        batches_submitted += 1
        with l1_server.request() as req:
            yield req
            yield env.timeout(l1_settlement_service_s)
            settle_t = float(env.now)
            for at in tx_arrivals:
                settle_lats_s.append(settle_t - at)

    def flush_if_needed(force: bool = False) -> None:
        nonlocal pending_arrivals, batch_start_t
        if not pending_arrivals:
            return
        age_s = float(env.now) - (batch_start_t if batch_start_t is not None else float(env.now))
        if force or len(pending_arrivals) >= batch_capacity or age_s >= max_wait_s:
            chunk = pending_arrivals
            pending_arrivals = []
            batch_start_t = None
            env.process(submit_batch(chunk))

    def timeout_flusher() -> Any:
        while done_arrivals < total_tx or pending_arrivals:
            yield env.timeout(max_wait_s / 2.0)
            flush_if_needed(force=False)

    def tx_proc(arr_t: float) -> Any:
        nonlocal batch_start_t, done_arrivals
        yield env.timeout(max(0.0, arr_t - env.now))
        queue_trace.append({"sim_time_s": round(float(env.now), 6), "queue_length": len(l2_server.queue) + len(pending_arrivals), "event": "arrive"})
        with l2_server.request() as req:
            yield req
            yield env.timeout(exec_service_time_s)
            exec_t = float(env.now)
            exec_lats_s.append(exec_t - arr_t)
            if batch_start_t is None:
                batch_start_t = exec_t
            pending_arrivals.append(arr_t)
            done_arrivals += 1
            flush_if_needed(force=(done_arrivals == total_tx))
            queue_trace.append({"sim_time_s": round(exec_t, 6), "queue_length": len(l2_server.queue) + len(pending_arrivals), "event": "executed"})

    env.process(timeout_flusher())
    for arr_t in arrival_times:
        env.process(tx_proc(float(arr_t)))
    env.run()

    total_sim_s = max(1e-9, float(env.now))
    ex_ms = np.asarray(exec_lats_s, dtype=float) * 1000.0
    st_ms = np.asarray(settle_lats_s, dtype=float) * 1000.0
    summary = {
        "benchmark_mode": "simpy_arrival_simulation",
        "is_simulated": True,
        "group": "G2",
        "arrival_pattern": arrival_pattern,
        "arrival_rate_tps": arrival_rate_tps,
        "batch_capacity": batch_capacity,
        "max_batch_wait_ms": max_batch_wait_ms,
        "calibrated_exec_service_us": round(exec_service_time_s * 1e6, 3),
        "assumed_l1_settlement_ms": round(l1_settlement_service_s * 1000.0, 3),
        "seed": seed,
        "num_transactions": total_tx,
        "batches_submitted": batches_submitted,
        "total_sim_time_s": round(total_sim_s, 6),
        "simulated_settlement_tps": round(total_tx / total_sim_s, 3),
        "mean_sim_exec_latency_ms": round(float(np.mean(ex_ms)), 6),
        "mean_sim_settlement_latency_ms": round(float(np.mean(st_ms)), 6),
        "p95_sim_settlement_latency_ms": round(float(np.percentile(st_ms, 95)), 6),
        "p99_sim_settlement_latency_ms": round(float(np.percentile(st_ms, 99)), 6),
        "max_queue_length": max([r["queue_length"] for r in queue_trace], default=0),
    }
    return summary, queue_trace


def _run_fault_injection_suite(num_tx: int, seed: int, num_accounts: int) -> list[dict[str, Any]]:
    """Experiment F: Verify rejection of faults separately from throughput benchmarks."""
    results: list[dict[str, Any]] = []

    # 1. Invalid tx workload (bad sig, insufficient bal, bad nonce, duplicate)
    inv_wl = generate_synthetic_workload(num_transactions=num_tx, seed=seed, profile="invalid", num_accounts=num_accounts)
    r_inv = Layer2Rollup(inv_wl.initial_state, batch_capacity=100, compression_level=6)
    r_inv.submit_transactions(inv_wl.transactions)
    res_inv = r_inv.execute_and_settle_all(flush_final=True)
    ok_inv, reason_inv = r_inv.verify_integrity(run_audit=True)
    results.append({
        "fault_case": "invalid_transactions",
        "expected_outcome": "REJECT_INVALID_TX_AND_CONSERVE_SUPPLY",
        "passed": bool(res_inv["rejected_tx"] > 0 and ok_inv and r_inv.sequencer.state.verify_supply_conservation()),
        "details": f"committed={res_inv['l1_settled_tx']}, rejected={res_inv['rejected_tx']}, audit={reason_inv}",
    })

    # Base valid batch for settlement fault tests
    valid_wl = generate_synthetic_workload(num_transactions=200, seed=seed, profile="uniform", num_accounts=50)
    r_base = Layer2Rollup(valid_wl.initial_state, batch_capacity=100, compression_level=6)
    r_base.submit_transactions(valid_wl.transactions)
    batches = r_base.sequencer.drain_and_flush(r_base.da_store, flush_final=True)
    b0, b1 = batches[0], batches[1]

    # 2. Duplicate batch submission
    ok0, _, _ = r_base.settlement.submit_batch(b0, r_base.da_store)
    ok_dup, dup_reason, _ = r_base.settlement.submit_batch(b0, r_base.da_store)
    results.append({
        "fault_case": "duplicate_batch_submission",
        "expected_outcome": "DUPLICATE_BATCH_SUBMISSION",
        "passed": bool(ok0 and not ok_dup and dup_reason == "DUPLICATE_BATCH_SUBMISSION"),
        "details": f"reason={dup_reason}",
    })

    # 3. Corrupted payload detection
    r_corr = Layer2Rollup(valid_wl.initial_state, batch_capacity=100, compression_level=6)
    r_corr.submit_transactions(_fresh_txs(valid_wl.transactions))
    bs_corr = r_corr.sequencer.drain_and_flush(r_corr.da_store, flush_final=True)
    r_corr.da_store.corrupt_payload(bs_corr[0].batch_id)
    ok_c, c_reason, _ = r_corr.settlement.submit_batch(bs_corr[0], r_corr.da_store)
    results.append({
        "fault_case": "corrupted_batch_payload",
        "expected_outcome": "CORRUPTED_COMPRESSED_PAYLOAD",
        "passed": bool(not ok_c and c_reason == "CORRUPTED_COMPRESSED_PAYLOAD"),
        "details": f"reason={c_reason}",
    })

    # 4. Missing payload detection
    r_miss = Layer2Rollup(valid_wl.initial_state, batch_capacity=100, compression_level=6)
    r_miss.submit_transactions(_fresh_txs(valid_wl.transactions))
    bs_miss = r_miss.sequencer.drain_and_flush(r_miss.da_store, flush_final=True)
    r_miss.da_store.delete_payload(bs_miss[0].batch_id)
    ok_m, m_reason, _ = r_miss.settlement.submit_batch(bs_miss[0], r_miss.da_store)
    results.append({
        "fault_case": "missing_batch_payload",
        "expected_outcome": "MISSING_PAYLOAD",
        "passed": bool(not ok_m and m_reason == "MISSING_PAYLOAD"),
        "details": f"reason={m_reason}",
    })

    # 5. Incorrect state root commitment
    r_sr = Layer2Rollup(valid_wl.initial_state, batch_capacity=100, compression_level=6)
    r_sr.submit_transactions(_fresh_txs(valid_wl.transactions))
    bs_sr = r_sr.sequencer.drain_and_flush(r_sr.da_store, flush_final=True)
    bs_sr[0].post_state_root = "f" * 64  # Tamper without re-sealing
    ok_s, s_reason, _ = r_sr.settlement.submit_batch(bs_sr[0], r_sr.da_store)
    results.append({
        "fault_case": "incorrect_state_commitment",
        "expected_outcome": "BATCH_COMMITMENT_MISMATCH",
        "passed": bool(not ok_s and s_reason == "BATCH_COMMITMENT_MISMATCH"),
        "details": f"reason={s_reason}",
    })

    # 6. Interrupted settlement rollback safety + retry
    r_int = Layer2Rollup(valid_wl.initial_state, batch_capacity=100, compression_level=6)
    r_int.submit_transactions(_fresh_txs(valid_wl.transactions))
    bs_int = r_int.sequencer.drain_and_flush(r_int.da_store, flush_final=True)
    ok_i, i_reason, _ = r_int.settlement.submit_batch(bs_int[0], r_int.da_store, simulate_interruption=True)
    state_unchanged = r_int.settlement.settled_state_root == r_int.settlement.genesis_state_root
    ok_retry, _, _ = r_int.settlement.submit_batch(bs_int[0], r_int.da_store, simulate_interruption=False)
    results.append({
        "fault_case": "interrupted_settlement",
        "expected_outcome": "ROLLBACK_SAFE_AND_RETRYABLE",
        "passed": bool(not ok_i and i_reason == "SETTLEMENT_INTERRUPTED" and state_unchanged and ok_retry),
        "details": f"reason={i_reason}, rollback_ok={state_unchanged}, retry_ok={ok_retry}",
    })

    # 7. Invalid batch sequence (skipping batch 0)
    r_seq = Layer2Rollup(valid_wl.initial_state, batch_capacity=100, compression_level=6)
    r_seq.submit_transactions(_fresh_txs(valid_wl.transactions))
    bs_seq = r_seq.sequencer.drain_and_flush(r_seq.da_store, flush_final=True)
    ok_q, q_reason, _ = r_seq.settlement.submit_batch(bs_seq[1], r_seq.da_store)
    results.append({
        "fault_case": "invalid_batch_sequence",
        "expected_outcome": "INVALID_BATCH_SEQUENCE",
        "passed": bool(not ok_q and "INVALID_BATCH_SEQUENCE" in q_reason),
        "details": f"reason={q_reason}",
    })

    # Keep b1 reference used cleanly
    _ = b1
    return results


def _write_phase2_report(
    output_dir: Path,
    system_info: dict[str, Any],
    paired_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    fault_results: list[dict[str, Any]],
    mode_b_df: pd.DataFrame,
    consistency_df: pd.DataFrame,
) -> Path:
    path = output_dir / "reports" / "phase2_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Q-BlockOpt — Phase 2 Report: Layer 2 Rollup-Inspired Batching (G1 vs G2)",
        "",
        "> **Scope:** Single-sequencer rollup-inspired simulator with stdlib `zlib` compression,",
        "> local data availability emulation, and simulated Layer 1 commitment-only settlement.",
        "> **NOT** a production optimistic or ZK rollup (no fraud/validity proofs or decentralised DA).",
        "",
        "## System Environment",
        f"- **OS:** `{system_info.get('os')}`",
        f"- **CPU:** `{system_info.get('processor')}` ({system_info.get('physical_cores')} cores / {system_info.get('logical_threads')} threads)",
        f"- **Python:** `{system_info.get('python_version')}` | **Git:** `{system_info.get('git_commit')}`",
        "",
        "## Paired G1 vs G2 Results (Matched Instrumentation, Interleaved Order)",
        "",
        "| Suite | Profile | Volume | Cap | Pairs | G1 TPS | G2 TPS | Diff % | Speedup | Settle Ops Red % | Data Red % | State Equal |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for _, r in paired_df.iterrows():
        lines.append(
            f"| {r['experiment_suite']} | {r['workload_profile']} | {int(r['num_transactions']):,} | "
            f"{int(r['capacity'])} | {int(r['n_pairs'])} | {r['g1_tps_mean']:.1f} | {r['g2_tps_mean']:.1f} | "
            f"{r['tps_improvement_pct_mean']:+.2f}% | {r['speedup_mean']:.3f}x | "
            f"{r['settlement_op_reduction_pct']:.1f}% | {r['data_size_reduction_pct']:.1f}% | {r['all_states_equal']} |"
        )

    if not comp_df.empty:
        lines.extend(["", "## Experiment D — Compression Sensitivity (G2)", "", "| Algorithm | Runs | Original Bytes | Compressed Bytes | Ratio | Reduction % | Comp Time (ms) |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for algo, grp in comp_df.groupby("compression_algorithm", sort=True):
            lines.append(
                f"| {algo} | {len(grp)} | {grp['uncompressed_bytes'].mean():.0f} | {grp['compressed_bytes'].mean():.0f} | "
                f"{grp['compression_ratio'].mean():.3f}x | {grp['reduction_pct'].mean():.2f}% | {grp['total_compression_ms'].mean():.3f} |"
            )

    lines.extend(["", "## Experiment F — Integrity & Fault Injection", "", "| Fault Case | Passed | Details |", "| :--- | :---: | :--- |"])
    for fr in fault_results:
        lines.append(f"| {fr['fault_case']} | {fr['passed']} | `{fr['details']}` |")

    lines.extend([
        "",
        f"## State Consistency Verification",
        f"- Total paired comparisons checked: `{len(consistency_df)}`",
        f"- Exact G1==G2 state equality: `{bool(consistency_df['states_equal'].all()) if not consistency_df.empty else 'N/A'}`",
    ])

    if not mode_b_df.empty:
        lines.extend(["", "## Experiment E — Mode B SimPy Arrival Simulation (SIMULATED Metrics Only)", "", f"Total simulated scenarios executed: `{len(mode_b_df)}`."])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_phase2_benchmark_suite(config_path: Path | None = None, quick: bool = False) -> dict[str, Any]:
    """Execute Experiments A–F and export all required Phase 2 artifacts."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "phase2.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if quick:
        cfg["experiment"]["random_seeds"] = [42, 43]
        cfg["workload"]["volumes"] = [500, 1000]
        cfg["workload"]["batch_capacities_sensitivity"] = [50, 100, 250]
        cfg["workload"]["sensitivity_volume"] = 500
        cfg["workload"]["profile_volume"] = 500
        cfg["workload"]["compression_volume"] = 500
        cfg["workload"]["fault_injection_volume"] = 500
        cfg["mode_b_simulation"]["volume"] = 500
        cfg["mode_b_simulation"]["arrival_rates_tps"] = [500.0, 2000.0]
        cfg["mode_b_simulation"]["batch_capacities"] = [100, 250]
        cfg["mode_b_simulation"]["seeds"] = [42, 43]

    out_dir = PROJECT_ROOT / cfg["paths"]["output_dir"]
    ds_dir = PROJECT_ROOT / cfg["paths"]["dataset_dir"]
    batch_dir = PROJECT_ROOT / cfg["paths"]["batch_dir"]
    for p in (out_dir / "raw", out_dir / "aggregated", out_dir / "figures", out_dir / "logs", out_dir / "reports", batch_dir, ds_dir):
        p.mkdir(parents=True, exist_ok=True)

    (out_dir / "experiment_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    system_info = collect_system_information()
    (out_dir / "system_information.json").write_text(json.dumps(system_info, indent=2), encoding="utf-8")

    seeds: list[int] = list(cfg["experiment"]["random_seeds"])
    num_accounts = int(cfg["blockchain"]["num_accounts"])
    initial_bal = int(cfg["blockchain"]["initial_balance"])
    min_amt = int(cfg["blockchain"]["min_amount"])
    max_amt = int(cfg["blockchain"]["max_amount"])
    fee = int(cfg["blockchain"]["transaction_fee"])
    mempool_cap = int(cfg["blockchain"]["mempool_capacity"])
    default_cap = int(cfg["blockchain"]["default_batch_capacity"])
    default_comp = int(cfg["blockchain"]["default_compression_level"])
    record_tx = bool(cfg["monitoring"]["record_per_tx_details"])
    export_tx_seed = int(cfg["monitoring"]["export_tx_latency_seed"])
    sample_interval = float(cfg["monitoring"]["sample_interval_s"])
    interleave = bool(cfg["experiment"].get("interleave_order", True))

    # Warm-up (excluded from statistics)
    warmup_n = int(cfg["experiment"].get("warmup_transactions", 100))
    if warmup_n > 0:
        w_wl = generate_synthetic_workload(warmup_n, seed=seeds[0], num_accounts=100, initial_balance=initial_bal, min_amount=min_amt, max_amount=max_amt, fee=fee)
        run_g1_matched(w_wl, default_cap, mempool_cap, "warmup", record_per_tx_details=record_tx)
        run_g2_matched(w_wl, default_cap, default_comp, mempool_cap, "warmup", record_per_tx_details=record_tx)

    kp_cache: dict[int, list[Any]] = {}

    def get_kps(s: int) -> list[Any]:
        if s not in kp_cache:
            kp_cache[s] = [derive_test_keypair(seed=s, index=i) for i in range(num_accounts)]
        return kp_cache[s]

    raw_rows: list[dict[str, Any]] = []
    batch_rows: list[dict[str, Any]] = []
    settle_rows: list[dict[str, Any]] = []
    tx_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []
    consistency_rows: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []

    order_rng = np.random.default_rng(12345)

    def run_paired(suite: str, profile: str, n_tx: int, cap: int, seed: int, comp_lvl: int = default_comp, save_da: bool = False) -> None:
        wl = generate_synthetic_workload(
            num_transactions=n_tx,
            seed=seed,
            profile=profile,
            num_accounts=num_accounts,
            initial_balance=initial_bal,
            min_amount=min_amt,
            max_amount=max_amt,
            fee=fee,
            hotspot_fraction=float(cfg["workload"]["hotspot_fraction"]),
            hotspot_tx_share=float(cfg["workload"]["hotspot_tx_share"]),
            high_conflict_accounts=int(cfg["workload"]["high_conflict_accounts"]),
            keypair_cache=get_kps(seed),
        )
        persisted = None
        if seed == export_tx_seed and n_tx <= int(cfg["workload"].get("persist_max_volume", 10000)):
            persisted = str(save_workload_jsonl(wl, ds_dir).relative_to(PROJECT_ROOT))
        meta = dict(wl.metadata)
        meta["persisted_file"] = persisted
        manifest_entries.append(meta)

        run_audit = (n_tx <= 10_000) and (seed == export_tx_seed)
        first_g2 = bool(interleave and order_rng.random() < 0.5)
        order = ["G2", "G1"] if first_g2 else ["G1", "G2"]

        g1_r: dict[str, Any] | None = None
        g2_r: dict[str, Any] | None = None
        for grp in order:
            if grp == "G1":
                r, txs, ress = run_g1_matched(wl, cap, mempool_cap, suite, sample_interval, record_tx)
                g1_r = r
                raw_rows.append(r)
                if seed == export_tx_seed and n_tx <= 10_000:
                    tx_rows.extend(txs)
                res_rows.extend(ress)
            else:
                r, txs, blks, sets, ress, _ = run_g2_matched(
                    wl, cap, comp_lvl, mempool_cap, suite, sample_interval, record_tx,
                    run_audit=run_audit, da_storage_dir=batch_dir if save_da else None, persist_da=save_da,
                )
                g2_r = r
                raw_rows.append(r)
                if seed == export_tx_seed and n_tx <= 10_000:
                    tx_rows.extend(txs)
                    batch_rows.extend(blks)
                    settle_rows.extend(sets)
                res_rows.extend(ress)

        assert g1_r is not None and g2_r is not None
        equal = (
            g1_r["state_root"] == g2_r["state_root"]
            and g1_r["total_supply"] == g2_r["total_supply"]
            and g1_r["fee_collector_balance"] == g2_r["fee_collector_balance"]
            and g1_r["l1_settled_tx"] == g2_r["l1_settled_tx"]
        )
        consistency_rows.append({
            "experiment_suite": suite,
            "workload_profile": profile,
            "num_transactions": n_tx,
            "capacity": cap,
            "seed": seed,
            "dataset_hash": wl.dataset_hash,
            "execution_order": "->".join(order),
            "g1_state_root": g1_r["state_root"],
            "g2_state_root": g2_r["state_root"],
            "states_equal": bool(equal),
            "supply_conserved_both": bool(g1_r["supply_conserved"] and g2_r["supply_conserved"]),
            "g1_integrity_ok": bool(g1_r["integrity_ok"]),
            "g2_integrity_ok": bool(g2_r["integrity_ok"]),
        })
        print(
            f"  [{suite}] {profile} n={n_tx:,} cap={cap} seed={seed} ({'->'.join(order)}) | "
            f"G1={g1_r['tps']:.1f} TPS | G2={g2_r['tps']:.1f} TPS | equal={equal}"
        )

    # Experiment A: Volume scaling
    print("\n[Experiment A] Paired Volume Scaling (G1 vs G2, cap=100)...")
    for vol in cfg["workload"]["volumes"]:
        for seed in seeds:
            run_paired("exp_a_volume_scaling", "uniform", int(vol), default_cap, seed, save_da=(seed == export_tx_seed and vol == 1000))

    # Experiment B: Batch capacity sensitivity (matched G1 block cap vs G2 batch cap)
    sens_vol = int(cfg["workload"]["sensitivity_volume"])
    print(f"\n[Experiment B] Matched Capacity Sensitivity (n={sens_vol:,})...")
    for cap in cfg["workload"]["batch_capacities_sensitivity"]:
        for seed in seeds:
            run_paired("exp_b_capacity_sensitivity", "uniform", sens_vol, int(cap), seed)

    # Experiment C: Workload sensitivity
    prof_vol = int(cfg["workload"]["profile_volume"])
    print(f"\n[Experiment C] Workload Profile Sensitivity (n={prof_vol:,})...")
    for prof in cfg["workload"]["profiles"]:
        for seed in seeds:
            run_paired("exp_c_workload_sensitivity", prof, prof_vol, default_cap, seed)

    # Experiment D: Compression sensitivity (G2 only across levels 0,1,6,9)
    comp_vol = int(cfg["workload"]["compression_volume"])
    print(f"\n[Experiment D] Compression Sensitivity (n={comp_vol:,})...")
    comp_rows: list[dict[str, Any]] = []
    for lvl in cfg["workload"]["compression_levels"]:
        for seed in seeds:
            wl = generate_synthetic_workload(comp_vol, seed=seed, profile="uniform", num_accounts=num_accounts, initial_balance=initial_bal, min_amount=min_amt, max_amount=max_amt, fee=fee, keypair_cache=get_kps(seed))
            r, _, blks, _, _, _ = run_g2_matched(
                wl, default_cap, int(lvl), mempool_cap, "exp_d_compression_sensitivity",
                sample_interval, record_per_tx_details=record_tx, run_audit=(seed == export_tx_seed),
            )
            raw_rows.append(r)
            comp_rows.append(r)
            if seed == export_tx_seed:
                batch_rows.extend(blks)
            print(f"  [exp_d] level={lvl} ({r['compression_algorithm']}) seed={seed} | orig={r['uncompressed_bytes']:,}B -> comp={r['compressed_bytes']:,}B ({r['reduction_pct']:.2f}% red)")

    # Experiment E: Mode B SimPy arrival simulation
    mode_b_summaries: list[dict[str, Any]] = []
    mode_b_traces: list[dict[str, Any]] = []
    if cfg.get("mode_b_simulation", {}).get("enabled", False):
        print("\n[Experiment E] Mode B SimPy Rollup Arrival Simulation (SIMULATED)...")
        exp_a_g2 = [r for r in raw_rows if r["experiment_suite"] == "exp_a_volume_scaling" and r["group"] == "G2"]
        calib_tps = float(np.mean([r["l2_exec_tps"] for r in exp_a_g2])) if exp_a_g2 else 5000.0
        calib_exec_s = 1.0 / max(1.0, calib_tps)
        l1_settle_s = float(cfg["mode_b_simulation"]["assumed_l1_settlement_service_ms"]) / 1000.0
        mb_vol = int(cfg["mode_b_simulation"]["volume"])

        for pat in cfg["mode_b_simulation"]["arrival_patterns"]:
            for rate in cfg["mode_b_simulation"]["arrival_rates_tps"]:
                for cap in cfg["mode_b_simulation"]["batch_capacities"]:
                    for seed in cfg["mode_b_simulation"]["seeds"]:
                        rng = np.random.default_rng(seed)
                        arrs = _generate_arrival_times(rng, mb_vol, float(rate), pat).tolist()
                        mb_s, mb_t = run_mode_b_rollup_simulation(
                            arrs, calib_exec_s, l1_settle_s, int(cap), max_batch_wait_ms=50.0,
                            arrival_pattern=pat, arrival_rate_tps=float(rate), seed=seed,
                        )
                        mb_s["sweep"] = "rate_capacity"
                        mode_b_summaries.append(mb_s)
                        if seed == export_tx_seed and cap == 100:
                            for pt in mb_t[::max(1, len(mb_t) // 400)]:
                                mode_b_traces.append({"arrival_pattern": pat, "arrival_rate_tps": float(rate), "batch_capacity": int(cap), "max_batch_wait_ms": 50.0, **pt})

        # Max batch waiting time sensitivity (20, 50, 100 ms)
        for wait_ms in cfg["mode_b_simulation"]["max_batch_wait_ms_list"]:
            for seed in cfg["mode_b_simulation"]["seeds"]:
                rng = np.random.default_rng(seed)
                arrs = _generate_arrival_times(rng, mb_vol, 2000.0, "bursty").tolist()
                mb_s, _ = run_mode_b_rollup_simulation(
                    arrs, calib_exec_s, l1_settle_s, batch_capacity=250, max_batch_wait_ms=float(wait_ms),
                    arrival_pattern="bursty", arrival_rate_tps=2000.0, seed=seed,
                )
                mb_s["sweep"] = "max_wait_sensitivity"
                mode_b_summaries.append(mb_s)
        print(f"  Completed {len(mode_b_summaries)} Mode B SIMULATED scenarios.")

    # Experiment F: Integrity & fault injection
    print("\n[Experiment F] Integrity & Fault-Injection Suite...")
    fault_results = _run_fault_injection_suite(int(cfg["workload"]["fault_injection_volume"]), export_tx_seed, num_accounts)
    for fr in fault_results:
        print(f"  [fault] {fr['fault_case']}: PASS={fr['passed']} ({fr['details']})")

    # Export ALL required Phase 2 CSV / JSON files
    raw_df = pd.DataFrame(raw_rows)
    paired_df = compute_paired_comparison(raw_df)
    comp_df = pd.DataFrame(comp_rows)
    mode_b_df = pd.DataFrame(mode_b_summaries)
    consistency_df = pd.DataFrame(consistency_rows)

    # Aggregated summary by suite + group + config
    sum_rows: list[dict[str, Any]] = []
    for key_vals, grp in raw_df.groupby(["experiment_suite", "group", "workload_profile", "num_transactions", "capacity", "compression_algorithm"], dropna=False, sort=True):
        suite, group, prof, n_tx, cap, calgo = key_vals
        row_s: dict[str, Any] = {
            "experiment_suite": suite, "group": group, "workload_profile": prof,
            "num_transactions": int(n_tx), "capacity": int(cap), "compression_algorithm": calgo,
            "n_runs": int(len(grp)),
        }
        for metric in ("tps", "elapsed_s", "mean_exec_latency_ms", "mean_settlement_latency_ms", "p95_settlement_latency_ms", "p99_settlement_latency_ms", "cpu_utilisation_pct", "peak_memory_mb"):
            if metric in grp.columns:
                st_m = summarize_series(grp[metric].to_numpy(dtype=float))
                for k, v in st_m.items():
                    if k != "n_runs":
                        row_s[f"{metric}_{k}"] = v
        sum_rows.append(row_s)
    summary_df = pd.DataFrame(sum_rows)

    raw_df.to_csv(out_dir / "raw" / "g1_g2_benchmark_raw.csv", index=False, na_rep="")
    summary_df.to_csv(out_dir / "aggregated" / "g1_g2_benchmark_summary.csv", index=False, na_rep="")
    paired_df.to_csv(out_dir / "aggregated" / "paired_comparison.csv", index=False, na_rep="")
    pd.DataFrame(batch_rows).to_csv(out_dir / "raw" / "batch_metrics.csv", index=False, na_rep="")
    comp_df.to_csv(out_dir / "raw" / "compression_metrics.csv", index=False, na_rep="")
    pd.DataFrame(settle_rows).to_csv(out_dir / "raw" / "settlement_metrics.csv", index=False, na_rep="")
    pd.DataFrame(tx_rows).to_csv(out_dir / "raw" / "transaction_latency.csv", index=False, na_rep="")
    pd.DataFrame(res_rows).to_csv(out_dir / "raw" / "resource_usage.csv", index=False, na_rep="")
    consistency_df.to_csv(out_dir / "aggregated" / "state_consistency.csv", index=False, na_rep="")
    pd.DataFrame(mode_b_traces).to_csv(out_dir / "raw" / "mode_b_queue_trace.csv", index=False, na_rep="")
    mode_b_df.to_csv(out_dir / "aggregated" / "mode_b_summary.csv", index=False, na_rep="")

    manifest_path = write_workload_manifest(manifest_entries, ds_dir)
    report_path = _write_phase2_report(out_dir, system_info, paired_df, comp_df, fault_results, mode_b_df, consistency_df)

    results_json = {
        "schema_version": "1.0",
        "experiment_name": cfg["experiment"]["name"],
        "quick_mode": quick,
        "synthetic_workloads": True,
        "system_information": system_info,
        "paired_comparison": json.loads(paired_df.to_json(orient="records")),
        "fault_injection_results": fault_results,
        "mode_b_simulated_count": int(len(mode_b_df)),
        "all_states_equal": bool(consistency_df["states_equal"].all()) if not consistency_df.empty else True,
        "all_fault_checks_passed": bool(all(f["passed"] for f in fault_results)),
        "workload_manifest_path": str(manifest_path.relative_to(PROJECT_ROOT)),
        "report_path": str(report_path.relative_to(PROJECT_ROOT)),
    }
    (out_dir / "aggregated" / "phase2_results.json").write_text(json.dumps(results_json, indent=2), encoding="utf-8")
    print(f"\nPhase 2 benchmark complete. Outputs saved to {out_dir}")
    return results_json
