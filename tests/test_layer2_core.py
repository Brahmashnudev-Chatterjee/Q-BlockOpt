"""Unit tests for Layer 2 pool, sequencer, batching, compression, and G1==G2 state parity."""

from __future__ import annotations

from pathlib import Path
import pytest

from blockchain.blockchain import Blockchain
from blockchain.transaction import Transaction, TransactionStatus
from experiments.workload_generator import generate_synthetic_workload
from layer2.batch import BatchStatus, GENESIS_BATCH_COMMITMENT, RollupBatch
from layer2.batch_optimizer import FixedBatchConfig, rank_measured_batch_configs
from layer2.compression import (
    compress_payload,
    decompress_payload,
    deserialize_transactions_canonical,
    serialize_transactions_canonical,
)
from layer2.data_availability import LocalDataAvailabilityStore
from layer2.metrics import Layer2RunMetrics
from layer2.rollup import Layer2Rollup
from layer2.transaction_pool import Layer2TransactionPool


def _clone(txs: list[Transaction]) -> list[Transaction]:
    return [Transaction.from_dict(tx.to_dict(include_timings=False)) for tx in txs]


def test_l2_pool_fifo_duplicate_and_removal() -> None:
    wl = generate_synthetic_workload(5, seed=42, num_accounts=10)
    pool = Layer2TransactionPool(max_capacity=3)
    assert pool.submit(wl.transactions[0], enqueue_wall_ns=10) == (True, "OK")
    assert pool.submit(wl.transactions[0], enqueue_wall_ns=11) == (False, "DUPLICATE_IN_MEMPOOL")
    assert pool.submit(wl.transactions[1], enqueue_wall_ns=12) == (True, "OK")
    assert pool.submit(wl.transactions[2], enqueue_wall_ns=13) == (True, "OK")
    assert pool.is_full
    assert pool.submit(wl.transactions[3], enqueue_wall_ns=14) == (False, "MEMPOOL_FULL")

    p0 = pool.pop_next(dequeue_wall_ns=50)
    assert p0 is not None and p0[0].tx_id == wl.transactions[0].tx_id
    assert pool.remove(wl.transactions[1].tx_id) is True
    assert pool.size == 1
    assert pool.mean_waiting_time_ns() >= 0.0
    pool.clear()
    assert pool.size == 0


@pytest.mark.parametrize("level", (None, 0, 1, 6, 9))
def test_compression_roundtrip_and_canonical_parity(level: int | None) -> None:
    wl = generate_synthetic_workload(25, seed=42, num_accounts=15)
    raw = serialize_transactions_canonical(wl.transactions)
    res = compress_payload(raw, level=level, verify_roundtrip=True)
    assert res.roundtrip_ok is True
    restored_bytes = decompress_payload(res.compressed_bytes, res.algorithm)
    assert restored_bytes == raw
    restored_txs = deserialize_transactions_canonical(restored_bytes)
    assert [t.tx_id for t in restored_txs] == [t.tx_id for t in wl.transactions]
    assert [t.signature for t in restored_txs] == [t.signature for t in wl.transactions]
    metrics_dict = res.to_metrics_dict()
    assert metrics_dict["roundtrip_ok"] is True


def test_deterministic_batch_commitments_and_partial_flush() -> None:
    wl = generate_synthetic_workload(12, seed=42, num_accounts=10)
    r1 = Layer2Rollup(wl.initial_state, batch_capacity=5, compression_level=6)
    r2 = Layer2Rollup(wl.initial_state, batch_capacity=5, compression_level=6)
    r1.submit_transactions(_clone(wl.transactions))
    r2.submit_transactions(_clone(wl.transactions))
    s1 = r1.execute_and_settle_all(flush_final=True)
    s2 = r2.execute_and_settle_all(flush_final=True)

    assert s1["batches_created"] == 3  # 5 + 5 + partial 2
    assert r1.batches[-1].tx_count == 2
    assert [b.batch_commitment for b in r1.batches] == [b.batch_commitment for b in r2.batches]
    assert [b.batch_id for b in r1.batches] == [b.batch_id for b in r2.batches]
    assert s1["batches_settled"] == s2["batches_settled"] == 3
    assert all(b.status == BatchStatus.SETTLED for b in r1.batches)


def test_g1_and_g2_produce_identical_final_state() -> None:
    wl = generate_synthetic_workload(150, seed=42, profile="hotspot", num_accounts=40)
    g1 = Blockchain(wl.initial_state, block_capacity=50)
    g1.submit_transactions(_clone(wl.transactions))
    g1.process_mempool(flush_final=True)

    g2 = Layer2Rollup(wl.initial_state, batch_capacity=50, compression_level=6)
    g2.submit_transactions(_clone(wl.transactions))
    summary = g2.execute_and_settle_all(flush_final=True)

    assert summary["l1_settled_tx"] == g1.committed_count == 150
    assert g2.sequencer.state.compute_state_root() == g1.state.compute_state_root()
    assert g2.settlement.settled_state_root == g1.state.compute_state_root()
    assert g2.sequencer.state.total_supply() == g1.state.total_supply()
    assert g2.sequencer.state.get_balance(g2.sequencer.state.fee_collector_address) == g1.state.get_balance(g1.state.fee_collector_address)
    assert g2.verify_integrity(run_audit=True) == (True, "OK")
    assert g2.sequencer.metrics.full_replay_audit_ns is not None


def test_da_disk_persistence_and_missing_metric_none(tmp_path: Path) -> None:
    wl = generate_synthetic_workload(15, seed=42, num_accounts=10)
    rollup = Layer2Rollup(
        wl.initial_state, batch_capacity=10, compression_level=6,
        da_storage_dir=tmp_path, persist_da_to_disk=True,
    )
    rollup.submit_transactions(wl.transactions)
    rollup.execute_and_settle_all(flush_final=True)
    assert len(list(tmp_path.glob("*.bin"))) == 2

    # Unmeasured audit metric stays None, never 0
    m = Layer2RunMetrics()
    assert m.to_dict()["full_replay_audit_ms"] is None

    # Config & deterministic ranking helper
    cfg = FixedBatchConfig(batch_capacity=100, compression_level=6, max_batch_wait_ms=50.0)
    assert cfg.batch_capacity == 100
    ranked = rank_measured_batch_configs([{"cap": 50, "tps": 100.0}, {"cap": 100, "tps": 200.0}, {"cap": 250, "tps": None}], metric="tps")
    assert ranked[0]["cap"] == 100

    # Ensure invalid tx signature gets rejected in sequencer
    bad_wl = generate_synthetic_workload(20, seed=42, profile="invalid", num_accounts=10)
    r_bad = Layer2Rollup(bad_wl.initial_state, batch_capacity=10, compression_level=6)
    r_bad.submit_transactions(bad_wl.transactions)
    s_bad = r_bad.execute_and_settle_all(flush_final=True)
    assert s_bad["rejected_tx"] > 0
    assert r_bad.sequencer.state.verify_supply_conservation()
    assert GENESIS_BATCH_COMMITMENT == "0" * 64
    assert isinstance(r_bad.batches[0], RollupBatch)
    assert bad_wl.transactions[0].status in (TransactionStatus.COMMITTED, TransactionStatus.VALIDATED, TransactionStatus.PENDING, TransactionStatus.REJECTED)
    assert isinstance(LocalDataAvailabilityStore(storage_dir=tmp_path), LocalDataAvailabilityStore)
