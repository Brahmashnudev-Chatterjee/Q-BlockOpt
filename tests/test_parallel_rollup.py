"""Integration tests verifying G2 == G2_G3 state parity and batch commitment integrity."""

from __future__ import annotations

from blockchain.transaction import Transaction
from experiments.workload_generator import generate_synthetic_workload
from layer2.rollup import Layer2Rollup
from parallel.config import ExecutionBackend, ParallelConfig, ParallelStrategy
from parallel.parallel_rollup import ParallelRollup


def _clone(txs: list[Transaction]) -> list[Transaction]:
    return [Transaction.from_dict(t.to_dict(include_timings=False)) for t in txs]


def test_g2_g3_matches_g2_state_and_commits_deterministically() -> None:
    wl = generate_synthetic_workload(100, seed=42, profile="uniform", num_accounts=30)
    g2 = Layer2Rollup(wl.initial_state, batch_capacity=50, compression_level=6)
    g2.submit_transactions(_clone(wl.transactions))
    g2.execute_and_settle_all(flush_final=True)

    p_cfg = ParallelConfig(workers=2, backend=ExecutionBackend.THREAD, strategy=ParallelStrategy.P3, chunk_size=25, window_size=50)
    g23 = ParallelRollup(wl.initial_state, batch_capacity=50, compression_level=6, parallel_config=p_cfg)
    g23.submit_transactions(_clone(wl.transactions))
    res = g23.execute_and_settle_all(flush_final=True)

    assert res["l1_settled_tx"] == 100
    assert g23.coordinator.finalize_state_root() == g2.sequencer.state.compute_state_root()
    assert g23.verify_integrity(run_audit=True) == (True, "OK")
