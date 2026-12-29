"""Integration tests verifying G1 == G3 state parity across P0–P3 strategies."""

from __future__ import annotations

import pytest

from blockchain.blockchain import Blockchain
from blockchain.transaction import Transaction
from experiments.workload_generator import generate_synthetic_workload
from parallel.config import ExecutionBackend, ParallelConfig, ParallelStrategy
from parallel.parallel_blockchain import ParallelBlockchain


def _clone(txs: list[Transaction]) -> list[Transaction]:
    return [Transaction.from_dict(t.to_dict(include_timings=False)) for t in txs]


@pytest.mark.parametrize("strategy", (ParallelStrategy.P0, ParallelStrategy.P1, ParallelStrategy.P2, ParallelStrategy.P3))
def test_g3_matches_g1_state_exactly(strategy: ParallelStrategy) -> None:
    wl = generate_synthetic_workload(120, seed=42, profile="hotspot", num_accounts=35)
    g1 = Blockchain(wl.initial_state, block_capacity=50)
    g1.submit_transactions(_clone(wl.transactions))
    g1.process_mempool(flush_final=True)

    p_cfg = ParallelConfig(workers=2, backend=ExecutionBackend.THREAD, strategy=strategy, chunk_size=32, window_size=40)
    g3 = ParallelBlockchain(wl.initial_state, block_capacity=50, parallel_config=p_cfg)
    g3.submit_transactions(_clone(wl.transactions))
    g3.process_mempool(flush_final=True)

    assert g3.committed_count == g1.committed_count == 120
    assert g3.coordinator.finalize_state_root() == g1.state.compute_state_root()
    assert g3.verify_chain_integrity() == (True, "OK")
