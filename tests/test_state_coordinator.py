"""Tests for DeterministicStateCoordinator, stale deltas, and shared fee collector."""

from __future__ import annotations

from blockchain.account import derive_fee_collector_keypair, derive_test_keypair
from blockchain.blockchain import Blockchain
from blockchain.state import AccountState
from blockchain.transaction import Transaction, create_signed_transaction
from experiments.workload_generator import generate_synthetic_workload
from parallel.config import ExecutionBackend, ParallelConfig, ParallelStrategy
from parallel.executor import execute_stage_deltas
from parallel.parallel_blockchain import ParallelBlockchain
from parallel.state_coordinator import DeterministicStateCoordinator


def test_coordinator_random_completion_order_and_stale_delta_reexec() -> None:
    wl = generate_synthetic_workload(30, seed=42, num_accounts=15)
    tmap = {i: t for i, t in enumerate(wl.transactions)}
    c1 = DeterministicStateCoordinator(wl.initial_state)
    c2 = DeterministicStateCoordinator(wl.initial_state)

    d1, _, _ = execute_stage_deltas(list(tmap.keys()), tmap, c1.read_snapshot_for_indices(list(tmap.keys()), tmap), set(), c1.state.fee_collector_address)
    c1.commit_deltas(d1, tmap, defer_fees=True)
    c2.commit_deltas(list(reversed(d1)), tmap, defer_fees=True)
    assert c1.finalize_state_root() == c2.finalize_state_root()
    assert c1.state.verify_supply_conservation()

    # Stale delta test
    c3 = DeterministicStateCoordinator(wl.initial_state)
    t0 = {0: wl.transactions[0]}
    stale_snap = c3.read_snapshot_for_indices([0], t0)
    c3.state.get_account(wl.transactions[0].sender).balance -= 1  # type: ignore[union-attr]
    ds, _, _ = execute_stage_deltas([0], t0, stale_snap, set(), c3.state.fee_collector_address)
    c3.commit_deltas(ds, t0)
    assert c3.stale_delta_rejections == 1 and c3.reexecution_count == 1


def test_fee_collector_as_sender_and_receiver_parity_with_g1() -> None:
    fc = derive_fee_collector_keypair(seed=0)
    u = derive_test_keypair(seed=42, index=0)
    st = AccountState(fee_collector_address=fc.address)
    st.create_account(u.address, initial_balance=5_000, public_key_hex=u.public_key_hex)

    txs = [
        create_signed_transaction(u, fc.address, amount=200, fee=10, nonce=0),
        create_signed_transaction(fc, u.address, amount=50, fee=5, nonce=0),
    ]
    txs_copy = [Transaction.from_dict(t.to_dict(include_timings=False)) for t in txs]

    g1 = Blockchain(st, block_capacity=10)
    g1.submit_transactions(txs)
    g1.process_mempool(flush_final=True)

    g3 = ParallelBlockchain(st, block_capacity=10, parallel_config=ParallelConfig(workers=2, backend=ExecutionBackend.THREAD, strategy=ParallelStrategy.P3))
    g3.submit_transactions(txs_copy)
    g3.process_mempool(flush_final=True)

    assert g3.coordinator.finalize_state_root() == g1.state.compute_state_root()
    assert g3.state.verify_supply_conservation()
