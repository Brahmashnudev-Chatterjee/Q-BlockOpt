"""Comprehensive unit and integration tests for Q-BlockOpt Phase 1 blockchain core."""

from __future__ import annotations

import pytest

from blockchain.account import (
    Account,
    derive_address_from_public_key,
    derive_fee_collector_keypair,
    derive_test_keypair,
    is_valid_address,
)
from blockchain.block import (
    EMPTY_MERKLE_ROOT,
    GENESIS_PREVIOUS_HASH,
    Block,
    compute_merkle_root,
    create_genesis_block,
    generate_merkle_proof,
    verify_merkle_proof,
)
from blockchain.blockchain import Blockchain
from blockchain.mempool import Mempool
from blockchain.state import AccountState
from blockchain.transaction import Transaction, TransactionStatus, create_signed_transaction


def _make_state(seed: int = 42, n: int = 5, balance: int = 10_000):
    kps = [derive_test_keypair(seed=seed, index=i) for i in range(n)]
    collector = derive_fee_collector_keypair(seed=0)
    state = AccountState(fee_collector_address=collector.address)
    for kp in kps:
        state.create_account(kp.address, initial_balance=balance, public_key_hex=kp.public_key_hex)
    return kps, state


def test_account_creation_and_address_validation() -> None:
    kp0 = derive_test_keypair(seed=42, index=0)
    kp0_repeat = derive_test_keypair(seed=42, index=0)
    assert kp0.address == kp0_repeat.address
    assert kp0.address == derive_address_from_public_key(kp0.public_key)
    assert is_valid_address(kp0.address)
    assert not is_valid_address("0xINVALID")
    assert not is_valid_address(kp0.address.upper())

    with pytest.raises(TypeError):
        Account(address=kp0.address, balance=10.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Account(address=kp0.address, balance=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Account(address=kp0.address, balance=-1)


def test_transaction_creation_hash_and_ed25519_signatures() -> None:
    kps, _ = _make_state()
    tx1 = create_signed_transaction(kps[0], kps[1].address, amount=100, fee=10, nonce=0, arrival_sim_time=0.5)
    tx2 = create_signed_transaction(kps[0], kps[1].address, amount=100, fee=10, nonce=0, arrival_sim_time=0.5)
    assert tx1.tx_id == tx2.tx_id
    assert tx1.signature == tx2.signature
    assert tx1.verify_integrity() == (True, "OK")

    # Tampered signature fails verification
    bad_sig = bytearray(bytes.fromhex(tx1.signature))
    bad_sig[0] ^= 0xAA
    tx1.signature = bytes(bad_sig).hex()
    assert not tx1.verify_signature()
    assert tx1.verify_integrity() == (False, "INVALID_SIGNATURE")

    # Tampered amount fails hash integrity
    tx_amt = create_signed_transaction(kps[0], kps[1].address, amount=50, fee=5, nonce=0)
    tx_amt.amount = 999
    assert tx_amt.validate_fields() == (False, "TX_HASH_MISMATCH")

    # Serialization round-trip
    restored = Transaction.from_dict(tx2.to_dict())
    assert restored.tx_id == tx2.tx_id
    assert restored.verify_integrity() == (True, "OK")


def test_negative_zero_and_float_amounts_rejected() -> None:
    kps, _ = _make_state()
    tx_zero = create_signed_transaction(kps[0], kps[1].address, amount=0, fee=1, nonce=0)
    assert tx_zero.validate_fields() == (False, "NON_POSITIVE_AMOUNT")

    tx_neg = create_signed_transaction(kps[0], kps[1].address, amount=-5, fee=1, nonce=0)
    assert tx_neg.validate_fields() == (False, "NON_POSITIVE_AMOUNT")

    tx_neg_fee = create_signed_transaction(kps[0], kps[1].address, amount=10, fee=-1, nonce=0)
    assert tx_neg_fee.validate_fields() == (False, "NEGATIVE_FEE")

    tx_float = Transaction(
        tx_id="0" * 64,
        sender=kps[0].address,
        receiver=kps[1].address,
        amount=10.5,  # type: ignore[arg-type]
        fee=1,
        nonce=0,
    )
    assert tx_float.validate_fields() == (False, "AMOUNT_NOT_INTEGER")


def test_state_atomic_updates_replay_and_supply_conservation() -> None:
    kps, state = _make_state(balance=500)
    initial_supply = state.total_supply()

    # Valid transaction
    tx_ok = create_signed_transaction(kps[0], kps[1].address, amount=200, fee=15, nonce=0)
    assert state.apply_transaction(tx_ok) == (True, "OK")
    assert state.get_balance(kps[0].address) == 285
    assert state.get_balance(kps[1].address) == 700
    assert state.get_balance(state.fee_collector_address) == 15
    assert state.get_nonce(kps[0].address) == 1
    assert state.verify_supply_conservation()
    assert state.total_supply() == initial_supply

    # Replay rejected atomically
    snap_before = state.compute_state_root()
    assert state.apply_transaction(tx_ok) == (False, "DUPLICATE_OR_REPLAY_TRANSACTION")
    assert state.compute_state_root() == snap_before

    # Insufficient balance rejected atomically
    tx_broke = create_signed_transaction(kps[0], kps[1].address, amount=1000, fee=10, nonce=1)
    ok, reason = state.apply_transaction(tx_broke)
    assert not ok and reason == "INSUFFICIENT_BALANCE"
    assert state.compute_state_root() == snap_before

    # Wrong nonce rejected atomically
    tx_nonce = create_signed_transaction(kps[0], kps[1].address, amount=10, fee=1, nonce=9)
    ok, reason = state.apply_transaction(tx_nonce)
    assert not ok and "INVALID_NONCE" in reason
    assert state.compute_state_root() == snap_before
    assert state.verify_supply_conservation()


def test_state_auto_creates_unknown_receiver_and_rejects_unknown_sender() -> None:
    kps, state = _make_state(balance=500)
    outsider = derive_test_keypair(seed=99, index=7)
    tx_unknown_sender = create_signed_transaction(outsider, kps[0].address, amount=10, fee=1, nonce=0)
    assert state.apply_transaction(tx_unknown_sender) == (False, "UNKNOWN_SENDER")

    tx_to_new = create_signed_transaction(kps[0], outsider.address, amount=50, fee=5, nonce=0)
    assert state.apply_transaction(tx_to_new) == (True, "OK")
    assert state.get_balance(outsider.address) == 50
    assert state.verify_supply_conservation()


def test_mempool_fifo_duplicate_and_capacity() -> None:
    kps, _ = _make_state()
    mp = Mempool(max_capacity=2)
    tx0 = create_signed_transaction(kps[0], kps[1].address, amount=10, fee=1, nonce=0)
    tx1 = create_signed_transaction(kps[0], kps[1].address, amount=11, fee=1, nonce=1)
    tx2 = create_signed_transaction(kps[0], kps[1].address, amount=12, fee=1, nonce=2)

    assert mp.add_transaction(tx0, enqueue_wall_ns=100) == (True, "OK")
    assert mp.add_transaction(tx0, enqueue_wall_ns=110) == (False, "DUPLICATE_IN_MEMPOOL")
    assert mp.add_transaction(tx1, enqueue_wall_ns=120) == (True, "OK")
    assert mp.add_transaction(tx2, enqueue_wall_ns=130) == (False, "MEMPOOL_FULL")
    assert mp.size == 2
    assert mp.max_observed_size == 2
    assert mp.total_rejected == 2

    popped0 = mp.pop_next(dequeue_wall_ns=200)
    assert popped0 is not None and popped0[0].tx_id == tx0.tx_id and popped0[1] == 100
    assert mp.remove(tx1.tx_id) is True
    assert mp.size == 0
    assert mp.pop_next() is None


def test_merkle_tree_empty_odd_even_and_proofs() -> None:
    assert compute_merkle_root([]) == EMPTY_MERKLE_ROOT
    ids_odd = ["a" * 64, "b" * 64, "c" * 64]
    root_odd = compute_merkle_root(ids_odd)
    # Odd leaves duplicate last leaf deterministically
    assert root_odd == compute_merkle_root(ids_odd + [ids_odd[-1]])

    for idx, tx_id in enumerate(ids_odd):
        proof = generate_merkle_proof(ids_odd, idx)
        assert verify_merkle_proof(tx_id, proof, root_odd)
    assert not verify_merkle_proof("f" * 64, generate_merkle_proof(ids_odd, 0), root_odd)


def test_genesis_block_and_tampering_detection() -> None:
    kps, state = _make_state()
    genesis = create_genesis_block(state_root=state.compute_state_root(), timestamp_ns=0)
    assert genesis.index == 0
    assert genesis.previous_hash == GENESIS_PREVIOUS_HASH
    assert genesis.verify_integrity(GENESIS_PREVIOUS_HASH) == (True, "OK")

    txs = [
        create_signed_transaction(kps[0], kps[1].address, amount=10, fee=1, nonce=0),
        create_signed_transaction(kps[1], kps[2].address, amount=15, fee=1, nonce=0),
    ]
    block = Block(
        index=1,
        previous_hash=genesis.block_hash,
        timestamp_ns=1000,
        transactions=txs,
        state_root=state.compute_state_root(),
    )
    block.seal()
    assert block.verify_integrity(genesis.block_hash) == (True, "OK")
    assert block.verify_inclusion(txs[0].tx_id)
    assert not block.verify_inclusion("0" * 64)

    # Tamper with tx inside block -> Merkle mismatch detected
    block.transactions[0].tx_id = "f" * 64
    ok, reason = block.verify_integrity(genesis.block_hash)
    assert not ok and reason == "MERKLE_ROOT_MISMATCH"


def test_blockchain_sequential_execution_replay_and_tamper_detection() -> None:
    kps, state = _make_state(balance=5_000)
    chain_a = Blockchain(initial_state=state, block_capacity=2)
    chain_b = Blockchain(initial_state=state, block_capacity=2)

    txs_a = [
        create_signed_transaction(kps[0], kps[1].address, amount=100, fee=5, nonce=0),
        create_signed_transaction(kps[1], kps[2].address, amount=50, fee=5, nonce=0),
        create_signed_transaction(kps[0], kps[3].address, amount=200, fee=5, nonce=1),
    ]
    txs_b = [Transaction.from_dict(tx.to_dict(include_timings=False)) for tx in txs_a]

    chain_a.submit_transactions(txs_a)
    summary_a = chain_a.process_mempool(flush_final=True)
    chain_b.submit_transactions(txs_b)
    chain_b.process_mempool(flush_final=True)

    assert summary_a["committed_total"] == 3
    assert summary_a["block_count"] == 2  # 2 txs + flushed final block of 1 tx
    assert chain_a.state.compute_state_root() == chain_b.state.compute_state_root()
    assert chain_a.verify_chain_integrity(verify_state_replay=True) == (True, "OK")
    assert chain_a.state.verify_supply_conservation()

    # Lookup APIs
    found_tx = chain_a.lookup_transaction(txs_a[0].tx_id)
    assert found_tx is not None and found_tx[0].index == 1
    found_blk = chain_a.lookup_block(chain_a.chain[1].block_hash)
    assert found_blk is not None and found_blk.index == 1

    # Tamper committed block link -> detected
    chain_a.chain[1].previous_hash = "deadbeef" * 8
    ok, reason = chain_a.verify_chain_integrity(verify_state_replay=False)
    assert not ok and "PREVIOUS_HASH_MISMATCH" in reason

    # Ensure invalid status check works
    assert txs_a[0].status == TransactionStatus.COMMITTED
