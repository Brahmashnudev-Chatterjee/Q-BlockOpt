"""Security, integrity, DA corruption, continuity, and audit tests for Layer 1 settlement."""

from __future__ import annotations

from experiments.workload_generator import generate_synthetic_workload
from layer2.batch import BatchStatus
from layer2.rollup import Layer2Rollup


def test_duplicate_batch_and_invalid_sequence_rejected() -> None:
    wl = generate_synthetic_workload(20, seed=42, num_accounts=10)
    r = Layer2Rollup(wl.initial_state, batch_capacity=10, compression_level=6)
    r.submit_transactions(wl.transactions)
    batches = r.sequencer.drain_and_flush(r.da_store, flush_final=True)
    assert len(batches) == 2

    # Skipping sequence 0 must fail
    ok_skip, reason_skip, _ = r.settlement.submit_batch(batches[1], r.da_store)
    assert not ok_skip and "INVALID_BATCH_SEQUENCE" in reason_skip

    # Valid sequence 0 succeeds
    ok0, _, _ = r.settlement.submit_batch(batches[0], r.da_store)
    assert ok0 is True

    # Re-submitting batch 0 fails as duplicate
    ok_dup, reason_dup, _ = r.settlement.submit_batch(batches[0], r.da_store)
    assert not ok_dup and reason_dup == "DUPLICATE_BATCH_SUBMISSION"


def test_corrupted_and_missing_payload_rejected() -> None:
    wl = generate_synthetic_workload(10, seed=42, num_accounts=10)
    r1 = Layer2Rollup(wl.initial_state, batch_capacity=10, compression_level=6)
    r1.submit_transactions(wl.transactions)
    b1 = r1.sequencer.drain_and_flush(r1.da_store, flush_final=True)[0]
    assert r1.da_store.corrupt_payload(b1.batch_id) is True
    ok_c, reason_c, _ = r1.settlement.submit_batch(b1, r1.da_store)
    assert not ok_c and reason_c == "CORRUPTED_COMPRESSED_PAYLOAD"

    wl2 = generate_synthetic_workload(10, seed=43, num_accounts=10)
    r2 = Layer2Rollup(wl2.initial_state, batch_capacity=10, compression_level=6)
    r2.submit_transactions(wl2.transactions)
    b2 = r2.sequencer.drain_and_flush(r2.da_store, flush_final=True)[0]
    assert r2.da_store.delete_payload(b2.batch_id) is True
    ok_m, reason_m, _ = r2.settlement.submit_batch(b2, r2.da_store)
    assert not ok_m and reason_m == "MISSING_PAYLOAD"


def test_incorrect_state_root_and_continuity_mismatch_rejected() -> None:
    wl = generate_synthetic_workload(20, seed=42, num_accounts=10)
    r = Layer2Rollup(wl.initial_state, batch_capacity=10, compression_level=6)
    r.submit_transactions(wl.transactions)
    b0, b1 = r.sequencer.drain_and_flush(r.da_store, flush_final=True)

    # Tampered post_state_root without re-sealing
    orig_post = b0.post_state_root
    b0.post_state_root = "f" * 64
    ok_bad, reason_bad, _ = r.settlement.submit_batch(b0, r.da_store)
    assert not ok_bad and reason_bad == "BATCH_COMMITMENT_MISMATCH"
    b0.post_state_root = orig_post
    b0.status = BatchStatus.CREATED
    assert r.settlement.submit_batch(b0, r.da_store)[0] is True

    # Re-seal b1 with broken pre_state_root continuity
    b1.pre_state_root = "a" * 64
    b1.seal()
    ok_cont, reason_cont, _ = r.settlement.submit_batch(b1, r.da_store)
    assert not ok_cont and reason_cont == "PRE_STATE_ROOT_CONTINUITY_MISMATCH"


def test_interrupted_settlement_is_atomic_and_retryable() -> None:
    wl = generate_synthetic_workload(10, seed=42, num_accounts=10)
    r = Layer2Rollup(wl.initial_state, batch_capacity=10, compression_level=6)
    r.submit_transactions(wl.transactions)
    b0 = r.sequencer.drain_and_flush(r.da_store, flush_final=True)[0]

    ok_int, reason_int, rec = r.settlement.submit_batch(b0, r.da_store, simulate_interruption=True)
    assert not ok_int and reason_int == "SETTLEMENT_INTERRUPTED" and rec is None
    assert r.settlement.settled_state_root == r.settlement.genesis_state_root
    assert len(r.settlement.records) == 0

    # Safe retry settles atomically
    ok_retry, _, rec_retry = r.settlement.submit_batch(b0, r.da_store, simulate_interruption=False)
    assert ok_retry and rec_retry is not None
    assert r.settlement.settled_state_root == b0.post_state_root
    assert r.settlement.verify_ledger_continuity() == (True, "OK")
    ok_aud, reason_aud, _ = r.settlement.audit_full_replay([b0], r.da_store)
    assert ok_aud and reason_aud == "OK"
