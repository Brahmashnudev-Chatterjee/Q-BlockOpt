"""Adversarial Phase 2 audit tests demonstrating commitment-only vs full replay."""

from __future__ import annotations

from experiments.workload_generator import generate_synthetic_workload
from layer2.rollup import Layer2Rollup


def test_adversarial_forged_post_state_root_commitment_vs_replay() -> None:
    """Prove commitment-only settlement cannot detect a re-sealed forged post-state root.

    Full replay auditing MUST detect the forged execution result.
    """
    wl = generate_synthetic_workload(20, seed=42, profile="uniform", num_accounts=10)
    rollup = Layer2Rollup(wl.initial_state, batch_capacity=20, compression_level=6)
    rollup.submit_transactions(wl.transactions)
    batch = rollup.sequencer.drain_and_flush(rollup.da_store, flush_final=True)[0]

    # Adversarially forge post_state_root AND re-seal commitment so all header/hash checks pass!
    genuine_post_root = batch.post_state_root
    batch.post_state_root = "deadbeef" * 8
    assert batch.post_state_root != genuine_post_root
    batch.seal()
    assert batch.verify_commitment() == (True, "OK")

    # Commitment-only L1 settlement ACCEPTS the internally consistent forged batch
    ok_settle, settle_reason, rec = rollup.settlement.submit_batch(batch, rollup.da_store)
    assert ok_settle is True and settle_reason == "OK" and rec is not None
    assert rec.verification_scope == "COMMITMENT_ONLY"

    # Full off-chain replay audit CATCHES the forged post-state root!
    ok_audit, audit_reason, _ = rollup.settlement.audit_full_replay([batch], rollup.da_store)
    assert ok_audit is False
    assert "AUDIT_POST_STATE_MISMATCH" in audit_reason
