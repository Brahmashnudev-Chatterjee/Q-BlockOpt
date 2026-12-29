"""State commitment records and continuity verification for simulated L1 settlement.

Important distinction:
    Commitment-only checks validate sequence order, parent commitment links,
    pre-state continuity, and payload/commitment hashes. They do NOT
    independently prove transaction execution correctness (unlike fraud proofs
    or validity proofs). Full execution correctness is audited separately via
    ``audit_batch_replay``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StateCommitmentRecord:
    """Immutable Layer 1 settlement commitment record for one accepted batch."""

    settlement_index: int
    batch_id: str
    sequence_number: int
    previous_batch_commitment: str
    batch_commitment: str
    pre_state_root: str
    post_state_root: str
    tx_count: int
    merkle_root: str
    uncompressed_size_bytes: int
    compressed_size_bytes: int
    settlement_submission_bytes: int
    l1_committed_wall_ns: int
    verification_scope: str = "COMMITMENT_ONLY"

    def to_dict(self) -> dict[str, Any]:
        return {
            "settlement_index": self.settlement_index,
            "batch_id": self.batch_id,
            "sequence_number": self.sequence_number,
            "previous_batch_commitment": self.previous_batch_commitment,
            "batch_commitment": self.batch_commitment,
            "pre_state_root": self.pre_state_root,
            "post_state_root": self.post_state_root,
            "tx_count": self.tx_count,
            "merkle_root": self.merkle_root,
            "uncompressed_size_bytes": self.uncompressed_size_bytes,
            "compressed_size_bytes": self.compressed_size_bytes,
            "settlement_submission_bytes": self.settlement_submission_bytes,
            "l1_committed_wall_ns": self.l1_committed_wall_ns,
            "verification_scope": self.verification_scope,
        }


def verify_commitment_continuity(
    previous_record: StateCommitmentRecord | None,
    genesis_state_root: str,
    genesis_batch_commitment: str,
    sequence_number: int,
    previous_batch_commitment: str,
    pre_state_root: str,
) -> tuple[bool, str]:
    """Verify sequential ordering, parent commitment link, and pre-state continuity."""
    expected_seq = 0 if previous_record is None else previous_record.sequence_number + 1
    expected_prev_commit = (
        genesis_batch_commitment if previous_record is None else previous_record.batch_commitment
    )
    expected_pre_state = (
        genesis_state_root if previous_record is None else previous_record.post_state_root
    )

    if sequence_number != expected_seq:
        return False, f"INVALID_BATCH_SEQUENCE_EXPECTED_{expected_seq}_GOT_{sequence_number}"
    if previous_batch_commitment != expected_prev_commit:
        return False, "PREVIOUS_BATCH_COMMITMENT_MISMATCH"
    if pre_state_root != expected_pre_state:
        return False, "PRE_STATE_ROOT_CONTINUITY_MISMATCH"
    return True, "OK"
