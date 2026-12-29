"""Structured Layer 2 metrics helper enforcing None/null for unmeasured fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Layer2RunMetrics:
    """Accumulator for G2 timings and sizes (unmeasured metrics remain None)."""

    submitted_tx: int = 0
    valid_tx: int = 0
    rejected_tx: int = 0
    l2_executed_tx: int = 0
    l1_settled_tx: int = 0
    l1_batch_submissions: int = 0
    l1_settlement_records: int = 0
    total_sig_verify_ns: int = 0
    total_validation_ns: int = 0
    total_execution_ns: int = 0
    total_batch_create_ns: int = 0
    total_merkle_ns: int = 0
    total_compression_ns: int = 0
    total_decompression_ns: int = 0
    total_commitment_ns: int = 0
    total_settlement_verify_ns: int = 0
    total_settlement_commit_ns: int = 0
    full_replay_audit_ns: int | None = None
    total_uncompressed_bytes: int = 0
    total_compressed_bytes: int = 0
    total_l1_submitted_bytes: int = 0
    total_retained_da_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Export metrics with missing/unmeasured values preserved as None."""
        return {
            "submitted_tx": self.submitted_tx,
            "valid_tx": self.valid_tx,
            "rejected_tx": self.rejected_tx,
            "l2_executed_tx": self.l2_executed_tx,
            "l1_settled_tx": self.l1_settled_tx,
            "l1_batch_submissions": self.l1_batch_submissions,
            "l1_settlement_records": self.l1_settlement_records,
            "total_sig_verify_ms": round(self.total_sig_verify_ns / 1e6, 3),
            "total_validation_ms": round(self.total_validation_ns / 1e6, 3),
            "total_execution_ms": round(self.total_execution_ns / 1e6, 3),
            "total_batch_create_ms": round(self.total_batch_create_ns / 1e6, 3),
            "total_merkle_ms": round(self.total_merkle_ns / 1e6, 3),
            "total_compression_ms": round(self.total_compression_ns / 1e6, 3),
            "total_decompression_ms": round(self.total_decompression_ns / 1e6, 3),
            "total_commitment_ms": round(self.total_commitment_ns / 1e6, 3),
            "total_settlement_verify_ms": round(self.total_settlement_verify_ns / 1e6, 3),
            "total_settlement_commit_ms": round(self.total_settlement_commit_ns / 1e6, 3),
            "full_replay_audit_ms": (
                round(self.full_replay_audit_ns / 1e6, 3)
                if self.full_replay_audit_ns is not None
                else None
            ),
            "total_uncompressed_bytes": self.total_uncompressed_bytes,
            "total_compressed_bytes": self.total_compressed_bytes,
            "total_l1_submitted_bytes": self.total_l1_submitted_bytes,
            "total_retained_da_bytes": self.total_retained_da_bytes,
        }
