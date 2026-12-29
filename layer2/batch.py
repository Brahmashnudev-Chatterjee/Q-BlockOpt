"""Rollup batch structure with deterministic domain-separated SHA-256 commitments.

Scope note:
    Nondeterministic wall-clock profiling timestamps are excluded from the
    deterministic batch commitment hash so identical transaction sequences and
    state roots produce byte-for-byte identical commitments across runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any

from blockchain.block import EMPTY_MERKLE_ROOT, compute_merkle_root

GENESIS_BATCH_COMMITMENT = "0" * 64
BATCH_COMMITMENT_DOMAIN = "Q-BlockOpt-L2-BATCH-COMMITMENT-v1"


class BatchStatus(str, Enum):
    """Lifecycle status of a rollup-inspired transaction batch."""

    CREATED = "CREATED"
    SUBMITTED = "SUBMITTED"
    SETTLED = "SETTLED"
    REJECTED = "REJECTED"


@dataclass
class RollupBatch:
    """Single deterministic Layer 2 batch submitted to the simulated Layer 1 ledger."""

    batch_id: str
    sequence_number: int
    previous_batch_commitment: str
    tx_ids: list[str] = field(default_factory=list)
    tx_count: int = 0
    merkle_root: str = EMPTY_MERKLE_ROOT
    pre_state_root: str = ""
    post_state_root: str = ""
    uncompressed_data_hash: str = ""
    compressed_payload_hash: str = ""
    uncompressed_size_bytes: int = 0
    compressed_size_bytes: int = 0
    compression_algorithm: str = "zlib-6"
    batch_commitment: str = ""
    # Profiling / lifecycle wall-clock timestamps (excluded from deterministic commitment)
    created_wall_ns: int = 0
    l2_exec_completed_wall_ns: int = 0
    l1_submitted_wall_ns: int | None = None
    l1_committed_wall_ns: int | None = None
    batch_accumulation_ns: int = 0
    compression_time_ns: int = 0
    decompression_time_ns: int = 0
    status: BatchStatus = BatchStatus.CREATED

    def deterministic_commitment_payload(self) -> dict[str, Any]:
        """Return canonical deterministic fields covered by ``batch_commitment``."""
        return {
            "domain": BATCH_COMMITMENT_DOMAIN,
            "sequence_number": self.sequence_number,
            "previous_batch_commitment": self.previous_batch_commitment,
            "tx_count": self.tx_count,
            "merkle_root": self.merkle_root,
            "pre_state_root": self.pre_state_root,
            "post_state_root": self.post_state_root,
            "uncompressed_data_hash": self.uncompressed_data_hash,
            "compressed_payload_hash": self.compressed_payload_hash,
            "uncompressed_size_bytes": self.uncompressed_size_bytes,
            "compressed_size_bytes": self.compressed_size_bytes,
            "compression_algorithm": self.compression_algorithm,
        }

    def compute_commitment(self) -> str:
        """Compute deterministic domain-separated SHA-256 batch commitment hash."""
        payload = json.dumps(
            self.deterministic_commitment_payload(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def seal(self) -> str:
        """Seal ``tx_count``, ``merkle_root``, ``batch_commitment``, and ``batch_id``."""
        self.tx_count = len(self.tx_ids)
        self.merkle_root = compute_merkle_root(self.tx_ids)
        self.batch_commitment = self.compute_commitment()
        if not self.batch_id:
            self.batch_id = f"L2B-{self.sequence_number:06d}-{self.batch_commitment[:12]}"
        return self.batch_commitment

    def verify_commitment(self) -> tuple[bool, str]:
        """Verify tx count, Merkle root, and deterministic batch commitment hash."""
        if self.tx_count != len(self.tx_ids):
            return False, "TX_COUNT_MISMATCH"
        expected_merkle = compute_merkle_root(self.tx_ids)
        if self.merkle_root != expected_merkle:
            return False, "MERKLE_ROOT_MISMATCH"
        expected_commitment = self.compute_commitment()
        if self.batch_commitment != expected_commitment:
            return False, "BATCH_COMMITMENT_MISMATCH"
        return True, "OK"

    @property
    def compression_ratio(self) -> float:
        if self.compressed_size_bytes == 0:
            return 1.0
        return self.uncompressed_size_bytes / self.compressed_size_bytes

    @property
    def reduction_pct(self) -> float:
        if self.uncompressed_size_bytes == 0:
            return 0.0
        return (1.0 - (self.compressed_size_bytes / self.uncompressed_size_bytes)) * 100.0

    def settlement_submission_bytes(self) -> int:
        """Approximate Layer 1 calldata bytes (compact commitment header + compressed payload)."""
        header_bytes = len(
            json.dumps(
                self.deterministic_commitment_payload(),
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        return header_bytes + self.compressed_size_bytes

    def to_summary_dict(self) -> dict[str, Any]:
        """Return JSON/CSV-friendly batch metadata record."""
        return {
            "batch_id": self.batch_id,
            "sequence_number": self.sequence_number,
            "previous_batch_commitment": self.previous_batch_commitment,
            "batch_commitment": self.batch_commitment,
            "tx_count": self.tx_count,
            "merkle_root": self.merkle_root,
            "pre_state_root": self.pre_state_root,
            "post_state_root": self.post_state_root,
            "uncompressed_data_hash": self.uncompressed_data_hash,
            "compressed_payload_hash": self.compressed_payload_hash,
            "uncompressed_size_bytes": self.uncompressed_size_bytes,
            "compressed_size_bytes": self.compressed_size_bytes,
            "compression_algorithm": self.compression_algorithm,
            "compression_ratio": round(self.compression_ratio, 4),
            "reduction_pct": round(self.reduction_pct, 4),
            "settlement_submission_bytes": self.settlement_submission_bytes(),
            "batch_accumulation_ms": round(self.batch_accumulation_ns / 1e6, 6),
            "compression_time_us": round(self.compression_time_ns / 1e3, 3),
            "decompression_time_us": round(self.decompression_time_ns / 1e3, 3),
            "created_wall_ns": self.created_wall_ns,
            "l2_exec_completed_wall_ns": self.l2_exec_completed_wall_ns,
            "l1_submitted_wall_ns": self.l1_submitted_wall_ns,
            "l1_committed_wall_ns": self.l1_committed_wall_ns,
            "status": self.status.value,
        }
