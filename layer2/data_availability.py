"""Local data availability emulation for Layer 2 batch payloads.

Disclaimer:
    This module emulates local persistence and integrity verification of
    complete batch payloads. It is NOT a decentralised data availability
    protocol or data availability sampling (DAS) network.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from blockchain.transaction import Transaction
from layer2.batch import RollupBatch
from layer2.compression import decompress_payload, deserialize_transactions_canonical


class LocalDataAvailabilityStore:
    """In-memory and optional disk-backed store for compressed Layer 2 batch payloads."""

    def __init__(self, storage_dir: Path | None = None, persist_to_disk: bool = False) -> None:
        self.storage_dir: Path | None = storage_dir
        self.persist_to_disk: bool = bool(persist_to_disk and storage_dir is not None)
        if self.persist_to_disk and self.storage_dir is not None:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._memory_store: dict[str, tuple[bytes, str]] = {}
        self.total_stored_bytes: int = 0

    def _file_path(self, batch_id: str) -> Path:
        assert self.storage_dir is not None
        return self.storage_dir / f"{batch_id}.bin"

    def store_payload(self, batch: RollupBatch, compressed_payload: bytes) -> int:
        """Store compressed payload bytes indexed by ``batch.batch_id``."""
        size = len(compressed_payload)
        self._memory_store[batch.batch_id] = (bytes(compressed_payload), batch.compression_algorithm)
        self.total_stored_bytes += size
        if self.persist_to_disk:
            self._file_path(batch.batch_id).write_bytes(compressed_payload)
        return size

    def has_payload(self, batch_id: str) -> bool:
        """Return True if payload exists in memory or on disk."""
        if batch_id in self._memory_store:
            return True
        if self.persist_to_disk:
            return self._file_path(batch_id).exists()
        return False

    def delete_payload(self, batch_id: str) -> bool:
        """Delete a stored payload (used for missing-payload fault-injection tests)."""
        removed = False
        if batch_id in self._memory_store:
            payload, _ = self._memory_store.pop(batch_id)
            self.total_stored_bytes = max(0, self.total_stored_bytes - len(payload))
            removed = True
        if self.persist_to_disk and self._file_path(batch_id).exists():
            self._file_path(batch_id).unlink()
            removed = True
        return removed

    def corrupt_payload(self, batch_id: str) -> bool:
        """Flip one byte in a stored payload (used for corruption fault tests)."""
        if batch_id not in self._memory_store:
            return False
        raw, algo = self._memory_store[batch_id]
        if not raw:
            return False
        buf = bytearray(raw)
        buf[0] ^= 0xFF
        corrupted = bytes(buf)
        self._memory_store[batch_id] = (corrupted, algo)
        if self.persist_to_disk:
            self._file_path(batch_id).write_bytes(corrupted)
        return True

    def retrieve_raw(self, batch_id: str, fallback_algorithm: str = "zlib-6") -> tuple[bytes, str] | None:
        """Retrieve compressed payload bytes and algorithm tag if available."""
        if batch_id in self._memory_store:
            return self._memory_store[batch_id]
        if self.persist_to_disk:
            fp = self._file_path(batch_id)
            if fp.exists():
                return fp.read_bytes(), fallback_algorithm
        return None

    def verify_and_reconstruct(self, batch: RollupBatch) -> tuple[bool, str, list[Transaction] | None]:
        """Verify payload availability, hashes, lossless decompression, and tx IDs."""
        entry = self.retrieve_raw(batch.batch_id, fallback_algorithm=batch.compression_algorithm)
        if entry is None:
            return False, "MISSING_PAYLOAD", None
        compressed_bytes, algorithm = entry

        actual_comp_hash = hashlib.sha256(compressed_bytes).hexdigest()
        if actual_comp_hash != batch.compressed_payload_hash:
            return False, "CORRUPTED_COMPRESSED_PAYLOAD", None

        try:
            raw_bytes = decompress_payload(compressed_bytes, algorithm)
        except Exception:
            return False, "DECOMPRESSION_FAILED", None

        actual_raw_hash = hashlib.sha256(raw_bytes).hexdigest()
        if actual_raw_hash != batch.uncompressed_data_hash:
            return False, "CORRUPTED_UNCOMPRESSED_PAYLOAD", None

        try:
            txs = deserialize_transactions_canonical(raw_bytes)
        except Exception:
            return False, "DESERIALIZATION_FAILED", None

        if [tx.tx_id for tx in txs] != batch.tx_ids:
            return False, "PAYLOAD_TX_ID_MISMATCH", None

        return True, "OK", txs
