"""Lossless canonical transaction payload compression using stdlib zlib.

Supports uncompressed mode (``algorithm="none"``) and zlib levels 1, 6, and 9.
All transaction signatures and reconstruction fields are preserved verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Any
import zlib

from blockchain.transaction import Transaction

SUPPORTED_LEVELS = (None, 0, 1, 6, 9)


def serialize_transactions_canonical(transactions: list[Transaction]) -> bytes:
    """Serialize ordered transactions canonically (preserving signatures & hashes).

    Uses identical JSON structure for G1 vs G2 data-size comparisons, excluding
    volatile profiling wall-clock timings.
    """
    payload = [tx.to_dict(include_timings=False) for tx in transactions]
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def deserialize_transactions_canonical(payload_bytes: bytes) -> list[Transaction]:
    """Reconstruct ordered Transaction objects from canonical serialized bytes."""
    raw_list = json.loads(payload_bytes.decode("utf-8"))
    if not isinstance(raw_list, list):
        raise ValueError("Canonical transaction payload must decode to a list.")
    return [Transaction.from_dict(item) for item in raw_list]


@dataclass(frozen=True)
class CompressionResult:
    """Measured lossless compression output and timing breakdown."""

    algorithm: str
    level: int | None
    original_bytes: bytes
    compressed_bytes: bytes
    original_size: int
    compressed_size: int
    original_hash: str
    compressed_hash: str
    compression_time_ns: int
    decompression_time_ns: int
    roundtrip_ok: bool

    @property
    def compression_ratio(self) -> float:
        """Ratio ``original_size / compressed_size`` (>= 1.0 indicates shrinkage)."""
        if self.compressed_size == 0:
            return 1.0
        return self.original_size / self.compressed_size

    @property
    def reduction_pct(self) -> float:
        """Percentage size reduction relative to original payload."""
        if self.original_size == 0:
            return 0.0
        return (1.0 - (self.compressed_size / self.original_size)) * 100.0

    def to_metrics_dict(self) -> dict[str, Any]:
        """Return JSON/CSV-friendly dictionary of compression metrics."""
        return {
            "algorithm": self.algorithm,
            "compression_level": -1 if self.level is None else self.level,
            "original_size_bytes": self.original_size,
            "compressed_size_bytes": self.compressed_size,
            "original_hash": self.original_hash,
            "compressed_hash": self.compressed_hash,
            "compression_ratio": round(self.compression_ratio, 4),
            "reduction_pct": round(self.reduction_pct, 4),
            "compression_time_us": round(self.compression_time_ns / 1e3, 3),
            "decompression_time_us": round(self.decompression_time_ns / 1e3, 3),
            "roundtrip_ok": self.roundtrip_ok,
        }


def compress_payload(
    raw_bytes: bytes,
    level: int | None = 6,
    verify_roundtrip: bool = True,
) -> CompressionResult:
    """Compress raw canonical bytes losslessly and optionally verify round-trip."""
    if level not in SUPPORTED_LEVELS:
        raise ValueError(f"Unsupported compression level {level!r}. Expected one of {SUPPORTED_LEVELS}.")

    original_hash = hashlib.sha256(raw_bytes).hexdigest()

    t0 = time.perf_counter_ns()
    if level is None or level == 0:
        compressed = raw_bytes
        algorithm = "none"
        eff_level: int | None = None
    else:
        compressed = zlib.compress(raw_bytes, level=level)
        algorithm = f"zlib-{level}"
        eff_level = level
    comp_ns = time.perf_counter_ns() - t0

    compressed_hash = hashlib.sha256(compressed).hexdigest()

    decomp_ns = 0
    roundtrip_ok = True
    if verify_roundtrip:
        t1 = time.perf_counter_ns()
        restored = compressed if eff_level is None else zlib.decompress(compressed)
        decomp_ns = time.perf_counter_ns() - t1
        roundtrip_ok = restored == raw_bytes

    return CompressionResult(
        algorithm=algorithm,
        level=eff_level,
        original_bytes=raw_bytes,
        compressed_bytes=compressed,
        original_size=len(raw_bytes),
        compressed_size=len(compressed),
        original_hash=original_hash,
        compressed_hash=compressed_hash,
        compression_time_ns=comp_ns,
        decompression_time_ns=decomp_ns,
        roundtrip_ok=roundtrip_ok,
    )


def decompress_payload(compressed_bytes: bytes, algorithm: str) -> bytes:
    """Decompress payload bytes according to ``algorithm`` tag."""
    if algorithm == "none":
        return compressed_bytes
    if algorithm.startswith("zlib"):
        return zlib.decompress(compressed_bytes)
    raise ValueError(f"Unsupported compression algorithm: {algorithm!r}")
