"""Read-after-write, write-after-read, write-after-write, and fee-barrier detection."""

from __future__ import annotations

from parallel.read_write_sets import ReadWriteSet


def detect_conflict(earlier: ReadWriteSet, later: ReadWriteSet) -> str | None:
    """Return conflict class between an earlier canonical tx and a later tx.

    Read-read accesses are explicitly independent and return ``None``.
    """
    if earlier.touches_fee_collector_directly or later.touches_fee_collector_directly:
        # Preserve exact barrier ordering around any tx directly touching the fee collector
        if earlier.touches_fee_collector_directly and later.touches_fee_collector_directly:
            return "FEE_BARRIER"
        if later.touches_fee_collector_directly:
            return "FEE_BARRIER"
        if earlier.touches_fee_collector_directly:
            return "FEE_BARRIER"

    if earlier.writes & later.writes:
        return "WAW"
    if earlier.writes & later.reads:
        return "RAW"
    if earlier.reads & later.writes:
        return "WAR"
    return None
