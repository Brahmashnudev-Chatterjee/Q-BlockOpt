"""Reference flooding protocol (N0) with standard duplicate suppression."""

from __future__ import annotations


def select_flooding_targets(
    peers: list[int],
    incoming_from: int | None,
) -> list[int]:
    """Forward newly seen messages to all eligible neighbours except the sender."""
    if incoming_from is None:
        return list(peers)
    return [pid for pid in peers if pid != incoming_from]
