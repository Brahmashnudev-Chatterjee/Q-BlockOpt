"""Per-node seen-message registry for duplicate suppression and loop prevention."""

from __future__ import annotations


class DeduplicationRegistry:
    """Tracks payload identifiers already received/accepted by a peer node."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self.duplicates_suppressed: int = 0

    def has_seen(self, payload_id: str) -> bool:
        return payload_id in self._seen

    def mark_seen(self, payload_id: str) -> bool:
        """Mark ``payload_id`` as seen. Returns True if novel, False if duplicate."""
        if payload_id in self._seen:
            self.duplicates_suppressed += 1
            return False
        self._seen.add(payload_id)
        return True

    @property
    def seen_count(self) -> int:
        return len(self._seen)
