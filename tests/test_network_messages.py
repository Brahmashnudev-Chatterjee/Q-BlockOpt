"""Tests for network message integrity, deduplication, and bounded queue behavior."""

from __future__ import annotations

from network.deduplication import DeduplicationRegistry
from network.message import MessageType, NetworkMessage, compute_payload_digest
from network.message_queue import BoundedMessageQueue


def test_message_integrity_dedup_and_bounded_queue() -> None:
    h = compute_payload_digest("blk-1")
    msg = NetworkMessage(
        message_id="m1", message_type=MessageType.BLOCK_PAYLOAD,
        origin_node=0, sender_node=0, destination_node=1,
        payload_id="blk-1", payload_hash=h, payload_size_bytes=1024,
    )
    assert msg.verify_integrity() is True
    assert msg.total_bytes == 1024 + 64
    hop = msg.clone_for_hop(1, 2)
    assert hop.hop_count == 1 and hop.payload_hash == h
    hop.is_corrupted = True
    assert hop.verify_integrity() is False

    reg = DeduplicationRegistry()
    assert reg.mark_seen("blk-1") is True
    assert reg.mark_seen("blk-1") is False
    assert reg.duplicates_suppressed == 1

    q = BoundedMessageQueue(max_capacity=2)
    assert q.enqueue(msg, 0.1) is True
    assert q.enqueue(msg, 0.2) is True
    assert q.enqueue(msg, 0.3) is False
    assert q.dropped_overflow_count == 1
    popped = q.dequeue(0.5)
    assert popped is not None and popped[1] == 0.4
