"""Simulated peer-to-peer blockchain node model."""

from __future__ import annotations

from dataclasses import dataclass, field

from network.congestion import CongestionMonitor
from network.deduplication import DeduplicationRegistry
from network.message_queue import BoundedMessageQueue


@dataclass
class NetworkPeer:
    """Single P2P node tracking peers, queues, dedup registry, and local stats."""

    node_id: int
    upload_mbps: float
    download_mbps: float
    queue_capacity: int = 500
    peers: list[int] = field(default_factory=list)
    is_available: bool = True
    in_queue: BoundedMessageQueue = field(init=False)
    out_queue: BoundedMessageQueue = field(init=False)
    dedup: DeduplicationRegistry = field(default_factory=DeduplicationRegistry)
    congestion: CongestionMonitor = field(default_factory=CongestionMonitor)
    bytes_sent: int = 0
    bytes_received: int = 0
    messages_sent: int = 0
    messages_received: int = 0
    forwarding_ops: int = 0
    payloads_delivered: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.in_queue = BoundedMessageQueue(max_capacity=self.queue_capacity)
        self.out_queue = BoundedMessageQueue(max_capacity=self.queue_capacity)
