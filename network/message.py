"""Network message model with canonical sizing, header overhead, and integrity hashes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib


class MessageType(str, Enum):
    """Supported blockchain P2P message types."""

    TX_ANNOUNCEMENT = "TX_ANNOUNCEMENT"
    TX_PAYLOAD = "TX_PAYLOAD"
    BLOCK_ANNOUNCEMENT = "BLOCK_ANNOUNCEMENT"
    BLOCK_PAYLOAD = "BLOCK_PAYLOAD"
    BATCH_ANNOUNCEMENT = "BATCH_ANNOUNCEMENT"
    BATCH_PAYLOAD = "BATCH_PAYLOAD"
    BATCH_COMMITMENT = "BATCH_COMMITMENT"
    PAYLOAD_REQUEST = "PAYLOAD_REQUEST"
    ACK = "ACK"
    RETRY_REQUEST = "RETRY_REQUEST"


@dataclass
class NetworkMessage:
    """Single network message tracking payload vs header overhead and delivery timestamps."""

    message_id: str
    message_type: MessageType
    origin_node: int
    sender_node: int
    destination_node: int | None
    payload_id: str
    payload_hash: str
    payload_size_bytes: int
    header_size_bytes: int = 64
    created_sim_time_s: float = 0.0
    transmitted_sim_time_s: float | None = None
    received_sim_time_s: float | None = None
    hop_count: int = 0
    retry_count: int = 0
    is_corrupted: bool = False
    batch_item_count: int = 1

    @property
    def total_bytes(self) -> int:
        return self.payload_size_bytes + self.header_size_bytes

    def verify_integrity(self) -> bool:
        """Verify message has not been flagged corrupted and has a valid 64-hex hash."""
        if self.is_corrupted:
            return False
        return isinstance(self.payload_hash, str) and len(self.payload_hash) == 64

    def clone_for_hop(
        self,
        new_sender: int,
        new_destination: int,
        hop_increment: int = 1,
        retry_count: int | None = None,
    ) -> NetworkMessage:
        """Create a lightweight forwarding message sharing payload hash/size (no heavy copy)."""
        return NetworkMessage(
            message_id=f"{self.message_id}:h{self.hop_count + hop_increment}:n{new_sender}->{new_destination}",
            message_type=self.message_type,
            origin_node=self.origin_node,
            sender_node=new_sender,
            destination_node=new_destination,
            payload_id=self.payload_id,
            payload_hash=self.payload_hash,
            payload_size_bytes=self.payload_size_bytes,
            header_size_bytes=self.header_size_bytes,
            created_sim_time_s=self.created_sim_time_s,
            hop_count=self.hop_count + hop_increment,
            retry_count=self.retry_count if retry_count is None else retry_count,
            is_corrupted=self.is_corrupted,
            batch_item_count=self.batch_item_count,
        )


def compute_payload_digest(identifier: str) -> str:
    """Deterministic SHA-256 hash helper for lightweight simulation payloads."""
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()
