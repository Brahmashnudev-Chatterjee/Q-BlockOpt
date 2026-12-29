"""Proposed immutable state delta produced by parallel/speculative execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StateDelta:
    """Proposed single-transaction state change returned to the authoritative coordinator."""

    tx_id: str
    canonical_index: int
    sender: str
    receiver: str
    sender_read_balance: int
    sender_read_nonce: int
    receiver_read_balance: int
    sender_balance_delta: int
    receiver_balance_delta: int
    new_sender_nonce: int
    fee_delta: int
    outcome: str               # "VALID" or "REJECTED"
    rejection_reason: str = "OK"
    execution_time_ns: int = 0
    worker_id: str = "main"
    is_self_transfer: bool = False
    touches_fee_collector_directly: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tx_id": self.tx_id,
            "canonical_index": self.canonical_index,
            "sender": self.sender,
            "receiver": self.receiver,
            "sender_balance_delta": self.sender_balance_delta,
            "receiver_balance_delta": self.receiver_balance_delta,
            "new_sender_nonce": self.new_sender_nonce,
            "fee_delta": self.fee_delta,
            "outcome": self.outcome,
            "rejection_reason": self.rejection_reason,
            "execution_time_ns": self.execution_time_ns,
            "worker_id": self.worker_id,
        }
