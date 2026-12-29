"""Transaction model with deterministic SHA-256 hashing and Ed25519 signatures.

All transfer amounts and fees use integer smallest-denomination units.
Floating-point representations are forbidden for value accounting.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from blockchain.account import (
    KeyPair,
    derive_address_from_public_key_bytes,
    is_valid_address,
    public_key_from_hex,
)


class TransactionStatus(str, Enum):
    """Lifecycle status of a blockchain transaction."""

    PENDING = "PENDING"
    VALIDATED = "VALIDATED"
    COMMITTED = "COMMITTED"
    REJECTED = "REJECTED"


def _is_strict_int(value: Any) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class Transaction:
    """Single account-based value transfer transaction for Q-BlockOpt."""

    tx_id: str
    sender: str
    receiver: str
    amount: int
    fee: int
    nonce: int
    arrival_sim_time: float = 0.0
    public_key_hex: str = ""
    signature: str = ""
    status: TransactionStatus = TransactionStatus.PENDING
    validation_result: str = "UNVALIDATED"
    arrival_wall_ns: int | None = None
    exec_start_ns: int | None = None
    exec_end_ns: int | None = None
    commit_ns: int | None = None

    def canonical_payload_dict(self) -> dict[str, Any]:
        """Return the canonical immutable fields covered by the transaction hash and signature."""
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "amount": self.amount,
            "fee": self.fee,
            "nonce": self.nonce,
            "arrival_sim_time": round(float(self.arrival_sim_time), 9),
        }

    def canonical_payload_bytes(self) -> bytes:
        """Serialize canonical transaction fields deterministically to UTF-8 JSON bytes."""
        return json.dumps(
            self.canonical_payload_dict(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    def compute_hash(self) -> str:
        """Compute the deterministic SHA-256 hex digest of the canonical transaction payload."""
        return hashlib.sha256(self.canonical_payload_bytes()).hexdigest()

    def sign(self, private_key: Ed25519PrivateKey) -> str:
        """Sign the transaction payload hash using Ed25519 and store the hex signature."""
        digest_bytes = bytes.fromhex(self.compute_hash())
        sig_bytes = private_key.sign(digest_bytes)
        self.signature = sig_bytes.hex()
        return self.signature

    def validate_fields(self) -> tuple[bool, str]:
        """Validate transaction field types, value bounds, addresses, and hash integrity."""
        if not isinstance(self.tx_id, str) or len(self.tx_id) != 64:
            return False, "INVALID_TX_ID"
        if not is_valid_address(self.sender):
            return False, "INVALID_SENDER_ADDRESS"
        if not is_valid_address(self.receiver):
            return False, "INVALID_RECEIVER_ADDRESS"
        if not _is_strict_int(self.amount):
            return False, "AMOUNT_NOT_INTEGER"
        if self.amount <= 0:
            return False, "NON_POSITIVE_AMOUNT"
        if not _is_strict_int(self.fee):
            return False, "FEE_NOT_INTEGER"
        if self.fee < 0:
            return False, "NEGATIVE_FEE"
        if not _is_strict_int(self.nonce):
            return False, "NONCE_NOT_INTEGER"
        if self.nonce < 0:
            return False, "NEGATIVE_NONCE"
        if isinstance(self.arrival_sim_time, bool) or not isinstance(
            self.arrival_sim_time, (int, float)
        ):
            return False, "INVALID_ARRIVAL_SIM_TIME"
        if self.arrival_sim_time < 0:
            return False, "NEGATIVE_ARRIVAL_SIM_TIME"
        expected_id = self.compute_hash()
        if self.tx_id != expected_id:
            return False, "TX_HASH_MISMATCH"
        return True, "OK"

    def verify_signature(self) -> bool:
        """Verify Ed25519 signature authenticity and public-key-to-sender address binding."""
        if not self.public_key_hex or not self.signature:
            return False
        try:
            pub_raw = bytes.fromhex(self.public_key_hex)
            if derive_address_from_public_key_bytes(pub_raw) != self.sender:
                return False
            pub_key = public_key_from_hex(self.public_key_hex)
            sig_bytes = bytes.fromhex(self.signature)
            if len(sig_bytes) != 64:
                return False
            digest_bytes = bytes.fromhex(self.compute_hash())
            pub_key.verify(sig_bytes, digest_bytes)
            return True
        except (ValueError, InvalidSignature, TypeError):
            return False

    def verify_integrity(self) -> tuple[bool, str]:
        """Verify both field/hash validity and Ed25519 signature authenticity."""
        fields_ok, reason = self.validate_fields()
        if not fields_ok:
            return False, reason
        if not self.verify_signature():
            return False, "INVALID_SIGNATURE"
        return True, "OK"

    def to_dict(self, include_timings: bool = True) -> dict[str, Any]:
        """Serialize transaction to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "tx_id": self.tx_id,
            "sender": self.sender,
            "receiver": self.receiver,
            "amount": self.amount,
            "fee": self.fee,
            "nonce": self.nonce,
            "arrival_sim_time": round(float(self.arrival_sim_time), 9),
            "public_key_hex": self.public_key_hex,
            "signature": self.signature,
            "status": self.status.value,
            "validation_result": self.validation_result,
        }
        if include_timings:
            data.update(
                {
                    "arrival_wall_ns": self.arrival_wall_ns,
                    "exec_start_ns": self.exec_start_ns,
                    "exec_end_ns": self.exec_end_ns,
                    "commit_ns": self.commit_ns,
                }
            )
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transaction:
        """Deserialize a Transaction instance from a dictionary."""
        status_raw = data.get("status", TransactionStatus.PENDING.value)
        return cls(
            tx_id=str(data["tx_id"]),
            sender=str(data["sender"]),
            receiver=str(data["receiver"]),
            amount=int(data["amount"]),
            fee=int(data["fee"]),
            nonce=int(data["nonce"]),
            arrival_sim_time=float(data.get("arrival_sim_time", 0.0)),
            public_key_hex=str(data.get("public_key_hex", "")),
            signature=str(data.get("signature", "")),
            status=TransactionStatus(status_raw),
            validation_result=str(data.get("validation_result", "UNVALIDATED")),
            arrival_wall_ns=data.get("arrival_wall_ns"),
            exec_start_ns=data.get("exec_start_ns"),
            exec_end_ns=data.get("exec_end_ns"),
            commit_ns=data.get("commit_ns"),
        )


def create_signed_transaction(
    sender_keypair: KeyPair,
    receiver: str,
    amount: int,
    fee: int,
    nonce: int,
    arrival_sim_time: float = 0.0,
) -> Transaction:
    """Create, hash, and Ed25519-sign a transaction using a test-only KeyPair."""
    tx = Transaction(
        tx_id="",
        sender=sender_keypair.address,
        receiver=receiver,
        amount=amount,
        fee=fee,
        nonce=nonce,
        arrival_sim_time=arrival_sim_time,
        public_key_hex=sender_keypair.public_key_hex,
    )
    tx.tx_id = tx.compute_hash()
    tx.sign(sender_keypair.private_key)
    return tx
