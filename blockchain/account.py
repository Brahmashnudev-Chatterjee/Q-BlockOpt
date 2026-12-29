"""Account representation and deterministic TEST-ONLY Ed25519 key utilities.

WARNING:
    All key derivation helpers in this module exist strictly for reproducible
    academic simulations inside Q-BlockOpt. They are NOT suitable for
    production systems or real cryptographic asset custody.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

ADDRESS_PREFIX = "0x"
ADDRESS_HEX_LENGTH = 40
TEST_KEY_DOMAIN = "Q-BlockOpt-TEST-ONLY-ED25519-v1"
FEE_COLLECTOR_INDEX = -1


def derive_address_from_public_key_bytes(public_key_bytes: bytes) -> str:
    """Derive a deterministic 20-byte hex account address from raw Ed25519 public key bytes."""
    if not isinstance(public_key_bytes, (bytes, bytearray)) or len(public_key_bytes) != 32:
        raise ValueError("Ed25519 public key bytes must be exactly 32 bytes long.")
    digest = hashlib.sha256(public_key_bytes).hexdigest()
    return f"{ADDRESS_PREFIX}{digest[:ADDRESS_HEX_LENGTH]}"


def derive_address_from_public_key(public_key: Ed25519PublicKey) -> str:
    """Derive a deterministic account address from an Ed25519PublicKey object."""
    raw = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return derive_address_from_public_key_bytes(raw)


def public_key_to_hex(public_key: Ed25519PublicKey) -> str:
    """Serialize an Ed25519 public key to its raw 64-character hex representation."""
    return public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()


def public_key_from_hex(public_key_hex: str) -> Ed25519PublicKey:
    """Deserialize an Ed25519 public key from raw hex bytes."""
    raw = bytes.fromhex(public_key_hex)
    if len(raw) != 32:
        raise ValueError("Ed25519 public key hex must decode to 32 bytes.")
    return Ed25519PublicKey.from_public_bytes(raw)


def is_valid_address(address: str) -> bool:
    """Validate Q-BlockOpt account address format (``0x`` + 40 lowercase hex chars)."""
    if not isinstance(address, str):
        return False
    if not address.startswith(ADDRESS_PREFIX) or len(address) != len(ADDRESS_PREFIX) + ADDRESS_HEX_LENGTH:
        return False
    hex_part = address[len(ADDRESS_PREFIX):]
    try:
        int(hex_part, 16)
    except ValueError:
        return False
    return hex_part == hex_part.lower()


@dataclass(frozen=True)
class KeyPair:
    """Test-only Ed25519 key pair paired with its derived account address."""

    address: str
    private_key: Ed25519PrivateKey
    public_key: Ed25519PublicKey
    public_key_hex: str
    is_test_only: bool = True


def derive_test_keypair(seed: int, index: int, label: str = "account") -> KeyPair:
    """Deterministically generate a TEST-ONLY Ed25519 key pair for benchmarks.

    NOT SUITABLE FOR PRODUCTION. Uses SHA-256 over a domain tag, seed, label,
    and account index as the 32-byte Ed25519 private key seed.
    """
    material = f"{TEST_KEY_DOMAIN}:{seed}:{label}:{index}".encode("utf-8")
    private_bytes = hashlib.sha256(material).digest()
    private_key = Ed25519PrivateKey.from_private_bytes(private_bytes)
    public_key = private_key.public_key()
    pub_hex = public_key_to_hex(public_key)
    address = derive_address_from_public_key(public_key)
    return KeyPair(
        address=address,
        private_key=private_key,
        public_key=public_key,
        public_key_hex=pub_hex,
        is_test_only=True,
    )


def derive_fee_collector_keypair(seed: int = 0) -> KeyPair:
    """Derive the deterministic designated fee-collector account for supply conservation."""
    return derive_test_keypair(seed=seed, index=FEE_COLLECTOR_INDEX, label="fee_collector")


def _validate_non_negative_int(value: int, field_name: str) -> int:
    """Reject booleans, floats, and negative values for integer accounting fields."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int (not {type(value).__name__}).")
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative, got {value}.")
    return value


@dataclass
class Account:
    """Mutable account entry stored in blockchain state.

    Balances use smallest-denomination integer units (never floating point).
    """

    address: str
    balance: int = 0
    nonce: int = 0
    public_key_hex: str = ""

    def __post_init__(self) -> None:
        if not is_valid_address(self.address):
            raise ValueError(f"Invalid account address: {self.address!r}")
        _validate_non_negative_int(self.balance, "balance")
        _validate_non_negative_int(self.nonce, "nonce")

    def to_dict(self) -> dict[str, object]:
        """Serialize account fields into a JSON-compatible dictionary."""
        return {
            "address": self.address,
            "balance": self.balance,
            "nonce": self.nonce,
            "public_key_hex": self.public_key_hex,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Account:
        """Reconstruct an Account instance from a dictionary."""
        return cls(
            address=str(data["address"]),
            balance=int(data["balance"]),  # type: ignore[arg-type]
            nonce=int(data["nonce"]),  # type: ignore[arg-type]
            public_key_hex=str(data.get("public_key_hex", "")),
        )
