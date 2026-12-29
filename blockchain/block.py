"""Block data structure, deterministic Merkle tree, and integrity verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

from blockchain.transaction import Transaction

EMPTY_MERKLE_ROOT = hashlib.sha256(b"EMPTY_MERKLE_TREE").hexdigest()
GENESIS_PREVIOUS_HASH = "0" * 64


def _hash_leaf(tx_id: str) -> str:
    return hashlib.sha256(b"LEAF:" + tx_id.encode("utf-8")).hexdigest()


def _hash_node(left: str, right: str) -> str:
    return hashlib.sha256(f"NODE:{left}:{right}".encode("utf-8")).hexdigest()


def compute_merkle_root(tx_ids: list[str]) -> str:
    """Compute a deterministic domain-separated SHA-256 Merkle root.

    - Empty blocks return ``EMPTY_MERKLE_ROOT``.
    - Odd leaf counts duplicate the final element at that tree level.
    """
    if not tx_ids:
        return EMPTY_MERKLE_ROOT
    level = [_hash_leaf(tx_id) for tx_id in tx_ids]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[str] = []
        for idx in range(0, len(level), 2):
            next_level.append(_hash_node(level[idx], level[idx + 1]))
        level = next_level
    return level[0]


def generate_merkle_proof(tx_ids: list[str], target_index: int) -> list[dict[str, str]]:
    """Generate a Merkle inclusion proof for ``tx_ids[target_index]``."""
    if not tx_ids or target_index < 0 or target_index >= len(tx_ids):
        raise IndexError("target_index out of range for Merkle proof.")
    level = [_hash_leaf(tx_id) for tx_id in tx_ids]
    proof: list[dict[str, str]] = []
    idx = target_index
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        if idx % 2 == 0:
            proof.append({"position": "right", "hash": level[idx + 1]})
        else:
            proof.append({"position": "left", "hash": level[idx - 1]})
        level = [_hash_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
        idx //= 2
    return proof


def verify_merkle_proof(
    tx_id: str,
    proof: list[dict[str, str]],
    expected_root: str,
) -> bool:
    """Verify a Merkle inclusion proof against ``expected_root``."""
    current = _hash_leaf(tx_id)
    for step in proof:
        sibling = step.get("hash", "")
        position = step.get("position", "")
        if position == "right":
            current = _hash_node(current, sibling)
        elif position == "left":
            current = _hash_node(sibling, current)
        else:
            return False
    return current == expected_root


@dataclass
class Block:
    """Single sequential block committing ordered transactions and a state root."""

    index: int
    previous_hash: str
    timestamp_ns: int
    transactions: list[Transaction] = field(default_factory=list)
    tx_count: int = 0
    merkle_root: str = EMPTY_MERKLE_ROOT
    state_root: str = ""
    block_hash: str = ""
    creation_time_ns: int = 0
    commit_time_ns: int = 0

    def header_dict(self) -> dict[str, Any]:
        """Return canonical block header fields covered by ``block_hash``."""
        return {
            "index": self.index,
            "previous_hash": self.previous_hash,
            "timestamp_ns": self.timestamp_ns,
            "tx_count": self.tx_count,
            "merkle_root": self.merkle_root,
            "state_root": self.state_root,
        }

    def compute_block_hash(self) -> str:
        """Compute deterministic SHA-256 hash of the canonical block header."""
        payload = json.dumps(
            self.header_dict(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def seal(self) -> str:
        """Compute ``tx_count``, ``merkle_root``, and ``block_hash`` from block contents."""
        self.tx_count = len(self.transactions)
        self.merkle_root = compute_merkle_root([tx.tx_id for tx in self.transactions])
        self.block_hash = self.compute_block_hash()
        return self.block_hash

    def verify_inclusion(self, tx_id: str) -> bool:
        """Verify that ``tx_id`` is included in this block and matches ``merkle_root``."""
        tx_ids = [tx.tx_id for tx in self.transactions]
        if tx_id not in tx_ids:
            return False
        idx = tx_ids.index(tx_id)
        proof = generate_merkle_proof(tx_ids, idx)
        return verify_merkle_proof(tx_id, proof, self.merkle_root)

    def verify_integrity(
        self,
        expected_previous_hash: str | None = None,
    ) -> tuple[bool, str]:
        """Validate block links, transaction count, Merkle root, and block hash."""
        if expected_previous_hash is not None and self.previous_hash != expected_previous_hash:
            return False, "PREVIOUS_HASH_MISMATCH"
        if self.tx_count != len(self.transactions):
            return False, "TX_COUNT_MISMATCH"
        expected_merkle = compute_merkle_root([tx.tx_id for tx in self.transactions])
        if self.merkle_root != expected_merkle:
            return False, "MERKLE_ROOT_MISMATCH"
        expected_hash = self.compute_block_hash()
        if self.block_hash != expected_hash:
            return False, "BLOCK_HASH_MISMATCH"
        return True, "OK"

    def to_summary_dict(self) -> dict[str, Any]:
        """Return compact metadata summary suitable for CSV export and explorers."""
        return {
            "block_index": self.index,
            "previous_hash": self.previous_hash,
            "block_hash": self.block_hash,
            "timestamp_ns": self.timestamp_ns,
            "tx_count": self.tx_count,
            "merkle_root": self.merkle_root,
            "state_root": self.state_root,
            "creation_time_ns": self.creation_time_ns,
            "commit_time_ns": self.commit_time_ns,
        }


def create_genesis_block(state_root: str, timestamp_ns: int = 0) -> Block:
    """Create the deterministic genesis block (index 0)."""
    block = Block(
        index=0,
        previous_hash=GENESIS_PREVIOUS_HASH,
        timestamp_ns=timestamp_ns,
        transactions=[],
        state_root=state_root,
    )
    block.seal()
    return block
