"""Explicit transaction read/write-set extraction for conflict detection.

Shared fee collector policy:
    Ordinary transactions defer their fee credit to a deterministic commutative
    fee-delta reduction at the coordinator, avoiding a false serialisation
    bottleneck on the shared ``fee_collector`` account. Whenever a transaction
    directly spends from or sends to ``fee_collector`` itself, it sets
    ``touches_fee_collector_directly = True`` and introduces an explicit
    barrier on the fee collector state key.
"""

from __future__ import annotations

from dataclasses import dataclass

from blockchain.transaction import Transaction


@dataclass(frozen=True)
class ReadWriteSet:
    """Immutable read and write state keys accessed by one transaction."""

    tx_id: str
    canonical_index: int
    reads: frozenset[str]
    writes: frozenset[str]
    touches_fee_collector_directly: bool = False
    is_self_transfer: bool = False


def balance_key(address: str) -> str:
    return f"bal:{address}"


def nonce_key(address: str) -> str:
    return f"nonce:{address}"


def replay_key(tx_id: str) -> str:
    return f"replay:{tx_id}"


def extract_read_write_set(
    tx: Transaction,
    canonical_index: int,
    fee_collector_address: str,
) -> ReadWriteSet:
    """Extract deterministic read/write state keys for one account-based transaction."""
    s_bal = balance_key(tx.sender)
    s_nonce = nonce_key(tx.sender)
    r_bal = balance_key(tx.receiver)
    rep = replay_key(tx.tx_id)

    touches_fc = (tx.sender == fee_collector_address) or (tx.receiver == fee_collector_address)
    is_self = tx.sender == tx.receiver

    reads = {s_bal, s_nonce, r_bal, rep}
    writes = {s_bal, s_nonce, r_bal, rep}

    # Explicit barrier key if this transaction reads/modifies the fee collector directly
    if touches_fc:
        fc_bal = balance_key(fee_collector_address)
        reads.add(fc_bal)
        writes.add(fc_bal)

    return ReadWriteSet(
        tx_id=tx.tx_id,
        canonical_index=canonical_index,
        reads=frozenset(reads),
        writes=frozenset(writes),
        touches_fee_collector_directly=touches_fc,
        is_self_transfer=is_self,
    )
