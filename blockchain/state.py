"""Account state management with atomic updates and currency supply conservation.

Transaction fee recipient policy:
    All transaction fees are credited to a dedicated deterministic
    ``fee_collector`` account initialised with balance 0. This ensures that
    total currency supply across all accounts (including ``fee_collector``)
    remains strictly conserved across every valid transaction execution.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from blockchain.account import (
    Account,
    derive_fee_collector_keypair,
    is_valid_address,
)
from blockchain.transaction import Transaction


class AccountState:
    """Deterministic integer-only account ledger and replay-protection store."""

    def __init__(self, fee_collector_address: str | None = None) -> None:
        self._accounts: dict[str, Account] = {}
        self._seen_tx_ids: set[str] = set()
        if fee_collector_address is None:
            fee_collector_address = derive_fee_collector_keypair(seed=0).address
        if not is_valid_address(fee_collector_address):
            raise ValueError(f"Invalid fee collector address: {fee_collector_address!r}")
        self.fee_collector_address: str = fee_collector_address
        self._accounts[fee_collector_address] = Account(
            address=fee_collector_address,
            balance=0,
            nonce=0,
        )
        self.initial_total_supply: int = 0

    def create_account(
        self,
        address: str,
        initial_balance: int = 0,
        nonce: int = 0,
        public_key_hex: str = "",
        allow_existing: bool = False,
    ) -> Account:
        """Create a new account in state and update expected initial supply."""
        if address in self._accounts:
            if allow_existing:
                return self._accounts[address]
            raise ValueError(f"Account already exists: {address}")
        account = Account(
            address=address,
            balance=initial_balance,
            nonce=nonce,
            public_key_hex=public_key_hex,
        )
        self._accounts[address] = account
        self.initial_total_supply += account.balance
        return account

    def get_account(self, address: str) -> Account | None:
        """Return the account object for an address, or None if absent."""
        return self._accounts.get(address)

    def has_account(self, address: str) -> bool:
        """Return True if the address exists in state."""
        return address in self._accounts

    def get_balance(self, address: str) -> int:
        """Return the integer balance for an address (0 if absent)."""
        acc = self._accounts.get(address)
        return acc.balance if acc is not None else 0

    def get_nonce(self, address: str) -> int:
        """Return the current expected nonce for an address (0 if absent)."""
        acc = self._accounts.get(address)
        return acc.nonce if acc is not None else 0

    def is_tx_seen(self, tx_id: str) -> bool:
        """Check whether a transaction ID has already been executed (replay protection)."""
        return tx_id in self._seen_tx_ids

    @property
    def account_count(self) -> int:
        """Total number of accounts tracked in state (including fee collector)."""
        return len(self._accounts)

    @property
    def seen_tx_count(self) -> int:
        """Total number of committed unique transaction IDs."""
        return len(self._seen_tx_ids)

    def list_accounts(self) -> list[Account]:
        """Return all accounts sorted deterministically by address."""
        return [self._accounts[addr] for addr in sorted(self._accounts.keys())]

    def validate_transaction_state(self, tx: Transaction) -> tuple[bool, str]:
        """Validate transaction against current state rules without mutating state."""
        if tx.tx_id in self._seen_tx_ids:
            return False, "DUPLICATE_OR_REPLAY_TRANSACTION"
        sender = self._accounts.get(tx.sender)
        if sender is None:
            return False, "UNKNOWN_SENDER"
        if tx.nonce != sender.nonce:
            return False, f"INVALID_NONCE_EXPECTED_{sender.nonce}_GOT_{tx.nonce}"
        total_debit = tx.amount + tx.fee
        if sender.balance < total_debit:
            return False, "INSUFFICIENT_BALANCE"
        return True, "OK"

    def apply_transaction(self, tx: Transaction) -> tuple[bool, str]:
        """Atomically validate and apply a single transaction to state.

        If any validation check fails, no account balance, nonce, or seen-set
        entry is modified.
        """
        ok, reason = self.validate_transaction_state(tx)
        if not ok:
            return False, reason

        sender = self._accounts[tx.sender]
        # Auto-create valid unknown receiver account with 0 balance.
        if tx.receiver not in self._accounts:
            self._accounts[tx.receiver] = Account(
                address=tx.receiver,
                balance=0,
                nonce=0,
            )
        receiver = self._accounts[tx.receiver]
        collector = self._accounts[self.fee_collector_address]

        total_debit = tx.amount + tx.fee
        sender.balance -= total_debit
        receiver.balance += tx.amount
        collector.balance += tx.fee
        sender.nonce += 1
        self._seen_tx_ids.add(tx.tx_id)
        return True, "OK"

    def total_supply(self) -> int:
        """Compute total integer currency units across all accounts (including fee collector)."""
        return sum(acc.balance for acc in self._accounts.values())

    def verify_supply_conservation(self) -> bool:
        """Return True iff total current supply equals initialised total supply."""
        return self.total_supply() == self.initial_total_supply

    def snapshot(self) -> dict[str, Any]:
        """Create a deterministic serialisable snapshot of full account state."""
        return {
            "fee_collector_address": self.fee_collector_address,
            "initial_total_supply": self.initial_total_supply,
            "accounts": [
                self._accounts[addr].to_dict() for addr in sorted(self._accounts.keys())
            ],
            "seen_tx_ids": sorted(self._seen_tx_ids),
        }

    @classmethod
    def from_snapshot(cls, snap: dict[str, Any]) -> AccountState:
        """Restore an AccountState instance from a snapshot produced by ``snapshot()``."""
        state = cls(fee_collector_address=str(snap["fee_collector_address"]))
        state._accounts = {}
        for acc_data in snap["accounts"]:
            acc = Account.from_dict(acc_data)
            state._accounts[acc.address] = acc
        state.initial_total_supply = int(snap["initial_total_supply"])
        state._seen_tx_ids = set(snap.get("seen_tx_ids", []))
        return state

    def clone(self) -> AccountState:
        """Return an independent deep copy of this state."""
        return AccountState.from_snapshot(self.snapshot())

    def compute_state_root(self) -> str:
        """Compute a deterministic SHA-256 commitment hash over sorted account states."""
        entries = [
            (addr, self._accounts[addr].balance, self._accounts[addr].nonce)
            for addr in sorted(self._accounts.keys())
        ]
        payload = json.dumps(
            {
                "fee_collector": self.fee_collector_address,
                "accounts": entries,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
