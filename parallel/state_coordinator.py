"""Authoritative deterministic state coordinator with deferred fee-delta reduction.

Guarantees exact equivalence to canonical sequential execution (G1):
- Proposed ``StateDelta`` objects arriving in arbitrary worker completion order
  are sorted by ``canonical_index`` before validation and commit.
- Stale deltas (whose read balance/nonce preconditions no longer match live
  state) are rejected and deterministically re-executed against live state.
- Ordinary transaction fees accumulate into ``_deferred_fee_total`` and are
  flushed deterministically to ``fee_collector`` before any direct fee-collector
  transaction executes AND before any state root commitment or finalization.
"""

from __future__ import annotations

import time
from typing import Any

from blockchain.account import Account
from blockchain.state import AccountState
from blockchain.transaction import Transaction, TransactionStatus
from parallel.state_delta import StateDelta


class DeterministicStateCoordinator:
    """Single authoritative commit point validating and applying proposed StateDeltas."""

    def __init__(self, initial_state: AccountState) -> None:
        self.state: AccountState = initial_state.clone()
        self._deferred_fee_total: int = 0
        self.reexecution_count: int = 0
        self.stale_delta_rejections: int = 0
        self.coordination_time_ns: int = 0
        self.applied_tx_ids: list[str] = []
        self.rejected_records: list[dict[str, Any]] = []

    @property
    def pending_deferred_fees(self) -> int:
        return self._deferred_fee_total

    def flush_deferred_fees(self) -> int:
        """Atomically credit accumulated deferred fees to ``fee_collector``."""
        flushed = self._deferred_fee_total
        if flushed > 0:
            collector = self.state.get_account(self.state.fee_collector_address)
            assert collector is not None
            collector.balance += flushed
            self._deferred_fee_total = 0
        return flushed

    def read_snapshot_for_indices(
        self,
        indices: list[int],
        tx_map: dict[int, Transaction],
    ) -> dict[str, tuple[int, int]]:
        """Capture immutable ``{address: (balance, nonce)}`` snapshot for a stage."""
        snap: dict[str, tuple[int, int]] = {}
        for idx in indices:
            tx = tx_map[idx]
            for addr in (tx.sender, tx.receiver):
                if addr not in snap:
                    acc = self.state.get_account(addr)
                    if acc is not None:
                        snap[addr] = (acc.balance, acc.nonce)
        return snap

    def commit_deltas(
        self,
        deltas: list[StateDelta],
        tx_map: dict[int, Transaction],
        defer_fees: bool = True,
    ) -> tuple[list[Transaction], list[dict[str, Any]]]:
        """Validate and apply proposed deltas strictly in canonical index order."""
        t0 = time.perf_counter_ns()
        accepted_txs: list[Transaction] = []
        newly_rejected: list[dict[str, Any]] = []

        # Canonical ordering guarantees determinism regardless of worker completion order!
        ordered = sorted(deltas, key=lambda d: d.canonical_index)
        for delta in ordered:
            tx = tx_map[delta.canonical_index]

            # Flush deferred fees BEFORE any tx directly touching the fee collector
            if delta.touches_fee_collector_directly:
                self.flush_deferred_fees()

            # Detect stale speculative reads against live authoritative state
            live_sender = self.state.get_account(tx.sender)
            live_s_bal = live_sender.balance if live_sender is not None else 0
            live_s_nonce = live_sender.nonce if live_sender is not None else -1
            live_receiver = self.state.get_account(tx.receiver)
            live_r_bal = live_receiver.balance if live_receiver is not None else 0

            is_stale = (
                live_s_bal != delta.sender_read_balance
                or live_s_nonce != delta.sender_read_nonce
                or live_r_bal != delta.receiver_read_balance
            )

            if is_stale or self.state.is_tx_seen(tx.tx_id):
                if is_stale:
                    self.stale_delta_rejections += 1
                    self.reexecution_count += 1
                # Re-execute deterministically against live state
                ok_re, reason_re = self.state.apply_transaction(tx)
                if not ok_re:
                    tx.status = TransactionStatus.REJECTED
                    tx.validation_result = reason_re
                    rej = {
                        "tx_id": tx.tx_id,
                        "sender": tx.sender,
                        "receiver": tx.receiver,
                        "nonce": tx.nonce,
                        "stage": "COORDINATOR_REEXEC",
                        "reason": reason_re,
                        "wall_ns": time.perf_counter_ns(),
                        "arrival_sim_time": tx.arrival_sim_time,
                    }
                    self.rejected_records.append(rej)
                    newly_rejected.append(rej)
                    continue
                tx.status = TransactionStatus.VALIDATED
                tx.validation_result = "OK"
                self.applied_tx_ids.append(tx.tx_id)
                accepted_txs.append(tx)
                continue

            if delta.outcome != "VALID":
                tx.status = TransactionStatus.REJECTED
                tx.validation_result = delta.rejection_reason
                rej = {
                    "tx_id": tx.tx_id,
                    "sender": tx.sender,
                    "receiver": tx.receiver,
                    "nonce": tx.nonce,
                    "stage": "STATE_VALIDATION",
                    "reason": delta.rejection_reason,
                    "wall_ns": time.perf_counter_ns(),
                    "arrival_sim_time": tx.arrival_sim_time,
                }
                self.rejected_records.append(rej)
                newly_rejected.append(rej)
                continue

            # Apply validated delta atomically
            assert live_sender is not None
            if not self.state.has_account(tx.receiver):
                self.state._accounts[tx.receiver] = Account(address=tx.receiver, balance=0, nonce=0)
            recv_acc = self.state.get_account(tx.receiver)
            assert recv_acc is not None

            live_sender.balance += delta.sender_balance_delta
            recv_acc.balance += delta.receiver_balance_delta
            live_sender.nonce = delta.new_sender_nonce
            self.state._seen_tx_ids.add(tx.tx_id)

            if defer_fees and not delta.touches_fee_collector_directly:
                self._deferred_fee_total += delta.fee_delta
            elif delta.fee_delta > 0:
                collector = self.state.get_account(self.state.fee_collector_address)
                assert collector is not None
                collector.balance += delta.fee_delta

            tx.status = TransactionStatus.VALIDATED
            tx.validation_result = "OK"
            self.applied_tx_ids.append(tx.tx_id)
            accepted_txs.append(tx)

        self.coordination_time_ns += time.perf_counter_ns() - t0
        return accepted_txs, newly_rejected

    def finalize_state_root(self) -> str:
        """Flush any deferred fees and return exact deterministic state root."""
        self.flush_deferred_fees()
        return self.state.compute_state_root()
