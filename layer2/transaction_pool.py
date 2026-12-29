"""Deterministic FIFO Layer 2 transaction pool reusing G1 admission semantics."""

from __future__ import annotations

from typing import Any

from blockchain.mempool import Mempool
from blockchain.transaction import Transaction


class Layer2TransactionPool:
    """FIFO off-chain transaction pool wrapping Q-BlockOpt's deterministic Mempool."""

    def __init__(self, max_capacity: int = 200_000) -> None:
        self._mempool = Mempool(max_capacity=max_capacity)
        self.submitted_count: int = 0
        self.total_submit_ns: int = 0

    @property
    def max_capacity(self) -> int:
        return self._mempool.max_capacity

    @property
    def size(self) -> int:
        return self._mempool.size

    @property
    def is_full(self) -> bool:
        return self._mempool.is_full

    @property
    def max_observed_size(self) -> int:
        return self._mempool.max_observed_size

    @property
    def total_accepted(self) -> int:
        return self._mempool.total_accepted

    @property
    def total_rejected(self) -> int:
        return self._mempool.total_rejected

    @property
    def rejected_records(self) -> list[dict[str, Any]]:
        return self._mempool.rejected_records

    @property
    def waiting_times_ns(self) -> list[int]:
        return self._mempool.waiting_times_ns

    def submit(self, tx: Transaction, enqueue_wall_ns: int | None = None) -> tuple[bool, str]:
        """Submit a transaction into the FIFO Layer 2 pool."""
        import time

        t0 = time.perf_counter_ns()
        self.submitted_count += 1
        ok, reason = self._mempool.add_transaction(tx, enqueue_wall_ns=enqueue_wall_ns or t0)
        self.total_submit_ns += time.perf_counter_ns() - t0
        return ok, reason

    def pop_next(self, dequeue_wall_ns: int | None = None) -> tuple[Transaction, int] | None:
        """Pop the oldest queued transaction (FIFO) and its queue wait time (ns)."""
        return self._mempool.pop_next(dequeue_wall_ns=dequeue_wall_ns)

    def peek_all(self) -> list[Transaction]:
        """Return queued transactions in canonical FIFO order."""
        return self._mempool.peek_all()

    def remove(self, tx_id: str) -> bool:
        """Remove a transaction by ID while keeping FIFO order intact."""
        return self._mempool.remove(tx_id)

    def mean_waiting_time_ns(self) -> float:
        return self._mempool.mean_waiting_time_ns()

    def clear(self) -> None:
        self._mempool.clear()
        self.submitted_count = 0
        self.total_submit_ns = 0
