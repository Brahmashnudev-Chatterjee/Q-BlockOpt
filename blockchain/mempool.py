"""Deterministic FIFO transaction mempool with duplicate and capacity controls."""

from __future__ import annotations

from collections import deque
import time
from typing import Any

from blockchain.transaction import Transaction, TransactionStatus


class Mempool:
    """Single-node FIFO transaction queue tracking waiting times and rejections."""

    def __init__(self, max_capacity: int = 100_000) -> None:
        if isinstance(max_capacity, bool) or not isinstance(max_capacity, int) or max_capacity <= 0:
            raise ValueError(f"max_capacity must be a positive integer, got {max_capacity!r}")
        self.max_capacity: int = max_capacity
        self._queue: deque[tuple[Transaction, int]] = deque()
        self._queued_ids: set[str] = set()
        self._rejected: list[dict[str, Any]] = []
        self._waiting_times_ns: list[int] = []
        self._max_observed_size: int = 0
        self._total_accepted: int = 0

    @property
    def size(self) -> int:
        """Current number of transactions waiting in the mempool."""
        return len(self._queue)

    @property
    def is_full(self) -> bool:
        """Return True when mempool has reached maximum capacity."""
        return len(self._queue) >= self.max_capacity

    @property
    def max_observed_size(self) -> int:
        """Maximum queue occupancy observed since creation or last clear."""
        return self._max_observed_size

    @property
    def total_accepted(self) -> int:
        """Total number of transactions accepted into the mempool."""
        return self._total_accepted

    @property
    def total_rejected(self) -> int:
        """Total number of transactions rejected at mempool admission."""
        return len(self._rejected)

    @property
    def rejected_records(self) -> list[dict[str, Any]]:
        """Copy of rejection records generated at mempool admission."""
        return list(self._rejected)

    @property
    def waiting_times_ns(self) -> list[int]:
        """Recorded wall-clock queue waiting times (in nanoseconds) for dequeued transactions."""
        return list(self._waiting_times_ns)

    def _record_rejection(self, tx: Transaction, reason: str, wall_ns: int) -> None:
        tx.status = TransactionStatus.REJECTED
        tx.validation_result = reason
        self._rejected.append(
            {
                "tx_id": tx.tx_id,
                "sender": tx.sender,
                "receiver": tx.receiver,
                "nonce": tx.nonce,
                "stage": "MEMPOOL",
                "reason": reason,
                "wall_ns": wall_ns,
                "arrival_sim_time": tx.arrival_sim_time,
            }
        )

    def add_transaction(
        self,
        tx: Transaction,
        enqueue_wall_ns: int | None = None,
    ) -> tuple[bool, str]:
        """Insert a transaction into the FIFO queue if unique and capacity permits."""
        now_ns = time.perf_counter_ns() if enqueue_wall_ns is None else enqueue_wall_ns
        if tx.tx_id in self._queued_ids:
            self._record_rejection(tx, "DUPLICATE_IN_MEMPOOL", now_ns)
            return False, "DUPLICATE_IN_MEMPOOL"
        if self.is_full:
            self._record_rejection(tx, "MEMPOOL_FULL", now_ns)
            return False, "MEMPOOL_FULL"

        tx.arrival_wall_ns = now_ns
        tx.status = TransactionStatus.PENDING
        self._queue.append((tx, now_ns))
        self._queued_ids.add(tx.tx_id)
        self._total_accepted += 1
        if len(self._queue) > self._max_observed_size:
            self._max_observed_size = len(self._queue)
        return True, "OK"

    def pop_next(self, dequeue_wall_ns: int | None = None) -> tuple[Transaction, int] | None:
        """Pop the oldest transaction (FIFO) and return ``(tx, wait_time_ns)``."""
        if not self._queue:
            return None
        tx, enqueue_ns = self._queue.popleft()
        self._queued_ids.discard(tx.tx_id)
        now_ns = time.perf_counter_ns() if dequeue_wall_ns is None else dequeue_wall_ns
        wait_ns = max(0, now_ns - enqueue_ns)
        self._waiting_times_ns.append(wait_ns)
        return tx, wait_ns

    def peek_all(self) -> list[Transaction]:
        """Return queued transactions in canonical FIFO order without removing them."""
        return [tx for tx, _ in self._queue]

    def remove(self, tx_id: str) -> bool:
        """Remove a specific transaction by ID while preserving FIFO order."""
        if tx_id not in self._queued_ids:
            return False
        new_queue: deque[tuple[Transaction, int]] = deque()
        removed = False
        while self._queue:
            item = self._queue.popleft()
            if not removed and item[0].tx_id == tx_id:
                removed = True
                continue
            new_queue.append(item)
        self._queue = new_queue
        self._queued_ids.discard(tx_id)
        return removed

    def mean_waiting_time_ns(self) -> float:
        """Return mean recorded waiting time in nanoseconds (0.0 if empty)."""
        if not self._waiting_times_ns:
            return 0.0
        return sum(self._waiting_times_ns) / len(self._waiting_times_ns)

    def clear(self) -> None:
        """Empty the mempool queue while keeping historical diagnostics clean."""
        self._queue.clear()
        self._queued_ids.clear()
        self._rejected.clear()
        self._waiting_times_ns.clear()
        self._max_observed_size = 0
        self._total_accepted = 0
