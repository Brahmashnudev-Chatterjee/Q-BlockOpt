"""Bounded FIFO message queue tracking overflows and simulated wait durations."""

from __future__ import annotations

from collections import deque

from network.message import NetworkMessage


class BoundedMessageQueue:
    """Bounded FIFO queue for incoming/outgoing node messages."""

    def __init__(self, max_capacity: int = 500) -> None:
        if max_capacity < 1:
            raise ValueError(f"max_capacity must be >= 1, got {max_capacity}")
        self.max_capacity = max_capacity
        self._queue: deque[tuple[NetworkMessage, float]] = deque()
        self.max_observed_size: int = 0
        self.dropped_overflow_count: int = 0
        self.total_enqueued: int = 0
        self.wait_times_s: list[float] = []

    @property
    def size(self) -> int:
        return len(self._queue)

    @property
    def occupancy_ratio(self) -> float:
        return self.size / self.max_capacity

    def enqueue(self, msg: NetworkMessage, sim_time_s: float) -> bool:
        """Attempt to enqueue a message; returns False on bounded queue overflow."""
        if len(self._queue) >= self.max_capacity:
            self.dropped_overflow_count += 1
            return False
        self._queue.append((msg, sim_time_s))
        self.total_enqueued += 1
        if len(self._queue) > self.max_observed_size:
            self.max_observed_size = len(self._queue)
        return True

    def dequeue(self, sim_time_s: float) -> tuple[NetworkMessage, float] | None:
        """Pop oldest message and return ``(msg, queue_wait_s)``."""
        if not self._queue:
            return None
        msg, enq_t = self._queue.popleft()
        wait_s = max(0.0, sim_time_s - enq_t)
        self.wait_times_s.append(wait_s)
        return msg, wait_s

    def mean_wait_s(self) -> float:
        return (sum(self.wait_times_s) / len(self.wait_times_s)) if self.wait_times_s else 0.0
