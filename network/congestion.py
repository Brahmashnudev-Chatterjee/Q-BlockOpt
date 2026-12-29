"""Congestion monitor maintaining causal historical link latency and queue occupancy."""

from __future__ import annotations


class CongestionMonitor:
    """Tracks per-link EWMA latency, delivery success, and queue pressure (causal only)."""

    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = alpha
        self._ewma_latency_s: dict[int, float] = {}
        self._attempts: dict[int, int] = {}
        self._successes: dict[int, int] = {}
        self.queue_samples: list[tuple[float, int]] = []

    def record_observation(self, peer_id: int, observed_latency_s: float, delivered: bool) -> None:
        self._attempts[peer_id] = self._attempts.get(peer_id, 0) + 1
        if delivered:
            self._successes[peer_id] = self._successes.get(peer_id, 0) + 1
            prev = self._ewma_latency_s.get(peer_id)
            self._ewma_latency_s[peer_id] = (
                observed_latency_s if prev is None else (1.0 - self.alpha) * prev + self.alpha * observed_latency_s
            )

    def estimated_latency_s(self, peer_id: int, default_s: float = 0.05) -> float:
        return self._ewma_latency_s.get(peer_id, default_s)

    def delivery_reliability(self, peer_id: int, default: float = 1.0) -> float:
        att = self._attempts.get(peer_id, 0)
        return (self._successes.get(peer_id, 0) / att) if att > 0 else default

    def record_queue_sample(self, sim_time_s: float, queue_depth: int) -> None:
        self.queue_samples.append((sim_time_s, queue_depth))
