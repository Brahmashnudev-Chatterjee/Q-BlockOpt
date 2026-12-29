"""Network link representation modelling propagation delay, jitter, bandwidth & loss."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from network.bandwidth import transmission_duration_s


@dataclass
class NetworkLink:
    """Bidirectional or directed P2P link between two simulated nodes."""

    src: int
    dst: int
    bandwidth_mbps: float
    base_delay_ms: float
    jitter_ms: float = 0.0
    loss_prob: float = 0.0
    is_available: bool = True
    transmitted_bytes: int = 0
    lost_messages: int = 0

    def sample_propagation_delay_s(self, rng: np.random.Generator) -> float:
        """Sample non-negative one-way propagation delay (seconds) with jitter."""
        jitter = float(rng.normal(0.0, self.jitter_ms)) if self.jitter_ms > 0.0 else 0.0
        return max(0.0005, (self.base_delay_ms + jitter) / 1000.0)

    def transmission_time_s(self, message_bytes: int) -> float:
        return transmission_duration_s(message_bytes, self.bandwidth_mbps)
