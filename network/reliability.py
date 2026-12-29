"""Message-level loss, retry tracking, and node/link failure injection rules.

Note: Models **message-level** loss (not individual IP packet fragmentation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FailureSchedule:
    """Deterministic temporary node and link outage windows for fault injection."""

    down_nodes: dict[int, tuple[float, float]] | None = None
    down_links: dict[tuple[int, int], tuple[float, float]] | None = None

    def is_node_up(self, node_id: int, sim_time_s: float) -> bool:
        if not self.down_nodes or node_id not in self.down_nodes:
            return True
        start, end = self.down_nodes[node_id]
        return not (start <= sim_time_s < end)

    def is_link_up(self, src: int, dst: int, sim_time_s: float) -> bool:
        if not self.down_links:
            return True
        for key in ((src, dst), (dst, src)):
            if key in self.down_links:
                start, end = self.down_links[key]
                if start <= sim_time_s < end:
                    return False
        return True


def should_drop_message(rng: np.random.Generator, loss_prob: float) -> bool:
    """Stochastically drop a message with probability ``loss_prob``."""
    if loss_prob <= 0.0:
        return False
    if loss_prob >= 1.0:
        return True
    return bool(rng.random() < loss_prob)
