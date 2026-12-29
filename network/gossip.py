"""Fixed-fanout seeded gossip propagation helper (Protocol N1)."""

from __future__ import annotations

import numpy as np


def select_gossip_targets(
    eligible_peers: list[int],
    fanout: int,
    rng: np.random.Generator,
) -> list[int]:
    """Deterministically sample up to ``fanout`` distinct neighbours without replacement."""
    if not eligible_peers:
        return []
    k = min(len(eligible_peers), max(1, fanout))
    if len(eligible_peers) <= k:
        return list(eligible_peers)
    idx = rng.choice(len(eligible_peers), size=k, replace=False)
    return [eligible_peers[int(i)] for i in sorted(idx)]
