"""Causal latency/bandwidth/queue/reliability-aware peer selection (Protocol N2)."""

from __future__ import annotations

import numpy as np

from network.peer import NetworkPeer


def select_peers_n2(
    sender: NetworkPeer,
    eligible_peers: list[int],
    all_peers: dict[int, NetworkPeer],
    fanout: int,
    rng: np.random.Generator,
    explore_prob: float = 0.2,
) -> list[int]:
    """Select up to ``fanout`` peers using only causal historical link observations.

    Includes an exploration probability safeguard to avoid locking onto a stale
    subset of peers and to preserve network-wide delivery coverage.
    """
    if not eligible_peers:
        return []
    k = min(len(eligible_peers), max(1, fanout))
    if len(eligible_peers) <= k:
        return list(eligible_peers)

    # Score strictly from causal historical state (lower score == preferred)
    scored: list[tuple[float, int]] = []
    for pid in eligible_peers:
        peer_obj = all_peers[pid]
        est_lat = sender.congestion.estimated_latency_s(pid, default_s=0.05)
        rel = sender.congestion.delivery_reliability(pid, default=1.0)
        q_pen = peer_obj.in_queue.occupancy_ratio
        bw_term = 1.0 / max(0.5, peer_obj.download_mbps)
        score = (est_lat * 10.0) + (q_pen * 1.5) + (bw_term * 2.0) + ((1.0 - rel) * 5.0)
        scored.append((score, pid))

    scored.sort(key=lambda item: (item[0], item[1]))
    explore_slots = 1 if (k >= 2 and rng.random() < explore_prob) else 0
    exploit_slots = k - explore_slots
    chosen = [pid for _, pid in scored[:exploit_slots]]
    remaining = [pid for _, pid in scored[exploit_slots:]]
    if explore_slots and remaining:
        pick = int(rng.choice(remaining))
        chosen.append(pick)
    return chosen
