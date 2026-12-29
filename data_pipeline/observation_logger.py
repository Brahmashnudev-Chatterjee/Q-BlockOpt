"""Non-overlapping observation-window logger enforcing complete target horizons."""

from __future__ import annotations

from typing import Any


def build_non_overlapping_windows(
    raw_steps: list[dict[str, Any]],
    window_s: float = 1.0,
    horizon_s: float = 1.0,
    sim_end_s: float | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Pair each observation window ``[t0, t0+window_s)`` with future horizon ``[t0+window_s, t0+window_s+horizon_s)``.

    Any window whose target horizon extends beyond ``sim_end_s`` or contains no
    future telemetry is excluded and counted in ``excluded_count``.
    """
    if not raw_steps:
        return [], 0
    end_limit = float(sim_end_s) if sim_end_s is not None else max(float(r["t_end_s"]) for r in raw_steps)
    paired: list[dict[str, Any]] = []
    excluded = 0

    for idx, step in enumerate(raw_steps):
        w_start = float(step["t_start_s"])
        w_end = float(step["t_end_s"])
        h_start = w_end
        h_end = h_start + horizon_s
        if h_end > end_limit + 1e-9:
            excluded += 1
            continue

        # Aggregate future horizon telemetry strictly from steps starting >= w_end and ending <= h_end
        future_steps = [
            fs for fs in raw_steps[idx + 1 :]
            if float(fs["t_start_s"]) >= h_start - 1e-9 and float(fs["t_end_s"]) <= h_end + 1e-9
        ]
        if not future_steps:
            excluded += 1
            continue

        cur_q = float(step["mempool_size"])
        fut_q_end = float(future_steps[-1]["mempool_size"])
        fut_wait_ms = float(sum(float(f["mean_wait_ms"]) for f in future_steps) / len(future_steps))
        paired.append({
            "window_id": int(step["window_id"]),
            "window_start_s": round(w_start, 4),
            "window_end_s": round(w_end, 4),
            "prediction_time_s": round(w_end, 4),
            "target_horizon_start_s": round(h_start, 4),
            "target_horizon_end_s": round(h_end, 4),
            "window_duration_s": round(window_s, 4),
            "current_step": step,
            "future_queue_growth": round(fut_q_end - cur_q, 4),
            "future_wait_time_ms": round(fut_wait_ms, 4),
        })
    return paired, excluded
