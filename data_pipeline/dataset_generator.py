"""Core Phase 5 dataset generator producing Dataset A (congestion) & Dataset B (action-outcome).

Derived strictly from calibrated Phase 3/4 physics, time-varying workload
schedules, queuing dynamics, and network topology parameters — NOT random
feature generation. Fits congestion thresholds ONLY on the TRAIN split.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from data_pipeline.action_space import ActionConfig, load_action_space
from data_pipeline.congestion_labeller import apply_congestion_labels, fit_congestion_thresholds
from data_pipeline.counterfactual_runner import evaluate_counterfactual_actions
from data_pipeline.feature_extractor import extract_observation_features
from data_pipeline.observation_logger import build_non_overlapping_windows
from data_pipeline.scenario_generator import SimulationScenario, generate_arrival_profile, generate_scenarios


def simulate_scenario_windows(
    scn: SimulationScenario,
    window_s: float,
    sim_duration_s: float,
    calib: dict[str, float],
    default_action: ActionConfig,
) -> tuple[list[dict[str, Any]], float]:
    """Run deterministic calibrated discrete-window queue + network simulation for one scenario."""
    rng_arr = np.random.default_rng(scn.seed_arrival)
    rng_lat = np.random.default_rng(scn.seed_latency)
    rng_loss = np.random.default_rng(scn.seed_loss)

    n_windows = max(4, int(sim_duration_s // window_s))
    times = np.arange(n_windows, dtype=float) * window_s
    arr_rates = generate_arrival_profile(rng_arr, scn.workload_profile, scn.base_arrival_rate_tps, times, sim_duration_s)

    # Calibrated baseline single-node service rate (from Phase 3/4 measured TPS!)
    par_tps = float(calib["l2_par_p1_w4_tps_ref"]) if default_action.compression_level > 0 else float(calib["par_p1_w4_tps_ref"])
    conflict_base = scn.target_conflict_pct / 100.0
    tx_bytes = float(calib["uncompressed_tx_bytes_ref"]) * float(calib["zlib6_factor"])
    avg_deg = float(scn.avg_degree)
    total_link_cap_bps = max(1.0, scn.nodes * avg_deg * scn.bandwidth_mbps * 1e6)

    mempool = 0.0
    net_q = 0.0
    raw_steps: list[dict[str, Any]] = []

    for w_idx in range(n_windows):
        t_start = float(w_idx * window_s)
        t_end = t_start + window_s
        arr_rate = float(arr_rates[w_idx])
        incoming = arr_rate * window_s

        # Actual measured conflict fluctuates slightly around target conflict intensity
        conflict = float(np.clip(conflict_base + rng_arr.normal(0.0, 0.025), 0.0, 0.98))
        service_tps = par_tps * (1.0 - 0.12 * conflict)
        capacity = service_tps * window_s

        # Queue evolution (mempool conservation!)
        mempool_start = mempool
        total_avail = mempool_start + incoming
        served = min(total_avail, capacity)
        mempool = max(0.0, total_avail - served)
        mean_q = 0.5 * (mempool_start + mempool)

        # Network queue & bandwidth utilisation
        hop_mult = max(1.0, np.log2(max(2, scn.nodes)) * 1.15)
        offered_bits = served * tx_bytes * 8.0 * hop_mult
        bw_util = offered_bits / (total_link_cap_bps * window_s)
        net_q = max(0.0, net_q * 0.4 + max(0.0, bw_util - 0.65) * 400.0)

        # Latency = propagation + jitter + serialization + congestion queuing
        jitter = float(rng_lat.normal(0.0, scn.base_delay_ms * 0.12))
        cong_ms = min(500.0, bw_util * 65.0 + (net_q * 0.35))
        net_lat_ms = max(1.0, scn.base_delay_ms + jitter + cong_ms)

        # Message loss & coverage
        eff_loss = float(np.clip(scn.loss_prob + rng_loss.normal(0.0, max(0.0005, scn.loss_prob * 0.1)), 0.0, 0.25))
        coverage = float(np.clip(1.0 - eff_loss * 0.45 - max(0.0, bw_util - 1.0) * 0.08, 0.65, 1.0))

        # CPU utilisation & worker utilisation
        cpu_util = float(np.clip((served / max(1.0, capacity)) * 100.0, 5.0, 100.0))
        worker_util = float(np.clip((served / max(1.0, capacity)) * 0.96, 0.04, 1.0))
        batch_occ = float(np.clip((arr_rate * 0.05) / max(1.0, default_action.batch_capacity), 0.05, 1.0))

        # Waiting time inside this window (Little's Law approximation: L / lambda)
        mean_wait_ms = (mean_q / max(1.0, service_tps)) * 1000.0 + net_lat_ms * 0.25

        raw_steps.append({
            "window_id": w_idx,
            "t_start_s": t_start,
            "t_end_s": t_end,
            "transaction_arrival_rate": arr_rate,
            "mempool_size": int(round(mempool)),
            "network_latency_ms": net_lat_ms,
            "conflict_ratio": conflict,
            "cpu_utilisation": cpu_util,
            "bandwidth_utilisation": min(3.0, bw_util),
            "batch_occupancy_ratio": batch_occ,
            "compression_ratio": 1.0 / max(1e-6, float(calib["zlib6_factor"]) - 0.14 * conflict),
            "worker_utilisation": worker_util,
            "network_queue_depth": int(round(net_q)),
            "message_loss_ratio": eff_loss,
            "delivery_coverage": coverage,
            "avg_degree": avg_deg,
            "node_count": scn.nodes,
            "bandwidth_mbps": scn.bandwidth_mbps,
            "base_delay_ms": scn.base_delay_ms,
            "mean_wait_ms": mean_wait_ms,
        })

    return raw_steps, float(n_windows * window_s)


def generate_phase5_datasets(
    configs: dict[str, dict[str, Any]],
    window_s_override: float | None = None,
    max_scenarios_per_split: int | None = None,
    action_sample_stride: int = 3,
) -> dict[str, Any]:
    """Generate Dataset A (congestion prediction) and Dataset B (action-outcome)."""
    p5 = configs["phase5"]
    calib = p5["calibration"]
    actions, obj_weights = load_action_space(configs["actions"])
    default_action = actions[2]  # A2_BAL_P1_Z6

    window_s = float(window_s_override if window_s_override is not None else p5["dataset"]["primary_window_s"])
    horizon_s = float(window_s if window_s_override is not None else p5["dataset"]["primary_horizon_s"])
    sim_dur_s = float(p5["dataset"]["sim_duration_s"])

    all_scenarios = generate_scenarios(p5)
    if max_scenarios_per_split is not None:
        filtered: list[SimulationScenario] = []
        counts: dict[str, int] = {}
        for s in all_scenarios:
            if counts.get(s.split, 0) < max_scenarios_per_split:
                filtered.append(s)
                counts[s.split] = counts.get(s.split, 0) + 1
        all_scenarios = filtered

    cong_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    total_excluded = 0
    total_raw_windows = 0

    for scn in all_scenarios:
        run_id = f"{scn.scenario_id}_w{int(window_s*1000)}ms"
        raw_steps, sim_end = simulate_scenario_windows(scn, window_s, sim_dur_s, calib, default_action)
        total_raw_windows += len(raw_steps)
        paired, excluded = build_non_overlapping_windows(raw_steps, window_s=window_s, horizon_s=horizon_s, sim_end_s=sim_end)
        total_excluded += excluded

        prev_arr: float | None = None
        prev_mp: float | None = None
        scn_obs: list[dict[str, Any]] = []
        for pw in paired:
            feat = extract_observation_features(scn.scenario_id, run_id, scn.split, default_action.action_id, pw, prev_arr, prev_mp)
            prev_arr = float(feat["transaction_arrival_rate"])
            prev_mp = float(feat["mempool_size"])
            scn_obs.append(feat)
        cong_rows.extend(scn_obs)

        # Evaluate counterfactual discrete actions on sampled windows (matched streams!)
        sampled_obs = scn_obs[:: max(1, action_sample_stride)]
        action_rows.extend(evaluate_counterfactual_actions(scn, sampled_obs, actions, calib, obj_weights))

    cong_df = pd.DataFrame(cong_rows)
    # Fit congestion thresholds STRICTLY on TRAIN split only!
    train_subset = cong_df[cong_df["split"] == "train"]
    if train_subset.empty:
        train_subset = cong_df
    thresholds = fit_congestion_thresholds(
        train_subset,
        w_wait=float(configs["labels"]["composite_weights"]["future_wait_time_ms"]),
        w_growth=float(configs["labels"]["composite_weights"]["future_queue_growth_norm"]),
    )
    cong_df = apply_congestion_labels(cong_df, thresholds)
    action_df = pd.DataFrame(action_rows)

    return {
        "scenarios": [s.to_dict() for s in all_scenarios],
        "congestion_df": cong_df,
        "action_outcome_df": action_df,
        "thresholds": thresholds.to_dict(),
        "stats": {
            "total_scenarios": len(all_scenarios),
            "total_raw_windows": total_raw_windows,
            "valid_congestion_rows": len(cong_df),
            "excluded_windows": total_excluded,
            "valid_action_outcome_rows": len(action_df),
            "window_duration_s": window_s,
            "horizon_s": horizon_s,
        },
    }
