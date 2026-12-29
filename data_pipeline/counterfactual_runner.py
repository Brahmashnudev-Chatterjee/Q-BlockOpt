"""Counterfactual action-outcome evaluator using calibrated Phase 3/4 physics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from data_pipeline.action_space import ActionConfig
from data_pipeline.objective_function import compute_objective_scores
from data_pipeline.pareto_analysis import compute_pareto_mask
from data_pipeline.scenario_generator import SimulationScenario


def _effective_service_tps(action: ActionConfig, conflict_ratio: float, calib: dict[str, float]) -> float:
    """Compute calibrated processing capacity (TPS) grounded in Phase 3/4 measurements."""
    seq_ref = float(calib["seq_tps_ref"])
    l2_seq = float(calib["l2_seq_tps_ref"])
    p1_w4 = float(calib["par_p1_w4_tps_ref"])
    l2_p1_w4 = float(calib["l2_par_p1_w4_tps_ref"])
    p3_w4 = float(calib["par_p3_w4_tps_ref"])

    if action.strategy == "P0":
        base = seq_ref if action.compression_level == 0 else l2_seq
    elif action.strategy == "P1":
        if action.compression_level == 0:
            scale = 1.0 if action.workers <= 1 else (0.70 if action.workers == 2 else (0.94 if action.workers == 3 else 1.0))
            base = seq_ref + (p1_w4 - seq_ref) * scale
        else:
            scale = 1.0 if action.workers <= 1 else (0.68 if action.workers == 2 else 1.0)
            base = l2_seq + (l2_p1_w4 - l2_seq) * scale
    else:  # P3 (parallel state + sigs, reflects Phase 3 DAG overhead penalty!)
        base = p3_w4 * (1.0 - 0.16 * conflict_ratio)

    # Empirical compression-level penalty from Phase 2 Experiment D
    comp_pen = {0: 1.0, 1: 0.96, 6: 0.93, 9: 0.91}.get(action.compression_level, 0.93)
    # Batch size efficiency factor (larger batches amortize header/commit overhead slightly)
    batch_fac = {50: 0.96, 100: 1.0, 250: 1.04, 500: 1.07}.get(action.batch_capacity, 1.0)
    return max(200.0, base * comp_pen * batch_fac)


def _compression_factor(level: int, conflict_ratio: float, calib: dict[str, float]) -> float:
    if level == 0:
        return 1.0
    base_f = {1: float(calib["zlib1_factor"]), 6: float(calib["zlib6_factor"]), 9: float(calib["zlib9_factor"])}.get(level, 0.421)
    # High-conflict workloads repeat addresses -> stronger zlib compression (Phase 2 Exp C: 70.7% vs 56.5%!)
    conflict_bonus = 0.14 * max(0.0, min(1.0, conflict_ratio))
    return max(0.25, base_f - conflict_bonus)


def evaluate_counterfactual_actions(
    scenario: SimulationScenario,
    obs_rows: list[dict[str, Any]],
    actions: list[ActionConfig],
    calib: dict[str, float],
    obj_weights: dict[str, float],
) -> list[dict[str, Any]]:
    """Evaluate every discrete action against matched observation states (Dataset B)."""
    rng = np.random.default_rng(scenario.seed_peer)
    tx_bytes_ref = float(calib["uncompressed_tx_bytes_ref"])
    results: list[dict[str, Any]] = []

    for obs in obs_rows:
        arr_rate = float(obs["transaction_arrival_rate"])
        mempool = float(obs["mempool_size"])
        conflict = float(obs["conflict_ratio"])
        net_lat_ms = float(obs["network_latency_ms"])
        loss = float(obs["message_loss_ratio"])
        n_nodes = max(2, int(obs["node_count"]))
        avg_deg = max(1.0, float(obs["avg_degree"]))
        bw_mbps = max(0.5, float(obs["bandwidth_mbps"]))

        group_rows: list[dict[str, Any]] = []
        for act in actions:
            cap_tps = _effective_service_tps(act, conflict, calib)
            # Slight matched environmental jitter (shared noise stream per state)
            env_jit = float(np.clip(rng.normal(1.0, 0.015), 0.94, 1.06))
            eff_tps = cap_tps * env_jit
            achieved_tps = min(arr_rate + mempool, eff_tps)

            comp_f = _compression_factor(act.compression_level, conflict, calib)
            eff_fanout = min(float(act.gossip_fanout), max(1.0, avg_deg - 0.5))
            # Expected payload bytes propagated per tx across overlay
            raw_bytes_per_tx = tx_bytes_ref * comp_f + (160.0 / act.batch_capacity)
            # Multi-hop duplication factor scales with effective fanout and node count
            hop_factor = max(1.0, np.log2(n_nodes) * (eff_fanout / max(1.0, avg_deg)) * 0.95 + (eff_fanout * 0.65))
            traffic_bytes = arr_rate * raw_bytes_per_tx * hop_factor * (1.0 + loss * 1.4)

            # Transmission + propagation + queuing + batch accumulation latency
            tx_ser_ms = ((raw_bytes_per_tx * act.batch_capacity * 8.0) / (bw_mbps * 1e6)) * 1000.0
            batch_wait_ms = (act.batch_capacity / max(1.0, arr_rate)) * 500.0
            q_over = max(0.0, (arr_rate - eff_tps) / max(1.0, eff_tps)) * 250.0 + (mempool / max(1.0, eff_tps)) * 500.0
            msg_batch_wait_ms = min(15.0, float(act.message_batch_size) * 0.2)
            total_lat_ms = net_lat_ms + tx_ser_ms + min(400.0, batch_wait_ms) + q_over + msg_batch_wait_ms

            # Delivery coverage (reflects Phase 4 Exp C fanout vs coverage tradeoff!)
            cov_base = 1.0 if eff_fanout >= 3.0 else (0.985 if eff_fanout >= 2.0 else 0.91)
            delivery = float(np.clip(cov_base - (loss * 0.65) - (0.04 if bw_mbps < 2.0 and arr_rate > 5000 else 0.0), 0.70, 1.0))

            group_rows.append({
                "scenario_id": obs["scenario_id"],
                "run_id": obs["run_id"],
                "window_id": obs["window_id"],
                "split": obs["split"],
                "window_start_s": obs["window_start_s"],
                "window_end_s": obs["window_end_s"],
                "prediction_time_s": obs["prediction_time_s"],
                "transaction_arrival_rate": obs["transaction_arrival_rate"],
                "mempool_size": obs["mempool_size"],
                "network_latency_ms": obs["network_latency_ms"],
                "conflict_ratio": obs["conflict_ratio"],
                "cpu_utilisation": obs["cpu_utilisation"],
                "bandwidth_utilisation": obs["bandwidth_utilisation"],
                "action_id": act.action_id,
                "batch_capacity": act.batch_capacity,
                "workers": act.workers,
                "strategy": act.strategy,
                "compression_level": act.compression_level,
                "gossip_fanout": act.gossip_fanout,
                "message_batch_size": act.message_batch_size,
                "outcome_tps": round(achieved_tps, 2),
                "outcome_latency_ms": round(total_lat_ms, 4),
                "outcome_traffic_bytes": round(traffic_bytes, 1),
                "outcome_delivery_ratio": round(delivery, 5),
                "outcome_compression_ratio": round(1.0 / max(1e-6, comp_f), 4),
            })

        gdf = pd.DataFrame(group_rows)
        scores = compute_objective_scores(gdf, weights=obj_weights)
        p_mask = compute_pareto_mask(
            gdf,
            maximize_cols=["outcome_tps", "outcome_delivery_ratio"],
            minimize_cols=["outcome_latency_ms", "outcome_traffic_bytes"],
        )
        for i, gr in enumerate(group_rows):
            gr["objective_score"] = round(float(scores[i]), 6)
            gr["is_pareto_optimal"] = bool(p_mask[i])
        results.extend(group_rows)

    return results
