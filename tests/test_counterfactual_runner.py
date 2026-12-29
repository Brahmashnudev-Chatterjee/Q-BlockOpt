"""Tests for counterfactual discrete action evaluation."""

from __future__ import annotations

from data_pipeline.action_space import load_action_space
from data_pipeline.config import load_phase5_configs
from data_pipeline.counterfactual_runner import evaluate_counterfactual_actions
from data_pipeline.scenario_generator import generate_scenarios


def test_counterfactual_runner_evaluates_all_actions_with_pareto() -> None:
    cfgs = load_phase5_configs()
    actions, weights = load_action_space(cfgs["actions"])
    scn = generate_scenarios(cfgs["phase5"])[0]
    obs = [{
        "scenario_id": scn.scenario_id,
        "run_id": f"{scn.scenario_id}_w1000ms",
        "window_id": 0,
        "split": scn.split,
        "window_start_s": 0.0,
        "window_end_s": 1.0,
        "prediction_time_s": 1.0,
        "transaction_arrival_rate": 3500.0,
        "mempool_size": 250,
        "network_latency_ms": 30.0,
        "conflict_ratio": 0.2,
        "cpu_utilisation": 45.0,
        "bandwidth_utilisation": 0.3,
        "message_loss_ratio": 0.01,
        "node_count": 20,
        "avg_degree": 4.0,
        "bandwidth_mbps": 20.0,
    }]
    rows = evaluate_counterfactual_actions(scn, obs, actions, cfgs["phase5"]["calibration"], weights)
    assert len(rows) == len(actions)
    assert any(r["is_pareto_optimal"] for r in rows)
    assert all(0.0 <= r["objective_score"] <= 1.0 for r in rows)
    assert all(0.7 <= r["outcome_delivery_ratio"] <= 1.0 for r in rows)
    # Higher compression level must yield higher or equal compression ratio
    z0 = next(r for r in rows if r["action_id"] == "A0_SEQ_LOW")
    z9 = next(r for r in rows if r["action_id"] == "A5_MAX_BATCH_Z9")
    assert z9["outcome_compression_ratio"] > z0["outcome_compression_ratio"]
