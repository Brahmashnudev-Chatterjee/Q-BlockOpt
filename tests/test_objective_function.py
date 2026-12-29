"""Tests for multi-objective utility scoring and Pareto non-dominance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_pipeline.objective_function import compute_objective_scores
from data_pipeline.pareto_analysis import compute_pareto_mask


def test_objective_scores_rank_dominating_row_highest() -> None:
    df = pd.DataFrame([
        {"outcome_tps": 10000.0, "outcome_latency_ms": 10.0, "outcome_traffic_bytes": 1000.0, "outcome_delivery_ratio": 1.0},
        {"outcome_tps": 2000.0, "outcome_latency_ms": 100.0, "outcome_traffic_bytes": 9000.0, "outcome_delivery_ratio": 0.8},
    ])
    scores = compute_objective_scores(df)
    assert np.isclose(scores[0], 1.0)
    assert np.isclose(scores[1], 0.0)
    assert compute_objective_scores(df.iloc[:0]).size == 0

    # Constant columns return neutral 0.5
    same = pd.concat([df.iloc[[0]], df.iloc[[0]]], ignore_index=True)
    assert np.allclose(compute_objective_scores(same), [0.5, 0.5])


def test_pareto_mask_identifies_exact_frontier() -> None:
    df = pd.DataFrame([
        {"outcome_tps": 100.0, "outcome_delivery_ratio": 1.0, "outcome_latency_ms": 10.0, "outcome_traffic_bytes": 500.0},
        {"outcome_tps": 50.0, "outcome_delivery_ratio": 0.9, "outcome_latency_ms": 20.0, "outcome_traffic_bytes": 800.0},
        {"outcome_tps": 80.0, "outcome_delivery_ratio": 1.0, "outcome_latency_ms": 12.0, "outcome_traffic_bytes": 200.0},
    ])
    mask = compute_pareto_mask(
        df,
        maximize_cols=["outcome_tps", "outcome_delivery_ratio"],
        minimize_cols=["outcome_latency_ms", "outcome_traffic_bytes"],
    )
    assert list(mask) == [True, False, True]
    assert compute_pareto_mask(df.iloc[:0], ["outcome_tps"], []).size == 0
