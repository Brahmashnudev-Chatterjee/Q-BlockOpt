"""Tests for train-only future congestion labelling thresholds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_pipeline.congestion_labeller import apply_congestion_labels, fit_congestion_thresholds


def test_fit_and_apply_congestion_thresholds_balanced() -> None:
    rng = np.random.default_rng(7)
    train_df = pd.DataFrame({
        "future_wait_time_ms": np.linspace(1.0, 200.0, 300),
        "future_queue_growth": rng.uniform(-50.0, 500.0, 300),
    })
    th = fit_congestion_thresholds(train_df, w_wait=0.60, w_growth=0.40)
    meta = th.to_dict()
    assert meta["high_min"] > meta["low_max"]

    labelled = apply_congestion_labels(train_df, th)
    counts = labelled["future_congestion_level"].value_counts()
    assert set(counts.index) == {"low", "moderate", "high"}
    assert all(70 <= c <= 130 for c in counts.values)

    # Frozen thresholds applied cleanly to extreme OOD rows
    ood = pd.DataFrame({"future_wait_time_ms": [0.5, 500.0], "future_queue_growth": [-10.0, 5000.0]})
    ood_lab = apply_congestion_labels(ood, th)
    assert list(ood_lab["future_congestion_level"]) == ["low", "high"]


def test_fit_congestion_thresholds_rejects_empty() -> None:
    with pytest.raises(ValueError, match="empty"):
        fit_congestion_thresholds(pd.DataFrame(columns=["future_wait_time_ms", "future_queue_growth"]))
