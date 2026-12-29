"""Tests for stratified scenario generation and arrival profiles."""

from __future__ import annotations

import numpy as np

from data_pipeline.config import load_phase5_configs
from data_pipeline.scenario_generator import (
    generate_arrival_profile,
    generate_scenarios,
    verify_topology_stats,
)


def test_generate_scenarios_disjoint_and_reproducible() -> None:
    p5 = load_phase5_configs()["phase5"]
    s1 = generate_scenarios(p5)
    s2 = generate_scenarios(p5)
    assert len(s1) == 180
    assert [x.to_dict() for x in s1] == [x.to_dict() for x in s2]
    by_split: dict[str, set[str]] = {}
    for scn in s1:
        by_split.setdefault(scn.split, set()).add(scn.scenario_id)
    assert set(by_split.keys()) == {"pilot", "train", "val", "test", "ood_test"}
    assert all(scn.is_ood == (scn.split == "ood_test") for scn in s1)
    assert all(scn.avg_degree >= 1 for scn in s1)


def test_generate_arrival_profiles_all_positive() -> None:
    times = np.arange(0, 60, 1.0)
    for profile in (
        "constant",
        "bursty",
        "time_varying",
        "sudden_spike",
        "gradual_ramp",
        "recovery",
        "uniform",
        "hotspot",
        "high_conflict",
    ):
        rng = np.random.default_rng(42)
        rates = generate_arrival_profile(rng, profile, 2000.0, times, 60.0)
        assert rates.shape == (60,)
        assert np.all(rates >= 50.0)


def test_verify_topology_stats_returns_metrics() -> None:
    p5 = load_phase5_configs()["phase5"]
    scn = generate_scenarios(p5)[0]
    stats = verify_topology_stats(scn)
    assert stats["node_count"] >= 2
    assert stats["edge_count"] >= 1
