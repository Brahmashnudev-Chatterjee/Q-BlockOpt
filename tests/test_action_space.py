"""Tests for discrete action space YAML parsing and metadata."""

from __future__ import annotations

import math

from data_pipeline.action_space import load_action_space
from data_pipeline.config import load_phase5_configs


def test_action_space_loads_valid_actions_and_weights() -> None:
    actions, weights = load_action_space(load_phase5_configs()["actions"])
    assert len(actions) == 8
    ids = [a.action_id for a in actions]
    assert len(set(ids)) == len(ids)
    assert math.isclose(sum(weights.values()), 1.0, rel_tol=1e-6)
    for a in actions:
        d = a.to_dict()
        assert d["batch_capacity"] in {50, 100, 250, 500}
        assert d["strategy"] in {"P0", "P1", "P3"}
        assert d["compression_level"] in {0, 1, 6, 9}
        assert d["workers"] >= 1
