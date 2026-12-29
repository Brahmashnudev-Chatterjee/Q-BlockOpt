"""Tests for Phase 5 canonical schema and YAML configuration loading."""

from __future__ import annotations

from data_pipeline.config import load_phase5_configs
from data_pipeline.schema import (
    ACTION_OUTCOME_COLUMNS,
    ALL_INPUT_FEATURES,
    AUXILIARY_FEATURES,
    CONGESTION_CLASSES,
    FUTURE_TARGET_COLUMNS,
    IDENTIFIER_COLUMNS,
    PRIMARY_QML_FEATURES,
)


def test_schema_tuples_disjoint_and_complete() -> None:
    assert len(PRIMARY_QML_FEATURES) == 6
    assert len(AUXILIARY_FEATURES) == 12
    assert ALL_INPUT_FEATURES == PRIMARY_QML_FEATURES + AUXILIARY_FEATURES
    assert set(ALL_INPUT_FEATURES).isdisjoint(FUTURE_TARGET_COLUMNS)
    assert set(ALL_INPUT_FEATURES).isdisjoint(IDENTIFIER_COLUMNS)
    assert CONGESTION_CLASSES == ("low", "moderate", "high")
    assert "objective_score" in ACTION_OUTCOME_COLUMNS
    assert "is_pareto_optimal" in ACTION_OUTCOME_COLUMNS


def test_load_phase5_configs_contains_all_sections() -> None:
    cfgs = load_phase5_configs()
    assert set(cfgs.keys()) == {"phase5", "schema", "labels", "actions"}
    total_scn = sum(v["scenarios"] for v in cfgs["phase5"]["splits"].values())
    assert total_scn >= 150
    assert cfgs["labels"]["primary_method"] == "train_quantile_composite"
    assert len(cfgs["actions"]["actions"]) == 8
