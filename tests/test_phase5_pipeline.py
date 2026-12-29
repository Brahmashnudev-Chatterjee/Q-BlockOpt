"""End-to-end integration test for Phase 5 dataset generation pipeline (quick mode)."""

from __future__ import annotations

from data_pipeline.config import load_phase5_configs
from data_pipeline.data_validator import validate_action_outcome_dataset, validate_congestion_dataset
from data_pipeline.dataset_generator import generate_phase5_datasets
from data_pipeline.dataset_splitter import split_by_column
from data_pipeline.leakage_detector import audit_no_leakage
from data_pipeline.schema import ALL_INPUT_FEATURES


def test_phase5_quick_generation_valid_and_leakage_free() -> None:
    cfgs = load_phase5_configs()
    res = generate_phase5_datasets(cfgs, window_s_override=1.0, max_scenarios_per_split=2, action_sample_stride=10)
    cong_df = res["congestion_df"]
    act_df = res["action_outcome_df"]
    assert len(cong_df) > 200
    assert len(act_df) > 100
    assert res["stats"]["excluded_windows"] == 10  # 10 scenarios x 1 trailing incomplete window
    assert validate_congestion_dataset(cong_df)["valid"] is True
    assert validate_action_outcome_dataset(act_df)["valid"] is True
    splits = split_by_column(cong_df)
    assert audit_no_leakage(cong_df, list(ALL_INPUT_FEATURES), splits)["leakage_free"] is True

    # Verify window override uses matching horizon (no 0-row bug on 2.0s/5.0s windows!)
    res_2s = generate_phase5_datasets(cfgs, window_s_override=2.0, max_scenarios_per_split=1, action_sample_stride=50)
    assert len(res_2s["congestion_df"]) > 20
    res_5s = generate_phase5_datasets(cfgs, window_s_override=5.0, max_scenarios_per_split=1, action_sample_stride=50)
    assert len(res_5s["congestion_df"]) > 5
