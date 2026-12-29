"""Dataset quality diagnostics (class balance, missingness, scenario diversity)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from data_pipeline.schema import PRIMARY_QML_FEATURES


def compute_quality_report(cong_df: pd.DataFrame, action_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize statistical health and coverage of both Phase 5 datasets."""
    class_dist = cong_df["future_congestion_level"].value_counts(normalize=False).to_dict()
    class_pct = {k: round(v / max(1, len(cong_df)) * 100.0, 2) for k, v in class_dist.items()}
    split_dist = cong_df["split"].value_counts().to_dict()
    split_class = {
        str(sp): grp["future_congestion_level"].value_counts().to_dict()
        for sp, grp in cong_df.groupby("split")
    }
    feat_summary = {}
    for col in PRIMARY_QML_FEATURES:
        s = cong_df[col]
        feat_summary[col] = {
            "min": round(float(s.min()), 4),
            "median": round(float(s.median()), 4),
            "mean": round(float(s.mean()), 4),
            "max": round(float(s.max()), 4),
            "std": round(float(s.std()), 4),
            "nulls": int(s.isna().sum()),
        }
    return {
        "congestion_rows": int(len(cong_df)),
        "action_outcome_rows": int(len(action_df)),
        "unique_scenarios": int(cong_df["scenario_id"].nunique()),
        "unique_runs": int(cong_df["run_id"].nunique()),
        "class_distribution": {str(k): int(v) for k, v in class_dist.items()},
        "class_distribution_pct": class_pct,
        "split_row_counts": {str(k): int(v) for k, v in split_dist.items()},
        "split_class_distribution": split_class,
        "primary_feature_summary": feat_summary,
        "pareto_optimal_action_count": int(action_df["is_pareto_optimal"].sum()) if "is_pareto_optimal" in action_df.columns else 0,
    }
