"""Dataset summary and correlation analytics for Phase 5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline.schema import PRIMARY_QML_FEATURES


def summarize_phase5_datasets(processed_dir: Path) -> dict[str, Any]:
    cong = pd.read_csv(processed_dir / "congestion_dataset.csv")
    act = pd.read_csv(processed_dir / "action_outcome_dataset.csv")
    corr = cong[list(PRIMARY_QML_FEATURES)].corr().round(4).to_dict()
    action_rank = (
        act.groupby("action_id", as_index=False)[["objective_score", "outcome_tps", "outcome_latency_ms", "outcome_traffic_bytes", "is_pareto_optimal"]]
        .mean()
        .sort_values("objective_score", ascending=False)
        .to_dict(orient="records")
    )
    return {
        "congestion_rows": len(cong),
        "action_rows": len(act),
        "primary_feature_correlation": corr,
        "action_mean_performance": action_rank,
    }
