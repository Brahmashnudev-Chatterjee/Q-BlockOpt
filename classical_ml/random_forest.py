"""Random Forest reference classifier wrapped in an unscaled Pipeline."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from classical_ml.preprocessing import wrap_in_pipeline


def build_random_forest(cfg: dict[str, Any] | None = None) -> Pipeline:
    p = cfg or {}
    est = RandomForestClassifier(
        n_estimators=int(p.get("n_estimators", 100)),
        max_features=str(p.get("max_features", "sqrt")),
        random_state=int(p.get("random_state", 42)),
        n_jobs=int(p.get("n_jobs", 2)),
    )
    return wrap_in_pipeline(est, scale=False)
