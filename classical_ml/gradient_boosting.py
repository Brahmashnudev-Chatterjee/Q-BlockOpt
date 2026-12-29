"""Gradient Boosting reference classifier wrapped in an unscaled Pipeline."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

from classical_ml.preprocessing import wrap_in_pipeline


def build_gradient_boosting(cfg: dict[str, Any] | None = None) -> Pipeline:
    p = cfg or {}
    est = GradientBoostingClassifier(
        n_estimators=int(p.get("n_estimators", 100)),
        learning_rate=float(p.get("learning_rate", 0.1)),
        max_depth=int(p.get("max_depth", 3)),
        random_state=int(p.get("random_state", 42)),
    )
    return wrap_in_pipeline(est, scale=False)
