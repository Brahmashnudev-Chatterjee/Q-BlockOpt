"""Decision Tree reference classifier wrapped in an unscaled Pipeline."""

from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from classical_ml.preprocessing import wrap_in_pipeline


def build_decision_tree(cfg: dict[str, Any] | None = None) -> Pipeline:
    p = cfg or {}
    est = DecisionTreeClassifier(
        criterion=str(p.get("criterion", "gini")),
        max_depth=p.get("max_depth", None),
        min_samples_split=int(p.get("min_samples_split", 2)),
        min_samples_leaf=int(p.get("min_samples_leaf", 1)),
        random_state=int(p.get("random_state", 42)),
    )
    return wrap_in_pipeline(est, scale=False)
