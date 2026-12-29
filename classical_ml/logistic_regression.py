"""Logistic Regression reference classifier wrapped in a scaled Pipeline."""

from __future__ import annotations

from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classical_ml.preprocessing import wrap_in_pipeline


def build_logistic_regression(cfg: dict[str, Any] | None = None) -> Pipeline:
    p = cfg or {}
    est = LogisticRegression(
        C=float(p.get("C", 1.0)),
        solver=str(p.get("solver", "lbfgs")),
        max_iter=int(p.get("max_iter", 2000)),
        random_state=int(p.get("random_state", 42)),
    )
    return wrap_in_pipeline(est, scale=True)
