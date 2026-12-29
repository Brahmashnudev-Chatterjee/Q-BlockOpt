"""Support Vector Machine (RBF kernel) reference classifier in scaled Pipeline."""

from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from classical_ml.preprocessing import wrap_in_pipeline


def build_svm(cfg: dict[str, Any] | None = None) -> Pipeline:
    p = cfg or {}
    est = SVC(
        kernel=str(p.get("kernel", "rbf")),
        C=float(p.get("C", 1.0)),
        gamma=p.get("gamma", "scale"),
        probability=bool(p.get("probability", False)),
        random_state=int(p.get("random_state", 42)),
    )
    return wrap_in_pipeline(est, scale=True)
