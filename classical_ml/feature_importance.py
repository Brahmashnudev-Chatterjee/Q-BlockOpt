"""Feature importance extraction utilities for tree-based and linear models."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline


def extract_feature_importances(
    pipeline: Pipeline,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Return normalized feature importances when exposed by the underlying estimator."""
    est = pipeline.named_steps.get("model", pipeline) if hasattr(pipeline, "named_steps") else pipeline
    if hasattr(est, "feature_importances_"):
        vals = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        vals = np.mean(np.abs(np.asarray(est.coef_, dtype=float)), axis=0)
        denom = float(vals.sum())
        if denom > 0:
            vals = vals / denom
    else:
        return []
    return [
        {"feature": name, "importance": round(float(val), 6)}
        for name, val in zip(feature_names, vals)
    ]
