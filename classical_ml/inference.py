"""Single-observation classical inference wrapper with range checks & latency."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from classical_ml.dataset_loader import CLASS_ORDER, PRIMARY_FEATURES


def predict_single_observation(
    pipeline: object,
    features: dict[str, float] | list[float] | np.ndarray,
    train_bounds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Predict congestion class, probabilities/decision scores, warnings & latency."""
    if isinstance(features, dict):
        x = np.array([[float(features[c]) for c in PRIMARY_FEATURES]], dtype=float)
        feat_dict = {c: float(features[c]) for c in PRIMARY_FEATURES}
    else:
        arr = np.asarray(features, dtype=float).reshape(1, len(PRIMARY_FEATURES))
        x = arr
        feat_dict = {c: float(arr[0, i]) for i, c in enumerate(PRIMARY_FEATURES)}

    warnings: list[str] = []
    if train_bounds:
        for col, (lo, hi) in train_bounds.items():
            val = feat_dict[col]
            if val < lo or val > hi:
                warnings.append(f"{col}={val:.3g} outside training range [{lo:.3g}, {hi:.3g}]")

    t0 = time.perf_counter_ns()
    pred_label = str(pipeline.predict(x)[0])  # type: ignore[union-attr]
    latency_ms = (time.perf_counter_ns() - t0) / 1e6

    est = pipeline.named_steps.get("model", pipeline) if hasattr(pipeline, "named_steps") else pipeline  # type: ignore[union-attr]
    classes = [str(c) for c in getattr(est, "classes_", CLASS_ORDER)]
    proba_map: dict[str, float] | None = None
    score_map: dict[str, float] | None = None
    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(x)[0]  # type: ignore[union-attr]
            proba_map = {cls: round(float(probs[i]), 6) for i, cls in enumerate(classes)}
        except Exception:
            proba_map = None
    if proba_map is None and hasattr(pipeline, "decision_function"):
        try:
            scores = np.asarray(pipeline.decision_function(x), dtype=float).ravel()  # type: ignore[union-attr]
            score_map = {classes[i]: round(float(scores[i]), 6) for i in range(min(len(classes), len(scores)))}
        except Exception:
            score_map = None

    return {
        "predicted_class": pred_label,
        "probabilities": proba_map,
        "decision_scores": score_map,
        "latency_ms": round(float(latency_ms), 5),
        "range_warnings": warnings,
        "inputs": feat_dict,
    }
