"""Multilayer Perceptron (32, 16) reference classifier in scaled Pipeline."""

from __future__ import annotations

from typing import Any

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from classical_ml.preprocessing import wrap_in_pipeline


def build_mlp(cfg: dict[str, Any] | None = None) -> Pipeline:
    p = cfg or {}
    hls = tuple(int(x) for x in p.get("hidden_layer_sizes", (32, 16)))
    est = MLPClassifier(
        hidden_layer_sizes=hls,
        activation=str(p.get("activation", "relu")),
        solver=str(p.get("solver", "adam")),
        alpha=float(p.get("alpha", 0.0001)),
        learning_rate_init=float(p.get("learning_rate_init", 0.001)),
        max_iter=int(p.get("max_iter", 500)),
        early_stopping=bool(p.get("early_stopping", False)),
        random_state=int(p.get("random_state", 42)),
    )
    return wrap_in_pipeline(est, scale=True)
