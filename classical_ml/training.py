"""Model factory and leak-free StratifiedGroupKFold training orchestration."""

from __future__ import annotations

from typing import Any
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from classical_ml.baseline_models import build_majority_baseline
from classical_ml.decision_tree import build_decision_tree
from classical_ml.evaluation import compute_classification_metrics
from classical_ml.gradient_boosting import build_gradient_boosting
from classical_ml.logistic_regression import build_logistic_regression
from classical_ml.neural_network import build_mlp
from classical_ml.random_forest import build_random_forest
from classical_ml.svm import build_svm


def build_all_principal_models(cfg: dict[str, Any]) -> dict[str, object]:
    """Build the 1 sklearn dummy baseline + 6 principal Phase 6B classical models."""
    m = cfg["models"]
    return {
        "dummy_majority": build_majority_baseline(),
        "logistic_regression": build_logistic_regression(m["logistic_regression"]),
        "decision_tree": build_decision_tree(m["decision_tree"]),
        "random_forest": build_random_forest(m["random_forest"]),
        "svm_rbf": build_svm(m["svm"]),
        "gradient_boosting": build_gradient_boosting(m["gradient_boosting"]),
        "mlp_32_16": build_mlp(m["mlp"]),
    }


def _safe_proba_and_scores(pipe: object, X: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    est = pipe.named_steps.get("model", pipe) if hasattr(pipe, "named_steps") else pipe  # type: ignore[union-attr]
    est_classes = getattr(est, "classes_", None)
    proba = None
    scores = None
    if hasattr(pipe, "predict_proba"):
        try:
            proba = pipe.predict_proba(X)  # type: ignore[union-attr]
        except Exception:
            proba = None
    if proba is None and hasattr(pipe, "decision_function"):
        try:
            scores = pipe.decision_function(X)  # type: ignore[union-attr]
        except Exception:
            scores = None
    return proba, scores, est_classes


def run_stratified_group_cv(
    model_name: str,
    pipeline_proto: object,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    n_splits: int = 5,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run leak-free StratifiedGroupKFold (preprocessing fit inside EACH fold!)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    fold_rows: list[dict[str, Any]] = []
    conv_warnings: list[str] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(X_train, y_train, groups_train)):
        # Strict group separation check per fold
        g_tr = set(np.unique(groups_train[tr_idx]).tolist())
        g_va = set(np.unique(groups_train[va_idx]).tolist())
        assert g_tr.isdisjoint(g_va), f"Group overlap in fold {fold_idx} for {model_name}!"

        pipe = clone(pipeline_proto)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe.fit(X_train[tr_idx], y_train[tr_idx])
            for w in caught:
                conv_warnings.append(f"fold_{fold_idx}:{w.category.__name__}:{w.message}")

        yp = pipe.predict(X_train[va_idx])
        proba, scores, est_cls = _safe_proba_and_scores(pipe, X_train[va_idx])
        m = compute_classification_metrics(y_train[va_idx], yp, y_proba=proba, y_scores=scores, est_classes=est_cls)
        n_iter = None
        est = pipe.named_steps.get("model", pipe) if hasattr(pipe, "named_steps") else pipe  # type: ignore[union-attr]
        if hasattr(est, "n_iter_"):
            raw_it = getattr(est, "n_iter_")
            n_iter = int(raw_it) if np.ndim(raw_it) == 0 else int(np.max(raw_it))

        fold_rows.append({
            "model": model_name,
            "fold": fold_idx,
            "train_rows": int(len(tr_idx)),
            "val_rows": int(len(va_idx)),
            "train_groups": int(len(g_tr)),
            "val_groups": int(len(g_va)),
            "group_overlap": 0,
            "n_iter": n_iter,
            **m,
        })

    return fold_rows, conv_warnings
