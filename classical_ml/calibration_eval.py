"""Group-safe probability calibration (sigmoid & isotonic) and ECE/Brier diagnostics.

Conventions documented explicitly:
- Multiclass Brier score = mean_i sum_k (p_{ik} - y_{ik})^2  (range [0, 2]; lower is better).
- Top-label ECE = weighted mean |acc(b) - conf(b)| over ``n_bins=10`` equal-width bins in [0, 1].
- Classwise ECE = mean over classes k of weighted |freq_k(b) - mean_p_k(b)| over 10 equal-width bins.
- Calibration is fit strictly via ``StratifiedGroupKFold`` on the TRAINING split ONLY
  (never using validation or reserved test observations).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize

from classical_ml.dataset_loader import CLASS_ORDER
from classical_ml.evaluation import _align_matrix, compute_classification_metrics


def compute_ece(y_true: np.ndarray, y_proba: np.ndarray, class_order: list[str] = list(CLASS_ORDER), n_bins: int = 10) -> tuple[float, float]:
    """Compute (top-label ECE, classwise ECE) using equal-width bins in [0, 1]."""
    yt = np.asarray(y_true, dtype=str)
    p = np.asarray(y_proba, dtype=float)
    n = len(yt)
    if n == 0:
        return 0.0, 0.0

    # Top-label ECE
    conf = np.max(p, axis=1)
    pred_idx = np.argmax(p, axis=1)
    pred_lbl = np.array([class_order[i] for i in pred_idx], dtype=str)
    correct = (pred_lbl == yt).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))

    # Classwise ECE
    yt_bin = label_binarize(yt, classes=class_order)
    cw_vals = []
    for k in range(len(class_order)):
        pk = p[:, k]
        yk = yt_bin[:, k].astype(float)
        c_ece = 0.0
        for b in range(n_bins):
            lo, hi = bins[b], bins[b + 1]
            mask = (pk >= lo) & (pk <= hi if b == n_bins - 1 else pk < hi)
            if np.any(mask):
                c_ece += (mask.sum() / n) * abs(float(yk[mask].mean()) - float(pk[mask].mean()))
        cw_vals.append(c_ece)

    return round(float(ece), 6), round(float(np.mean(cw_vals)), 6)


def fit_group_safe_calibrated_model(
    pipeline_proto: object,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    method: str = "sigmoid",
    n_splits: int = 5,
) -> tuple[CalibratedClassifierCV, float]:
    """Fit ``CalibratedClassifierCV`` using explicit scenario-disjoint ``StratifiedGroupKFold``."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    cv_splits = list(sgkf.split(X_train, y_train, groups_train))
    for tr_i, va_i in cv_splits:
        assert set(np.unique(groups_train[tr_i])).isdisjoint(set(np.unique(groups_train[va_i])))
    cal = CalibratedClassifierCV(estimator=clone(pipeline_proto), method=method, cv=cv_splits)
    t0 = time.perf_counter_ns()
    cal.fit(X_train, y_train)
    cal_time_s = (time.perf_counter_ns() - t0) / 1e9
    return cal, round(float(cal_time_s), 5)


def evaluate_calibrated_predictions(
    model_name: str,
    cal_method: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    y_scores: np.ndarray | None,
    est_classes: np.ndarray,
    cal_time_s: float = 0.0,
    n_bins: int = 10,
) -> dict[str, Any]:
    order = list(CLASS_ORDER)
    m = compute_classification_metrics(y_true, y_pred, y_proba=y_proba, y_scores=y_scores, est_classes=est_classes, class_order=order)
    ece, cw_ece = (None, None)
    if y_proba is not None:
        aligned_p = _align_matrix(np.asarray(y_proba, dtype=float), est_classes, order)
        ece, cw_ece = compute_ece(y_true, aligned_p, class_order=order, n_bins=n_bins)
    return {
        "model": model_name,
        "calibration": cal_method,
        "macro_f1": m["macro_f1"],
        "high_recall": m["high_recall"],
        "roc_auc_ovr_macro": m["roc_auc_ovr_macro"],
        "log_loss": m["log_loss"],
        "brier_multiclass": m["brier_multiclass"],
        "ece": ece,
        "classwise_ece": cw_ece,
        "calibration_time_s": cal_time_s,
    }
