"""Comprehensive multiclass classification metrics with strict null semantics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from classical_ml.dataset_loader import CLASS_ORDER


def _multiclass_brier(y_true_bin: np.ndarray, y_proba: np.ndarray) -> float:
    return float(np.mean(np.sum((y_proba - y_true_bin) ** 2, axis=1)))


def _align_matrix(mat: np.ndarray, est_classes: np.ndarray, target_order: list[str]) -> np.ndarray:
    """Align probability or decision-score columns to canonical ``CLASS_ORDER``."""
    out = np.zeros((mat.shape[0], len(target_order)), dtype=float)
    cls_list = [str(c) for c in est_classes]
    for j, c in enumerate(target_order):
        if c in cls_list:
            out[:, j] = mat[:, cls_list.index(c)]
    return out


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    y_scores: np.ndarray | None = None,
    est_classes: np.ndarray | None = None,
    class_order: tuple[str, ...] | list[str] = CLASS_ORDER,
) -> dict[str, Any]:
    """Compute full Phase 6B metric suite; unavailable metrics return ``None`` + reason."""
    order = list(class_order)
    yt = np.asarray(y_true, dtype=str)
    yp = np.asarray(y_pred, dtype=str)
    yt_bin = label_binarize(yt, classes=order)

    # Per-class recall to extract high-congestion recall cleanly
    _, rec_cls, _, _ = precision_recall_fscore_support(yt, yp, labels=order, zero_division=0)
    high_recall = float(rec_cls[order.index("high")]) if "high" in order else None

    out: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(yt, yp)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, yp)), 6),
        "macro_precision": round(float(precision_score(yt, yp, labels=order, average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(yt, yp, labels=order, average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(yt, yp, labels=order, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(yt, yp, labels=order, average="weighted", zero_division=0)), 6),
        "high_recall": round(high_recall, 6) if high_recall is not None else None,
        "mcc": round(float(matthews_corrcoef(yt, yp)), 6),
        "cohen_kappa": round(float(cohen_kappa_score(yt, yp)), 6),
        "roc_auc_ovr_macro": None,
        "avg_precision_macro": None,
        "log_loss": None,
        "brier_multiclass": None,
        "unavailable_reason": None,
    }

    score_mat = None
    if y_proba is not None and est_classes is not None:
        aligned_p = _align_matrix(np.asarray(y_proba, dtype=float), est_classes, order)
        row_sums = aligned_p.sum(axis=1, keepdims=True)
        aligned_p = np.where(row_sums > 0, aligned_p / np.maximum(1e-12, row_sums), 1.0 / len(order))
        score_mat = aligned_p
        lex_order = sorted(order)
        lex_idx = [order.index(c) for c in lex_order]
        out["log_loss"] = round(float(log_loss(yt, aligned_p[:, lex_idx], labels=lex_order)), 6)
        out["brier_multiclass"] = round(_multiclass_brier(yt_bin, aligned_p), 6)
    elif y_scores is not None and est_classes is not None:
        s_arr = np.asarray(y_scores, dtype=float)
        if s_arr.ndim == 2 and s_arr.shape[1] == len(order):
            score_mat = _align_matrix(s_arr, est_classes, order)
        out["unavailable_reason"] = "Model configured without calibrated probabilities (probability=False); log_loss and brier_multiclass are null; decision_function used for ROC-AUC/AP where applicable."
    else:
        out["unavailable_reason"] = "Predictor exposes neither probability nor decision-score outputs."

    if score_mat is not None and len(np.unique(yt)) == len(order):
        try:
            out["roc_auc_ovr_macro"] = round(float(roc_auc_score(yt_bin, score_mat, average="macro", multi_class="ovr")), 6)
        except ValueError:
            out["roc_auc_ovr_macro"] = None
        try:
            out["avg_precision_macro"] = round(float(average_precision_score(yt_bin, score_mat, average="macro")), 6)
        except ValueError:
            out["avg_precision_macro"] = None

    return out


def compute_per_class_metrics(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_order: tuple[str, ...] | list[str] = CLASS_ORDER,
) -> list[dict[str, Any]]:
    order = list(class_order)
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=order, zero_division=0)
    return [
        {
            "model": model_name,
            "class": cls,
            "precision": round(float(prec[i]), 6),
            "recall": round(float(rec[i]), 6),
            "f1": round(float(f1[i]), 6),
            "support": int(sup[i]),
        }
        for i, cls in enumerate(order)
    ]
