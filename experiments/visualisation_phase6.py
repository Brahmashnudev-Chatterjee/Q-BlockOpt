"""Publication-quality Phase 6B development/validation figures (12 x PNG 300 DPI + PDF).

Every figure is explicitly labelled as DEVELOPMENT / VALIDATION results (never final test!).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, confusion_matrix, precision_recall_curve, roc_curve, roc_auc_score
from sklearn.preprocessing import label_binarize

from classical_ml.dataset_loader import CLASS_ORDER

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.tight_layout()
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def generate_phase6b_figures() -> list[Path]:
    _style()
    r6 = PROJECT_ROOT / "results" / "phase6"
    agg = r6 / "aggregated"
    fig_dir = r6 / "figures"
    saved: list[Path] = []

    comp = pd.read_csv(agg / "model_comparison.csv").sort_values("macro_f1", ascending=True)
    cv = pd.read_csv(r6 / "raw" / "grouped_cv_results.csv")
    pc = pd.read_csv(agg / "per_class_metrics.csv")
    res = pd.read_csv(agg / "resource_metrics.csv")
    preds = pd.read_csv(r6 / "predictions" / "validation_predictions.csv")

    # 1. Validation Accuracy
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.barh(comp["model"], comp["accuracy"], color="#00B4D8")
    ax.set_xlim(0, 1.05); ax.set_xlabel("Accuracy (Validation Split)")
    ax.set_title("Phase 6B Development: Validation Accuracy Comparison (Not Final Test)")
    saved.extend(_save(fig, fig_dir, "fig01_val_accuracy"))

    # 2. Validation Macro F1
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.barh(comp["model"], comp["macro_f1"], color="#2EC4B6")
    ax.set_xlim(0, 1.05); ax.set_xlabel("Macro F1 (Primary Metric — Validation Split)")
    ax.set_title("Phase 6B Development: Validation Macro F1 Comparison (Not Final Test)")
    saved.extend(_save(fig, fig_dir, "fig02_val_macro_f1"))

    # 3. Balanced Accuracy
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.barh(comp["model"], comp["balanced_accuracy"], color="#9D4EDD")
    ax.set_xlim(0, 1.05); ax.set_xlabel("Balanced Accuracy (Validation Split)")
    ax.set_title("Phase 6B Development: Balanced Accuracy Comparison (Not Final Test)")
    saved.extend(_save(fig, fig_dir, "fig03_val_balanced_accuracy"))

    # 4. Per-class precision, recall, F1 heatmap
    piv = pc.pivot_table(index="model", columns="class", values="f1")[list(CLASS_ORDER)]
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, ax=ax)
    ax.set_title("Phase 6B Development: Per-Class F1 Heatmap (Validation Split)")
    saved.extend(_save(fig, fig_dir, "fig04_per_class_f1_heatmap"))

    # 5. Confusion matrices (6 principal models in 2x3 grid)
    principal = ["logistic_regression", "decision_tree", "random_forest", "svm_rbf", "gradient_boosting", "mlp_32_16"]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 8.0))
    for ax_i, mname in zip(axes.flat, principal):
        sub = preds[preds["model"] == mname]
        cm = confusion_matrix(sub["y_true"], sub["y_pred"], labels=list(CLASS_ORDER))
        ConfusionMatrixDisplay(cm, display_labels=list(CLASS_ORDER)).plot(ax=ax_i, colorbar=False, cmap="Blues")
        ax_i.grid(False)
        ax_i.set_title(f"{mname} (Val)", fontsize=10)
    fig.suptitle("Phase 6B Development: Validation Confusion Matrices (Not Final Test)", fontweight="bold")
    saved.extend(_save(fig, fig_dir, "fig05_confusion_matrices"))

    # 6. Multiclass macro-average ROC curves (where probabilities or scores exist)
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for mname in principal:
        sub = preds[preds["model"] == mname]
        if sub["prob_low"].notna().all():
            smat = sub[["prob_low", "prob_moderate", "prob_high"]].to_numpy(dtype=float)
        elif sub["score_low"].notna().all():
            smat = sub[["score_low", "score_moderate", "score_high"]].to_numpy(dtype=float)
        else:
            continue
        yt_bin = label_binarize(sub["y_true"].to_numpy(dtype=str), classes=list(CLASS_ORDER))
        fpr, tpr, _ = roc_curve(yt_bin.ravel(), smat.ravel())
        auc = roc_auc_score(yt_bin, smat, average="macro", multi_class="ovr")
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{mname} (macro AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#6c757d")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Phase 6B Development: Multiclass ROC Curves (Validation Split)")
    ax.legend(fontsize=8.5)
    saved.extend(_save(fig, fig_dir, "fig06_multiclass_roc"))

    # 7. Precision-Recall curves (micro-averaged visual with macro AP)
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for mname in principal:
        sub = preds[preds["model"] == mname]
        if sub["prob_low"].notna().all():
            smat = sub[["prob_low", "prob_moderate", "prob_high"]].to_numpy(dtype=float)
        elif sub["score_low"].notna().all():
            smat = sub[["score_low", "score_moderate", "score_high"]].to_numpy(dtype=float)
        else:
            continue
        yt_bin = label_binarize(sub["y_true"].to_numpy(dtype=str), classes=list(CLASS_ORDER))
        prec, rec, _ = precision_recall_curve(yt_bin.ravel(), smat.ravel())
        ap = average_precision_score(yt_bin, smat, average="macro")
        ax.plot(rec, prec, linewidth=1.8, label=f"{mname} (macro AP={ap:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Phase 6B Development: Multiclass PR Curves (Validation Split)")
    ax.legend(fontsize=8.5)
    saved.extend(_save(fig, fig_dir, "fig07_multiclass_pr"))

    # 8. Grouped CV Macro F1 distribution
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.boxplot(data=cv, x="model", y="macro_f1", color="#00B4D8", ax=ax)
    sns.stripplot(data=cv, x="model", y="macro_f1", color="#0b132b", size=5, alpha=0.8, ax=ax)
    ax.tick_params(axis="x", rotation=25); ax.set_ylabel("Macro F1 (5-Fold StratifiedGroupKFold)")
    ax.set_title("Phase 6B Development: Scenario-Grouped CV Score Distributions")
    saved.extend(_save(fig, fig_dir, "fig08_grouped_cv_macro_f1"))

    # 9. Training time comparison
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    rs = res.sort_values("train_wall_s", ascending=True)
    ax.barh(rs["model"], rs["train_wall_s"], color="#FF9F1C")
    ax.set_xlabel("Wall-Clock Training Time (s)")
    ax.set_title("Phase 6B Development: Training Time Comparison (Full Train Split)")
    saved.extend(_save(fig, fig_dir, "fig09_training_time"))

    # 10. Inference latency comparison (median vs P95 single observation)
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    x = np.arange(len(res)); w = 0.36
    ax.bar(x - w / 2, res["single_latency_median_ms"], w, label="Median (ms)", color="#2EC4B6")
    ax.bar(x + w / 2, res["single_latency_p95_ms"], w, label="P95 (ms)", color="#FF595E")
    ax.set_xticks(x); ax.set_xticklabels(res["model"], rotation=25); ax.set_ylabel("Single-Obs Pipeline Latency (ms)")
    ax.set_title("Phase 6B Development: Single-Observation Inference Latency (ms)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig10_inference_latency"))

    # 11. Peak process RSS memory
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.barh(res["model"], res["peak_rss_mb"], color="#3A506B")
    ax.set_xlabel("Absolute Peak Process RSS (MB)")
    ax.set_title("Phase 6B Development: Peak Process RSS Memory (Not Incremental)")
    saved.extend(_save(fig, fig_dir, "fig11_peak_memory"))

    # 12. Macro F1 vs Inference Latency trade-off (log x-axis avoids label clustering)
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    trade = comp[comp["single_latency_median_ms"].notna()].sort_values("single_latency_median_ms").reset_index(drop=True)
    ax.scatter(trade["single_latency_median_ms"], trade["macro_f1"], s=110, color="#00B4D8", edgecolors="#0b132b", zorder=3)
    offsets = {
        "dummy_majority": (8, 6),
        "decision_tree": (-45, -18),
        "logistic_regression": (-92, 4),
        "svm_rbf": (10, -14),
        "mlp_32_16": (10, 8),
        "gradient_boosting": (10, 0),
        "random_forest": (-65, -18),
    }
    for _, r in trade.iterrows():
        ox, oy = offsets.get(str(r["model"]), (8, 4))
        ax.annotate(r["model"], (r["single_latency_median_ms"], r["macro_f1"]), textcoords="offset points", xytext=(ox, oy), fontsize=8.5, arrowprops=dict(arrowstyle="-", color="#6c757d", lw=0.7))
    ax.set_xscale("log")
    ax.set_xlabel("Median Single-Observation Latency (ms, log scale)"); ax.set_ylabel("Validation Macro F1")
    ax.set_title("Phase 6B Development: Macro F1 vs Inference Latency Trade-Off (Val Split)")
    saved.extend(_save(fig, fig_dir, "fig12_f1_vs_latency_tradeoff"))

    print(f"Generated {len(saved)} Phase 6B figure files ({len(saved)//2} figures x PNG/PDF) in {fig_dir}")
    return saved
