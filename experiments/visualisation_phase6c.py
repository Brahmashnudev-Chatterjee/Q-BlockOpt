"""Publication-quality Phase 6C figures (10 x 300-DPI PNG + PDF, DEV/VAL ONLY)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"
    fig.tight_layout()
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def generate_phase6c_figures() -> list[Path]:
    _style()
    r6c = PROJECT_ROOT / "results" / "phase6" / "phase6c"
    fig_dir = r6c / "figures"
    saved: list[Path] = []

    cal = pd.read_csv(r6c / "calibration_results.csv")
    noise = pd.read_csv(r6c / "robustness_results.csv")
    miss = pd.read_csv(r6c / "missing_telemetry_results.csv")
    delay = pd.read_csv(r6c / "delayed_telemetry_results.csv")
    stress = pd.read_csv(r6c / "development_stress_results.csv")
    boot = pd.read_csv(r6c / "bootstrap_confidence_intervals.csv")
    par = pd.read_csv(r6c / "classical_model_pareto.csv")

    # 1. Calibration Log Loss & ECE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    cal_p = cal[cal["log_loss"].notna()]
    sns.barplot(data=cal_p, x="model", y="log_loss", hue="calibration", ax=ax1)
    ax1.tick_params(axis="x", rotation=25); ax1.set_title("Log Loss: Uncalibrated vs Group-Safe Calibrated (Val)")
    sns.barplot(data=cal_p, x="model", y="ece", hue="calibration", ax=ax2)
    ax2.tick_params(axis="x", rotation=25); ax2.set_title("Top-Label ECE (10 Bins — Val Split)")
    saved.extend(_save(fig, fig_dir, "fig01_calibration_logloss_ece"))

    # 2. Noise Robustness
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    sns.lineplot(data=noise, x="noise_level_pct", y="macro_f1", hue="model", marker="o", ax=ax)
    ax.set_xlabel("Measurement Noise (% of Train Feature Std)"); ax.set_ylabel("Validation Macro F1")
    ax.set_title("Phase 6C Development: Measurement-Noise Robustness")
    saved.extend(_save(fig, fig_dir, "fig02_noise_robustness"))

    # 3. Missing Telemetry (Isolated vs Contiguous Outage)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    for ax_i, pat in ((ax1, "isolated"), (ax2, "contiguous_outage")):
        sns.lineplot(data=miss[miss["pattern"] == pat], x="target_missing_pct", y="macro_f1", hue="model", marker="o", ax=ax_i)
        ax_i.set_xlabel("Target Missing Rate (%)"); ax_i.set_ylabel("Validation Macro F1")
        ax_i.set_title(f"Missing Telemetry: {pat.replace('_', ' ').title()}")
    saved.extend(_save(fig, fig_dir, "fig03_missing_telemetry_robustness"))

    # 4. Delayed Telemetry (Common-Observation Subset)
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    sns.lineplot(data=delay, x="delay_windows", y="common_macro_f1", hue="model", marker="s", ax=ax)
    ax.set_xlabel("Telemetry Delay (Observation Windows)"); ax.set_ylabel("Macro F1 (Common Val Subset)")
    ax.set_title("Phase 6C Development: Delayed Telemetry Robustness (Same Scenario)")
    saved.extend(_save(fig, fig_dir, "fig04_delayed_telemetry_robustness"))

    # 5. Development Stress Shift (seed 30000+)
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    st_s = stress.sort_values("macro_f1", ascending=True)
    ax.barh(st_s["model"], st_s["macro_f1"], color="#9D4EDD")
    ax.set_xlim(0, 1.05); ax.set_xlabel("Macro F1 (Dev Stress Scenarios — NOT Final OOD)")
    ax.set_title("Phase 6C Development: Distribution-Shift Stress Test (seed 30000+)")
    saved.extend(_save(fig, fig_dir, "fig05_dev_stress_shift"))

    # 6. Scenario Bootstrap CI Forest Plot
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    y_pos = np.arange(len(boot))
    labels = boot["model_a"] + " − " + boot["model_b"]
    ax.errorbar(boot["diff_a_minus_b"], y_pos, xerr=[boot["diff_a_minus_b"] - boot["ci_95_low"], boot["ci_95_high"] - boot["diff_a_minus_b"]], fmt="o", color="#00B4D8", ecolor="#3A506B", capsize=4)
    ax.axvline(0.0, linestyle="--", color="#FF595E")
    ax.set_yticks(y_pos); ax.set_yticklabels(labels)
    ax.set_xlabel("Macro F1 Difference (1,000 Scenario-Cluster Bootstrap Replicates)")
    ax.set_title("Phase 6C Development: Paired Scenario-Level 95% CIs (Val Split)")
    saved.extend(_save(fig, fig_dir, "fig06_bootstrap_ci_forest"))

    # 7. Classical Model Pareto Frontier (Macro F1 vs Latency, colored by Pareto)
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    for flag, color, lbl in ((True, "#2EC4B6", "Pareto-Optimal"), (False, "#6c757d", "Dominated")):
        sub = par[par["is_pareto_optimal"] == flag]
        ax.scatter(sub["single_latency_median_ms"], sub["macro_f1"], s=110, color=color, label=lbl, edgecolors="#0b132b", zorder=3)
    for _, r in par.iterrows():
        ax.annotate(r["model"], (r["single_latency_median_ms"], r["macro_f1"]), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
    ax.set_xscale("log"); ax.set_xlabel("Median Single-Obs Latency (ms, log)"); ax.set_ylabel("Validation Macro F1")
    ax.set_title("Phase 6C Development: Classical Model Pareto Frontier")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig07_classical_pareto_frontier"))

    # 8. Default vs Tuned
    dvt_p = r6c / "default_vs_tuned.csv"
    if dvt_p.exists():
        dvt = pd.read_csv(dvt_p)
        fig, ax = plt.subplots(figsize=(9.0, 4.6))
        x = np.arange(len(dvt)); w = 0.36
        ax.bar(x - w / 2, dvt["default_val_macro_f1"], w, label="Default", color="#3A506B")
        ax.bar(x + w / 2, dvt["tuned_val_macro_f1"], w, label="Tuned (3-fold Group CV)", color="#2EC4B6")
        ax.set_xticks(x); ax.set_xticklabels(dvt["model"], rotation=25); ax.set_ylim(0.75, 0.95)
        ax.set_ylabel("Validation Macro F1"); ax.set_title("Phase 6C Development: Default vs Tuned Models")
        ax.legend()
        saved.extend(_save(fig, fig_dir, "fig08_default_vs_tuned"))

    # 9. Matched Training-Size Learning Curves
    ms_p = r6c / "matched_subset_results.csv"
    if ms_p.exists():
        ms = pd.read_csv(ms_p)
        fig, ax = plt.subplots(figsize=(9.0, 4.8))
        sns.lineplot(data=ms, x="train_size", y="val_macro_f1", hue="model", marker="o", ax=ax)
        ax.set_xscale("log"); ax.set_xlabel("Training Observations (Nested Subsets, log scale)"); ax.set_ylabel("Validation Macro F1")
        ax.set_title("Phase 6C Development: Matched Training-Size Curves (Val Split)")
        saved.extend(_save(fig, fig_dir, "fig09_matched_training_sizes"))

    # 10. Feature Ablation (Leave-One-Feature-Out Delta)
    ab_p = r6c / "feature_ablation_results.csv"
    if ab_p.exists():
        ab = pd.read_csv(ab_p)
        piv = ab.pivot_table(index="dropped_feature", columns="model", values="delta_macro_f1")
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        sns.heatmap(piv, annot=True, fmt="+.4f", cmap="RdBu", center=0.0, ax=ax)
        ax.set_title("Phase 6C Development: Leave-One-Feature-Out Δ Macro F1")
        saved.extend(_save(fig, fig_dir, "fig10_feature_ablation_heatmap"))

    print(f"Generated {len(saved)} Phase 6C figure files ({len(saved)//2} figures x PNG/PDF) in {fig_dir}")
    return saved
