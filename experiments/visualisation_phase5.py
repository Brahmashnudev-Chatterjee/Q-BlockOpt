"""Publication-quality Phase 5 figures (10 charts x 300-DPI PNG + PDF)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data_pipeline.schema import PRIMARY_QML_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.tight_layout()
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def generate_phase5_figures() -> list[Path]:
    _style()
    proc = PROJECT_ROOT / "datasets" / "processed" / "phase5"
    sim = PROJECT_ROOT / "datasets" / "simulation" / "phase5"
    out = PROJECT_ROOT / "results" / "phase5"
    fig_dir = out / "figures"
    saved: list[Path] = []

    cong = pd.read_csv(proc / "congestion_dataset.csv")
    act = pd.read_csv(proc / "action_outcome_dataset.csv")
    scn = pd.read_csv(sim / "scenarios.csv")
    ws_df = pd.read_csv(out / "aggregated" / "window_sensitivity.csv")

    # 1. Class distribution across splits
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ct = pd.crosstab(cong["split"], cong["future_congestion_level"], normalize="index") * 100.0
    for col in ("low", "moderate", "high"):
        if col not in ct.columns:
            ct[col] = 0.0
    ct[["low", "moderate", "high"]].plot(kind="bar", stacked=True, color=["#2EC4B6", "#FF9F1C", "#FF595E"], ax=ax)
    ax.set_ylabel("Percentage (%)"); ax.set_title("Future Congestion Class Distribution Across Disjoint Splits"); ax.tick_params(axis="x", rotation=0)
    saved.extend(_save(fig, fig_dir, "fig01_class_distribution"))

    # 2. Primary 6 QML feature distributions
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8))
    for ax_i, col in zip(axes.flat, PRIMARY_QML_FEATURES):
        sns.histplot(cong[col], bins=35, color="#00B4D8", ax=ax_i)
        ax_i.set_title(col.replace("_", " ").title(), fontsize=10.5)
    saved.extend(_save(fig, fig_dir, "fig02_primary_feature_distributions"))

    # 3. Correlation heatmap
    fig, ax = plt.subplots(figsize=(8.0, 6.5))
    corr_cols = list(PRIMARY_QML_FEATURES) + ["queue_pressure_index", "congestion_load_product", "future_wait_time_ms"]
    sns.heatmap(cong[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature & Target Correlation Heatmap (Dataset A)")
    saved.extend(_save(fig, fig_dir, "fig03_feature_correlation_heatmap"))

    # 4. Workload & topology coverage
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    scn["workload_profile"].value_counts().plot(kind="bar", color="#9D4EDD", ax=ax1)
    ax1.set_title("Scenarios by Workload Profile"); ax1.tick_params(axis="x", rotation=30)
    scn["topology"].value_counts().plot(kind="bar", color="#2EC4B6", ax=ax2)
    ax2.set_title("Scenarios by Network Topology"); ax2.tick_params(axis="x", rotation=25)
    saved.extend(_save(fig, fig_dir, "fig04_workload_regime_coverage"))

    # 5. Action objective scores
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    sns.boxplot(data=act, x="action_id", y="objective_score", color="#00B4D8", ax=ax)
    ax.set_title("Multi-Objective Utility Score Distribution by Action (Dataset B)")
    ax.tick_params(axis="x", rotation=25)
    saved.extend(_save(fig, fig_dir, "fig05_action_objective_scores"))

    # 6. Action Pareto frontier (sampled scatter)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    samp = act.sample(min(3000, len(act)), random_state=42)
    sns.scatterplot(data=samp, x="outcome_latency_ms", y="outcome_tps", hue="is_pareto_optimal", palette={True: "#2EC4B6", False: "#6c757d"}, alpha=0.55, s=18, ax=ax)
    ax.set_title("Action-Outcome Throughput vs Latency (Pareto Highlight)")
    saved.extend(_save(fig, fig_dir, "fig06_action_pareto_frontier"))

    # 7. Quantum angle scaling [0, pi]
    q_train = np.load(out / "splits" / "X_quantum_train.npy")
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.6))
    for i, ax_i in enumerate(axes.flat):
        sns.histplot(q_train[:, i], bins=30, color="#9D4EDD", ax=ax_i)
        ax_i.set_title(f"q{i}: {PRIMARY_QML_FEATURES[i]} (rad)", fontsize=9.8)
        ax_i.set_xlim(0, np.pi)
    saved.extend(_save(fig, fig_dir, "fig07_quantum_angle_scaling"))

    # 8. Future horizon separation by congestion class
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    sns.boxplot(data=cong, x="future_congestion_level", y="future_wait_time_ms", hue="future_congestion_level", order=["low", "moderate", "high"], palette=["#2EC4B6", "#FF9F1C", "#FF595E"], legend=False, ax=ax)
    ax.set_yscale("log"); ax.set_ylabel("Future Wait Time (ms, log scale)")
    ax.set_title("Future Horizon Wait Time Separation Across Labelled Classes")
    saved.extend(_save(fig, fig_dir, "fig08_future_horizon_separation"))

    # 9. Observation-window sensitivity
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    ax.bar(ws_df["window_s"].astype(str) + "s", ws_df["rows"], color="#3A506B", width=0.48)
    ax.set_xlabel("Observation Window Duration"); ax.set_ylabel("Valid Rows Generated")
    ax.set_title("Observation-Window Sensitivity (0.5s, 1.0s, 2.0s, 5.0s)")
    saved.extend(_save(fig, fig_dir, "fig09_window_size_sensitivity"))

    # 10. Split scenario coverage
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    scn_sp = cong.groupby("split", as_index=False)["scenario_id"].nunique()
    ax.bar(scn_sp["split"], scn_sp["scenario_id"], color="#00B4D8", width=0.5)
    ax.set_ylabel("Unique Disjoint Scenarios"); ax.set_title("Disjoint Scenario Counts by Dataset Split")
    saved.extend(_save(fig, fig_dir, "fig10_split_scenario_coverage"))

    print(f"Generated {len(saved)} Phase 5 figure files ({len(saved) // 2} figures x PNG/PDF) in {fig_dir}")
    return saved
