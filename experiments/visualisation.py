"""Publication-quality Phase 1 visualisations generated strictly from real benchmark logs.

Every chart is saved as both 300-DPI PNG and vector PDF inside
``results/phase1/figures/``. No hypothetical or fabricated values are plotted.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless Windows execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Consistent publication-oriented styling
PALETTE = {
    "cyan": "#00D4FF",
    "purple": "#9D4EDD",
    "teal": "#2EC4B6",
    "amber": "#FF9F1C",
    "coral": "#FF595E",
    "navy": "#0B132B",
    "slate": "#3A506B",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def _err_arrays(df: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Build asymmetric non-negative error bars from CI95 low/high columns."""
    mean_col = f"{metric}_mean"
    low_col = f"{metric}_ci95_low"
    high_col = f"{metric}_ci95_high"
    if low_col not in df.columns or high_col not in df.columns:
        zeros = np.zeros(len(df))
        return zeros, zeros
    means = df[mean_col].to_numpy(dtype=float)
    lows = df[low_col].fillna(df[mean_col]).to_numpy(dtype=float)
    highs = df[high_col].fillna(df[mean_col]).to_numpy(dtype=float)
    return np.maximum(0.0, means - lows), np.maximum(0.0, highs - means)


def generate_phase1_figures(results_dir: Path | None = None) -> list[Path]:
    """Generate all 12 required Phase 1 figures from exported CSV files."""
    _configure_style()
    if results_dir is None:
        results_dir = PROJECT_ROOT / "results" / "phase1"

    raw_path = results_dir / "raw" / "baseline_benchmark_raw.csv"
    sum_path = results_dir / "aggregated" / "baseline_benchmark_summary.csv"
    lat_path = results_dir / "raw" / "transaction_latency.csv"
    queue_path = results_dir / "raw" / "mode_b_queue_trace.csv"
    fig_dir = results_dir / "figures"

    if not raw_path.exists() or not sum_path.exists():
        raise FileNotFoundError(
            f"Missing benchmark CSVs under {results_dir}. Run `python main.py benchmark` first."
        )

    raw_df = pd.read_csv(raw_path)
    sum_df = pd.read_csv(sum_path)
    saved_paths: list[Path] = []

    main_sum = sum_df[sum_df["experiment_suite"] == "main_volume_scaling"].sort_values("num_transactions")
    main_raw = raw_df[raw_df["experiment_suite"] == "main_volume_scaling"].sort_values("num_transactions")
    vols = main_sum["num_transactions"].to_numpy(dtype=float)
    x_pos = np.arange(len(main_sum))
    x_labels = [f"{int(v):,}" for v in vols]

    # 1. Transaction volume vs throughput
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x_pos, main_sum["tps_mean"], marker="o", linewidth=2.2, color=PALETTE["slate"], label="G1 Sequential Mean TPS")
    for _, row in main_sum.iterrows():
        idx = int(np.where(vols == row["num_transactions"])[0][0])
        ax.annotate(f"{row['tps_mean']:.0f}", (idx, row["tps_mean"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel("Transaction Volume (count)")
    ax.set_ylabel("Committed Throughput (TPS)")
    ax.set_title("G1 Baseline: Transaction Volume vs. Throughput (Mode A, Wall-Clock)")
    ax.legend()
    saved_paths.extend(_save_fig(fig, fig_dir, "fig01_volume_vs_throughput"))

    # 2. Transaction volume vs total processing time
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x_pos, main_sum["elapsed_s_mean"], color=PALETTE["teal"], edgecolor="white", width=0.58)
    for idx, val in enumerate(main_sum["elapsed_s_mean"]):
        ax.text(idx, val + max(main_sum["elapsed_s_mean"]) * 0.02, f"{val:.2f}s", ha="center", fontsize=8.5)
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel("Transaction Volume (count)")
    ax.set_ylabel("Total Elapsed Processing Time (seconds)")
    ax.set_title("G1 Baseline: Transaction Volume vs. Total Processing Time")
    saved_paths.extend(_save_fig(fig, fig_dir, "fig02_volume_vs_processing_time"))

    # 3. Transaction volume vs mean latency
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x_pos, main_sum["mean_latency_ms_mean"], marker="s", linewidth=2.2, color=PALETTE["purple"], label="Mean Commit Latency")
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel("Transaction Volume (count)")
    ax.set_ylabel("Mean Transaction Latency (ms)")
    ax.set_title("G1 Baseline: Transaction Volume vs. Mean Commit Latency")
    ax.legend()
    saved_paths.extend(_save_fig(fig, fig_dir, "fig03_volume_vs_mean_latency"))

    # 4. P50, P95, and P99 latency comparison
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    width = 0.25
    ax.bar(x_pos - width, main_sum["median_latency_ms_mean"], width, label="P50 (Median)", color=PALETTE["teal"])
    ax.bar(x_pos, main_sum["p95_latency_ms_mean"], width, label="P95", color=PALETTE["amber"])
    ax.bar(x_pos + width, main_sum["p99_latency_ms_mean"], width, label="P99", color=PALETTE["coral"])
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel("Transaction Volume (count)")
    ax.set_ylabel("Transaction Latency (ms)")
    ax.set_title("G1 Baseline: P50, P95, and P99 Commit Latency by Volume")
    ax.legend()
    saved_paths.extend(_save_fig(fig, fig_dir, "fig04_latency_percentiles"))

    # 5. Transaction latency distribution (canonical seed)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    if lat_path.exists() and lat_path.stat().st_size > 10:
        lat_df = pd.read_csv(lat_path)
        lat_main = lat_df[lat_df["experiment_suite"] == "main_volume_scaling"]
        if not lat_main.empty:
            target_vol = int(lat_main["num_transactions"].max())
            sample_vals = lat_main[lat_main["num_transactions"] == target_vol]["latency_ms"].to_numpy()
            sns.histplot(sample_vals, bins=40, kde=True, color=PALETTE["slate"], ax=ax)
            ax.axvline(float(np.median(sample_vals)), color=PALETTE["teal"], linestyle="--", label=f"P50 = {np.median(sample_vals):.1f} ms")
            ax.axvline(float(np.percentile(sample_vals, 95)), color=PALETTE["amber"], linestyle="--", label=f"P95 = {np.percentile(sample_vals, 95):.1f} ms")
            ax.axvline(float(np.percentile(sample_vals, 99)), color=PALETTE["coral"], linestyle="--", label=f"P99 = {np.percentile(sample_vals, 99):.1f} ms")
            ax.set_title(f"G1 Transaction Latency Distribution (Uniform, n={target_vol:,}, seed=42)")
            ax.legend()
        else:
            ax.text(0.5, 0.5, "No latency rows available", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "transaction_latency.csv not found", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("End-to-End Commit Latency (ms)")
    ax.set_ylabel("Transaction Count")
    saved_paths.extend(_save_fig(fig, fig_dir, "fig05_latency_distribution"))

    # 6. Mempool queue size over simulated time (Mode B SIMULATED)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    if queue_path.exists() and queue_path.stat().st_size > 10:
        q_df = pd.read_csv(queue_path)
        for (pattern, rate), g in q_df.groupby(["arrival_pattern", "arrival_rate_tps"]):
            g_sorted = g.sort_values("sim_time_s")
            # Downsample uniformly if huge for crisp vector PDF rendering
            if len(g_sorted) > 1500:
                idx_sample = np.linspace(0, len(g_sorted) - 1, 1500, dtype=int)
                g_sorted = g_sorted.iloc[idx_sample]
            ax.plot(g_sorted["sim_time_s"], g_sorted["queue_length"], linewidth=1.3, label=f"{pattern}, {rate:.0f} TPS")
        ax.legend(title="Arrival Scenario", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Mode B queue trace available", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Simulated Time (seconds)")
    ax.set_ylabel("Mempool Queue Occupancy (transactions)")
    ax.set_title("Mode B (SIMULATED): Mempool Queue Size Over Simulated Time")
    saved_paths.extend(_save_fig(fig, fig_dir, "fig06_mempool_queue_over_time"))

    # 7. CPU utilisation comparison
    fig, ax = plt.subplots(figsize=(8, 4.8))
    low_e, high_e = _err_arrays(main_sum, "cpu_utilisation_pct")
    ax.bar(x_pos, main_sum["cpu_utilisation_pct_mean"], yerr=[low_e, high_e], capsize=4, color=PALETTE["slate"], width=0.55)
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel("Transaction Volume (count)")
    ax.set_ylabel("Process CPU Utilisation (%)")
    ax.set_title("G1 Baseline: Process CPU Utilisation (Single-Core Ref ≈ 100%)")
    saved_paths.extend(_save_fig(fig, fig_dir, "fig07_cpu_utilisation"))

    # 8. Peak memory consumption comparison
    fig, ax = plt.subplots(figsize=(8, 4.8))
    low_e, high_e = _err_arrays(main_sum, "peak_memory_mb")
    ax.bar(x_pos, main_sum["peak_memory_mb_mean"], yerr=[low_e, high_e], capsize=4, color=PALETTE["purple"], width=0.55)
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel("Transaction Volume (count)")
    ax.set_ylabel("Peak Resident Memory RSS (MB)")
    ax.set_title("G1 Baseline: Peak Process Memory Consumption by Volume")
    saved_paths.extend(_save_fig(fig, fig_dir, "fig08_peak_memory"))

    # 9. Workload profile performance comparison
    prof_sum = sum_df[sum_df["experiment_suite"] == "workload_profile_comparison"].sort_values("workload_profile")
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    if not prof_sum.empty:
        px = np.arange(len(prof_sum))
        low_e, high_e = _err_arrays(prof_sum, "tps")
        colors = [PALETTE["teal"], PALETTE["amber"], PALETTE["coral"]][: len(prof_sum)]
        ax.bar(px, prof_sum["tps_mean"], yerr=[low_e, high_e], capsize=5, color=colors, width=0.52)
        ax.set_xticks(px, [p.replace("_", " ").title() for p in prof_sum["workload_profile"]])
        prof_n = int(prof_sum["num_transactions"].iloc[0])
        ax.set_title(f"G1 Workload Profile Throughput Comparison (n={prof_n:,}, 95% CI)")
    ax.set_xlabel("Workload Profile")
    ax.set_ylabel("Committed Throughput (TPS)")
    saved_paths.extend(_save_fig(fig, fig_dir, "fig09_workload_profiles"))

    # 10. Transaction validation & execution time breakdown
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    breakdown_raw = main_raw.groupby("num_transactions", as_index=False)[
        ["mean_sig_verify_us", "mean_validation_us", "mean_execution_us"]
    ].mean()
    # Non-sig validation overhead = total validation minus sig verification
    other_val = np.maximum(0.0, breakdown_raw["mean_validation_us"] - breakdown_raw["mean_sig_verify_us"])
    bx = np.arange(len(breakdown_raw))
    blabels = [f"{int(v):,}" for v in breakdown_raw["num_transactions"]]
    ax.bar(bx, breakdown_raw["mean_sig_verify_us"], label="Ed25519 Signature Verify", color=PALETTE["coral"], width=0.56)
    ax.bar(bx, other_val, bottom=breakdown_raw["mean_sig_verify_us"], label="Field/Hash & State Validation", color=PALETTE["amber"], width=0.56)
    ax.bar(bx, breakdown_raw["mean_execution_us"], bottom=breakdown_raw["mean_sig_verify_us"] + other_val, label="Atomic State Execution", color=PALETTE["teal"], width=0.56)
    ax.set_xticks(bx, blabels)
    ax.set_xlabel("Transaction Volume (count)")
    ax.set_ylabel("Mean Time per Transaction (microseconds)")
    ax.set_title("G1 Baseline: Per-Transaction Validation & Execution Breakdown")
    ax.legend()
    saved_paths.extend(_save_fig(fig, fig_dir, "fig10_time_breakdown"))

    # 11. Block capacity sensitivity analysis
    bc_sum = sum_df[sum_df["experiment_suite"] == "block_capacity_sensitivity"].sort_values("block_capacity")
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    if not bc_sum.empty:
        bx = np.arange(len(bc_sum))
        low_e, high_e = _err_arrays(bc_sum, "tps")
        ax.bar(bx, bc_sum["tps_mean"], yerr=[low_e, high_e], capsize=5, color=PALETTE["slate"], width=0.52)
        ax.set_xticks(bx, [str(int(c)) for c in bc_sum["block_capacity"]])
        sens_n = int(bc_sum["num_transactions"].iloc[0])
        ax.set_title(f"G1 Block Capacity Sensitivity (Uniform, n={sens_n:,}, 95% CI)")
    ax.set_xlabel("Block Capacity (transactions / block)")
    ax.set_ylabel("Committed Throughput (TPS)")
    saved_paths.extend(_save_fig(fig, fig_dir, "fig11_block_capacity_sensitivity"))

    # 12. Throughput comparison with 95% confidence intervals
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    low_e, high_e = _err_arrays(main_sum, "tps")
    ax.errorbar(
        x_pos,
        main_sum["tps_mean"],
        yerr=[low_e, high_e],
        fmt="o-",
        capsize=6,
        linewidth=2.2,
        markersize=7,
        color=PALETTE["slate"],
        ecolor=PALETTE["coral"],
        label="Mean TPS ± 95% CI (Student's t)",
    )
    # Overlay individual independent seeded runs for transparency
    for idx, vol in enumerate(vols):
        pts = main_raw[main_raw["num_transactions"] == vol]["tps"].to_numpy()
        jitter = np.linspace(-0.08, 0.08, len(pts)) if len(pts) > 1 else np.array([0.0])
        ax.scatter(
            np.full(len(pts), idx) + jitter,
            pts,
            color=PALETTE["teal"],
            alpha=0.75,
            s=28,
            zorder=4,
            label="Individual Seeded Runs" if idx == 0 else None,
        )
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel("Transaction Volume (count)")
    ax.set_ylabel("Committed Throughput (TPS)")
    ax.set_title("G1 Baseline: Throughput with 95% Confidence Intervals Across Runs")
    ax.legend()
    saved_paths.extend(_save_fig(fig, fig_dir, "fig12_throughput_ci95"))

    print(f"Generated {len(saved_paths)} figure files ({len(saved_paths) // 2} figures x PNG/PDF) in {fig_dir}")
    return saved_paths
