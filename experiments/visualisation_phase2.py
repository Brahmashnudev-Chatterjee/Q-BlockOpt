"""Publication-quality Phase 2 figures (16 charts x 300-DPI PNG + PDF).

Strictly grounded in exported CSV/JSON outputs under ``results/phase2/``.
Clearly distinguishes measured wall-clock Mode A metrics from Mode B SIMULATED
queue metrics.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent

C = {
    "g1": "#3A506B",
    "g2": "#00B4D8",
    "purple": "#9D4EDD",
    "teal": "#2EC4B6",
    "amber": "#FF9F1C",
    "coral": "#FF595E",
}


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.tight_layout()
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def generate_phase2_figures(results_dir: Path | None = None) -> list[Path]:
    """Generate all 16 required Phase 2 comparative figures."""
    _style()
    if results_dir is None:
        results_dir = PROJECT_ROOT / "results" / "phase2"

    raw_df = pd.read_csv(results_dir / "raw" / "g1_g2_benchmark_raw.csv")
    sum_df = pd.read_csv(results_dir / "aggregated" / "g1_g2_benchmark_summary.csv")
    paired_df = pd.read_csv(results_dir / "aggregated" / "paired_comparison.csv")
    comp_df = pd.read_csv(results_dir / "raw" / "compression_metrics.csv")
    cons_df = pd.read_csv(results_dir / "aggregated" / "state_consistency.csv")
    mb_path = results_dir / "aggregated" / "mode_b_summary.csv"
    mb_df = pd.read_csv(mb_path) if mb_path.exists() and mb_path.stat().st_size > 10 else pd.DataFrame()
    fig_dir = results_dir / "figures"
    saved: list[Path] = []

    pa = paired_df[paired_df["experiment_suite"] == "exp_a_volume_scaling"].sort_values("num_transactions")
    sa = sum_df[sum_df["experiment_suite"] == "exp_a_volume_scaling"].sort_values("num_transactions")
    sa1 = sa[sa["group"] == "G1"].sort_values("num_transactions")
    sa2 = sa[sa["group"] == "G2"].sort_values("num_transactions")
    x = np.arange(len(pa))
    xlabels = [f"{int(v):,}" for v in pa["num_transactions"]]
    w = 0.36

    # 1. G1 vs G2 throughput across volumes
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    ax.bar(x - w / 2, pa["g1_tps_mean"], w, label="G1 Sequential", color=C["g1"])
    ax.bar(x + w / 2, pa["g2_tps_mean"], w, label="G2 Rollup-Inspired (zlib-6)", color=C["g2"])
    ax.set_xticks(x, xlabels)
    ax.set_xlabel("Transaction Volume")
    ax.set_ylabel("End-to-End Settlement Throughput (TPS)")
    ax.set_title("G1 vs G2 Throughput Across Volumes (Mode A, Measured Wall-Clock)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig01_g1_g2_throughput"))

    # 2. G1 vs G2 processing time
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    ax.bar(x - w / 2, sa1["elapsed_s_mean"], w, label="G1 Sequential", color=C["g1"])
    ax.bar(x + w / 2, sa2["elapsed_s_mean"], w, label="G2 Rollup-Inspired", color=C["g2"])
    ax.set_xticks(x, xlabels)
    ax.set_xlabel("Transaction Volume")
    ax.set_ylabel("Total Elapsed Processing Time (s)")
    ax.set_title("G1 vs G2 Total Processing Time (Mode A, Measured Wall-Clock)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig02_g1_g2_processing_time"))

    # 3. G1 vs G2 mean execution latency
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    ax.plot(x, sa1["mean_exec_latency_ms_mean"], marker="o", linewidth=2.2, color=C["g1"], label="G1 Mean Exec Latency")
    ax.plot(x, sa2["mean_exec_latency_ms_mean"], marker="s", linewidth=2.2, color=C["g2"], label="G2 Mean L2 Exec Latency")
    ax.set_xticks(x, xlabels)
    ax.set_xlabel("Transaction Volume")
    ax.set_ylabel("Mean Execution Latency (ms)")
    ax.set_title("G1 vs G2 Mean Execution Latency by Volume (Mode A)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig03_g1_g2_mean_exec_latency"))

    # 4. G1 vs G2 P95 & P99 settlement latency
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    bw = 0.2
    ax.bar(x - 1.5 * bw, sa1["p95_settlement_latency_ms_mean"], bw, label="G1 P95", color=C["g1"])
    ax.bar(x - 0.5 * bw, sa2["p95_settlement_latency_ms_mean"], bw, label="G2 P95", color=C["g2"])
    ax.bar(x + 0.5 * bw, sa1["p99_settlement_latency_ms_mean"], bw, label="G1 P99", color=C["amber"])
    ax.bar(x + 1.5 * bw, sa2["p99_settlement_latency_ms_mean"], bw, label="G2 P99", color=C["coral"])
    ax.set_xticks(x, xlabels)
    ax.set_xlabel("Transaction Volume")
    ax.set_ylabel("End-to-End Settlement Latency (ms)")
    ax.set_title("G1 vs G2 P95 and P99 Settlement Latency (Mode A)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig04_g1_g2_p95_p99_latency"))

    # 5. Batch capacity vs throughput (matched G1 vs G2)
    pb = paired_df[paired_df["experiment_suite"] == "exp_b_capacity_sensitivity"].sort_values("capacity")
    bx = np.arange(len(pb))
    bl = [str(int(c)) for c in pb["capacity"]]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.bar(bx - w / 2, pb["g1_tps_mean"], w, label="G1 (Matched Block Cap)", color=C["g1"])
    ax.bar(bx + w / 2, pb["g2_tps_mean"], w, label="G2 (Batch Cap)", color=C["g2"])
    ax.set_xticks(bx, bl)
    ax.set_xlabel("Block / Batch Capacity (transactions)")
    ax.set_ylabel("End-to-End Settlement Throughput (TPS)")
    ax.set_title("Matched Capacity Sensitivity: G1 vs G2 Throughput (Mode A)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig05_capacity_vs_throughput"))

    # 6. Batch capacity vs settlement latency
    sb = sum_df[sum_df["experiment_suite"] == "exp_b_capacity_sensitivity"].sort_values("capacity")
    sb1 = sb[sb["group"] == "G1"].sort_values("capacity")
    sb2 = sb[sb["group"] == "G2"].sort_values("capacity")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(bx, sb1["mean_settlement_latency_ms_mean"], marker="o", linewidth=2.2, color=C["g1"], label="G1 Mean Commit Latency")
    ax.plot(bx, sb2["mean_settlement_latency_ms_mean"], marker="s", linewidth=2.2, color=C["g2"], label="G2 Mean L1 Settlement Latency")
    ax.set_xticks(bx, bl)
    ax.set_xlabel("Block / Batch Capacity (transactions)")
    ax.set_ylabel("Mean Settlement Latency (ms)")
    ax.set_title("Batch Capacity vs Mean Settlement Latency (Mode A)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig06_capacity_vs_settlement_latency"))

    # 7. Batch capacity vs Layer 1 settlement operations
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.bar(bx, pb["g2_l1_settlement_ops_mean"], color=C["purple"], width=0.52, label="L1 Batch Settlement Records")
    for idx, val in enumerate(pb["g2_l1_settlement_ops_mean"]):
        ax.text(idx, val + max(pb["g2_l1_settlement_ops_mean"]) * 0.02, f"{val:.0f}", ha="center", fontsize=9)
    ax.set_xticks(bx, bl)
    ax.set_xlabel("Batch Capacity (transactions / batch)")
    ax.set_ylabel("Layer 1 Settlement Records (count)")
    ax.set_title("G2 Batch Capacity vs Layer 1 Settlement Submissions")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig07_capacity_vs_settlement_ops"))

    # 8. Original vs compressed payload size
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    cg = comp_df.groupby("compression_algorithm", as_index=False)[["uncompressed_bytes", "compressed_bytes", "reduction_pct", "total_compression_ms"]].mean()
    cx = np.arange(len(cg))
    ax.bar(cx - w / 2, cg["uncompressed_bytes"] / 1e6, w, label="Canonical Original (MB)", color=C["g1"])
    ax.bar(cx + w / 2, cg["compressed_bytes"] / 1e6, w, label="Compressed Payload (MB)", color=C["teal"])
    ax.set_xticks(cx, cg["compression_algorithm"])
    ax.set_xlabel("Compression Algorithm / Level")
    ax.set_ylabel("Total Payload Size (MB)")
    ax.set_title("Experiment D: Original vs Lossless Compressed Payload Size")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig08_original_vs_compressed_size"))

    # 9. Compression level vs computational overhead
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.bar(cx, cg["total_compression_ms"], color=C["amber"], width=0.5, label="Compression Time (ms)")
    ax2 = ax.twinx()
    ax2.plot(cx, cg["reduction_pct"], marker="o", color=C["purple"], linewidth=2.2, label="Size Reduction (%)")
    ax.set_xticks(cx, cg["compression_algorithm"])
    ax.set_xlabel("Compression Algorithm / Level")
    ax.set_ylabel("Mean Total Compression Time (ms)")
    ax2.set_ylabel("Payload Reduction (%)")
    ax.set_title("Compression Level: Computational Overhead vs Data Reduction")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    saved.extend(_save(fig, fig_dir, "fig09_compression_overhead"))

    # 10. Transaction processing time breakdown (G1 vs G2 at max volume)
    target_n = int(raw_df[raw_df["experiment_suite"] == "exp_a_volume_scaling"]["num_transactions"].max())
    br_a = raw_df[(raw_df["experiment_suite"] == "exp_a_volume_scaling") & (raw_df["num_transactions"] == target_n)]
    b_g1 = br_a[br_a["group"] == "G1"].mean(numeric_only=True)
    b_g2 = br_a[br_a["group"] == "G2"].mean(numeric_only=True)
    cats = ["G1 Sequential", "G2 Rollup-Inspired"]
    sig_ms = [b_g1["total_sig_verify_ms"], b_g2["total_sig_verify_ms"]]
    val_other_ms = [
        max(0.0, b_g1["total_validation_ms"] - b_g1["total_sig_verify_ms"]),
        max(0.0, b_g2["total_validation_ms"] - b_g2["total_sig_verify_ms"]),
    ]
    exec_ms = [b_g1["total_execution_ms"], b_g2["total_execution_ms"]]
    batch_comp_ms = [b_g1["total_batch_create_ms"], b_g2["total_batch_create_ms"]]
    settle_ms = [b_g1["total_settlement_commit_ms"], (b_g2["total_settlement_verify_ms"] + b_g2["total_settlement_commit_ms"])]
    tx_x = np.arange(2)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    b1 = np.array(sig_ms)
    b2 = b1 + np.array(val_other_ms)
    b3 = b2 + np.array(exec_ms)
    b4 = b3 + np.array(batch_comp_ms)
    ax.bar(tx_x, sig_ms, width=0.48, label="Ed25519 Sig Verify", color=C["coral"])
    ax.bar(tx_x, val_other_ms, bottom=b1, width=0.48, label="Field/State Validation", color=C["amber"])
    ax.bar(tx_x, exec_ms, bottom=b2, width=0.48, label="State Execution", color=C["teal"])
    ax.bar(tx_x, batch_comp_ms, bottom=b3, width=0.48, label="Batch/Block + Compress", color=C["g2"])
    ax.bar(tx_x, settle_ms, bottom=b4, width=0.48, label="L1 Settlement Verify/Commit", color=C["purple"])
    ax.set_xticks(tx_x, cats)
    ax.set_ylabel("Mean Stage Time (ms)")
    ax.set_title(f"Processing Stage Breakdown: G1 vs G2 (Uniform, n={target_n:,})")
    ax.legend(fontsize=8.5)
    saved.extend(_save(fig, fig_dir, "fig10_time_breakdown"))

    # 11. CPU and memory comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    ax1.bar(x - w / 2, sa1["cpu_utilisation_pct_mean"], w, label="G1", color=C["g1"])
    ax1.bar(x + w / 2, sa2["cpu_utilisation_pct_mean"], w, label="G2", color=C["g2"])
    ax1.set_xticks(x, xlabels)
    ax1.set_xlabel("Volume")
    ax1.set_ylabel("Process CPU Utilisation (%)")
    ax1.set_title("CPU Utilisation (Single-Core Ref ≈ 100%)")
    ax1.legend()
    ax2.bar(x - w / 2, sa1["peak_memory_mb_mean"], w, label="G1", color=C["g1"])
    ax2.bar(x + w / 2, sa2["peak_memory_mb_mean"], w, label="G2", color=C["purple"])
    ax2.set_xticks(x, xlabels)
    ax2.set_xlabel("Volume")
    ax2.set_ylabel("Peak RSS Memory (MB)")
    ax2.set_title("Peak Memory Consumption")
    ax2.legend()
    saved.extend(_save(fig, fig_dir, "fig11_cpu_memory_comparison"))

    # 12. Workload profile comparison
    pc = paired_df[paired_df["experiment_suite"] == "exp_c_workload_sensitivity"].sort_values("workload_profile")
    px = np.arange(len(pc))
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.bar(px - w / 2, pc["g1_tps_mean"], w, label="G1 Sequential", color=C["g1"])
    ax.bar(px + w / 2, pc["g2_tps_mean"], w, label="G2 Rollup-Inspired", color=C["g2"])
    ax.set_xticks(px, [p.replace("_", " ").title() for p in pc["workload_profile"]])
    ax.set_xlabel("Workload Profile")
    ax.set_ylabel("End-to-End Settlement Throughput (TPS)")
    ax.set_title("Experiment C: Workload Profile Comparison (Matched Cap=100)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig12_workload_profiles"))

    # 13. Arrival rate vs queue size (Mode B SIMULATED)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    if not mb_df.empty:
        rc = mb_df[(mb_df["sweep"] == "rate_capacity") & (mb_df["batch_capacity"] == 100)]
        for pat, grp in rc.groupby("arrival_pattern"):
            g = grp.groupby("arrival_rate_tps", as_index=False)["max_queue_length"].mean().sort_values("arrival_rate_tps")
            ax.plot(g["arrival_rate_tps"], g["max_queue_length"], marker="o", linewidth=2.2, label=f"{pat} arrivals")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No Mode B simulation data", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Arrival Rate (TPS)")
    ax.set_ylabel("Mean Max Queue Length (tx)")
    ax.set_title("Mode B (SIMULATED): Arrival Rate vs Max Queue Size (cap=100)")
    saved.extend(_save(fig, fig_dir, "fig13_arrival_rate_vs_queue"))

    # 14. Batch waiting time sensitivity (Mode B SIMULATED)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    if not mb_df.empty:
        ws = mb_df[mb_df["sweep"] == "max_wait_sensitivity"]
        if not ws.empty:
            wg = ws.groupby("max_batch_wait_ms", as_index=False)[["mean_sim_settlement_latency_ms", "batches_submitted"]].mean().sort_values("max_batch_wait_ms")
            wx = np.arange(len(wg))
            ax.bar(wx, wg["mean_sim_settlement_latency_ms"], color=C["purple"], width=0.5, label="Mean Sim Settlement Latency (ms)")
            ax.set_xticks(wx, [f"{int(v)} ms" for v in wg["max_batch_wait_ms"]])
            ax.legend()
    ax.set_xlabel("Maximum Batch Waiting Time")
    ax.set_ylabel("Mean Simulated Settlement Latency (ms)")
    ax.set_title("Mode B (SIMULATED): Batch Waiting Time Sensitivity (Bursty, 2k TPS)")
    saved.extend(_save(fig, fig_dir, "fig14_batch_wait_sensitivity"))

    # 15. Paired throughput improvement (%) with 95% CI
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    means = pa["tps_improvement_pct_mean"].to_numpy(dtype=float)
    lows = pa["tps_improvement_pct_ci95_low"].fillna(pa["tps_improvement_pct_mean"]).to_numpy(dtype=float)
    highs = pa["tps_improvement_pct_ci95_high"].fillna(pa["tps_improvement_pct_mean"]).to_numpy(dtype=float)
    yerr = [np.maximum(0.0, means - lows), np.maximum(0.0, highs - means)]
    colors = [C["teal"] if m >= 0 else C["coral"] for m in means]
    ax.bar(x, means, yerr=yerr, capsize=5, color=colors, width=0.52)
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xticks(x, xlabels)
    ax.set_xlabel("Transaction Volume")
    ax.set_ylabel("Paired Throughput Difference: (G2 - G1) / G1 (%)")
    ax.set_title("Paired G2 vs G1 Throughput Change ± 95% CI (Exploratory, n=5 pairs)")
    saved.extend(_save(fig, fig_dir, "fig15_paired_improvement_ci95"))

    # 16. State consistency & integrity validation summary
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    checks = {
        "Exact G1==G2 State": float(cons_df["states_equal"].mean() * 100.0) if not cons_df.empty else 0.0,
        "Supply Conserved": float(cons_df["supply_conserved_both"].mean() * 100.0) if not cons_df.empty else 0.0,
        "G1 Chain Integrity": float(cons_df["g1_integrity_ok"].mean() * 100.0) if not cons_df.empty else 0.0,
        "G2 Ledger Integrity": float(cons_df["g2_integrity_ok"].mean() * 100.0) if not cons_df.empty else 0.0,
    }
    ax.bar(list(checks.keys()), list(checks.values()), color=[C["teal"], C["g2"], C["g1"], C["purple"]], width=0.52)
    ax.set_ylim(0, 112)
    for idx, val in enumerate(checks.values()):
        ax.text(idx, val + 2.5, f"{val:.1f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Pass Rate Across Paired Runs (%)")
    ax.set_title(f"State Consistency & Integrity Validation Summary ({len(cons_df)} Pairs)")
    saved.extend(_save(fig, fig_dir, "fig16_state_consistency_summary"))

    print(f"Generated {len(saved)} Phase 2 figure files ({len(saved) // 2} figures x PNG/PDF) in {fig_dir}")
    return saved
