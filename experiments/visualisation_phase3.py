"""Publication-quality Phase 3 figures (20 charts x 300-DPI PNG + PDF)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent

C = {
    "G1": "#3A506B",
    "G2": "#00B4D8",
    "G3": "#2EC4B6",
    "G2_G3": "#9D4EDD",
    "amber": "#FF9F1C",
    "coral": "#FF595E",
}


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "savefig.dpi": 300, "font.size": 10,
        "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.tight_layout()
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [png, pdf]


def generate_phase3_figures(results_dir: Path | None = None) -> list[Path]:
    _style()
    if results_dir is None:
        results_dir = PROJECT_ROOT / "results" / "phase3"

    raw_df = pd.read_csv(results_dir / "raw" / "parallel_benchmark_raw.csv")
    ws_df = pd.read_csv(results_dir / "aggregated" / "worker_scaling.csv")
    ab_df = pd.read_csv(results_dir / "raw" / "strategy_ablation.csv")
    ch_df = pd.read_csv(results_dir / "raw" / "chunk_size_sensitivity.csv")
    win_df = pd.read_csv(results_dir / "raw" / "scheduling_window_sensitivity.csv")
    conf_df = pd.read_csv(results_dir / "raw" / "conflict_sensitivity.csv")
    cons_df = pd.read_csv(results_dir / "aggregated" / "state_consistency.csv")
    fault_df = pd.read_csv(results_dir / "aggregated" / "fault_injection_results.csv")
    fig_dir = results_dir / "figures"
    saved: list[Path] = []

    exp_a = raw_df[raw_df["experiment_suite"] == "exp_a_volume_scaling"]
    vols = sorted(exp_a["num_transactions"].unique())
    x = np.arange(len(vols))
    xl = [f"{int(v):,}" for v in vols]
    groups = ["G1", "G2", "G3", "G2_G3"]
    w = 0.2

    # 1. G1/G2/G3/G2_G3 throughput comparison
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for i, grp in enumerate(groups):
        vals = [exp_a[(exp_a["group"] == grp) & (exp_a["num_transactions"] == v)]["tps"].mean() for v in vols]
        ax.bar(x + (i - 1.5) * w, vals, w, label=grp, color=C[grp])
    ax.set_xticks(x, xl)
    ax.set_xlabel("Transaction Volume")
    ax.set_ylabel("End-to-End Throughput (TPS)")
    ax.set_title("G1 / G2 / G3 / G2_G3 Throughput Across Volumes (Matched Cap=100)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig01_four_group_throughput"))

    # 2. Volume vs processing time
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    for grp in groups:
        vals = [exp_a[(exp_a["group"] == grp) & (exp_a["num_transactions"] == v)]["elapsed_s"].mean() for v in vols]
        ax.plot(x, vals, marker="o", linewidth=2.1, label=grp, color=C[grp])
    ax.set_xticks(x, xl)
    ax.set_xlabel("Transaction Volume")
    ax.set_ylabel("Total Processing Time (s)")
    ax.set_title("Transaction Volume vs Processing Time (All Groups)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig02_volume_vs_time"))

    # 3. Worker count vs throughput
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for backend, col in (("thread", C["G3"]), ("process", C["G2_G3"])):
        sub = ws_df[ws_df["backend"] == backend].sort_values("workers")
        if not sub.empty:
            ax.plot(sub["workers"], sub["tps_mean"], marker="o", linewidth=2.2, label=f"{backend} pool", color=col)
    ax.axvline(4, color="gray", linestyle="--", linewidth=1, label="Physical cores (4)")
    ax.set_xlabel("Worker Count (p)")
    ax.set_ylabel("Mean Throughput (TPS)")
    ax.set_title("Experiment B: Worker Count vs Throughput (G3 P1, n=10,000)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig03_workers_vs_throughput"))

    # 4. Worker count vs speedup
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for backend, col in (("thread", C["G3"]), ("process", C["G2_G3"])):
        sub = ws_df[ws_df["backend"] == backend].sort_values("workers")
        if not sub.empty:
            ax.plot(sub["workers"], sub["measured_speedup"], marker="s", linewidth=2.2, label=f"{backend} measured S(p)", color=col)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("Worker Count (p)")
    ax.set_ylabel("Measured Speedup S(p) = T(1) / T(p)")
    ax.set_title("Worker Count vs Measured Speedup (p=8 oversubscribed)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig04_workers_vs_speedup"))

    # 5. Worker count vs parallel efficiency
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for backend, col in (("thread", C["G3"]), ("process", C["G2_G3"])):
        sub = ws_df[ws_df["backend"] == backend].sort_values("workers")
        if not sub.empty:
            ax.plot(sub["workers"], sub["parallel_efficiency"], marker="^", linewidth=2.2, label=f"{backend} E(p)=S(p)/p", color=col)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1, label="Ideal E=1.0")
    ax.set_xlabel("Worker Count (p)")
    ax.set_ylabel("Parallel Efficiency E(p)")
    ax.set_title("Worker Count vs Parallel Efficiency")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig05_workers_vs_efficiency"))

    # 6. Measured vs Amdahl theoretical speedup
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    th = ws_df[ws_df["backend"] == "thread"].sort_values("workers")
    pr = ws_df[ws_df["backend"] == "process"].sort_values("workers")
    if not th.empty:
        f_val = float(th["estimated_parallel_fraction_f"].iloc[0])
        ax.plot(th["workers"], th["amdahl_theoretical_speedup"], linestyle="--", marker="x", color=C["coral"], linewidth=2.2, label=f"Amdahl Theoretical (f={f_val:.2f})")
        ax.plot(th["workers"], th["measured_speedup"], marker="o", color=C["G3"], linewidth=2.2, label="Thread Measured")
    if not pr.empty:
        ax.plot(pr["workers"], pr["measured_speedup"], marker="s", color=C["G2_G3"], linewidth=2.2, label="Process Measured")
    ax.set_xlabel("Worker Count (p)")
    ax.set_ylabel("Speedup")
    ax.set_title("Measured vs Amdahl's Law Theoretical Speedup")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig06_amdahl_comparison"))

    # 7. Thread vs process performance
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ws_piv = ws_df.pivot(index="workers", columns="backend", values="tps_mean")
    ws_piv.plot(kind="bar", ax=ax, color=[C.get("G2_G3"), C.get("G3")])
    ax.set_xlabel("Worker Count")
    ax.set_ylabel("Mean Throughput (TPS)")
    ax.set_title("Thread Pool vs Spawn Process Pool Performance")
    ax.tick_params(axis="x", rotation=0)
    saved.extend(_save(fig, fig_dir, "fig07_thread_vs_process"))

    # 8. P0 / P1 / P2 / P3 strategy ablation
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ab_g = ab_df.groupby(["workload_profile", "strategy"], as_index=False)["tps"].mean()
    sns.barplot(data=ab_g, x="workload_profile", y="tps", hue="strategy", hue_order=["P0", "P1", "P2", "P3"], palette=[C["G1"], C["G3"], C["amber"], C["G2_G3"]], ax=ax)
    ax.set_xlabel("Workload Profile")
    ax.set_ylabel("Mean Throughput (TPS)")
    ax.set_title("Experiment C: Parallel Strategy Ablation (P0 / P1 / P2 / P3)")
    saved.extend(_save(fig, fig_dir, "fig08_strategy_ablation"))

    # 9. Chunk-size sensitivity
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    cg = ch_df.groupby(["backend", "chunk_size"], as_index=False)["tps"].mean()
    for backend, col in (("thread", C["G3"]), ("process", C["G2_G3"])):
        sub = cg[cg["backend"] == backend].sort_values("chunk_size")
        if not sub.empty:
            ax.plot(sub["chunk_size"].astype(str), sub["tps"], marker="o", linewidth=2.1, label=backend, color=col)
    ax.set_xlabel("Verification Chunk Size (txs / task)")
    ax.set_ylabel("Mean Throughput (TPS)")
    ax.set_title("Experiment D: Signature Verification Chunk-Size Sensitivity")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig09_chunk_size_sensitivity"))

    # 10. Scheduling window sensitivity
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    wg = win_df.groupby(["workload_profile", "window_size"], as_index=False)["tps"].mean()
    for prof, col in (("uniform", C["G3"]), ("high_conflict", C["coral"])):
        sub = wg[wg["workload_profile"] == prof].sort_values("window_size")
        if not sub.empty:
            ax.plot(sub["window_size"].astype(str), sub["tps"], marker="o", linewidth=2.1, label=prof, color=col)
    ax.set_xlabel("Scheduling Window Size (txs)")
    ax.set_ylabel("Mean Throughput (TPS)")
    ax.set_title("Experiment E: Scheduling Window Size Sensitivity (P2)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig10_window_sensitivity"))

    # 11. Conflict ratio vs throughput
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    cfg_g = conf_df.groupby("target_conflict_pct", as_index=False)[["measured_conflict_ratio", "tps", "available_parallelism", "critical_path_length", "max_stage_width"]].mean()
    ax.plot(cfg_g["measured_conflict_ratio"] * 100.0, cfg_g["tps"], marker="o", linewidth=2.2, color=C["G2_G3"])
    ax.set_xlabel("Measured Conflict Ratio (%)")
    ax.set_ylabel("Mean Throughput (TPS)")
    ax.set_title("Experiment F: Measured Conflict Ratio vs Throughput (G3 P3)")
    saved.extend(_save(fig, fig_dir, "fig11_conflict_vs_throughput"))

    # 12. Conflict ratio vs available parallelism
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.plot(cfg_g["measured_conflict_ratio"] * 100.0, cfg_g["available_parallelism"], marker="s", linewidth=2.2, color=C["G3"], label="Available Parallelism (N / CritPath)")
    ax.set_xlabel("Measured Conflict Ratio (%)")
    ax.set_ylabel("Available Parallelism")
    ax.set_title("Experiment F: Measured Conflict Ratio vs DAG Available Parallelism")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig12_conflict_vs_parallelism"))

    # 13. Representative transaction dependency graph
    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    gml_path = results_dir / "graphs" / "representative_dag.graphml"
    if gml_path.exists():
        dg = nx.read_graphml(gml_path)
        stages = list(nx.topological_generations(dg))
        pos = {}
        node_colors = []
        stage_map = {}
        for si, stg in enumerate(stages):
            for ri, nid in enumerate(sorted(stg)):
                pos[nid] = (si, -ri)
                stage_map[nid] = si
        cmap = plt.cm.cool
        max_s = max(1, len(stages) - 1)
        for n in dg.nodes():
            node_colors.append(cmap(stage_map[n] / max_s))
        nx.draw(dg, pos=pos, with_labels=True, node_color=node_colors, node_size=420, font_size=7, edge_color="#555555", arrows=True, ax=ax)
        ax.set_title("Representative Transaction Dependency DAG (24 txs, coloured by stage)")
    else:
        ax.text(0.5, 0.5, "No GraphML DAG found", ha="center", va="center", transform=ax.transAxes)
    saved.extend(_save(fig, fig_dir, "fig13_representative_dag"))

    # 14. Critical path & stage width analysis
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.plot(cfg_g["measured_conflict_ratio"] * 100.0, cfg_g["critical_path_length"], marker="o", color=C["coral"], label="Critical Path Length")
    ax.plot(cfg_g["measured_conflict_ratio"] * 100.0, cfg_g["max_stage_width"], marker="s", color=C["G2"], label="Max Stage Width")
    ax.set_xlabel("Measured Conflict Ratio (%)")
    ax.set_ylabel("Transactions / Stages (count)")
    ax.set_title("Critical Path Length vs Max Stage Width (500-tx Window)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig14_critical_path_stages"))

    # 15. Worker utilisation proxy (aggregate_cpu_s / (elapsed_s * workers))
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for backend, col in (("thread", C["G3"]), ("process", C["G2_G3"])):
        sub = ws_df[ws_df["backend"] == backend].sort_values("workers")
        if not sub.empty and sub["aggregate_cpu_s_mean"].notna().all():
            util = (sub["aggregate_cpu_s_mean"] / np.maximum(1e-9, sub["elapsed_s_mean"] * sub["workers"])) * 100.0
            ax.plot(sub["workers"], util, marker="o", linewidth=2.2, label=f"{backend} pool", color=col)
    ax.set_xlabel("Worker Count (p)")
    ax.set_ylabel("Est. Aggregate Worker Utilisation (%)")
    ax.set_title("Estimated Multicore CPU Utilisation (Parent + Child CPU Time)")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig15_worker_utilisation"))

    # 16. Processing overhead breakdown (G1 vs G2 vs G3 vs G2_G3 at max vol)
    max_v = int(exp_a["num_transactions"].max())
    sub_b = exp_a[exp_a["num_transactions"] == max_v]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    sig_vals = [sub_b[sub_b["group"] == g]["total_sig_verify_ms"].mean() for g in groups]
    exec_vals = [sub_b[sub_b["group"] == g]["total_state_exec_ms"].mean() for g in groups]
    blk_vals = [sub_b[sub_b["group"] == g]["total_block_create_ms"].mean() for g in groups]
    gx = np.arange(len(groups))
    ax.bar(gx, sig_vals, width=0.5, label="Sig Verification (wall)", color=C["coral"])
    ax.bar(gx, exec_vals, bottom=sig_vals, width=0.5, label="State Execution", color=C["G3"])
    ax.bar(gx, blk_vals, bottom=np.array(sig_vals) + np.array(exec_vals), width=0.5, label="Block/Batch + Compress", color=C["G2"])
    ax.set_xticks(gx, groups)
    ax.set_ylabel("Mean Stage Wall-Clock Time (ms)")
    ax.set_title(f"Processing Stage Breakdown Across Groups (n={max_v:,})")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig16_overhead_breakdown"))

    # 17. P95 & P99 latency comparison
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    p95_vals = [exp_a[(exp_a["group"] == g) & (exp_a["num_transactions"] == max_v)]["p95_latency_ms"].mean() for g in groups]
    p99_vals = [exp_a[(exp_a["group"] == g) & (exp_a["num_transactions"] == max_v)]["p99_latency_ms"].mean() for g in groups]
    ax.bar(gx - 0.18, p95_vals, 0.36, label="P95 Latency", color=C["amber"])
    ax.bar(gx + 0.18, p99_vals, 0.36, label="P99 Latency", color=C["coral"])
    ax.set_xticks(gx, groups)
    ax.set_ylabel("End-to-End Commit/Settlement Latency (ms)")
    ax.set_title(f"P95 and P99 Latency Comparison (n={max_v:,})")
    ax.legend()
    saved.extend(_save(fig, fig_dir, "fig17_p95_p99_latency"))

    # 18. CPU & memory scaling
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for backend, col in (("thread", C["G3"]), ("process", C["G2_G3"])):
        sub = ws_df[ws_df["backend"] == backend].sort_values("workers")
        if not sub.empty:
            ax1.plot(sub["workers"], sub["aggregate_cpu_s_mean"], marker="o", label=backend, color=col)
            ax2.plot(sub["workers"], sub["peak_parent_rss_mb_mean"], marker="s", label=f"{backend} parent RSS", color=col)
    ax1.set_xlabel("Workers"); ax1.set_ylabel("Aggregate CPU Time (s)"); ax1.set_title("Parent + Child CPU Time"); ax1.legend()
    ax2.set_xlabel("Workers"); ax2.set_ylabel("Peak Parent RSS (MB)"); ax2.set_title("Peak Parent Memory (RSS)"); ax2.legend()
    saved.extend(_save(fig, fig_dir, "fig18_cpu_memory_scaling"))

    # 19. Layer 2 + parallel interaction (Exp G)
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    eg = raw_df[raw_df["experiment_suite"] == "exp_g_l2_parallel_interaction"]
    if not eg.empty:
        eg_g = eg.groupby(["capacity", "group"], as_index=False)["tps"].mean()
        sns.barplot(data=eg_g, x="capacity", y="tps", hue="group", hue_order=groups, palette=C, ax=ax)
    ax.set_xlabel("Block / Batch Capacity")
    ax.set_ylabel("Mean Throughput (TPS)")
    ax.set_title("Experiment G: Layer 2 & Parallel Execution Interaction")
    saved.extend(_save(fig, fig_dir, "fig19_l2_parallel_interaction"))

    # 20. State consistency & fault-injection summary
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    eq_pct = float(cons_df["states_equal"].mean() * 100.0) if not cons_df.empty else 0.0
    fi_pct = float(fault_df["passed"].mean() * 100.0) if not fault_df.empty else 0.0
    int_pct = float(raw_df["integrity_ok"].mean() * 100.0)
    sup_pct = float(raw_df["supply_conserved"].mean() * 100.0)
    lbls = ["Exact 4-Group State", "Fault Injection", "Chain/Ledger Integrity", "Supply Conserved"]
    vals = [eq_pct, fi_pct, int_pct, sup_pct]
    ax.bar(lbls, vals, color=[C["G3"], C["G2_G3"], C["G1"], C["G2"]], width=0.52)
    ax.set_ylim(0, 114)
    for i, v in enumerate(vals):
        ax.text(i, v + 2.5, f"{v:.1f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Pass Rate (%)")
    ax.set_title("Phase 3 State Consistency, Integrity & Fault-Injection Summary")
    saved.extend(_save(fig, fig_dir, "fig20_consistency_and_faults"))

    print(f"Generated {len(saved)} Phase 3 figure files ({len(saved) // 2} figures x PNG/PDF) in {fig_dir}")
    return saved
