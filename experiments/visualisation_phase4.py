"""Publication-quality Phase 4 figures (22 charts x 300-DPI PNG + PDF)."""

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

C = {"G1": "#3A506B", "G2": "#00B4D8", "G3": "#2EC4B6", "G2_G3": "#7B2CBF", "G4": "#FF9F1C", "G5": "#00F5D4"}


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


def generate_phase4_figures(results_dir: Path | None = None) -> list[Path]:
    _style()
    if results_dir is None:
        results_dir = PROJECT_ROOT / "results" / "phase4"
    fig_dir = results_dir / "figures"
    saved: list[Path] = []

    topo_df = pd.read_csv(results_dir / "raw" / "topology_comparison.csv")
    node_df = pd.read_csv(results_dir / "raw" / "node_scalability.csv")
    fan_df = pd.read_csv(results_dir / "raw" / "gossip_fanout_sensitivity.csv")
    bw_df = pd.read_csv(results_dir / "raw" / "bandwidth_sensitivity.csv")
    proto_df = pd.read_csv(results_dir / "raw" / "communication_strategy_ablation.csv")
    cong_df = pd.read_csv(results_dir / "raw" / "congestion_metrics.csv")
    rel_df = pd.read_csv(results_dir / "raw" / "reliability_metrics.csv")
    six_df = pd.read_csv(results_dir / "aggregated" / "six_group_comparison.csv")
    paired_df = pd.read_csv(results_dir / "aggregated" / "paired_comparison.csv")
    cn_df = pd.read_csv(results_dir / "raw" / "compression_network_interaction.csv")
    fault_df = pd.read_csv(results_dir / "aggregated" / "fault_injection_results.csv")
    qt_path = results_dir / "traces" / "network_queue_trace.csv"
    qt_df = pd.read_csv(qt_path) if qt_path.exists() and qt_path.stat().st_size > 10 else pd.DataFrame()

    # 1. Topology comparison
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    tg = topo_df.groupby(["topology", "nodes"], as_index=False)["mean_propagation_ms"].mean()
    sns.barplot(data=tg, x="topology", y="mean_propagation_ms", hue="nodes", ax=ax)
    ax.set_title("SIMULATED: Network Topology vs Mean Propagation Latency")
    ax.set_ylabel("Mean Propagation Latency (ms)"); ax.tick_params(axis="x", rotation=15)
    saved.extend(_save(fig, fig_dir, "fig01_topology_comparison"))

    # 2. Representative P2P topology graph
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    gp = results_dir / "topologies" / "representative_small_world_20.graphml"
    if gp.exists():
        g = nx.read_graphml(gp)
        pos = nx.spring_layout(g, seed=42)
        nx.draw(g, pos=pos, with_labels=True, node_color="#00B4D8", node_size=360, font_size=8, edge_color="#6c757d", ax=ax)
    ax.set_title("Representative Watts–Strogatz Small-World Overlay (n=20)")
    saved.extend(_save(fig, fig_dir, "fig02_representative_topology"))

    # 3. Node count vs propagation latency
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ng = node_df.groupby(["protocol", "nodes"], as_index=False)["mean_propagation_ms"].mean()
    for p, col in (("N0", "#3A506B"), ("N4", "#00B4D8")):
        s = ng[ng["protocol"] == p].sort_values("nodes")
        ax.plot(s["nodes"], s["mean_propagation_ms"], marker="o", linewidth=2.2, label=p, color=col)
    ax.set_xlabel("Nodes"); ax.set_ylabel("Mean Propagation Latency (ms)"); ax.set_title("SIMULATED: Node Scalability vs Propagation Latency"); ax.legend()
    saved.extend(_save(fig, fig_dir, "fig03_nodes_vs_latency"))

    # 4. Node count vs communication overhead
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    no = node_df.groupby(["protocol", "nodes"], as_index=False)["communication_overhead_ratio"].mean()
    for p, col in (("N0", "#3A506B"), ("N4", "#9D4EDD")):
        s = no[no["protocol"] == p].sort_values("nodes")
        ax.plot(s["nodes"], s["communication_overhead_ratio"], marker="s", linewidth=2.2, label=p, color=col)
    ax.set_xlabel("Nodes"); ax.set_ylabel("Transmitted / Useful Payload Ratio"); ax.set_title("SIMULATED: Node Count vs Communication Overhead"); ax.legend()
    saved.extend(_save(fig, fig_dir, "fig04_nodes_vs_overhead"))

    # 5. Gossip fanout vs latency
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    fg = fan_df.groupby(["nodes", "fanout"], as_index=False)[["mean_propagation_ms", "delivery_ratio"]].mean()
    sns.lineplot(data=fg, x="fanout", y="mean_propagation_ms", hue="nodes", marker="o", ax=ax)
    ax.set_title("SIMULATED: Gossip Fanout vs Propagation Latency"); ax.set_ylabel("Mean Propagation Latency (ms)")
    saved.extend(_save(fig, fig_dir, "fig05_fanout_vs_latency"))

    # 6. Gossip fanout vs delivery coverage
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    sns.lineplot(data=fg, x="fanout", y="delivery_ratio", hue="nodes", marker="s", ax=ax)
    ax.set_ylim(0, 1.05); ax.set_title("SIMULATED: Gossip Fanout vs Delivery Coverage"); ax.set_ylabel("Delivery Ratio")
    saved.extend(_save(fig, fig_dir, "fig06_fanout_vs_coverage"))

    # 7. Bandwidth vs latency
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bg = bw_df.groupby(["bandwidth_mbps", "delay_min_ms"], as_index=False)["mean_propagation_ms"].mean()
    sns.lineplot(data=bg, x="bandwidth_mbps", y="mean_propagation_ms", hue="delay_min_ms", marker="o", ax=ax)
    ax.set_xscale("log"); ax.set_title("SIMULATED: Bandwidth vs Propagation Latency"); ax.set_ylabel("Mean Latency (ms)")
    saved.extend(_save(fig, fig_dir, "fig07_bandwidth_vs_latency"))

    # 8. Network delay sensitivity
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    dg = bw_df.groupby("delay_min_ms", as_index=False)["mean_propagation_ms"].mean()
    ax.bar(dg["delay_min_ms"].astype(str), dg["mean_propagation_ms"], color="#FF9F1C", width=0.5)
    ax.set_xlabel("One-Way Propagation Delay (ms)"); ax.set_ylabel("Mean Total Propagation (ms)"); ax.set_title("SIMULATED: Network Delay Sensitivity")
    saved.extend(_save(fig, fig_dir, "fig08_delay_sensitivity"))

    # 9. Communication strategy ablation
    pg = proto_df.groupby("protocol", as_index=False)[["mean_propagation_ms", "duplicate_messages", "total_transmitted_bytes", "time_to_50_ms", "time_to_90_ms", "time_to_95_ms"]].mean().sort_values("protocol")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.bar(pg["protocol"], pg["mean_propagation_ms"], color=["#3A506B", "#00B4D8", "#2EC4B6", "#9D4EDD", "#FF9F1C"], width=0.52)
    ax.set_ylabel("Mean Propagation Latency (ms)"); ax.set_title("SIMULATED: Protocol Ablation (N0–N4)")
    saved.extend(_save(fig, fig_dir, "fig09_protocol_ablation"))

    # 10. Duplicate message comparison
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.bar(pg["protocol"], pg["duplicate_messages"], color="#FF595E", width=0.52)
    ax.set_ylabel("Mean Duplicate Messages"); ax.set_title("SIMULATED: Duplicate Messages by Protocol (N0–N4)")
    saved.extend(_save(fig, fig_dir, "fig10_duplicate_messages"))

    # 11. Network traffic comparison
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.bar(pg["protocol"], pg["total_transmitted_bytes"] / 1e6, color="#9D4EDD", width=0.52)
    ax.set_ylabel("Total Transmitted Traffic (MB)"); ax.set_title("SIMULATED: Network Traffic Volume by Protocol (N0–N4)")
    saved.extend(_save(fig, fig_dir, "fig11_network_traffic"))

    # 12. Arrival rate vs queue size
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    cg = cong_df.groupby(["arrival_pattern", "tx_arrival_rate_tps"], as_index=False)["max_queue_size"].mean()
    sns.lineplot(data=cg, x="tx_arrival_rate_tps", y="max_queue_size", hue="arrival_pattern", marker="o", ax=ax)
    ax.set_xlabel("TX Arrival Rate (TPS)"); ax.set_ylabel("Max Outgoing Queue Size"); ax.set_title("SIMULATED: Arrival Rate vs Queue Depth")
    saved.extend(_save(fig, fig_dir, "fig12_arrival_vs_queue"))

    # 13. Congestion evolution over simulated time
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    if not qt_df.empty:
        ax.plot(qt_df["sim_time_s"], qt_df["total_queue_depth"], color="#FF595E", linewidth=1.8)
    ax.set_xlabel("Simulated Time (s)"); ax.set_ylabel("Total Network Queue Depth"); ax.set_title("SIMULATED: Congestion Evolution Over Time (N4)")
    saved.extend(_save(fig, fig_dir, "fig13_congestion_over_time"))

    # 14. Reliability & retransmission
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    rg = rel_df.groupby("loss_prob", as_index=False)[["delivery_ratio", "retried_messages"]].mean()
    ax.bar(rg["loss_prob"].astype(str), rg["retried_messages"], color="#FF9F1C", width=0.48, label="Retried Messages")
    ax2 = ax.twinx()
    ax2.plot(rg["loss_prob"].astype(str), rg["delivery_ratio"], marker="o", color="#2EC4B6", linewidth=2.2, label="Delivery Ratio")
    ax.set_xlabel("Message Loss Probability"); ax.set_ylabel("Retries"); ax2.set_ylabel("Delivery Ratio")
    ax.set_title("SIMULATED: Reliability & Retransmission Sensitivity")
    saved.extend(_save(fig, fig_dir, "fig14_reliability_retransmission"))

    # 15. Node coverage milestones
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for _, row in pg.iterrows():
        ys = [row["time_to_50_ms"] or np.nan, row["time_to_90_ms"] or np.nan, row["time_to_95_ms"] or np.nan]
        ax.plot(["50%", "90%", "95%"], ys, marker="o", linewidth=2.0, label=row["protocol"])
    ax.set_xlabel("Coverage Milestone"); ax.set_ylabel("Mean Time (ms)"); ax.set_title("SIMULATED: Node Coverage Milestones (N0–N4)"); ax.legend()
    saved.extend(_save(fig, fig_dir, "fig15_coverage_milestones"))

    # 16. G1 vs G4 communication comparison
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    g14 = six_df[six_df["group"].isin(["G1", "G4"])].groupby(["num_transactions", "group"], as_index=False)["total_transmitted_bytes"].mean()
    sns.barplot(data=g14, x="num_transactions", y="total_transmitted_bytes", hue="group", palette={"G1": C["G1"], "G4": C["G4"]}, ax=ax)
    ax.set_title("SIMULATED: G1 (N0) vs G4 (N4) Transmitted Bytes"); ax.set_ylabel("Total Transmitted Bytes")
    saved.extend(_save(fig, fig_dir, "fig16_g1_vs_g4_traffic"))

    # 17. Six-group throughput comparison (Mode A local measured TPS)
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    sg = six_df.groupby(["num_transactions", "group"], as_index=False)["local_measured_tps"].mean()
    sns.barplot(data=sg, x="num_transactions", y="local_measured_tps", hue="group", hue_order=["G1", "G2", "G3", "G2_G3", "G4", "G5"], palette=C, ax=ax)
    ax.set_title("Six-Group Local Measured Processing Throughput (Mode A Wall-Clock)"); ax.set_ylabel("Local TPS")
    saved.extend(_save(fig, fig_dir, "fig17_six_group_throughput"))

    # 18. Six-group simulated end-to-end latency
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    sl = six_df.groupby(["num_transactions", "group"], as_index=False)["simulated_e2e_latency_ms"].mean()
    sns.barplot(data=sl, x="num_transactions", y="simulated_e2e_latency_ms", hue="group", hue_order=["G1", "G2", "G3", "G2_G3", "G4", "G5"], palette=C, ax=ax)
    ax.set_title("SIMULATED: Six-Group End-to-End Latency (Mode A + Mode B)"); ax.set_ylabel("Simulated E2E Latency (ms)")
    saved.extend(_save(fig, fig_dir, "fig18_six_group_latency"))

    # 19. Compression x bandwidth interaction
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    cng = cn_df.groupby(["environment", "compression_label"], as_index=False)["mean_propagation_ms"].mean()
    sns.barplot(data=cng, x="environment", y="mean_propagation_ms", hue="compression_label", ax=ax)
    ax.set_title("SIMULATED: Compression Level x Bandwidth Environment"); ax.set_ylabel("Mean Propagation Latency (ms)")
    saved.extend(_save(fig, fig_dir, "fig19_compression_bandwidth"))

    # 20. Local processing runtime comparison
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    rg6 = six_df.groupby("group", as_index=False)[["local_elapsed_s", "simulation_runtime_ms"]].mean()
    ax.bar(rg6["group"], rg6["local_elapsed_s"], color=[C[g] for g in rg6["group"]], width=0.52)
    ax.set_ylabel("Mean Local Processing Time (s)"); ax.set_title("Mode A: Local Wall-Clock Processing Time by Group")
    saved.extend(_save(fig, fig_dir, "fig20_local_runtime"))

    # 21. Paired network traffic reduction CI
    fig, ax = plt.subplots(figsize=(9.0, 4.9))
    p_max = paired_df[paired_df["num_transactions"] == paired_df["num_transactions"].max()]
    if not p_max.empty:
        ms = p_max["traffic_reduction_pct_mean"].to_numpy(dtype=float)
        lo = p_max["traffic_reduction_ci95_low"].fillna(p_max["traffic_reduction_pct_mean"]).to_numpy(dtype=float)
        hi = p_max["traffic_reduction_ci95_high"].fillna(p_max["traffic_reduction_pct_mean"]).to_numpy(dtype=float)
        ax.bar(p_max["target_group"], ms, yerr=[np.maximum(0, ms - lo), np.maximum(0, hi - ms)], capsize=5, color=[C.get(g, "#00B4D8") for g in p_max["target_group"]], width=0.5)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_ylabel("Network Traffic Reduction vs G1 (%)"); ax.set_title("Paired Network Traffic Reduction ± 95% CI (Max Volume)")
    saved.extend(_save(fig, fig_dir, "fig21_paired_traffic_ci95"))

    # 22. State consistency & fault-injection summary
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    eq_p = float(paired_df["all_states_equal"].mean() * 100.0) if not paired_df.empty else 0.0
    fi_p = float(fault_df["passed"].mean() * 100.0) if not fault_df.empty else 0.0
    in_p = float(six_df["integrity_ok"].mean() * 100.0)
    sp_p = float(six_df["supply_conserved"].mean() * 100.0)
    ax.bar(["6-Group State Equal", "Fault Injection", "Integrity", "Supply Conserved"], [eq_p, fi_p, in_p, sp_p], color=["#2EC4B6", "#9D4EDD", "#3A506B", "#00B4D8"], width=0.52)
    ax.set_ylim(0, 115)
    for i, v in enumerate([eq_p, fi_p, in_p, sp_p]):
        ax.text(i, v + 2.5, f"{v:.1f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Pass Rate (%)"); ax.set_title("Phase 4 State Consistency & Fault-Injection Summary")
    saved.extend(_save(fig, fig_dir, "fig22_consistency_and_faults"))

    print(f"Generated {len(saved)} Phase 4 figure files ({len(saved) // 2} figures x PNG/PDF) in {fig_dir}")
    return saved
