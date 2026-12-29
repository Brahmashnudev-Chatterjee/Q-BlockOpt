"""Q-BlockOpt | Blockchain Research Laboratory — Streamlit Dashboard (Phases 1–3).

Launch with:
    .venv\\Scripts\\python.exe -m streamlit run dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
P1_DIR = PROJECT_ROOT / "results" / "phase1"
P2_DIR = PROJECT_ROOT / "results" / "phase2"
P3_DIR = PROJECT_ROOT / "results" / "phase3"

CUSTOM_CSS = """
<style>
.stApp { background: radial-gradient(circle at top right, #1b1640 0%, #0b132b 45%, #060b19 100%); color: #e6f1ff; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1633 0%, #11132e 100%); border-right: 1px solid rgba(0, 212, 255, 0.2); }
.kpi-card { background: rgba(17, 25, 54, 0.85); border: 1px solid rgba(0, 212, 255, 0.35); border-radius: 12px; padding: 14px 16px; }
.kpi-label { font-size: 0.75rem; color: #8be9fd; text-transform: uppercase; letter-spacing: 0.06em; }
.kpi-value { font-size: 1.45rem; font-weight: 700; color: #ffffff; margin-top: 4px; }
.kpi-sub { font-size: 0.72rem; color: #b794f4; margin-top: 2px; }
.phase-badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; background: rgba(46, 196, 182, 0.18); color: #80ffdb; border: 1px solid rgba(46, 196, 182, 0.55); }
</style>
"""


def _kpi(label: str, value: str, sub: str = "") -> str:
    return f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'


def _page_overview() -> None:
    st.title("Q-BlockOpt | Blockchain Research Laboratory")
    st.caption("Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing.")
    st.markdown('<span class="phase-badge">Active: Phases 1–3 (G1, G2, G3 &amp; G2_G3 Parallel Execution)</span>', unsafe_allow_html=True)
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi("Completed Phases", "0, 1, 2, 3", "G1, G2, G3, G2_G3"), unsafe_allow_html=True)
    c2.markdown(_kpi("Parallel Engine", "P0–P3", "Thread & Spawn Process"), unsafe_allow_html=True)
    c3.markdown(_kpi("Fee Handling", "Deferred Δ", "Explicit barrier safety"), unsafe_allow_html=True)
    c4.markdown(_kpi("Phases 4–7", "Planned", "No fabricated metrics"), unsafe_allow_html=True)

    st.dataframe(pd.DataFrame([
        {"Phase": "Phase 0", "Scope": "Python 3.11 Env & QML/SimPy/NX Verification", "Status": "Completed"},
        {"Phase": "Phase 1 (G1)", "Scope": "Conventional Sequential Blockchain Baseline", "Status": "Completed (v2 corrected)"},
        {"Phase": "Phase 2 (G2)", "Scope": "Layer 2 Rollup-Inspired Batching & zlib Compression", "Status": "Completed (audited)"},
        {"Phase": "Phase 3 (G3 / G2_G3)", "Scope": "Dependency-Aware Parallel Execution", "Status": "Active"},
        {"Phase": "Phase 4 (G4)", "Scope": "Adaptive P2P Network Optimisation", "Status": "Planned"},
        {"Phase": "Phase 5 (G7)", "Scope": "Classical ML Congestion Prediction", "Status": "Planned"},
        {"Phase": "Phase 6 (G8–G9)", "Scope": "6-Qubit VQC & QSVM Models", "Status": "Planned"},
        {"Phase": "Phase 7", "Scope": "Hybrid Adaptive Controller", "Status": "Planned"},
    ]), use_container_width=True, hide_index=True)


def _page_parallel_lab() -> None:
    st.header("Parallel Execution Laboratory (G3 / G2_G3)")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    grp = c1.selectbox("Group", ["G3", "G2_G3"])
    n_tx = c2.slider("Txs", 100, 3000, 500, step=100)
    workers = c3.selectbox("Workers", [1, 2, 3, 4], index=3)
    backend = c4.selectbox("Backend", ["thread", "process"], index=0)
    strat = c5.selectbox("Strategy", ["P0", "P1", "P2", "P3"], index=1)
    prof = c6.selectbox("Profile", ["uniform", "hotspot", "high_conflict"], index=0)

    c7, c8, c9 = st.columns(3)
    chunk = c7.selectbox("Chunk Size", [1, 16, 32, 64, 128, 256], index=3)
    win = c8.selectbox("Window Size", [100, 250, 500, 1000], index=2)
    seed = int(c9.number_input("Seed", 0, 99999, 42))

    if st.button("Run Parallel Simulation", type="primary"):
        from experiments.benchmark_phase3 import run_g2_g3, run_g3
        from experiments.workload_generator import generate_synthetic_workload
        from parallel.config import ExecutionBackend, ParallelConfig, ParallelStrategy

        with st.spinner("Running real parallel simulation..."):
            wl = generate_synthetic_workload(n_tx, seed=seed, profile=prof, num_accounts=300)
            p_cfg = ParallelConfig(workers=workers, backend=ExecutionBackend(backend), strategy=ParallelStrategy(strat), chunk_size=chunk, window_size=win)
            if grp == "G3":
                row, _, _ = run_g3(wl, 100, 200_000, p_cfg, "dashboard_live")
            else:
                row = run_g2_g3(wl, 100, 6, 200_000, p_cfg, "dashboard_live")
            st.session_state["last_p3"] = row

    row = st.session_state.get("last_p3")
    if not row:
        st.info("Click **Run Parallel Simulation** to execute live (note: Streamlit uses thread backend safely; process spawn runs cleanly from guarded worker calls).")
        return
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(_kpi("Measured TPS", f"{row['tps']:,.1f}", f"Elapsed {row['elapsed_s']:.4f} s"), unsafe_allow_html=True)
    k2.markdown(_kpi("Sig Verify", f"{row['total_sig_verify_ms']:.1f} ms", f"Workers={row['workers']} ({row['backend']})"), unsafe_allow_html=True)
    k3.markdown(_kpi("Integrity & Supply", "VALID" if row["integrity_ok"] and row["supply_conserved"] else "FAIL", f"Re-execs: {row['reexecution_count']}"), unsafe_allow_html=True)
    k4.markdown(_kpi("Fallbacks", f"{row['fallback_events']}", f"State: {row['state_root'][:10]}..."), unsafe_allow_html=True)


def _page_dag_explorer() -> None:
    st.header("Transaction Dependency Graph Explorer")
    gml = P3_DIR / "graphs" / "representative_dag.graphml"
    if not gml.exists():
        st.warning("Run Phase 3 benchmarks first to generate `representative_dag.graphml`.")
        return
    dg = nx.read_graphml(gml)
    stages = list(nx.topological_generations(dg))
    pos = {}
    stage_of = {}
    for si, stg in enumerate(stages):
        for ri, nid in enumerate(sorted(stg)):
            pos[nid] = (si, -ri)
            stage_of[nid] = si

    edge_x, edge_y = [], []
    for u, v in dg.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    node_x = [pos[n][0] for n in dg.nodes()]
    node_y = [pos[n][1] for n in dg.nodes()]
    node_c = [stage_of[n] for n in dg.nodes()]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1.2, color="#6c757d"), hoverinfo="none"))
    fig.add_trace(go.Scatter(x=node_x, y=node_y, mode="markers+text", text=list(dg.nodes()), textposition="top center",
                             marker=dict(size=16, color=node_c, colorscale="Viridis", showscale=True, colorbar=dict(title="Stage"))))
    fig.update_layout(title="Representative 24-Tx Dependency DAG (coloured by topological stage)", template="plotly_dark", height=480)
    st.plotly_chart(fig, use_container_width=True)


def _page_workers() -> None:
    st.header("Worker Monitoring & Scaling")
    p = P3_DIR / "aggregated" / "worker_scaling.csv"
    if not p.exists():
        st.warning("No Phase 3 worker scaling CSV yet.")
        return
    df = pd.read_csv(p)
    fig = px.line(df, x="workers", y="tps_mean", color="backend", markers=True, title="Measured Throughput vs Worker Count (p=8 oversubscribed)", template="plotly_dark", color_discrete_sequence=["#9D4EDD", "#2EC4B6"])
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)


def _page_amdahl() -> None:
    st.header("Amdahl Scaling Analysis")
    p = P3_DIR / "aggregated" / "worker_scaling.csv"
    if not p.exists():
        st.warning("No Phase 3 worker scaling CSV yet.")
        return
    df = pd.read_csv(p)
    fig = go.Figure()
    for backend, col in (("thread", "#2EC4B6"), ("process", "#9D4EDD")):
        sub = df[df["backend"] == backend].sort_values("workers")
        if not sub.empty:
            fig.add_trace(go.Scatter(x=sub["workers"], y=sub["measured_speedup"], mode="lines+markers", name=f"{backend} measured", line=dict(color=col, width=2.5)))
    th = df[df["backend"] == "thread"].sort_values("workers")
    if not th.empty:
        fig.add_trace(go.Scatter(x=th["workers"], y=th["amdahl_theoretical_speedup"], mode="lines+markers", name="Amdahl theoretical", line=dict(color="#FF595E", dash="dash")))
    fig.update_layout(title="Measured vs Amdahl Theoretical Speedup", xaxis_title="Workers (p)", yaxis_title="Speedup S(p)", template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)


def _page_sig_analytics() -> None:
    st.header("Signature Verification & Chunk-Size Analytics")
    p = P3_DIR / "raw" / "chunk_size_sensitivity.csv"
    if not p.exists():
        st.warning("No chunk-size CSV yet.")
        return
    df = pd.read_csv(p)
    g = df.groupby(["backend", "chunk_size"], as_index=False)["tps"].mean()
    fig = px.line(g, x="chunk_size", y="tps", color="backend", markers=True, log_x=True, title="Chunk Size vs Throughput", template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)


def _page_conflicts() -> None:
    st.header("Conflict Sensitivity Analysis")
    p = P3_DIR / "raw" / "conflict_sensitivity.csv"
    if not p.exists():
        st.warning("No conflict sensitivity CSV yet.")
        return
    df = pd.read_csv(p)
    g = df.groupby("target_conflict_pct", as_index=False)[["measured_conflict_ratio", "tps", "available_parallelism"]].mean()
    fig = px.line(g, x="measured_conflict_ratio", y="available_parallelism", markers=True, title="Measured Conflict Ratio vs Available Parallelism", template="plotly_dark", color_discrete_sequence=["#00D4FF"])
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(g, use_container_width=True, hide_index=True)


def _page_strategy() -> None:
    st.header("Parallel Strategy Ablation (P0 / P1 / P2 / P3)")
    p = P3_DIR / "raw" / "strategy_ablation.csv"
    if not p.exists():
        st.warning("No strategy ablation CSV yet.")
        return
    df = pd.read_csv(p)
    g = df.groupby(["workload_profile", "strategy"], as_index=False)["tps"].mean()
    fig = px.bar(g, x="workload_profile", y="tps", color="strategy", barmode="group", title="P0–P3 Throughput Across Workload Profiles", template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)


def _page_four_group() -> None:
    st.header("G1 / G2 / G3 / G2_G3 Comparison")
    p = P3_DIR / "aggregated" / "group_comparison.csv"
    if not p.exists():
        st.warning("No group comparison CSV yet.")
        return
    df = pd.read_csv(p)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Export Group Comparison CSV", df.to_csv(index=False).encode("utf-8"), "group_comparison.csv", "text/csv")


def _page_figures() -> None:
    st.header("Publication Figures Gallery")
    choice = st.radio("Phase", ["Phase 3 (Parallel)", "Phase 2 (G1 vs G2)", "Phase 1 (Baseline)"], horizontal=True)
    fdir = (P3_DIR if "3" in choice else P2_DIR if "2" in choice else P1_DIR) / "figures"
    pngs = sorted(fdir.glob("*.png"))
    cols = st.columns(2)
    for i, p in enumerate(pngs):
        cols[i % 2].image(str(p), caption=p.stem, use_container_width=True)


def _page_l2_lab() -> None:
    st.header("Layer 2 Rollup Laboratory (G2)")
    if st.button("Run G2 Rollup Simulation", type="primary"):
        from experiments.benchmark_phase2 import run_g2_matched
        from experiments.workload_generator import generate_synthetic_workload

        wl = generate_synthetic_workload(300, seed=42, num_accounts=200)
        row, _, blks, sets, _, _ = run_g2_matched(wl, 100, 6, 5000, "dashboard_g2", run_audit=True)
        st.session_state["last_g2_dash"] = (row, blks, sets)
    data = st.session_state.get("last_g2_dash")
    if data:
        row, _, _ = data
        st.json({"tps": row["tps"], "data_reduction_pct": row["reduction_pct"], "integrity_ok": row["integrity_ok"]})
    else:
        st.info("Click **Run G2 Rollup Simulation** to execute a live G2 rollup run.")


def _page_batch_explorer() -> None:
    st.header("Batch Explorer (G2)")
    p = P2_DIR / "raw" / "batch_metrics.csv"
    st.dataframe(pd.read_csv(p).head(200), use_container_width=True, hide_index=True) if p.exists() else st.warning("No batch_metrics.csv found.")


def _page_l1_settlement() -> None:
    st.header("L1 Settlement Explorer (G2)")
    p = P2_DIR / "raw" / "settlement_metrics.csv"
    st.dataframe(pd.read_csv(p).head(200), use_container_width=True, hide_index=True) if p.exists() else st.warning("No settlement_metrics.csv found.")


def _page_compression() -> None:
    st.header("Compression Analytics (G2)")
    p = P2_DIR / "raw" / "compression_metrics.csv"
    st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True) if p.exists() else st.warning("No compression_metrics.csv found.")


def _page_state_consistency() -> None:
    st.header("State Consistency Verification")
    p = P3_DIR / "aggregated" / "state_consistency.csv"
    p_fallback = P2_DIR / "aggregated" / "state_consistency.csv"
    target = p if p.exists() else p_fallback
    st.dataframe(pd.read_csv(target), use_container_width=True, hide_index=True) if target.exists() else st.warning("No state_consistency.csv found.")


def _page_legacy_g2() -> None:
    st.header("Phase 2 — G1 vs G2 Comparison")
    p = P2_DIR / "aggregated" / "paired_comparison.csv"
    if p.exists():
        st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True)
    else:
        st.warning("No Phase 2 paired_comparison.csv found.")


def _page_methodology() -> None:
    st.header("Research Methodology & Limitations")
    st.markdown("""
- **Phase 3 (G3 & G2_G3):** Implements concurrent Ed25519 signature verification (thread & Windows spawn process pools, immutable tuples with zero private keys), near-linear indexed NetworkX DAGs, deferred fee-delta reduction with explicit barriers, and deterministic coordinator commits.
- **Safety & Determinism:** All four groups (`G1`, `G2`, `G3`, `G2_G3`) verify every signature and produce identical final ledger state roots for identical workloads.
- **Limitations:** Single-node 4-core Windows simulator; no network optimisation, classical ML, or QML yet. Mode B SimPy metrics are **SIMULATED**.
    """)


def main() -> None:
    st.set_page_config(page_title="Q-BlockOpt | Blockchain Research Laboratory", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.sidebar.title("Q-BlockOpt Lab")
    st.sidebar.caption("Phases 1–3 · G1 / G2 / G3 / G2_G3")
    page = st.sidebar.radio("Navigation", [
        "Overview",
        "Parallel Execution Lab",
        "Dependency Graph Explorer",
        "Worker Monitoring",
        "Amdahl Scaling Analysis",
        "Signature Verification Analytics",
        "Conflict Analysis",
        "Parallel Strategy Comparison",
        "G1/G2/G3/G2_G3 Comparison",
        "Layer 2 Rollup Laboratory",
        "Batch Explorer",
        "L1 Settlement Explorer",
        "Compression Analytics",
        "G1 vs G2 Comparison",
        "State Consistency",
        "Publication Figures",
        "Research Methodology",
    ])
    {
        "Overview": _page_overview,
        "Parallel Execution Lab": _page_parallel_lab,
        "Dependency Graph Explorer": _page_dag_explorer,
        "Worker Monitoring": _page_workers,
        "Amdahl Scaling Analysis": _page_amdahl,
        "Signature Verification Analytics": _page_sig_analytics,
        "Conflict Analysis": _page_conflicts,
        "Parallel Strategy Comparison": _page_strategy,
        "G1/G2/G3/G2_G3 Comparison": _page_four_group,
        "Layer 2 Rollup Laboratory": _page_l2_lab,
        "Batch Explorer": _page_batch_explorer,
        "L1 Settlement Explorer": _page_l1_settlement,
        "Compression Analytics": _page_compression,
        "G1 vs G2 Comparison": _page_legacy_g2,
        "State Consistency": _page_state_consistency,
        "Publication Figures": _page_figures,
        "Research Methodology": _page_methodology,
    }[page]()


if __name__ == "__main__":
    main()
