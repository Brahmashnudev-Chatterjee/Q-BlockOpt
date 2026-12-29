"""Q-BlockOpt | Blockchain Research Laboratory — Streamlit Dashboard (Phases 1 & 2).

Launch with:
    .venv\\Scripts\\python.exe -m streamlit run dashboard.py

Preserves all Phase 1 Group G1 pages and adds Group G2 Layer 2 Rollup-Inspired
analytics, batch/settlement explorers, compression metrics, paired G1 vs G2
comparison, and state consistency verification. No fabricated metrics are shown.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
P1_DIR = PROJECT_ROOT / "results" / "phase1"
P2_DIR = PROJECT_ROOT / "results" / "phase2"

CUSTOM_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at top right, #1b1640 0%, #0b132b 45%, #060b19 100%);
    color: #e6f1ff;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1633 0%, #11132e 100%);
    border-right: 1px solid rgba(0, 212, 255, 0.2);
}
.kpi-card {
    background: rgba(17, 25, 54, 0.85);
    border: 1px solid rgba(0, 212, 255, 0.35);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
}
.kpi-label { font-size: 0.76rem; color: #8be9fd; text-transform: uppercase; letter-spacing: 0.06em; }
.kpi-value { font-size: 1.48rem; font-weight: 700; color: #ffffff; margin-top: 4px; }
.kpi-sub { font-size: 0.73rem; color: #b794f4; margin-top: 2px; }
.phase-badge {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 0.72rem; font-weight: 600;
    background: rgba(0, 212, 255, 0.16); color: #8be9fd;
    border: 1px solid rgba(0, 212, 255, 0.5);
}
</style>
"""


def _kpi(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'
    )


def _run_g1_interactive(n_tx: int, cap: int, profile: str, seed: int, accounts: int) -> dict[str, object]:
    from blockchain.blockchain import Blockchain
    from experiments.workload_generator import generate_synthetic_workload

    wl = generate_synthetic_workload(n_tx, seed=seed, profile=profile, num_accounts=accounts)
    chain = Blockchain(wl.initial_state, block_capacity=cap, mempool_capacity=max(20_000, n_tx * 2))
    t0 = time.perf_counter_ns()
    chain.submit_transactions(wl.transactions)
    mp_snap = [tx.to_dict(include_timings=True) for tx in chain.mempool.peek_all()[:500]]
    chain.process_mempool(flush_final=True)
    elapsed_s = max(1e-9, (time.perf_counter_ns() - t0) / 1e9)
    ok, reason = chain.verify_chain_integrity(verify_state_replay=True)
    lats = [ns / 1e6 for ns in chain.finalize_tx_latencies_ns()]
    ls = pd.Series(lats) if lats else pd.Series([0.0])
    return {
        "workload_id": wl.workload_id, "dataset_hash": wl.dataset_hash,
        "committed": chain.committed_count, "rejected": chain.rejected_count,
        "block_count": len(chain.chain) - 1, "elapsed_s": elapsed_s,
        "tps": chain.committed_count / elapsed_s,
        "mean_latency_ms": float(ls.mean()), "p99_latency_ms": float(ls.quantile(0.99)),
        "integrity_ok": ok, "integrity_reason": reason,
        "supply_conserved": chain.state.verify_supply_conservation(),
        "total_supply": chain.state.total_supply(),
        "final_state_root": chain.state.compute_state_root(),
        "fee_collector": chain.state.fee_collector_address,
        "mempool_snapshot": mp_snap,
        "blocks": [b.to_summary_dict() for b in chain.chain],
        "block_tx_lookup": {b.index: [tx.to_dict(include_timings=True) for tx in b.transactions] for b in chain.chain},
        "accounts": [a.to_dict() for a in chain.state.list_accounts()],
        "tx_records": chain.tx_records,
        "rejections": chain.rejected_records,
    }


def _run_g2_interactive(n_tx: int, batch_cap: int, profile: str, comp_lvl: int, seed: int, accounts: int) -> dict[str, object]:
    from experiments.workload_generator import generate_synthetic_workload
    from layer2.rollup import Layer2Rollup

    wl = generate_synthetic_workload(n_tx, seed=seed, profile=profile, num_accounts=accounts)
    rollup = Layer2Rollup(wl.initial_state, batch_capacity=batch_cap, compression_level=comp_lvl, pool_capacity=max(20_000, n_tx * 2))
    t0 = time.perf_counter_ns()
    rollup.submit_transactions(wl.transactions)
    summary = rollup.execute_and_settle_all(flush_final=True)
    elapsed_s = max(1e-9, (time.perf_counter_ns() - t0) / 1e9)
    ok, reason = rollup.verify_integrity(run_audit=True)
    ex_ms = [ns / 1e6 for ns in rollup.execution_latencies_ns()]
    st_ms = [ns / 1e6 for ns in rollup.settlement_latencies_ns()]
    m = rollup.sequencer.metrics
    return {
        "workload_id": wl.workload_id, "dataset_hash": wl.dataset_hash,
        "summary": summary, "elapsed_s": elapsed_s,
        "tps": m.l1_settled_tx / elapsed_s,
        "mean_exec_ms": float(pd.Series(ex_ms).mean()) if ex_ms else 0.0,
        "mean_settle_ms": float(pd.Series(st_ms).mean()) if st_ms else 0.0,
        "compression_ratio": (m.total_uncompressed_bytes / m.total_compressed_bytes) if m.total_compressed_bytes else 1.0,
        "reduction_pct": (1 - m.total_compressed_bytes / m.total_uncompressed_bytes) * 100.0 if m.total_uncompressed_bytes else 0.0,
        "l1_submissions": m.l1_batch_submissions,
        "integrity_ok": ok, "integrity_reason": reason,
        "state_root": rollup.sequencer.state.compute_state_root(),
        "settled_root": rollup.settlement.settled_state_root,
        "audit_ms": (m.full_replay_audit_ns or 0) / 1e6,
        "batches": [b.to_summary_dict() for b in rollup.batches],
        "settlements": [r.to_dict() for r in rollup.settlement.records],
    }


def _page_overview() -> None:
    st.title("Q-BlockOpt | Blockchain Research Laboratory")
    st.caption("Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing.")
    st.markdown('<span class="phase-badge">Active: Phase 1 (G1 Baseline) & Phase 2 (G2 Rollup-Inspired Batching)</span>', unsafe_allow_html=True)
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi("Completed Phases", "0, 1, 2", "G1 & G2 implemented"), unsafe_allow_html=True)
    c2.markdown(_kpi("Compression", "zlib", "Levels 0/1/6/9 lossless"), unsafe_allow_html=True)
    c3.markdown(_kpi("Settlement Scope", "Commitment-Only", "Separate full replay audit"), unsafe_allow_html=True)
    c4.markdown(_kpi("Phases 3–7", "Planned", "No fabricated metrics"), unsafe_allow_html=True)

    roadmap = pd.DataFrame([
        {"Phase": "Phase 0", "Component": "Python 3.11 Env, PennyLane, Qiskit, SimPy, NX", "Status": "Completed"},
        {"Phase": "Phase 1 (G1)", "Component": "Conventional Sequential Blockchain Baseline", "Status": "Completed (v2 corrected)"},
        {"Phase": "Phase 2 (G2)", "Component": "Layer 2 Rollup-Inspired Batching & Compression", "Status": "Active"},
        {"Phase": "Phase 3 (G3)", "Component": "Dependency-Aware Parallel Execution", "Status": "Planned"},
        {"Phase": "Phase 4 (G4)", "Component": "Adaptive P2P Network Communication", "Status": "Planned"},
        {"Phase": "Phase 5 (G7)", "Component": "Classical ML Congestion Prediction", "Status": "Planned"},
        {"Phase": "Phase 6 (G8–G9)", "Component": "6-Qubit VQC & QSVM Models", "Status": "Planned"},
        {"Phase": "Phase 7", "Component": "Hybrid Adaptive Controller Integration", "Status": "Planned"},
    ])
    st.dataframe(roadmap, use_container_width=True, hide_index=True)


def _page_g1_sim() -> None:
    st.header("Conventional Sequential Blockchain Simulator (G1)")
    c1, c2, c3, c4, c5 = st.columns(5)
    n_tx = c1.slider("Transactions", 50, 5000, 500, step=50, key="g1_n")
    cap = c2.selectbox("Block Capacity", [25, 50, 100, 250, 500], index=2, key="g1_cap")
    prof = c3.selectbox("Profile", ["uniform", "hotspot", "high_conflict", "invalid"], key="g1_p")
    seed = int(c4.number_input("Seed", 0, 99999, 42, key="g1_s"))
    accs = c5.selectbox("Accounts", [100, 250, 500, 1000], index=3, key="g1_a")
    if st.button("Run G1 Simulation", type="primary"):
        with st.spinner("Running sequential G1 simulation..."):
            st.session_state["last_sim"] = _run_g1_interactive(n_tx, cap, prof, seed, accs)
    sim = st.session_state.get("last_sim")
    if not sim:
        st.info("Click **Run G1 Simulation** to execute a real wall-clock run.")
        return
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(_kpi("Measured TPS", f"{sim['tps']:,.1f}", f"Elapsed {sim['elapsed_s']:.4f} s"), unsafe_allow_html=True)
    k2.markdown(_kpi("Mean / P99 Latency", f"{sim['mean_latency_ms']:.2f} ms", f"P99 {sim['p99_latency_ms']:.2f} ms"), unsafe_allow_html=True)
    k3.markdown(_kpi("Committed / Rejected", f"{sim['committed']:,} / {sim['rejected']}", f"Blocks {sim['block_count']}"), unsafe_allow_html=True)
    k4.markdown(_kpi("Integrity & Supply", "VALID" if sim["integrity_ok"] and sim["supply_conserved"] else "FAIL", f"Supply {sim['total_supply']:,}"), unsafe_allow_html=True)


def _page_g2_lab() -> None:
    st.header("Layer 2 Rollup-Inspired Laboratory (G2)")
    st.caption("Flow: **L2 FIFO Pool → Sequential Sequencer → Compressed Batch → Local DA Store → L1 Commitment Settlement**")
    c1, c2, c3, c4, c5 = st.columns(5)
    n_tx = c1.slider("Transactions", 50, 5000, 500, step=50, key="g2_n")
    bcap = c2.selectbox("Batch Capacity", [50, 100, 250, 500, 1000], index=1, key="g2_cap")
    prof = c3.selectbox("Profile", ["uniform", "hotspot", "high_conflict", "invalid"], key="g2_p")
    comp = c4.selectbox("zlib Level", [0, 1, 6, 9], index=2, key="g2_c")
    seed = int(c5.number_input("Seed", 0, 99999, 42, key="g2_s"))
    if st.button("Run G2 Rollup Simulation", type="primary"):
        with st.spinner("Executing off-chain sequencer, compressing batches & settling on L1..."):
            st.session_state["last_g2"] = _run_g2_interactive(n_tx, bcap, prof, comp, seed, 500)
    sim = st.session_state.get("last_g2")
    if not sim:
        st.info("Click **Run G2 Rollup Simulation** to run a live rollup-inspired batch pipeline.")
        return
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(_kpi("Settlement TPS", f"{sim['tps']:,.1f}", f"Elapsed {sim['elapsed_s']:.4f} s"), unsafe_allow_html=True)
    k2.markdown(_kpi("Exec / Settle Lat.", f"{sim['mean_exec_ms']:.2f} ms", f"Settle {sim['mean_settle_ms']:.2f} ms"), unsafe_allow_html=True)
    k3.markdown(_kpi("Batches / L1 Ops", f"{sim['l1_submissions']}", f"Audit {sim['audit_ms']:.2f} ms"), unsafe_allow_html=True)
    k4.markdown(_kpi("Compression", f"{sim['compression_ratio']:.2f}x", f"{sim['reduction_pct']:.1f}% reduced"), unsafe_allow_html=True)
    st.caption(f"Workload: `{sim['workload_id']}` | Integrity: `{sim['integrity_ok']}` ({sim['integrity_reason']}) | L2==L1 State: `{sim['state_root'] == sim['settled_root']}`")

    # Pipeline Sankey diagram of actual transaction movement
    s = sim["summary"]
    fig = go.Figure(data=[go.Sankey(
        node=dict(label=["Submitted", "L2 Executed", "Rejected", "Batched & Compressed", "L1 Settled"], color=["#3A506B", "#00D4FF", "#FF595E", "#9D4EDD", "#2EC4B6"]),
        link=dict(source=[0, 0, 1, 3], target=[1, 2, 3, 4], value=[s["l2_executed_tx"], max(0, s["rejected_tx"]), s["l2_executed_tx"], s["l1_settled_tx"]]),
    )])
    fig.update_layout(title="Measured Transaction Flow Through Layer 2 Pipeline", template="plotly_dark", height=320)
    st.plotly_chart(fig, use_container_width=True)


def _page_batch_explorer() -> None:
    st.header("Layer 2 Batch Explorer")
    sim = st.session_state.get("last_g2")
    if sim:
        df = pd.DataFrame(sim["batches"])
    elif (P2_DIR / "raw" / "batch_metrics.csv").exists():
        df = pd.read_csv(P2_DIR / "raw" / "batch_metrics.csv")
    else:
        st.warning("Run a G2 simulation or Phase 2 benchmark first.")
        return
    st.dataframe(df.head(300), use_container_width=True, hide_index=True)
    st.download_button("Export Batch Metrics CSV", df.to_csv(index=False).encode("utf-8"), "batch_metrics.csv", "text/csv")


def _page_settlement_explorer() -> None:
    st.header("Layer 1 Settlement Explorer")
    sim = st.session_state.get("last_g2")
    if sim:
        df = pd.DataFrame(sim["settlements"])
    elif (P2_DIR / "raw" / "settlement_metrics.csv").exists():
        df = pd.read_csv(P2_DIR / "raw" / "settlement_metrics.csv")
    else:
        st.warning("Run a G2 simulation or Phase 2 benchmark first.")
        return
    st.info("Scope: **COMMITMENT_ONLY** records (sequence order, parent hash, pre-state continuity, payload hash). Full execution correctness is audited separately.")
    st.dataframe(df.head(300), use_container_width=True, hide_index=True)
    st.download_button("Export Settlement Records CSV", df.to_csv(index=False).encode("utf-8"), "settlement_metrics.csv", "text/csv")


def _page_compression() -> None:
    st.header("Compression Analytics (Experiment D)")
    p = P2_DIR / "raw" / "compression_metrics.csv"
    if not p.exists():
        st.warning("No Phase 2 compression metrics yet. Run `python main.py benchmark --phase 2`.")
        return
    df = pd.read_csv(p)
    g = df.groupby("compression_algorithm", as_index=False)[["uncompressed_bytes", "compressed_bytes", "reduction_pct", "total_compression_ms"]].mean()
    fig = px.bar(g, x="compression_algorithm", y=["uncompressed_bytes", "compressed_bytes"], barmode="group", title="Canonical Payload Size vs Lossless zlib Output (bytes)", template="plotly_dark", color_discrete_sequence=["#3A506B", "#2EC4B6"])
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(g, use_container_width=True, hide_index=True)


def _page_compare() -> None:
    st.header("G1 vs G2 Paired Comparison")
    p = P2_DIR / "aggregated" / "paired_comparison.csv"
    if not p.exists():
        st.warning("No paired benchmark results found. Run `python main.py benchmark --phase 2`.")
        return
    df = pd.read_csv(p)
    st.caption("All comparisons are strictly paired by identical workload SHA-256 hash, seed, and matched instrumentation (Mode A wall-clock).")
    pa = df[df["experiment_suite"] == "exp_a_volume_scaling"].sort_values("num_transactions")
    if not pa.empty:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=pa["num_transactions"].astype(str), y=pa["g1_tps_mean"], name="G1 Sequential", marker_color="#3A506B"))
        fig.add_trace(go.Bar(x=pa["num_transactions"].astype(str), y=pa["g2_tps_mean"], name="G2 Rollup-Inspired", marker_color="#00D4FF"))
        fig.update_layout(barmode="group", title="Paired G1 vs G2 Throughput (Matched Capacity = 100)", xaxis_title="Volume", yaxis_title="TPS", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Export Paired Comparison CSV", df.to_csv(index=False).encode("utf-8"), "paired_comparison.csv", "text/csv")


def _page_consistency() -> None:
    st.header("State Consistency & Fault Injection Verification")
    cp = P2_DIR / "aggregated" / "state_consistency.csv"
    jp = P2_DIR / "aggregated" / "phase2_results.json"
    if cp.exists():
        cdf = pd.read_csv(cp)
        c1, c2, c3 = st.columns(3)
        c1.markdown(_kpi("Pairs Checked", f"{len(cdf)}", "Matched workload hashes"), unsafe_allow_html=True)
        c2.markdown(_kpi("Exact G1==G2 State", f"{cdf['states_equal'].mean()*100:.1f}%", "State roots match"), unsafe_allow_html=True)
        c3.markdown(_kpi("Supply Conserved", f"{cdf['supply_conserved_both'].mean()*100:.1f}%", "Both G1 & G2"), unsafe_allow_html=True)
        st.dataframe(cdf, use_container_width=True, hide_index=True)
    if jp.exists():
        jd = json.loads(jp.read_text(encoding="utf-8"))
        st.subheader("Experiment F — Fault-Injection Results")
        st.dataframe(pd.DataFrame(jd.get("fault_injection_results", [])), use_container_width=True, hide_index=True)


def _page_mempool() -> None:
    st.header("Transaction Mempool Explorer (G1)")
    sim = st.session_state.get("last_sim")
    if not sim:
        st.warning("Run a G1 simulation first.")
        return
    st.dataframe(pd.DataFrame(sim["mempool_snapshot"]), use_container_width=True, hide_index=True)


def _page_blocks() -> None:
    st.header("Blockchain Block Explorer (G1)")
    sim = st.session_state.get("last_sim")
    if not sim:
        st.warning("Run a G1 simulation first.")
        return
    st.dataframe(pd.DataFrame(sim["blocks"]), use_container_width=True, hide_index=True)


def _page_accounts() -> None:
    st.header("Account State Viewer (G1)")
    sim = st.session_state.get("last_sim")
    if not sim:
        st.warning("Run a G1 simulation first.")
        return
    st.dataframe(pd.DataFrame(sim["accounts"]), use_container_width=True, hide_index=True)


def _page_figures() -> None:
    st.header("Generated Figures Gallery")
    phase = st.radio("Select Phase", ["Phase 2 (G1 vs G2)", "Phase 1 (G1 Baseline)"], horizontal=True)
    fig_dir = (P2_DIR if "2" in phase else P1_DIR) / "figures"
    pngs = sorted(fig_dir.glob("*.png"))
    if not pngs:
        st.warning(f"No PNG figures found in {fig_dir}.")
        return
    cols = st.columns(2)
    for i, p in enumerate(pngs):
        cols[i % 2].image(str(p), caption=p.stem, use_container_width=True)


def _page_methodology() -> None:
    st.header("Research Methodology & Limitations")
    st.markdown(
        """
- **Phase 1 (G1):** Conventional single-node sequential blockchain baseline (corrected v2 exports preserve originals and replace unmeasured sentinel `0.000` with `null`/`N/A`).
- **Phase 2 (G2):** Rollup-inspired single-sequencer batching with lossless `zlib` compression, local DA emulation, and commitment-only simulated L1 settlement (full replay audit timed separately).
- **Fairness:** G1 is re-run in Phase 2 using identical workload hashes, identical `record_per_tx_details=True` instrumentation, and interleaved randomised execution order.
- **Limitations:** No fraud/validity proofs, decentralised sequencers, distributed consensus, parallel workers, network optimisation, or ML/QML models yet. Mode B metrics are **SIMULATED**.
        """
    )


def main() -> None:
    st.set_page_config(page_title="Q-BlockOpt | Blockchain Research Laboratory", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.sidebar.title("Q-BlockOpt Lab")
    st.sidebar.caption("Phases 1 & 2 · G1 vs G2")
    nav = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "G1 Conventional Simulator",
            "Layer 2 Rollup Laboratory",
            "Batch Explorer",
            "L1 Settlement Explorer",
            "Compression Analytics",
            "G1 vs G2 Comparison",
            "State Consistency",
            "Mempool Explorer (G1)",
            "Block Explorer (G1)",
            "Account State Viewer (G1)",
            "Publication Figures",
            "Research Methodology",
        ],
    )
    {
        "Overview": _page_overview,
        "G1 Conventional Simulator": _page_g1_sim,
        "Layer 2 Rollup Laboratory": _page_g2_lab,
        "Batch Explorer": _page_batch_explorer,
        "L1 Settlement Explorer": _page_settlement_explorer,
        "Compression Analytics": _page_compression,
        "G1 vs G2 Comparison": _page_compare,
        "State Consistency": _page_consistency,
        "Mempool Explorer (G1)": _page_mempool,
        "Block Explorer (G1)": _page_blocks,
        "Account State Viewer (G1)": _page_accounts,
        "Publication Figures": _page_figures,
        "Research Methodology": _page_methodology,
    }[nav]()


if __name__ == "__main__":
    main()
