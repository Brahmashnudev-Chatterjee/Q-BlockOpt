"""Q-BlockOpt | Blockchain Research Laboratory — Streamlit Dashboard (Phase 1).

Launch with:
    .venv\\Scripts\\python.exe -m streamlit run dashboard.py

All interactive simulations run strictly sequentially (Group G1 baseline).
Future phases (Layer 2 rollups, parallel execution, network optimisation,
classical ML, Quantum ML) are explicitly marked as planned with zero
fabricated performance numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results" / "phase1"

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
.kpi-label {
    font-size: 0.78rem;
    color: #8be9fd;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #ffffff;
    margin-top: 4px;
}
.kpi-sub {
    font-size: 0.74rem;
    color: #b794f4;
    margin-top: 2px;
}
.phase-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    background: rgba(157, 78, 221, 0.25);
    color: #e0aaff;
    border: 1px solid rgba(157, 78, 221, 0.55);
}
</style>
"""


def _kpi_card(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def _run_interactive_simulation(
    num_transactions: int,
    block_capacity: int,
    profile: str,
    seed: int,
    num_accounts: int,
) -> dict[str, object]:
    """Execute one sequential G1 simulation and return inspectable artifacts."""
    import time
    from blockchain.blockchain import Blockchain
    from experiments.workload_generator import generate_synthetic_workload

    wl = generate_synthetic_workload(
        num_transactions=num_transactions,
        seed=seed,
        profile=profile,
        num_accounts=num_accounts,
    )
    chain = Blockchain(
        initial_state=wl.initial_state,
        block_capacity=block_capacity,
        mempool_capacity=max(20_000, num_transactions * 2),
        record_per_tx_details=True,
    )
    t0 = time.perf_counter_ns()
    chain.submit_transactions(wl.transactions)
    # Snapshot top of mempool before draining so the explorer has real data
    mempool_snapshot = [tx.to_dict(include_timings=True) for tx in chain.mempool.peek_all()[:500]]
    chain.process_mempool(flush_final=True)
    elapsed_s = max(1e-9, (time.perf_counter_ns() - t0) / 1e9)
    integrity_ok, integrity_reason = chain.verify_chain_integrity(verify_state_replay=True)
    supply_ok = chain.state.verify_supply_conservation()
    latencies_ms = [ns / 1e6 for ns in chain.finalize_tx_latencies_ns()]
    lat_series = pd.Series(latencies_ms) if latencies_ms else pd.Series([0.0])

    return {
        "workload_id": wl.workload_id,
        "dataset_hash": wl.dataset_hash,
        "profile": profile,
        "seed": seed,
        "num_transactions": num_transactions,
        "block_capacity": block_capacity,
        "submitted": chain.submitted_count,
        "committed": chain.committed_count,
        "rejected": chain.rejected_count,
        "block_count": len(chain.chain) - 1,
        "elapsed_s": elapsed_s,
        "tps": chain.committed_count / elapsed_s,
        "mean_latency_ms": float(lat_series.mean()),
        "p95_latency_ms": float(lat_series.quantile(0.95)),
        "p99_latency_ms": float(lat_series.quantile(0.99)),
        "integrity_ok": integrity_ok,
        "integrity_reason": integrity_reason,
        "supply_conserved": supply_ok,
        "final_state_root": chain.state.compute_state_root(),
        "total_supply": chain.state.total_supply(),
        "mempool_snapshot": mempool_snapshot,
        "blocks": [b.to_summary_dict() for b in chain.chain],
        "block_tx_lookup": {
            b.index: [tx.to_dict(include_timings=True) for tx in b.transactions]
            for b in chain.chain
        },
        "accounts": [a.to_dict() for a in chain.state.list_accounts()],
        "tx_records": chain.tx_records,
        "rejections": chain.rejected_records,
        "fee_collector": chain.state.fee_collector_address,
    }


def _page_overview() -> None:
    st.title("Q-BlockOpt | Blockchain Research Laboratory")
    st.caption(
        "Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing "
        "Through Adaptive Layer 2 Rollups, Parallel Transaction Execution and Network Communication."
    )
    st.markdown('<span class="phase-badge">Active Module: Phase 1 — Group G1 Sequential Baseline</span>', unsafe_allow_html=True)
    st.write("")

    col1, col2, col3, col4 = st.columns(4)
    col1.markdown(_kpi_card("Experimental Group", "G1", "Single-node sequential baseline"), unsafe_allow_html=True)
    col2.markdown(_kpi_card("Cryptography", "Ed25519", "Test-only keys + SHA-256"), unsafe_allow_html=True)
    col3.markdown(_kpi_card("Phase 0 Status", "Complete", "Python 3.11 + PennyLane + Qiskit"), unsafe_allow_html=True)
    col4.markdown(_kpi_card("Future Phases", "Planned", "No fabricated metrics displayed"), unsafe_allow_html=True)

    st.subheader("Research Roadmap Status")
    roadmap = pd.DataFrame(
        [
            {"Phase": "Phase 0", "Component": "Environment, Venv, QML/SimPy/NX Verification", "Status": "Completed"},
            {"Phase": "Phase 1 (G1)", "Component": "Conventional Sequential Blockchain Baseline", "Status": "Active"},
            {"Phase": "Phase 2 (G2)", "Component": "Layer 2 Rollup-Inspired Batching", "Status": "Planned"},
            {"Phase": "Phase 3 (G3)", "Component": "Dependency-Aware Parallel Execution", "Status": "Planned"},
            {"Phase": "Phase 4 (G4)", "Component": "Adaptive P2P Network Communication", "Status": "Planned"},
            {"Phase": "Phase 5 (G7)", "Component": "Classical ML Congestion Prediction", "Status": "Planned"},
            {"Phase": "Phase 6 (G8–G9)", "Component": "6-Qubit VQC & QSVM Models", "Status": "Planned"},
            {"Phase": "Phase 7", "Component": "Hybrid Adaptive Controller Integration", "Status": "Planned"},
        ]
    )
    st.dataframe(roadmap, use_container_width=True, hide_index=True)

    sum_path = RESULTS_DIR / "aggregated" / "baseline_benchmark_summary.csv"
    if sum_path.exists():
        st.subheader("Latest Recorded Phase 1 Baseline Snapshot (Measured Wall-Clock)")
        df = pd.read_csv(sum_path)
        main_df = df[df["experiment_suite"] == "main_volume_scaling"].sort_values("num_transactions")
        if not main_df.empty:
            st.dataframe(
                main_df[
                    [
                        "num_transactions",
                        "n_runs",
                        "tps_mean",
                        "tps_ci95_low",
                        "tps_ci95_high",
                        "elapsed_s_mean",
                        "mean_latency_ms_mean",
                        "p99_latency_ms_mean",
                        "all_integrity_ok",
                        "all_supply_conserved",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )


def _page_simulator() -> None:
    st.header("Conventional Sequential Blockchain Simulator (G1)")
    st.info(
        "Runs a real single-node sequential simulation using **measured wall-clock timing**. "
        "Workloads are **synthetic** and use **test-only Ed25519 keys**. "
        "Long benchmarks should be run via CLI (`python main.py benchmark`)."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    tx_vol = c1.slider("Transaction Volume", 50, 5000, 500, step=50)
    block_cap = c2.selectbox("Block Capacity", [25, 50, 100, 250, 500], index=2)
    profile = c3.selectbox("Workload Profile", ["uniform", "hotspot", "high_conflict", "invalid"], index=0)
    seed = int(c4.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1))
    accounts = c5.selectbox("Accounts", [100, 250, 500, 1000], index=3)

    if st.button("Run Sequential Simulation", type="primary"):
        with st.spinner("Generating synthetic workload and processing sequentially..."):
            sim = _run_interactive_simulation(tx_vol, block_cap, profile, seed, accounts)
            st.session_state["last_sim"] = sim
        st.success(f"Simulation complete: {sim['committed']:,} committed, {sim['rejected']} rejected.")

    sim = st.session_state.get("last_sim")
    if sim is None:
        st.warning("Click **Run Sequential Simulation** to generate real transaction, block, and state data.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(_kpi_card("Throughput (Measured)", f"{sim['tps']:,.1f} TPS", f"Elapsed: {sim['elapsed_s']:.4f} s"), unsafe_allow_html=True)
    k2.markdown(_kpi_card("Mean / P99 Latency", f"{sim['mean_latency_ms']:.2f} ms", f"P99: {sim['p99_latency_ms']:.2f} ms"), unsafe_allow_html=True)
    k3.markdown(_kpi_card("Committed / Rejected", f"{sim['committed']:,} / {sim['rejected']}", f"Blocks: {sim['block_count']}"), unsafe_allow_html=True)
    k4.markdown(_kpi_card("Integrity & Supply", "VALID" if sim["integrity_ok"] and sim["supply_conserved"] else "FAIL", f"Supply: {sim['total_supply']:,}"), unsafe_allow_html=True)

    st.caption(f"Workload ID: `{sim['workload_id']}` | Dataset Hash: `{sim['dataset_hash']}` | State Root: `{sim['final_state_root']}`")

    if sim["tx_records"]:
        tx_df = pd.DataFrame(sim["tx_records"])
        tx_df["latency_ms"] = (tx_df["commit_ns"] - tx_df["arrival_wall_ns"]) / 1e6
        fig = px.histogram(
            tx_df,
            x="latency_ms",
            nbins=35,
            title="Measured End-to-End Commit Latency Distribution (ms)",
            color_discrete_sequence=["#00D4FF"],
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.download_button(
            "Export Simulation Transactions (CSV)",
            data=tx_df.to_csv(index=False).encode("utf-8"),
            file_name=f"qblockopt_{sim['workload_id']}_tx.csv",
            mime="text/csv",
        )


def _page_mempool() -> None:
    st.header("Transaction Mempool Explorer")
    sim = st.session_state.get("last_sim")
    if sim is None:
        st.warning("Run a simulation on the **Conventional Simulator** page to inspect queued transactions.")
        return
    st.caption(f"Showing pre-drain FIFO mempool snapshot (up to 500 transactions) from `{sim['workload_id']}`.")
    mp_df = pd.DataFrame(sim["mempool_snapshot"])
    st.dataframe(mp_df, use_container_width=True, hide_index=True)
    if sim["rejections"]:
        st.subheader("Rejected Transactions")
        st.dataframe(pd.DataFrame(sim["rejections"]), use_container_width=True, hide_index=True)


def _page_blocks() -> None:
    st.header("Blockchain Block Explorer")
    sim = st.session_state.get("last_sim")
    if sim is None:
        st.warning("Run a simulation on the **Conventional Simulator** page to inspect blocks and hashes.")
        return
    blk_df = pd.DataFrame(sim["blocks"])
    st.dataframe(blk_df, use_container_width=True, hide_index=True)
    selected_idx = st.selectbox("Inspect Block Index", blk_df["block_index"].tolist())
    blk_row = blk_df[blk_df["block_index"] == selected_idx].iloc[0]
    st.json(blk_row.to_dict())
    txs = sim["block_tx_lookup"].get(int(selected_idx), [])
    if txs:
        st.subheader(f"Transactions in Block {selected_idx} ({len(txs)})")
        st.dataframe(pd.DataFrame(txs), use_container_width=True, hide_index=True)
    st.download_button(
        "Export Block Metadata (CSV)",
        data=blk_df.to_csv(index=False).encode("utf-8"),
        file_name=f"qblockopt_{sim['workload_id']}_blocks.csv",
        mime="text/csv",
    )


def _page_accounts() -> None:
    st.header("Account State Viewer")
    sim = st.session_state.get("last_sim")
    if sim is None:
        st.warning("Run a simulation on the **Conventional Simulator** page to inspect final account states.")
        return
    acc_df = pd.DataFrame(sim["accounts"])
    st.caption(f"Designated fee collector account: `{sim['fee_collector']}` | Final State Root: `{sim['final_state_root']}`")
    search = st.text_input("Filter by Address Prefix (e.g., 0x...)")
    if search:
        acc_df = acc_df[acc_df["address"].str.contains(search, case=False, na=False)]
    st.dataframe(acc_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Export Account State (CSV)",
        data=acc_df.to_csv(index=False).encode("utf-8"),
        file_name=f"qblockopt_{sim['workload_id']}_accounts.csv",
        mime="text/csv",
    )


def _page_analytics() -> None:
    st.header("Performance Analytics")
    raw_path = RESULTS_DIR / "raw" / "baseline_benchmark_raw.csv"
    sum_path = RESULTS_DIR / "aggregated" / "baseline_benchmark_summary.csv"
    if not raw_path.exists() or not sum_path.exists():
        st.warning("No Phase 1 benchmark outputs found yet. Run `python main.py benchmark --config config/phase1.yaml`.")
        return

    raw_df = pd.read_csv(raw_path)
    sum_df = pd.read_csv(sum_path)
    main_sum = sum_df[sum_df["experiment_suite"] == "main_volume_scaling"].sort_values("num_transactions")

    st.caption("All charts below display **measured wall-clock** offline results (Mode A) unless explicitly labelled SIMULATED (Mode B).")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=main_sum["num_transactions"],
            y=main_sum["tps_mean"],
            error_y=dict(
                type="data",
                array=(main_sum["tps_ci95_high"].fillna(main_sum["tps_mean"]) - main_sum["tps_mean"]).clip(lower=0),
                visible=True,
            ),
            mode="lines+markers",
            name="Mean TPS ± 95% CI",
            line=dict(color="#00D4FF", width=3),
        )
    )
    fig.update_layout(
        title="G1 Measured Throughput vs. Volume (95% Student's t CI)",
        xaxis_title="Transaction Volume",
        yaxis_title="Committed TPS",
        template="plotly_dark",
    )
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(
        main_sum.melt(
            id_vars=["num_transactions"],
            value_vars=["median_latency_ms_mean", "p95_latency_ms_mean", "p99_latency_ms_mean"],
            var_name="Percentile",
            value_name="Latency_ms",
        ),
        x="num_transactions",
        y="Latency_ms",
        color="Percentile",
        barmode="group",
        title="G1 Latency Percentiles (P50 / P95 / P99, Measured Wall-Clock)",
        template="plotly_dark",
        color_discrete_sequence=["#2EC4B6", "#FF9F1C", "#FF595E"],
    )
    st.plotly_chart(fig2, use_container_width=True)

    bc_sum = sum_df[sum_df["experiment_suite"] == "block_capacity_sensitivity"].sort_values("block_capacity")
    if not bc_sum.empty:
        fig3 = px.bar(
            bc_sum,
            x="block_capacity",
            y="tps_mean",
            title="Block Capacity Sensitivity (Measured Wall-Clock)",
            template="plotly_dark",
            color_discrete_sequence=["#9D4EDD"],
        )
        st.plotly_chart(fig3, use_container_width=True)

    st.download_button(
        "Download Full Raw Benchmark CSV",
        data=raw_df.to_csv(index=False).encode("utf-8"),
        file_name="baseline_benchmark_raw.csv",
        mime="text/csv",
    )


def _page_results() -> None:
    st.header("Experimental Results & Figures (Phase 1)")
    json_path = RESULTS_DIR / "aggregated" / "baseline_results.json"
    if not json_path.exists():
        st.warning("No exported `baseline_results.json` found. Run `python main.py benchmark`.")
        return
    data = json.loads(json_path.read_text(encoding="utf-8"))
    st.subheader("Recorded System Environment")
    st.json(data.get("system_information", {}))

    mode_b = data.get("mode_b_simulated_summary", [])
    if mode_b:
        st.subheader("Mode B — SimPy Arrival-Driven Simulation (SIMULATED Metrics Only)")
        st.dataframe(pd.DataFrame(mode_b), use_container_width=True, hide_index=True)

    fig_dir = RESULTS_DIR / "figures"
    pngs = sorted(fig_dir.glob("*.png"))
    if pngs:
        st.subheader(f"Generated Publication Figures ({len(pngs)})")
        cols = st.columns(2)
        for idx, p in enumerate(pngs):
            cols[idx % 2].image(str(p), caption=p.stem, use_container_width=True)


def _page_methodology() -> None:
    st.header("Research Methodology & Scientific Scope")
    st.markdown(
        """
- **G1 Control Group (Implemented — Phase 1):** Single-node sequential account-based blockchain simulator using integer accounting, Ed25519 signatures (test-only keys), SHA-256 hashing, deterministic binary Merkle trees, FIFO mempool, and strict state-root replay verification.
- **Timing Separation:** Mode A measures real elapsed wall-clock processing time (`time.perf_counter_ns()`) after offline transaction generation and signing. Mode B simulates arrival-driven queues via SimPy using a calibrated service time and is strictly labelled **SIMULATED**.
- **Statistical Replication:** Independent random seeds (`42–46`) are treated as replication units; 95% confidence intervals use the Student's *t*-distribution.
- **Limitations:** No distributed consensus, peer-to-peer finality, or adversarial network security is implemented in Phase 1.
- **Planned Subsequent Phases (No Data Yet):**
  - Layer 2 rollup-inspired batching (Phase 2 — *Planned*)
  - Dependency-aware parallel execution (Phase 3 — *Planned*)
  - Adaptive P2P network communication (Phase 4 — *Planned*)
  - Classical ML congestion prediction (Phase 5 — *Planned*)
  - 6-qubit PennyLane VQC & QSVM (Phase 6 — *Planned*)
  - Hybrid adaptive controller integration (Phase 7 — *Planned*)
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Q-BlockOpt | Blockchain Research Laboratory",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.sidebar.title("Q-BlockOpt Lab")
    st.sidebar.caption("Phase 1 · G1 Sequential Baseline")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Conventional Simulator",
            "Mempool Explorer",
            "Block Explorer",
            "Account State Viewer",
            "Performance Analytics",
            "Experimental Results",
            "Research Methodology",
        ],
    )

    pages = {
        "Overview": _page_overview,
        "Conventional Simulator": _page_simulator,
        "Mempool Explorer": _page_mempool,
        "Block Explorer": _page_blocks,
        "Account State Viewer": _page_accounts,
        "Performance Analytics": _page_analytics,
        "Experimental Results": _page_results,
        "Research Methodology": _page_methodology,
    }
    pages[page]()


if __name__ == "__main__":
    main()
