"""Q-BlockOpt | Blockchain Research Laboratory — Streamlit Dashboard (Phases 1–5).

Preserves ALL Phase 1, Phase 2, Phase 3, and Phase 4 pages and adds Phase 5
ML Dataset Explorer and Action-Outcome Pareto Viewer. No ML/QML models are
trained yet (Phase 6).
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
P1_DIR = PROJECT_ROOT / "results" / "phase1"
P2_DIR = PROJECT_ROOT / "results" / "phase2"
P3_DIR = PROJECT_ROOT / "results" / "phase3"
P4_DIR = PROJECT_ROOT / "results" / "phase4"
P5_DIR = PROJECT_ROOT / "results" / "phase5"
P6_DIR = PROJECT_ROOT / "results" / "phase6"
P6C_DIR = P6_DIR / "phase6c"
P5_PROC_DIR = PROJECT_ROOT / "datasets" / "processed" / "phase5"
ML_WIN_PATH = PROJECT_ROOT / "datasets" / "simulation" / "phase4" / "ml_observation_windows.csv"

CUSTOM_CSS = """
<style>
.stApp { background: radial-gradient(circle at top right, #1b1640 0%, #0b132b 45%, #060b19 100%); color: #e6f1ff; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1633 0%, #11132e 100%); border-right: 1px solid rgba(0, 212, 255, 0.2); }
.kpi-card { background: rgba(17, 25, 54, 0.85); border: 1px solid rgba(0, 212, 255, 0.35); border-radius: 12px; padding: 14px 16px; }
.kpi-label { font-size: 0.75rem; color: #8be9fd; text-transform: uppercase; letter-spacing: 0.06em; }
.kpi-value { font-size: 1.45rem; font-weight: 700; color: #ffffff; margin-top: 4px; }
.kpi-sub { font-size: 0.72rem; color: #b794f4; margin-top: 2px; }
</style>
"""


def _kpi(label: str, value: str, sub: str = "") -> str:
    return f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'


def _page_overview() -> None:
    st.title("Q-BlockOpt | Blockchain Research Laboratory")
    st.caption("Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing.")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi("Completed Phases", "0–6B", "G1–G5 + Classical ML Dev"), unsafe_allow_html=True)
    c2.markdown(_kpi("Classical Models", "8", "2 baselines + 6 principal"), unsafe_allow_html=True)
    c3.markdown(_kpi("Reserved Tests", "Locked", "Not evaluated in Phase 6B"), unsafe_allow_html=True)
    c4.markdown(_kpi("Quantum ML", "Planned", "Phase 6C/7 — NONE trained"), unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([
        {"Phase": "0", "Scope": "Python 3.11 + PennyLane + Qiskit + SimPy + NX", "Status": "Completed"},
        {"Phase": "1 (G1)", "Scope": "Sequential Blockchain Baseline", "Status": "Completed (v2)"},
        {"Phase": "2 (G2)", "Scope": "Layer 2 Rollup-Inspired Batching & Compression", "Status": "Completed (audited)"},
        {"Phase": "3 (G3/G2_G3)", "Scope": "Dependency-Aware Parallel Execution", "Status": "Completed (v2)"},
        {"Phase": "4 (G4/G5)", "Scope": "P2P Network Communication & Combined Stack", "Status": "Completed (v2)"},
        {"Phase": "5–6A (Datasets)", "Scope": "ML Dataset Generation, Audit & Surrogate Calibration", "Status": "Completed (v2)"},
        {"Phase": "6B (Classical ML)", "Scope": "6 Classical Models + 2 Baselines (Val Only)", "Status": "Active"},
        {"Phase": "6C–7 (QML)", "Scope": "Tuning, 6-Qubit VQC/QSVM, Adaptive Controller", "Status": "Planned"},
    ]), use_container_width=True, hide_index=True)


def _page_network_lab() -> None:
    st.header("Network Communication Laboratory (G4 / G5 — SIMULATED)")
    c1, c2, c3, c4, c5 = st.columns(5)
    grp = c1.selectbox("Group", ["G4", "G5", "G1"])
    nodes = c2.selectbox("Nodes", [5, 10, 20, 50], index=2)
    topo = c3.selectbox("Topology", ["watts_strogatz", "full_mesh", "ring", "erdos_renyi", "barabasi_albert"])
    proto = c4.selectbox("Protocol", ["N0", "N1", "N2", "N3", "N4"], index=4)
    fanout = c5.selectbox("Fanout", [2, 3, 5, 8], index=1)
    c6, c7, c8, c9 = st.columns(4)
    bw = c6.selectbox("Bandwidth (Mbps)", [1.0, 5.0, 10.0, 20.0, 100.0], index=3)
    loss = c7.selectbox("Loss Prob", [0.0, 0.001, 0.01, 0.05], index=0)
    mbatch = c8.selectbox("Msg Batch Cap", [10, 25, 50, 100], index=1)
    seed = int(c9.number_input("Seed", 0, 99999, 42))

    if st.button("Run Network Simulation", type="primary"):
        from experiments.workload_generator import generate_synthetic_workload
        from network.config import NetworkConfig, NetworkEnvironment, NetworkProtocol, TopologyType
        from network.integrated_blockchain import run_integrated_group

        with st.spinner("Running local processing + SimPy network propagation..."):
            wl = generate_synthetic_workload(500, seed=seed, num_accounts=200)
            ncfg = NetworkConfig.from_environment(
                NetworkEnvironment.MODERATE, nodes=nodes, topology=TopologyType(topo),
                protocol=NetworkProtocol(proto), seed=seed, bandwidth_mbps=bw,
                loss_prob=loss, fanout=fanout, message_batch_size=mbatch,
            )
            res = run_integrated_group(grp, wl, ncfg, capacity=100, compression_level=6, log_ml_windows=True)
            st.session_state["last_net"] = res
    res = st.session_state.get("last_net")
    if not res:
        st.info("Click **Run Network Simulation** to execute a live SimPy propagation run.")
        return
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(_kpi("Local TPS (Mode A)", f"{res['local_measured_tps']:,.1f}", f"State valid: {res['integrity_ok']}"), unsafe_allow_html=True)
    k2.markdown(_kpi("Prop Lat (SIM)", f"{res['mean_propagation_ms'] or 0:.1f} ms", f"P95: {res['p95_propagation_ms'] or 0:.1f} ms"), unsafe_allow_html=True)
    k3.markdown(_kpi("Delivery Ratio", f"{res['delivery_ratio']*100:.1f}%", f"Duplicates: {res['duplicate_messages']}"), unsafe_allow_html=True)
    k4.markdown(_kpi("Traffic (SIM)", f"{res['total_transmitted_bytes']/1e3:,.1f} KB", f"Overhead: {res['communication_overhead_ratio']}x"), unsafe_allow_html=True)


def _page_topology() -> None:
    st.header("Interactive Network Topology Explorer")
    gp = P4_DIR / "topologies" / "representative_small_world_20.graphml"
    if not gp.exists():
        st.warning("Run Phase 4 benchmark first.")
        return
    g = nx.read_graphml(gp)
    pos = nx.spring_layout(g, seed=42)
    ex, ey = [], []
    for u, v in g.edges():
        ex.extend([pos[u][0], pos[v][0], None]); ey.extend([pos[u][1], pos[v][1], None])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#6c757d", width=1.2), hoverinfo="none"))
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in g.nodes()], y=[pos[n][1] for n in g.nodes()], mode="markers+text", text=list(g.nodes()), textposition="top center", marker=dict(size=16, color="#00D4FF")))
    fig.update_layout(title="Watts–Strogatz Small-World P2P Overlay (n=20)", template="plotly_dark", height=480)
    st.plotly_chart(fig, use_container_width=True)


def _page_gossip_trace() -> None:
    st.header("Gossip Propagation Trace")
    p = P4_DIR / "traces" / "network_message_trace.csv"
    if not p.exists():
        st.warning("No trace CSV found.")
        return
    df = pd.read_csv(p)
    st.dataframe(df.head(300), use_container_width=True, hide_index=True)
    st.download_button("Export Trace CSV", df.to_csv(index=False).encode("utf-8"), "network_message_trace.csv", "text/csv")


def _page_congestion() -> None:
    st.header("Network Congestion Monitoring (SIMULATED)")
    p = P4_DIR / "raw" / "congestion_metrics.csv"
    if p.exists():
        df = pd.read_csv(p)
        st.plotly_chart(px.line(df.groupby(["arrival_pattern", "tx_arrival_rate_tps"], as_index=False)["max_queue_size"].mean(), x="tx_arrival_rate_tps", y="max_queue_size", color="arrival_pattern", markers=True, template="plotly_dark"), use_container_width=True)
    else:
        st.warning("No congestion_metrics.csv found.")


def _page_bandwidth() -> None:
    st.header("Bandwidth Analytics (SIMULATED)")
    p = P4_DIR / "raw" / "bandwidth_sensitivity.csv"
    if p.exists():
        df = pd.read_csv(p)
        st.plotly_chart(px.line(df.groupby(["bandwidth_mbps", "delay_min_ms"], as_index=False)["mean_propagation_ms"].mean(), x="bandwidth_mbps", y="mean_propagation_ms", color="delay_min_ms", log_x=True, markers=True, template="plotly_dark"), use_container_width=True)
    else:
        st.warning("No bandwidth_sensitivity.csv found.")


def _page_reliability() -> None:
    st.header("Message Delivery & Reliability (SIMULATED)")
    p = P4_DIR / "raw" / "reliability_metrics.csv"
    if p.exists():
        st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True)
    else:
        st.warning("No reliability_metrics.csv found.")


def _page_comm_ablation() -> None:
    st.header("Communication Strategy Comparison (N0–N4)")
    p = P4_DIR / "aggregated" / "network_benchmark_summary.csv"
    if p.exists():
        df = pd.read_csv(p)
        st.plotly_chart(px.bar(df, x="protocol", y="total_transmitted_bytes", title="Mean Transmitted Bytes by Protocol", template="plotly_dark", color_discrete_sequence=["#9D4EDD"]), use_container_width=True)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.warning("No network_benchmark_summary.csv found.")


def _page_six_group() -> None:
    st.header("G1–G5 Integrated Six-Group Comparison")
    p = P4_DIR / "aggregated" / "paired_comparison.csv"
    if p.exists():
        df = pd.read_csv(p)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Export Six-Group Paired CSV", df.to_csv(index=False).encode("utf-8"), "paired_comparison.csv", "text/csv")
    else:
        st.warning("No Phase 4 paired_comparison.csv found.")


def _page_ml_features() -> None:
    st.header("Future ML Feature Monitor (Causal Phase 5 Readiness)")
    st.info("Observation-window features logged strictly causally — **no labels generated and no ML/QML trained yet**.")
    if ML_WIN_PATH.exists():
        df = pd.read_csv(ML_WIN_PATH)
        st.dataframe(df.head(200), use_container_width=True, hide_index=True)
        st.download_button("Export ML Feature Windows CSV", df.to_csv(index=False).encode("utf-8"), "ml_observation_windows.csv", "text/csv")
    else:
        st.warning("No ml_observation_windows.csv found.")


def _csv_viewer(title: str, path: Path) -> None:
    st.header(title)
    st.dataframe(pd.read_csv(path).head(200), use_container_width=True, hide_index=True) if path.exists() else st.warning(f"Missing {path.name}")


def _page_phase5_ml_explorer() -> None:
    st.header("Phase 5 ML Dataset Explorer (SIMULATED & Calibrated)")
    st.info("No ML/QML models trained yet (Phase 6). All thresholds and scalers are fit strictly on the **TRAIN** split.")
    cong_path = P5_PROC_DIR / "congestion_dataset.csv"
    qual_path = P5_DIR / "aggregated" / "dataset_quality.json"
    if not cong_path.exists():
        st.warning("No Phase 5 congestion_dataset.csv found. Run `python main.py dataset --phase 5`.")
        return
    df = pd.read_csv(cong_path)
    if qual_path.exists():
        q = json.loads(qual_path.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(_kpi("Dataset A Rows", f"{q['congestion_rows']:,}", "Congestion prediction"), unsafe_allow_html=True)
        c2.markdown(_kpi("Dataset B Rows", f"{q['action_outcome_rows']:,}", "Action-outcome records"), unsafe_allow_html=True)
        c3.markdown(_kpi("Unique Scenarios", f"{q['unique_scenarios']}", "Scenario-disjoint splits"), unsafe_allow_html=True)
        c4.markdown(_kpi("Pareto Actions", f"{q['pareto_optimal_action_count']:,}", "Non-dominated rows"), unsafe_allow_html=True)
    cls_counts = (
        df.groupby(["split", "future_congestion_level"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    st.plotly_chart(
        px.bar(
            cls_counts,
            x="split",
            y="count",
            color="future_congestion_level",
            barmode="stack",
            title="Future Congestion Class Distribution Across Disjoint Splits",
            color_discrete_map={"low": "#2EC4B6", "moderate": "#FF9F1C", "high": "#FF595E"},
            template="plotly_dark",
        ),
        use_container_width=True,
    )
    st.dataframe(df.head(250), use_container_width=True, hide_index=True)
    st.download_button(
        "Export Congestion Dataset CSV",
        df.to_csv(index=False).encode("utf-8"),
        "congestion_dataset.csv",
        "text/csv",
    )


def _page_phase5_pareto() -> None:
    st.header("Action-Outcome Pareto Viewer (SIMULATED & Calibrated)")
    st.info("No ML/QML models trained yet (Phase 6). Counterfactual actions evaluated on matched states using calibrated Phase 3/4 physics.")
    act_path = P5_PROC_DIR / "action_outcome_dataset.csv"
    if not act_path.exists():
        st.warning("No Phase 5 action_outcome_dataset.csv found. Run `python main.py dataset --phase 5`.")
        return
    df = pd.read_csv(act_path)
    samp = df.sample(min(3000, len(df)), random_state=42)
    st.plotly_chart(
        px.scatter(
            samp,
            x="outcome_latency_ms",
            y="outcome_tps",
            color="is_pareto_optimal",
            hover_data=["action_id", "outcome_traffic_bytes", "outcome_delivery_ratio", "objective_score"],
            title="Action-Outcome Throughput vs Latency (Pareto Frontier Sample)",
            color_discrete_map={True: "#2EC4B6", False: "#6c757d"},
            template="plotly_dark",
        ),
        use_container_width=True,
    )
    st.plotly_chart(
        px.box(
            df,
            x="action_id",
            y="objective_score",
            title="Multi-Objective Utility Score by Discrete Action",
            template="plotly_dark",
            color_discrete_sequence=["#00D4FF"],
        ),
        use_container_width=True,
    )
    st.dataframe(df.head(250), use_container_width=True, hide_index=True)
    st.download_button(
        "Export Action-Outcome Dataset CSV",
        df.to_csv(index=False).encode("utf-8"),
        "action_outcome_dataset.csv",
        "text/csv",
    )


def _page_phase6_classical_lab() -> None:
    st.header("Phase 6 Classical ML Laboratory (Development / Validation ONLY)")
    st.info("Displays **development validation** metrics only (`train=6,832`, `val=1,464`). Reserved final test sets are locked. **Zero quantum models trained.**")
    comp_p = P6_DIR / "aggregated" / "model_comparison.csv"
    if not comp_p.exists():
        st.warning("Run `python main.py train-classical --config config/phase6.yaml` first.")
        return
    df = pd.read_csv(comp_p)
    best = df.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi("Best Val Model", str(best["model"]), "Primary: Macro F1"), unsafe_allow_html=True)
    c2.markdown(_kpi("Val Macro F1", f"{best['macro_f1']:.4f}", "Development split"), unsafe_allow_html=True)
    c3.markdown(_kpi("High Recall", f"{best['high_recall']:.4f}", "Secondary metric"), unsafe_allow_html=True)
    c4.markdown(_kpi("Balanced Acc", f"{best['balanced_accuracy']:.4f}", "3 congestion classes"), unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Export Model Comparison CSV", df.to_csv(index=False).encode("utf-8"), "model_comparison.csv", "text/csv")


def _page_phase6_comparison() -> None:
    st.header("Development Model Comparison (Validation Split)")
    comp_p = P6_DIR / "aggregated" / "model_comparison.csv"
    cv_p = P6_DIR / "raw" / "grouped_cv_results.csv"
    if not comp_p.exists():
        st.warning("No Phase 6B results found.")
        return
    df = pd.read_csv(comp_p)
    metric = st.selectbox("Metric", ["macro_f1", "accuracy", "balanced_accuracy", "high_recall", "mcc", "weighted_f1"])
    st.plotly_chart(px.bar(df, x="model", y=metric, color=metric, color_continuous_scale="Tealgrn", title=f"Validation {metric} (Not Final Test)", template="plotly_dark"), use_container_width=True)
    if cv_p.exists():
        cv_df = pd.read_csv(cv_p)
        st.plotly_chart(px.box(cv_df, x="model", y="macro_f1", points="all", title="5-Fold StratifiedGroupKFold Macro F1 (Scenario-Disjoint)", template="plotly_dark", color_discrete_sequence=["#9D4EDD"]), use_container_width=True)


def _page_phase6_cm() -> None:
    st.header("Validation Confusion Matrix Explorer (Development Split)")
    pred_p = P6_DIR / "predictions" / "validation_predictions.csv"
    if not pred_p.exists():
        st.warning("No validation_predictions.csv found.")
        return
    preds = pd.read_csv(pred_p)
    mchoice = st.selectbox("Model", sorted(preds["model"].unique()))
    sub = preds[preds["model"] == mchoice]
    order = ["low", "moderate", "high"]
    cm = pd.crosstab(pd.Categorical(sub["y_true"], categories=order, ordered=True), pd.Categorical(sub["y_pred"], categories=order, ordered=True), dropna=False)
    st.plotly_chart(px.imshow(cm, text_auto=True, x=order, y=order, labels=dict(x="Predicted", y="Actual (Validation)"), color_continuous_scale="Blues", title=f"{mchoice} Confusion Matrix (Val Split)", template="plotly_dark"), use_container_width=True)


def _page_phase6_inference() -> None:
    st.header("Classical Inference Demonstration (Model Prediction vs Observation)")
    st.warning("Outputs below are **single-observation classical model predictions**, NOT measured blockchain telemetry.")
    reg_p = P6_DIR / "manifests" / "model_registry.json"
    bounds_p = P6_DIR / "aggregated" / "train_feature_bounds.json"
    if not reg_p.exists():
        st.warning("No trained Phase 6B model registry found.")
        return
    from classical_ml.inference import predict_single_observation
    from classical_ml.model_registry import load_registered_model

    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    model_name = st.selectbox("Registered Classical Model", sorted(reg["models"].keys()))
    c1, c2, c3 = st.columns(3)
    arr = c1.number_input("transaction_arrival_rate (TPS)", 0.0, 100000.0, 2500.0)
    mp = c2.number_input("mempool_size (txs)", 0.0, 1000000.0, 500.0)
    lat = c3.number_input("network_latency_ms (ms)", 0.0, 5000.0, 45.0)
    c4, c5, c6 = st.columns(3)
    conf = c4.number_input("conflict_ratio", 0.0, 1.0, 0.25)
    cpu = c5.number_input("cpu_utilisation (%)", 0.0, 100.0, 55.0)
    bw = c6.number_input("bandwidth_utilisation", 0.0, 5.0, 0.15)
    if st.button("Run Classical Prediction", type="primary"):
        pipe, info = load_registered_model(reg_p, model_name, verify_hash=True)
        bounds = json.loads(bounds_p.read_text(encoding="utf-8")) if bounds_p.exists() else None
        out = predict_single_observation(pipe, {
            "transaction_arrival_rate": arr, "mempool_size": mp, "network_latency_ms": lat,
            "conflict_ratio": conf, "cpu_utilisation": cpu, "bandwidth_utilisation": bw,
        }, train_bounds=bounds)
        k1, k2 = st.columns(2)
        k1.markdown(_kpi("Predicted Class", out["predicted_class"].upper(), f"Model: {model_name}"), unsafe_allow_html=True)
        k2.markdown(_kpi("Inference Latency", f"{out['latency_ms']:.4f} ms", "Pipeline-inclusive single call"), unsafe_allow_html=True)
        if out["range_warnings"]:
            for w in out["range_warnings"]:
                st.warning(w)
        if out["probabilities"]:
            st.json({"probabilities": out["probabilities"], "model_metadata": {"val_macro_f1": info.get("val_macro_f1"), "sha256": info.get("sha256", "")[:16]}})
        elif out["decision_scores"]:
            st.json({"decision_scores": out["decision_scores"], "model_metadata": {"val_macro_f1": info.get("val_macro_f1"), "sha256": info.get("sha256", "")[:16]}})


def _page_p6c_tuning() -> None:
    st.header("Hyperparameter Optimisation Laboratory (Development / Validation)")
    p = P6C_DIR / "default_vs_tuned.csv"
    if not p.exists():
        st.warning("Run Phase 6C tuning first.")
        return
    st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True)


def _page_p6c_dvt() -> None:
    st.header("Default versus Tuned Models (Development / Validation)")
    p = P6C_DIR / "default_vs_tuned.csv"
    if not p.exists():
        st.warning("No default_vs_tuned.csv found.")
        return
    df = pd.read_csv(p)
    st.plotly_chart(px.bar(df.melt(id_vars="model", value_vars=["default_val_macro_f1", "tuned_val_macro_f1"]), x="model", y="value", color="variable", barmode="group", title="Default vs Tuned Validation Macro F1 (Not Final Test)", template="plotly_dark"), use_container_width=True)


def _page_p6c_subsets() -> None:
    st.header("Matched Training-Size Explorer (Nested Subsets — Val Split)")
    p = P6C_DIR / "matched_subset_results.csv"
    if not p.exists():
        st.warning("No matched_subset_results.csv found.")
        return
    df = pd.read_csv(p)
    sel = st.multiselect("Models", sorted(df["model"].unique()), default=sorted(df["model"].unique()))
    st.plotly_chart(px.line(df[df["model"].isin(sel)], x="train_size", y="val_macro_f1", color="model", log_x=True, markers=True, template="plotly_dark"), use_container_width=True)
    st.dataframe(df[df["model"].isin(sel)], use_container_width=True, hide_index=True)


def _page_p6c_ablation() -> None:
    st.header("Feature Importance and Ablation (Development / Validation)")
    mode = st.radio("Experiment", ["Leave-One-Out (6 Primary)", "6 vs 18 Features", "Operational Label Sensitivity"], horizontal=True)
    fmap = {"Leave-One-Out (6 Primary)": "feature_ablation_results.csv", "6 vs 18 Features": "extended_18_feature_results.csv", "Operational Label Sensitivity": "operational_label_sensitivity.csv"}
    p = P6C_DIR / fmap[mode]
    st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True) if p.exists() else st.warning(f"Missing {p.name}")


def _page_p6c_calibration() -> None:
    st.header("Probability Calibration (Group-Safe Sigmoid & Isotonic — Val Split)")
    p = P6C_DIR / "calibration_results.csv"
    if not p.exists():
        st.warning("No calibration_results.csv found.")
        return
    df = pd.read_csv(p)
    m = st.selectbox("Calibration Metric", ["log_loss", "brier_multiclass", "ece", "classwise_ece", "macro_f1", "high_recall"])
    st.plotly_chart(px.bar(df.dropna(subset=[m]), x="model", y=m, color="calibration", barmode="group", title=f"{m} by Calibration Method (Val Split)", template="plotly_dark"), use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)


def _page_p6c_robustness() -> None:
    st.header("Robustness Analysis (Noise, Missing, Delayed & Dev Stress — Val Split)")
    tab = st.radio("Perturbation", ["Measurement Noise", "Missing Telemetry", "Delayed Telemetry", "Dev Stress (seed 30000+)"], horizontal=True)
    if tab == "Measurement Noise" and (P6C_DIR / "robustness_results.csv").exists():
        df = pd.read_csv(P6C_DIR / "robustness_results.csv")
        st.plotly_chart(px.line(df, x="noise_level_pct", y="macro_f1", color="model", markers=True, template="plotly_dark"), use_container_width=True)
    elif tab == "Missing Telemetry" and (P6C_DIR / "missing_telemetry_results.csv").exists():
        df = pd.read_csv(P6C_DIR / "missing_telemetry_results.csv")
        pat = st.selectbox("Pattern", sorted(df["pattern"].unique()))
        st.plotly_chart(px.line(df[df["pattern"] == pat], x="target_missing_pct", y="macro_f1", color="model", markers=True, template="plotly_dark"), use_container_width=True)
    elif tab == "Delayed Telemetry" and (P6C_DIR / "delayed_telemetry_results.csv").exists():
        df = pd.read_csv(P6C_DIR / "delayed_telemetry_results.csv")
        st.plotly_chart(px.line(df, x="delay_windows", y="common_macro_f1", color="model", markers=True, template="plotly_dark"), use_container_width=True)
    elif (P6C_DIR / "development_stress_results.csv").exists():
        df = pd.read_csv(P6C_DIR / "development_stress_results.csv")
        st.plotly_chart(px.bar(df, x="model", y="macro_f1", color="model", title="Dev Stress Shift (NOT Final OOD)", template="plotly_dark"), use_container_width=True)


def _page_p6c_pareto() -> None:
    st.header("Classical Model Pareto Frontier (Development / Validation)")
    p = P6C_DIR / "classical_model_pareto.csv"
    if not p.exists():
        st.warning("No classical_model_pareto.csv found.")
        return
    df = pd.read_csv(p)
    st.plotly_chart(px.scatter(df, x="single_latency_median_ms", y="macro_f1", color="is_pareto_optimal", hover_data=["model", "high_recall", "log_loss", "noise10_macro_f1", "file_size_kb"], log_x=True, size="high_recall", title="Classical Pareto Frontier (Not Final Test)", template="plotly_dark"), use_container_width=True)
    st.dataframe(df, use_container_width=True, hide_index=True)


def _page_figures() -> None:
    st.header("Publication Figures Gallery")
    choice = st.radio("Phase", ["Phase 6C", "Phase 6B", "Phase 5", "Phase 4", "Phase 3", "Phase 2", "Phase 1"], horizontal=True)
    fmap = {"Phase 6C": P6C_DIR, "Phase 6B": P6_DIR, "Phase 5": P5_DIR, "Phase 4": P4_DIR, "Phase 3": P3_DIR, "Phase 2": P2_DIR, "Phase 1": P1_DIR}
    pngs = sorted((fmap[choice] / "figures").glob("*.png"))
    cols = st.columns(2)
    for i, p in enumerate(pngs):
        cols[i % 2].image(str(p), caption=p.stem, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="Q-BlockOpt | Blockchain Research Laboratory", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.sidebar.title("Q-BlockOpt Lab")
    st.sidebar.caption("Phases 1–6C · Calibration & Robustness")
    pages = {
        "Overview": _page_overview,
        "Hyperparameter Optimisation Laboratory": _page_p6c_tuning,
        "Default versus Tuned Models": _page_p6c_dvt,
        "Matched Training-Size Explorer": _page_p6c_subsets,
        "Feature Importance and Ablation": _page_p6c_ablation,
        "Probability Calibration": _page_p6c_calibration,
        "Robustness Analysis": _page_p6c_robustness,
        "Classical Model Pareto Frontier": _page_p6c_pareto,
        "Phase 6 Classical ML Laboratory": _page_phase6_classical_lab,
        "Development Model Comparison": _page_phase6_comparison,
        "Validation Confusion Matrix Explorer": _page_phase6_cm,
        "Classical Inference Demonstration": _page_phase6_inference,
        "Phase 5 ML Dataset Explorer": _page_phase5_ml_explorer,
        "Action-Outcome Pareto Viewer": _page_phase5_pareto,
        "Network Communication Lab": _page_network_lab,
        "Network Topology Explorer": _page_topology,
        "Gossip Propagation Visualisation": _page_gossip_trace,
        "Network Congestion Monitoring": _page_congestion,
        "Bandwidth Analytics": _page_bandwidth,
        "Message Delivery & Reliability": _page_reliability,
        "Communication Strategy Comparison": _page_comm_ablation,
        "G1–G5 Integrated Comparison": _page_six_group,
        "Future ML Feature Monitor": _page_ml_features,
        # Preserved Phase 3 pages
        "Parallel Execution Lab": lambda: _csv_viewer("Parallel Execution Lab (G3 / G2_G3)", P3_DIR / "aggregated" / "group_comparison.csv"),
        "Dependency Graph Explorer": lambda: _csv_viewer("Dependency Graph Metrics", P3_DIR / "raw" / "dependency_graph_metrics.csv"),
        "Worker Monitoring": lambda: _csv_viewer("Worker Monitoring & Scaling", P3_DIR / "aggregated" / "worker_scaling.csv"),
        "Amdahl Scaling Analysis": lambda: _csv_viewer("Amdahl Scaling Analysis", P3_DIR / "aggregated" / "worker_scaling.csv"),
        "G1/G2/G3/G2_G3 Comparison": lambda: _csv_viewer("G1/G2/G3/G2_G3 Comparison", P3_DIR / "aggregated" / "group_comparison.csv"),
        # Preserved Phase 2 pages
        "Layer 2 Rollup Laboratory": lambda: _csv_viewer("Layer 2 Rollup Laboratory (G2)", P2_DIR / "aggregated" / "paired_comparison.csv"),
        "Batch Explorer": lambda: _csv_viewer("Batch Explorer", P2_DIR / "raw" / "batch_metrics.csv"),
        "L1 Settlement Explorer": lambda: _csv_viewer("L1 Settlement Explorer", P2_DIR / "raw" / "settlement_metrics.csv"),
        "Compression Analytics": lambda: _csv_viewer("Compression Analytics", P2_DIR / "raw" / "compression_metrics.csv"),
        "G1 vs G2 Comparison": lambda: _csv_viewer("G1 vs G2 Comparison", P2_DIR / "aggregated" / "paired_comparison.csv"),
        "State Consistency": lambda: _csv_viewer("State Consistency Verification", P4_DIR / "aggregated" / "state_consistency.csv"),
        "Publication Figures": _page_figures,
    }
    choice = st.sidebar.radio("Navigation", list(pages.keys()))
    pages[choice]()


if __name__ == "__main__":
    main()
