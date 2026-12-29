"""Q-BlockOpt — Phase 6A: Dataset Audit, Surrogate Validation & Methodological Corrections.

Strictly ZERO ML or QML model training occurs in this script.
Preserves ALL Phase 0-5 files untouched and writes all new/corrected outputs to:
  - results/phase5/v2_corrected/
  - results/phase5/reports/methodology_addendum_v2.md
  - results/phase6/audit/
  - results/phase6/manifests/
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import cohen_kappa_score
from sklearn.preprocessing import StandardScaler

from data_pipeline.action_space import ActionConfig, load_action_space
from data_pipeline.config import load_phase5_configs
from data_pipeline.congestion_labeller import CongestionLabelThresholds, apply_congestion_labels
from data_pipeline.counterfactual_runner import _compression_factor, _effective_service_tps
from data_pipeline.dataset_generator import simulate_scenario_windows
from data_pipeline.dataset_splitter import split_by_column, verify_disjoint_scenarios
from data_pipeline.feature_engineering import add_causal_interaction_features
from data_pipeline.feature_extractor import extract_observation_features
from data_pipeline.leakage_detector import audit_no_leakage
from data_pipeline.observation_logger import build_non_overlapping_windows
from data_pipeline.pareto_analysis import compute_pareto_mask
from data_pipeline.quantum_preprocessing import QuantumAnglePreprocessor
from data_pipeline.scenario_generator import SimulationScenario
from data_pipeline.schema import ALL_INPUT_FEATURES, CONGESTION_CLASSES, PRIMARY_QML_FEATURES
from experiments.workload_generator import generate_synthetic_workload
from network.config import NetworkConfig, NetworkEnvironment, NetworkProtocol, TopologyType
from network.integrated_blockchain import run_integrated_group

PROJECT_ROOT = Path(__file__).resolve().parent.parent
P5_PROC = PROJECT_ROOT / "datasets" / "processed" / "phase5"
P5_SIM = PROJECT_ROOT / "datasets" / "simulation" / "phase5"
P5_SPLITS = PROJECT_ROOT / "results" / "phase5" / "splits"
P5_REG = PROJECT_ROOT / "results" / "phase5" / "registry" / "dataset_registry.json"
P5_META = PROJECT_ROOT / "results" / "phase5" / "aggregated" / "preprocessing_metadata.json"

P5_V2 = PROJECT_ROOT / "results" / "phase5" / "v2_corrected"
P5_V2_FIGS = P5_V2 / "figures"
P5_V2_SIX = P5_V2 / "six_feature"
P5_V2_OP = P5_V2 / "operational_labels"
P5_V2_OOD = P5_V2 / "ood_multiclass"
P5_V2_SUB = P5_V2 / "subsets"
P5_ADDENDUM = PROJECT_ROOT / "results" / "phase5" / "reports" / "methodology_addendum_v2.md"

P6_AUDIT = PROJECT_ROOT / "results" / "phase6" / "audit"
P6_MAN = PROJECT_ROOT / "results" / "phase6" / "manifests"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _obs_id_series(df: pd.DataFrame) -> pd.Series:
    return df["scenario_id"].astype(str) + "_w" + df["window_id"].astype(str)


def _save_fig(fig: plt.Figure, stem: str) -> list[str]:
    P5_V2_FIGS.mkdir(parents=True, exist_ok=True)
    png = P5_V2_FIGS / f"{stem}.png"
    pdf = P5_V2_FIGS / f"{stem}.pdf"
    fig.tight_layout()
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return [str(png), str(pdf)]


def _verify_registry_hashes() -> dict[str, Any]:
    reg = json.loads(P5_REG.read_text(encoding="utf-8"))
    checks = {}
    all_ok = True
    for name, info in reg["datasets"].items():
        p = Path(info["path"])
        exists = p.exists()
        actual_hash = _sha256_file(p) if exists else None
        actual_size = int(p.stat().st_size) if exists else None
        ok = exists and (actual_hash == info["sha256"]) and (actual_size == info["size_bytes"])
        all_ok = all_ok and ok
        checks[name] = {
            "exists": exists,
            "size_bytes": actual_size,
            "expected_size_bytes": info["size_bytes"],
            "sha256_match": actual_hash == info["sha256"],
            "sha256": actual_hash,
        }
    return {"all_verified": all_ok, "datasets": checks}


def _audit_independence_and_leakage(
    cong: pd.DataFrame, act: pd.DataFrame, scn: pd.DataFrame
) -> dict[str, Any]:
    splits = split_by_column(cong)
    split_disjoint = verify_disjoint_scenarios(splits)
    leak = audit_no_leakage(cong, list(ALL_INPUT_FEATURES), splits)

    # Check run_id and observation_id disjointness across splits
    split_names = sorted(splits.keys())
    run_overlaps: dict[str, int] = {}
    obs_overlaps: dict[str, int] = {}
    workload_shared: dict[str, list[str]] = {}
    scn_wl = scn[["scenario_id", "split", "workload_profile", "seed_workload", "seed_topology", "seed_latency", "seed_loss", "seed_peer", "seed_arrival"]]
    seed_cols = ["seed_workload", "seed_topology", "seed_latency", "seed_loss", "seed_peer", "seed_arrival"]
    seed_overlaps: dict[str, int] = {}

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            key = f"{a}__{b}"
            r1, r2 = set(splits[a]["run_id"].unique()), set(splits[b]["run_id"].unique())
            o1, o2 = set(_obs_id_series(splits[a])), set(_obs_id_series(splits[b]))
            run_overlaps[key] = len(r1 & r2)
            obs_overlaps[key] = len(o1 & o2)
            w1 = set(scn_wl.loc[scn_wl["split"] == a, "workload_profile"].unique())
            w2 = set(scn_wl.loc[scn_wl["split"] == b, "workload_profile"].unique())
            workload_shared[key] = sorted(w1 & w2)
            sa = set(scn_wl.loc[scn_wl["split"] == a, seed_cols].to_numpy().ravel().tolist())
            sb = set(scn_wl.loc[scn_wl["split"] == b, seed_cols].to_numpy().ravel().tolist())
            seed_overlaps[key] = len(sa & sb)

    # Verify timestamp semantics on every single row of Dataset A
    ts_checks = {
        "window_start_le_end": int((cong["window_start_s"] > cong["window_end_s"] + 1e-9).sum()),
        "window_end_eq_pred_time": int((np.abs(cong["window_end_s"] - cong["prediction_time_s"]) > 1e-9).sum()),
        "pred_time_le_horizon_start": int((cong["prediction_time_s"] > cong["target_horizon_start_s"] + 1e-9).sum()),
        "horizon_start_lt_end": int((cong["target_horizon_start_s"] >= cong["target_horizon_end_s"]).sum()),
        "future_cols_in_primary6": sorted(set(PRIMARY_QML_FEATURES) & {c for c in cong.columns if c.startswith(("future_", "outcome_"))}),
        "future_cols_in_extended18": sorted(set(ALL_INPUT_FEATURES) & {c for c in cong.columns if c.startswith(("future_", "outcome_"))}),
    }
    ts_ok = (
        ts_checks["window_start_le_end"] == 0
        and ts_checks["window_end_eq_pred_time"] == 0
        and ts_checks["pred_time_le_horizon_start"] == 0
        and ts_checks["horizon_start_lt_end"] == 0
        and not ts_checks["future_cols_in_primary6"]
        and not ts_checks["future_cols_in_extended18"]
    )

    # Counterfactual action-state independence across splits
    act_splits = split_by_column(act)
    act_state_overlaps: dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            if a in act_splits and b in act_splits:
                s1 = set(_obs_id_series(act_splits[a]))
                s2 = set(_obs_id_series(act_splits[b]))
                act_state_overlaps[f"{a}__{b}"] = len(s1 & s2)

    return {
        "leakage_audit_base": leak,
        "split_scenario_check": split_disjoint,
        "run_id_overlaps": run_overlaps,
        "observation_id_overlaps": obs_overlaps,
        "counterfactual_state_overlaps": act_state_overlaps,
        "seed_stream_overlaps": seed_overlaps,
        "workload_profile_types_shared_intentionally": workload_shared,
        "workload_profile_note": (
            "Workload profile category names (e.g., bursty, hotspot) intentionally appear across splits "
            "so models generalise across unseen scenarios/seeds of each regime. scenario_id, run_id, "
            "observation_id, and counterfactual state keys are strictly disjoint across ALL splits. "
            "Raw integer seed streams are strictly disjoint across train, val, test, ood_test, and "
            "ood_multiclass; however, pilot (seed_start=900, stride=17 -> max 1059) overlaps numerically "
            "with train (seed_start=1000) on 16 integer seeds (pilot is excluded from training/CV/testing)."
        ),
        "timestamp_availability_checks": ts_checks,
        "timestamps_strictly_causal": ts_ok,
        "all_independence_checks_passed": (
            leak["leakage_free"]
            and ts_ok
            and all(v == 0 for v in run_overlaps.values())
            and all(v == 0 for v in obs_overlaps.values())
            and all(v == 0 for v in act_state_overlaps.values())
            and all(v == 0 for v in seed_overlaps.values())
        ),
    }


def _audit_counterfactual_pre_action_states(act: pd.DataFrame) -> dict[str, Any]:
    pre_cols = [
        "transaction_arrival_rate",
        "mempool_size",
        "network_latency_ms",
        "conflict_ratio",
        "cpu_utilisation",
        "bandwidth_utilisation",
        "prediction_time_s",
    ]
    inconsistent_states = 0
    action_count_mismatches = 0
    sample_hashes: list[dict[str, str]] = []
    state_hash_list: list[str] = []

    for (sid, wid), grp in act.groupby(["scenario_id", "window_id"], sort=True):
        if len(grp) != 8 or grp["action_id"].nunique() != 8:
            action_count_mismatches += 1
        nunique_per_col = grp[pre_cols].nunique(dropna=False)
        if int((nunique_per_col > 1).sum()) > 0:
            inconsistent_states += 1
        first = grp.iloc[0]
        payload = {c: float(first[c]) for c in pre_cols}
        payload["scenario_id"] = str(sid)
        payload["window_id"] = int(wid)
        h = _sha256_json(payload)
        state_hash_list.append(h)
        if len(sample_hashes) < 5:
            sample_hashes.append({"state_key": f"{sid}_w{wid}", "pre_action_state_hash": h})

    # Verify whether Dataset B contains ledger state roots (it does NOT — it is a surrogate!)
    has_ledger_state_root = "state_root" in act.columns
    return {
        "total_action_outcome_rows": int(len(act)),
        "unique_pre_action_states": len(state_hash_list),
        "expected_actions_per_state": 8,
        "action_count_mismatches": action_count_mismatches,
        "inconsistent_pre_action_states": inconsistent_states,
        "all_pre_action_states_equivalent": (inconsistent_states == 0 and action_count_mismatches == 0),
        "pre_action_state_manifest_sha256": _sha256_json(state_hash_list),
        "sample_pre_action_state_hashes": sample_hashes,
        "contains_executed_ledger_state_root": has_ledger_state_root,
        "ledger_vs_surrogate_statement": (
            "Dataset B counterfactual rows are generated by a calibrated surrogate model evaluating "
            "feasibility/performance equations rather than executing 30,240 full Ed25519 ledger replays. "
            "Therefore, cryptographic ledger state consistency is NOT claimed for surrogate rows; "
            "actual ledger state equivalence is verified strictly in real Phase 1-4 simulator runs."
        ),
    }


def _audit_pareto_frontiers(act: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    mismatches = 0
    state_records: list[dict[str, Any]] = []
    dominance_counts: list[int] = []
    recomputed_flags = np.zeros(len(act), dtype=bool)
    max_cols = ["outcome_tps", "outcome_delivery_ratio"]
    min_cols = ["outcome_latency_ms", "outcome_traffic_bytes"]

    for (sid, wid), grp in act.groupby(["scenario_id", "window_id"], sort=True):
        idx = grp.index.to_numpy()
        p_mask = compute_pareto_mask(grp, maximize_cols=max_cols, minimize_cols=min_cols)
        orig_mask = grp["is_pareto_optimal"].to_numpy(dtype=bool)
        recomputed_flags[idx] = p_mask
        diff = int(np.sum(p_mask != orig_mask))
        mismatches += diff

        vmax = grp[max_cols].to_numpy(dtype=float)
        vmin = grp[min_cols].to_numpy(dtype=float)
        for i in range(len(grp)):
            dom_by = 0
            for j in range(len(grp)):
                if i == j:
                    continue
                if np.all(vmax[j] >= vmax[i]) and np.all(vmin[j] <= vmin[i]) and (np.any(vmax[j] > vmax[i]) or np.any(vmin[j] < vmin[i])):
                    dom_by += 1
            dominance_counts.append(dom_by)

        state_records.append({
            "scenario_id": str(sid),
            "window_id": int(wid),
            "split": str(grp["split"].iloc[0]),
            "horizon_s": 1.0,
            "actions_evaluated": int(len(grp)),
            "original_pareto_count": int(orig_mask.sum()),
            "recomputed_pareto_count": int(p_mask.sum()),
            "mismatch_count": diff,
        })

    # Per-action summary
    act_tmp = act.copy()
    act_tmp["recomputed_pareto"] = recomputed_flags
    act_tmp["dominated_by_count"] = dominance_counts
    per_action = (
        act_tmp.groupby("action_id", as_index=False)
        .agg(
            total_rows=("is_pareto_optimal", "count"),
            original_pareto_rows=("is_pareto_optimal", "sum"),
            recomputed_pareto_rows=("recomputed_pareto", "sum"),
            mean_dominated_by=("dominated_by_count", "mean"),
            mean_objective_score=("objective_score", "mean"),
        )
    )
    per_action["pareto_rate_pct"] = np.round(per_action["recomputed_pareto_rows"] / per_action["total_rows"] * 100.0, 2)
    per_action["record_type"] = "action_summary"

    state_df = pd.DataFrame(state_records)
    per_action.to_csv(P6_AUDIT / "pareto_validation.csv", index=False)
    state_df.to_csv(P5_V2 / "pareto_per_state_audit.csv", index=False)

    summary = {
        "total_rows_audited": int(len(act)),
        "unique_states_audited": int(len(state_df)),
        "original_pareto_count": int(act["is_pareto_optimal"].sum()),
        "recomputed_pareto_count": int(recomputed_flags.sum()),
        "mismatches_vs_original": mismatches,
        "exact_match": mismatches == 0,
        "pareto_share_pct": round(float(recomputed_flags.mean() * 100.0), 2),
        "mean_frontier_size_per_8_actions": round(float(state_df["recomputed_pareto_count"].mean()), 3),
        "min_frontier_size": int(state_df["recomputed_pareto_count"].min()),
        "max_frontier_size": int(state_df["recomputed_pareto_count"].max()),
        "per_action_summary": per_action.to_dict(orient="records"),
        "interpretation": (
            "15,153 / 30,240 (50.11%) rows are non-dominated because 4 objectives (max TPS, max delivery, "
            "min latency, min traffic) are evaluated across only 8 discrete actions. A5_MAX_BATCH_Z9 "
            "is non-dominated in 100% of states (minimum traffic via zlib-9 + fanout=2), while "
            "A1_BAL_P1_Z1 is strictly dominated in 100% of states (0% Pareto-optimal)."
        ),
    }
    return summary, state_df


def _build_six_feature_aligned_datasets(cong: pd.DataFrame) -> dict[str, Any]:
    """Create primary 6-feature classical & aligned quantum datasets (preserving 18-feature)."""
    P5_V2_SIX.mkdir(parents=True, exist_ok=True)
    meta_p5 = json.loads(P5_META.read_text(encoding="utf-8"))
    q_meta = meta_p5["quantum_angle_scaler_train_only"]
    q_prep = QuantumAnglePreprocessor(
        feature_cols=list(PRIMARY_QML_FEATURES),
        data_min=np.array(q_meta["data_min"], dtype=float),
        data_max=np.array(q_meta["data_max"], dtype=float),
    )

    splits = split_by_column(cong)
    train_df = splits["train"]
    scaler6 = StandardScaler().fit(train_df[list(PRIMARY_QML_FEATURES)].to_numpy(dtype=float))

    split_summary: dict[str, Any] = {}
    for sp_name, sp_df in splits.items():
        # Verify exact alignment with Phase 5 saved split CSV and quantum .npy!
        orig_csv = pd.read_csv(P5_SPLITS / f"congestion_{sp_name}.csv")
        orig_q = np.load(P5_SPLITS / f"X_quantum_{sp_name}.npy")
        assert len(orig_csv) == len(sp_df), f"Split size mismatch for {sp_name}"
        assert (_obs_id_series(orig_csv).values == _obs_id_series(sp_df).values).all(), f"Observation ID mismatch for {sp_name}"

        x_c6 = scaler6.transform(sp_df[list(PRIMARY_QML_FEATURES)].to_numpy(dtype=float))
        x_q6 = q_prep.transform(sp_df)
        assert np.allclose(x_q6, orig_q, atol=1e-6), f"Quantum array mismatch for {sp_name}"

        obs_ids = _obs_id_series(sp_df).to_numpy(dtype=str)
        y_q = sp_df["future_congestion_level"].to_numpy(dtype=str)

        np.save(P5_V2_SIX / f"X_classical6_{sp_name}.npy", x_c6)
        np.save(P5_V2_SIX / f"X_quantum6_{sp_name}.npy", x_q6)
        np.save(P5_V2_SIX / f"y_quantile_{sp_name}.npy", y_q)
        np.save(P5_V2_SIX / f"observation_ids_{sp_name}.npy", obs_ids)

        split_summary[sp_name] = {
            "rows": int(len(sp_df)),
            "features": 6,
            "obs_id_sha256": _sha256_json(obs_ids.tolist()),
            "x_classical6_mean": [round(float(x), 5) for x in x_c6.mean(axis=0)],
            "x_quantum6_range": [round(float(x_q6.min()), 5), round(float(x_q6.max()), 5)],
        }

    meta_out = {
        "feature_order": list(PRIMARY_QML_FEATURES),
        "extended_18_feature_preserved_at": "results/phase5/splits/X_classical_*.npy",
        "scaler_fit_split": "train_only",
        "cv_policy": "During Phase 6 cross-validation, fit StandardScaler and QuantumAnglePreprocessor separately inside EACH training fold — never reuse this global train scaler for CV.",
        "scaler_mean_train": [round(float(x), 6) for x in scaler6.mean_],
        "scaler_scale_train": [round(float(x), 6) for x in scaler6.scale_],
        "quantum_data_min_train": [round(float(x), 6) for x in q_prep.data_min],
        "quantum_data_max_train": [round(float(x), 6) for x in q_prep.data_max],
        "splits": split_summary,
    }
    (P5_V2_SIX / "six_feature_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return meta_out


def _build_operational_labels(cong: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Calibrate operational SLA congestion labels strictly on PILOT scenarios (no forced balance)."""
    P5_V2_OP.mkdir(parents=True, exist_ok=True)
    pilot = cong[cong["split"] == "pilot"]
    p_wait_q = {q: float(np.quantile(pilot["future_wait_time_ms"], q)) for q in (0.50, 0.75, 0.90)}
    p_grow_q = {q: float(np.quantile(pilot["future_queue_growth"], q)) for q in (0.50, 0.75, 0.90)}

    # Transparent operational SLA boundaries anchored to pilot service behavior:
    # - LOW (Healthy SLA): future_wait_time_ms <= 25 ms AND future_queue_growth <= 0 txs
    #   (sub-25 ms wait and non-growing mempool; pilot median wait is 14.23 ms).
    # - HIGH (SLA Breach / Active Backlog): future_wait_time_ms >= 100 ms OR future_queue_growth >= 100 txs
    #   (100 ms+ confirmation wait or >= 1 standard block/batch of 100 txs queued in next 1s window).
    # - MODERATE (Elevated): intermediate regime between Healthy SLA and SLA Breach.
    low_wait_ms = 25.0
    high_wait_ms = 100.0
    low_growth_tx = 0.0
    high_growth_tx = 100.0

    def _label_op(df: pd.DataFrame) -> np.ndarray:
        w = df["future_wait_time_ms"].to_numpy(dtype=float)
        g = df["future_queue_growth"].to_numpy(dtype=float)
        is_high = (w >= high_wait_ms) | (g >= high_growth_tx)
        is_low = (~is_high) & (w <= low_wait_ms) & (g <= low_growth_tx)
        return np.where(is_high, "high", np.where(is_low, "low", "moderate"))

    cong_op = cong.copy()
    cong_op["operational_congestion_level"] = _label_op(cong_op)

    rows_sens: list[dict[str, Any]] = []
    splits = split_by_column(cong_op)
    for sp_name, sp_df in splits.items():
        y_q = sp_df["future_congestion_level"].to_numpy(dtype=str)
        y_op = sp_df["operational_congestion_level"].to_numpy(dtype=str)
        np.save(P5_V2_OP / f"y_operational_{sp_name}.npy", y_op)
        sp_df.to_csv(P5_V2_OP / f"congestion_operational_{sp_name}.csv", index=False)

        agree = float(np.mean(y_q == y_op))
        kappa = float(cohen_kappa_score(y_q, y_op)) if len(set(y_q) | set(y_op)) > 1 else 1.0
        for cls in CONGESTION_CLASSES:
            rows_sens.append({
                "split": sp_name,
                "total_rows": int(len(sp_df)),
                "class": cls,
                "quantile_count": int(np.sum(y_q == cls)),
                "quantile_pct": round(float(np.mean(y_q == cls) * 100.0), 2),
                "operational_count": int(np.sum(y_op == cls)),
                "operational_pct": round(float(np.mean(y_op == cls) * 100.0), 2),
                "agreement_rate": round(agree, 4),
                "cohen_kappa": round(kappa, 4),
            })

    sens_df = pd.DataFrame(rows_sens)
    sens_df.to_csv(P6_AUDIT / "label_sensitivity.csv", index=False)

    overall_agree = float(np.mean(cong_op["future_congestion_level"] == cong_op["operational_congestion_level"]))
    overall_kappa = float(cohen_kappa_score(cong_op["future_congestion_level"], cong_op["operational_congestion_level"]))
    cm = pd.crosstab(cong_op["future_congestion_level"], cong_op["operational_congestion_level"]).to_dict()

    meta = {
        "calibration_split": "pilot_only",
        "pilot_future_wait_ms_quantiles": {str(k): round(v, 3) for k, v in p_wait_q.items()},
        "pilot_future_queue_growth_quantiles": {str(k): round(v, 3) for k, v in p_grow_q.items()},
        "thresholds": {
            "low_rule": "future_wait_time_ms <= 25.0 AND future_queue_growth <= 0.0",
            "high_rule": "future_wait_time_ms >= 100.0 OR future_queue_growth >= 100.0",
            "moderate_rule": "otherwise",
            "balanced_forced": False,
        },
        "overall_agreement_rate": round(overall_agree, 4),
        "overall_cohen_kappa": round(overall_kappa, 4),
        "overall_quantile_counts": cong_op["future_congestion_level"].value_counts().to_dict(),
        "overall_operational_counts": cong_op["operational_congestion_level"].value_counts().to_dict(),
        "confusion_matrix_quantile_rows_vs_operational_cols": cm,
    }
    (P5_V2_OP / "operational_label_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta, sens_df


def _generate_additional_ood_multiclass(configs: dict[str, dict[str, Any]], op_meta: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate 24 independent multi-class OOD scenarios (unseen regimes, seed family 9000+)."""
    P5_V2_OOD.mkdir(parents=True, exist_ok=True)
    p5 = configs["phase5"]
    calib = p5["calibration"]
    actions, _ = load_action_space(configs["actions"])
    default_action = actions[2]

    # Unseen workload/network parameter values absent from training grid!
    ood_rates = [400.0, 900.0, 1800.0, 3200.0, 6200.0, 12500.0]
    ood_nodes = [15, 35, 75]
    ood_bws = [3.0, 15.0, 35.0, 75.0]
    ood_delays = [8.0, 35.0, 75.0, 130.0]
    ood_losses = [0.005, 0.025]
    ood_conflicts = [15.0, 40.0, 65.0]
    ood_workloads = ["constant", "time_varying", "gradual_ramp", "recovery", "sudden_spike", "bursty"]
    ood_topos = ["erdos_renyi", "watts_strogatz", "barabasi_albert", "ring"]

    rng = np.random.default_rng(9000)
    scenarios: list[SimulationScenario] = []
    for i in range(24):
        rate = float(ood_rates[i % len(ood_rates)])
        nodes = int(ood_nodes[i % len(ood_nodes)])
        topo = str(ood_topos[(i + 1) % len(ood_topos)])
        bw = float(ood_bws[(i * 3) % len(ood_bws)])
        delay = float(ood_delays[(i + 2) % len(ood_delays)])
        loss = float(ood_losses[i % len(ood_losses)])
        wl = str(ood_workloads[i % len(ood_workloads)])
        conflict = float(ood_conflicts[i % len(ood_conflicts)])
        avg_deg = min(nodes - 1, 2 if topo == "ring" else 6)  # unseen avg_degree=6!
        s_root = 9000 + i * 29
        scenarios.append(SimulationScenario(
            scenario_id=f"ood_mc_scn_{i:04d}",
            split="ood_multiclass",
            workload_profile=wl,
            base_arrival_rate_tps=rate,
            nodes=nodes,
            topology=topo,
            avg_degree=max(1, avg_deg),
            bandwidth_mbps=bw,
            base_delay_ms=delay,
            loss_prob=loss,
            target_conflict_pct=conflict,
            seed_workload=s_root + 1,
            seed_topology=s_root + 2,
            seed_latency=s_root + 3,
            seed_loss=s_root + 4,
            seed_peer=s_root + 5,
            seed_arrival=s_root + 6,
            is_ood=True,
        ))

    rows: list[dict[str, Any]] = []
    for scn in scenarios:
        run_id = f"{scn.scenario_id}_w1000ms"
        raw_steps, sim_end = simulate_scenario_windows(scn, 1.0, 62.0, calib, default_action)
        paired, _ = build_non_overlapping_windows(raw_steps, window_s=1.0, horizon_s=1.0, sim_end_s=sim_end)
        prev_arr, prev_mp = None, None
        for pw in paired:
            feat = extract_observation_features(scn.scenario_id, run_id, "ood_multiclass", default_action.action_id, pw, prev_arr, prev_mp)
            prev_arr = float(feat["transaction_arrival_rate"])
            prev_mp = float(feat["mempool_size"])
            rows.append(feat)

    ood_df = add_causal_interaction_features(pd.DataFrame(rows))

    # Apply FROZEN train quantile thresholds & FROZEN pilot operational thresholds
    meta_p5 = json.loads(P5_META.read_text(encoding="utf-8"))
    th_d = meta_p5["congestion_thresholds_train_only"]
    q_th = CongestionLabelThresholds(
        wait_scale=th_d["wait_scale"], growth_scale=th_d["growth_scale"],
        low_max=th_d["low_max"], high_min=th_d["high_min"],
        w_wait=th_d["w_wait"], w_growth=th_d["w_growth"],
    )
    ood_df = apply_congestion_labels(ood_df, q_th)
    w = ood_df["future_wait_time_ms"].to_numpy(dtype=float)
    g = ood_df["future_queue_growth"].to_numpy(dtype=float)
    is_high = (w >= 100.0) | (g >= 100.0)
    is_low = (~is_high) & (w <= 25.0) & (g <= 0.0)
    ood_df["operational_congestion_level"] = np.where(is_high, "high", np.where(is_low, "low", "moderate"))

    # Transform using FROZEN train scalers (6-feature & 18-feature & quantum)
    six_meta = json.loads((P5_V2_SIX / "six_feature_metadata.json").read_text(encoding="utf-8"))
    x_raw6 = ood_df[list(PRIMARY_QML_FEATURES)].to_numpy(dtype=float)
    x_c6 = (x_raw6 - np.array(six_meta["scaler_mean_train"])) / np.array(six_meta["scaler_scale_train"])
    c18_meta = meta_p5["classical_scaler_train_only"]
    x_raw18 = ood_df[list(ALL_INPUT_FEATURES)].to_numpy(dtype=float)
    x_c18 = (x_raw18 - np.array(c18_meta["mean"])) / np.array(c18_meta["scale"])
    q_meta = meta_p5["quantum_angle_scaler_train_only"]
    q_prep = QuantumAnglePreprocessor(list(PRIMARY_QML_FEATURES), np.array(q_meta["data_min"]), np.array(q_meta["data_max"]))
    x_q6 = q_prep.transform(ood_df)

    csv_path = P5_V2_OOD / "ood_multiclass_dataset.csv"
    scn_path = P5_V2_OOD / "ood_multiclass_scenarios.csv"
    ood_df.to_csv(csv_path, index=False)
    pd.DataFrame([s.to_dict() for s in scenarios]).to_csv(scn_path, index=False)
    np.save(P5_V2_OOD / "X_classical6_ood_multiclass.npy", x_c6)
    np.save(P5_V2_OOD / "X_classical18_ood_multiclass.npy", x_c18)
    np.save(P5_V2_OOD / "X_quantum6_ood_multiclass.npy", x_q6)
    np.save(P5_V2_OOD / "y_quantile_ood_multiclass.npy", ood_df["future_congestion_level"].to_numpy(dtype=str))
    np.save(P5_V2_OOD / "y_operational_ood_multiclass.npy", ood_df["operational_congestion_level"].to_numpy(dtype=str))
    np.save(P5_V2_OOD / "observation_ids_ood_multiclass.npy", _obs_id_series(ood_df).to_numpy(dtype=str))

    manifest = {
        "name": "ood_multiclass",
        "purpose": "Independent multi-class OOD generalisation set covering unseen workload/network parameter values; kept separate from frozen Phase 5 partitions.",
        "extreme_stress_test_preserved": "results/phase5/splits/congestion_ood_test.csv (10 scenarios, 610 rows, 100% high)",
        "seed_family": "9000+ (disjoint from 900, 1000, 3000, 5000, 7000)",
        "scenario_count": len(scenarios),
        "row_count": int(len(ood_df)),
        "unseen_values_used": {
            "arrival_rates_tps": ood_rates,
            "nodes": ood_nodes,
            "bandwidths_mbps": ood_bws,
            "delays_ms": ood_delays,
            "loss_probs": ood_losses,
            "avg_degree_non_ring": 6,
            "conflict_targets_pct": ood_conflicts,
        },
        "quantile_class_distribution": ood_df["future_congestion_level"].value_counts().to_dict(),
        "operational_class_distribution": ood_df["operational_congestion_level"].value_counts().to_dict(),
        "dataset_sha256": _sha256_file(csv_path),
        "scenarios_sha256": _sha256_file(scn_path),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (P5_V2_OOD / "ood_multiclass_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return ood_df, manifest


def _validate_surrogate_against_real_simulators(configs: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run independent Phase 1-4 simulator executions and measure surrogate prediction errors."""
    calib = dict(configs["phase5"]["calibration"])
    # Dev vs Holdout split of real validation runs (so any recalibration ONLY uses dev!)
    cases = [
        # (split, group, profile, seed, n_tx, bw_mbps, delay_min, delay_max, loss_prob, nodes, topo, proto, fanout, mbatch, comp_lvl, strategy, workers, cap)
        ("dev", "G1", "uniform", 801, 500, 20.0, 20.0, 60.0, 0.0, 20, "watts_strogatz", "N0", 3, 10, 0, "P0", 1, 100),
        ("dev", "G2", "uniform", 802, 500, 20.0, 20.0, 60.0, 0.0, 20, "watts_strogatz", "N0", 3, 10, 6, "P0", 1, 100),
        ("dev", "G3", "uniform", 803, 500, 20.0, 20.0, 60.0, 0.0, 20, "watts_strogatz", "N0", 3, 10, 0, "P1", 4, 100),
        ("dev", "G2_G3", "uniform", 804, 500, 20.0, 20.0, 60.0, 0.0, 20, "watts_strogatz", "N0", 3, 10, 6, "P1", 4, 100),
        ("dev", "G4", "hotspot", 805, 500, 10.0, 30.0, 90.0, 0.01, 20, "watts_strogatz", "N4", 3, 25, 0, "P0", 1, 100),
        ("dev", "G5", "high_conflict", 806, 500, 10.0, 30.0, 90.0, 0.01, 20, "watts_strogatz", "N4", 3, 25, 6, "P1", 4, 100),
        ("dev", "G2", "high_conflict", 807, 1000, 50.0, 10.0, 30.0, 0.0, 10, "erdos_renyi", "N0", 3, 10, 6, "P0", 1, 100),
        ("dev", "G5", "uniform", 808, 1000, 5.0, 50.0, 120.0, 0.01, 20, "watts_strogatz", "N4", 3, 25, 6, "P1", 4, 250),
        # Held-out validation runs (NEVER touched during recalibration!)
        ("holdout", "G1", "hotspot", 851, 500, 20.0, 20.0, 60.0, 0.0, 20, "watts_strogatz", "N0", 3, 10, 0, "P0", 1, 100),
        ("holdout", "G2", "uniform", 852, 1000, 20.0, 20.0, 60.0, 0.001, 20, "watts_strogatz", "N0", 3, 10, 6, "P0", 1, 100),
        ("holdout", "G3", "high_conflict", 853, 1000, 50.0, 10.0, 30.0, 0.0, 20, "watts_strogatz", "N0", 3, 10, 0, "P1", 4, 100),
        ("holdout", "G2_G3", "hotspot", 854, 1000, 10.0, 25.0, 75.0, 0.01, 20, "watts_strogatz", "N0", 3, 10, 6, "P1", 4, 100),
        ("holdout", "G4", "uniform", 855, 500, 5.0, 40.0, 100.0, 0.0, 20, "watts_strogatz", "N4", 3, 25, 0, "P0", 1, 100),
        ("holdout", "G5", "uniform", 856, 1000, 20.0, 20.0, 80.0, 0.001, 20, "watts_strogatz", "N4", 3, 25, 6, "P1", 4, 100),
    ]

    val_rows: list[dict[str, Any]] = []
    for (vsplit, grp, prof, seed, n_tx, bw, dmin, dmax, loss, nodes, topo, proto, fanout, mbatch, comp_lvl, strat, workers, cap) in cases:
        wl = generate_synthetic_workload(n_tx, seed=seed, profile=prof, num_accounts=200)
        ncfg = NetworkConfig.from_environment(
            NetworkEnvironment.MODERATE, nodes=nodes, topology=TopologyType(topo),
            protocol=NetworkProtocol(proto), seed=seed, bandwidth_mbps=bw,
            delay_min_ms=dmin, delay_max_ms=dmax, loss_prob=loss,
            fanout=fanout, message_batch_size=mbatch,
        )
        res = run_integrated_group(grp, wl, ncfg, capacity=cap, compression_level=comp_lvl, max_propagated_units=20, log_ml_windows=False)

        # Surrogate baseline predictions for the exact same group/config
        act = ActionConfig(grp, grp, cap, workers, strat, comp_lvl, fanout, mbatch)
        est_conflict = 0.05 if prof == "uniform" else (0.35 if prof == "hotspot" else 0.70)
        pred_tps = _effective_service_tps(act, est_conflict, calib)
        comp_f = _compression_factor(comp_lvl, est_conflict, calib)
        avg_deg = float(res["topo_avg_degree"])
        eff_fanout = float(res["mean_effective_fanout"])
        tx_bytes_ref = float(calib["uncompressed_tx_bytes_ref"])
        pred_unit_bytes = (tx_bytes_ref * comp_f) * cap + (706.0 if comp_lvl > 0 else 0.0)
        # Actual average transmitted bytes per propagated unit across overlay
        n_units = max(1, int(res["units_broadcast"]))
        actual_traffic_per_unit = float(res["total_transmitted_bytes"]) / n_units
        pred_hop_mult = max(1.0, float(res["messages_transmitted"]) / n_units)
        # Compare baseline formula (from counterfactual_runner) against actual per-tx * n_tx_broadcast
        eff_f_sur = min(float(fanout), max(1.0, avg_deg - 0.5))
        hop_factor_sur = max(1.0, np.log2(nodes) * (eff_f_sur / max(1.0, avg_deg)) * 0.95 + (eff_f_sur * 0.65))
        raw_bytes_per_tx = tx_bytes_ref * comp_f + (160.0 / cap)
        pred_traffic_per_unit = raw_bytes_per_tx * cap * hop_factor_sur * (1.0 + loss * 1.4)

        avg_delay_ms = 0.5 * (dmin + dmax)
        tx_ser_ms = ((pred_unit_bytes * 8.0) / (bw * 1e6)) * 1000.0
        # Baseline multi-hop propagation estimate (simple expected hops * one-way delay + ser)
        pred_prop_ms = float(res["topo_avg_shortest_path_length"]) * (avg_delay_ms + tx_ser_ms)
        actual_prop_ms = float(res["mean_propagation_ms"] or 0.0)
        actual_tps = float(res["local_measured_tps"])
        actual_comp = float(res["compression_ratio"])
        pred_comp = 1.0 / max(1e-6, comp_f)
        actual_del = float(res["delivery_ratio"])
        pred_del = float(np.clip((1.0 if eff_f_sur >= 3.0 else 0.985) - (loss * 0.65), 0.70, 1.0))

        # Queue check (actual max_queue_size from SimPy vs Little's law proxy)
        actual_max_q = int(res["max_queue_size"])

        val_rows.append({
            "val_split": vsplit,
            "group": grp,
            "profile": prof,
            "seed": seed,
            "n_tx": n_tx,
            "capacity": cap,
            "compression_level": comp_lvl,
            "bandwidth_mbps": bw,
            "avg_delay_ms": avg_delay_ms,
            "actual_local_tps": round(actual_tps, 2),
            "pred_surrogate_tps": round(pred_tps, 2),
            "tps_err_pct": round((pred_tps - actual_tps) / max(1e-6, actual_tps) * 100.0, 2),
            "actual_prop_ms": round(actual_prop_ms, 2),
            "pred_surrogate_prop_ms": round(pred_prop_ms, 2),
            "prop_err_pct": round((pred_prop_ms - actual_prop_ms) / max(1e-6, actual_prop_ms) * 100.0, 2),
            "actual_traffic_bytes_per_unit": round(actual_traffic_per_unit, 1),
            "pred_traffic_bytes_per_unit": round(pred_traffic_per_unit, 1),
            "traffic_err_pct": round((pred_traffic_per_unit - actual_traffic_per_unit) / max(1e-6, actual_traffic_per_unit) * 100.0, 2),
            "actual_compression_ratio": round(actual_comp, 4),
            "pred_compression_ratio": round(pred_comp, 4),
            "actual_delivery_ratio": round(actual_del, 5),
            "pred_delivery_ratio": round(pred_del, 5),
            "actual_max_queue_size": actual_max_q,
            "actual_integrity_ok": bool(res["integrity_ok"]),
            "actual_supply_conserved": bool(res["supply_conserved"]),
            "actual_state_root": str(res["state_root"]),
            "actual_mean_effective_fanout": round(eff_fanout, 3),
            "actual_hop_mult": round(pred_hop_mult, 3),
        })

    vdf = pd.DataFrame(val_rows)

    def _metrics(sub: pd.DataFrame, pred_col: str, act_col: str) -> dict[str, float]:
        err = sub[pred_col].to_numpy(dtype=float) - sub[act_col].to_numpy(dtype=float)
        act_v = sub[act_col].to_numpy(dtype=float)
        return {
            "mae": round(float(np.mean(np.abs(err))), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "mape_pct": round(float(np.mean(np.abs(err) / np.maximum(1e-6, np.abs(act_v))) * 100.0), 2),
            "bias": round(float(np.mean(err)), 3),
        }

    dev_df = vdf[vdf["val_split"] == "dev"]
    hold_df = vdf[vdf["val_split"] == "holdout"]
    base_metrics = {
        "dev": {
            "tps": _metrics(dev_df, "pred_surrogate_tps", "actual_local_tps"),
            "prop_ms": _metrics(dev_df, "pred_surrogate_prop_ms", "actual_prop_ms"),
            "traffic_per_unit": _metrics(dev_df, "pred_traffic_bytes_per_unit", "actual_traffic_bytes_per_unit"),
            "compression": _metrics(dev_df, "pred_compression_ratio", "actual_compression_ratio"),
            "delivery": _metrics(dev_df, "pred_delivery_ratio", "actual_delivery_ratio"),
        },
        "holdout": {
            "tps": _metrics(hold_df, "pred_surrogate_tps", "actual_local_tps"),
            "prop_ms": _metrics(hold_df, "pred_surrogate_prop_ms", "actual_prop_ms"),
            "traffic_per_unit": _metrics(hold_df, "pred_traffic_bytes_per_unit", "actual_traffic_bytes_per_unit"),
            "compression": _metrics(hold_df, "pred_compression_ratio", "actual_compression_ratio"),
            "delivery": _metrics(hold_df, "pred_delivery_ratio", "actual_delivery_ratio"),
        },
    }

    # Check if any primary metric has substantial error (MAPE > 25% on dev) -> calibrate v2 strictly on DEV!
    recalibrated = False
    v2_factors = {"tps_scale": 1.0, "prop_scale": 1.0, "traffic_scale": 1.0}
    if (
        base_metrics["dev"]["tps"]["mape_pct"] > 25.0
        or base_metrics["dev"]["prop_ms"]["mape_pct"] > 25.0
        or base_metrics["dev"]["traffic_per_unit"]["mape_pct"] > 25.0
    ):
        recalibrated = True
        v2_factors["tps_scale"] = round(float(np.median(dev_df["actual_local_tps"] / np.maximum(1.0, dev_df["pred_surrogate_tps"]))), 4)
        v2_factors["prop_scale"] = round(float(np.median(dev_df["actual_prop_ms"] / np.maximum(1.0, dev_df["pred_surrogate_prop_ms"]))), 4)
        v2_factors["traffic_scale"] = round(float(np.median(dev_df["actual_traffic_bytes_per_unit"] / np.maximum(1.0, dev_df["pred_traffic_bytes_per_unit"]))), 4)

    vdf["pred_v2_tps"] = np.round(vdf["pred_surrogate_tps"] * v2_factors["tps_scale"], 2)
    vdf["pred_v2_prop_ms"] = np.round(vdf["pred_surrogate_prop_ms"] * v2_factors["prop_scale"], 2)
    vdf["pred_v2_traffic_per_unit"] = np.round(vdf["pred_traffic_bytes_per_unit"] * v2_factors["traffic_scale"], 1)

    hold_v2 = vdf[vdf["val_split"] == "holdout"]
    v2_holdout_metrics = {
        "tps": _metrics(hold_v2, "pred_v2_tps", "actual_local_tps"),
        "prop_ms": _metrics(hold_v2, "pred_v2_prop_ms", "actual_prop_ms"),
        "traffic_per_unit": _metrics(hold_v2, "pred_v2_traffic_per_unit", "actual_traffic_bytes_per_unit"),
    }

    vdf.to_csv(P6_AUDIT / "surrogate_validation.csv", index=False)
    summary = {
        "dev_run_count": int(len(dev_df)),
        "holdout_run_count": int(len(hold_df)),
        "all_real_runs_integrity_ok": bool(vdf["actual_integrity_ok"].all()),
        "all_real_runs_supply_conserved": bool(vdf["actual_supply_conserved"].all()),
        "baseline_metrics": base_metrics,
        "recalibration_triggered_on_dev": recalibrated,
        "v2_dev_only_scale_factors": v2_factors,
        "v2_holdout_metrics": v2_holdout_metrics,
    }
    return vdf, summary


def _build_nested_training_subsets(cong: pd.DataFrame) -> dict[str, Any]:
    """Create strictly nested, scenario-diverse TRAIN-only subsets: 250, 500, 1000, 2000."""
    P5_V2_SUB.mkdir(parents=True, exist_ok=True)
    train_df = cong[cong["split"] == "train"].copy().reset_index(drop=True)
    train_df["observation_id"] = _obs_id_series(train_df)

    # Round-robin across all 112 train scenarios AND cycling across classes (low, moderate, high)
    rng = np.random.default_rng(6100)
    buckets: dict[tuple[str, str], list[str]] = {}
    scenarios = sorted(train_df["scenario_id"].unique())
    for sid in scenarios:
        sdf = train_df[train_df["scenario_id"] == sid]
        for cls in CONGESTION_CLASSES:
            ids = sdf.loc[sdf["future_congestion_level"] == cls, "observation_id"].tolist()
            if ids:
                rng.shuffle(ids)
                buckets[(sid, cls)] = ids

    ordered_ids: list[str] = []
    target_max = 2000
    round_idx = 0
    while len(ordered_ids) < target_max:
        added_this_round = 0
        for cls in CONGESTION_CLASSES:
            for sid in scenarios:
                key = (sid, cls)
                b = buckets.get(key)
                if b and round_idx < len(b):
                    ordered_ids.append(b[round_idx])
                    added_this_round += 1
                    if len(ordered_ids) >= target_max:
                        break
            if len(ordered_ids) >= target_max:
                break
        if added_this_round == 0:
            break
        round_idx += 1

    # Build strict nested subsets
    sizes = [250, 500, 1000, 2000]
    id_to_row = train_df.set_index("observation_id")
    subsets_meta: dict[str, Any] = {}
    prev_set: set[str] = set()
    for sz in sizes:
        ids = ordered_ids[:sz]
        cur_set = set(ids)
        assert prev_set.issubset(cur_set), f"Nesting violation at {sz}"
        prev_set = cur_set
        sub_df = id_to_row.loc[ids].reset_index()
        out_csv = P5_V2_SUB / f"train_subset_{sz}.csv"
        sub_df[["observation_id", "scenario_id", "window_id", "future_congestion_level"]].to_csv(out_csv, index=False)
        subsets_meta[f"train_{sz}"] = {
            "rows": int(len(ids)),
            "unique_scenarios": int(sub_df["scenario_id"].nunique()),
            "class_counts": sub_df["future_congestion_level"].value_counts().to_dict(),
            "observation_ids_sha256": _sha256_json(ids),
            "file_path": str(out_csv),
            "file_sha256": _sha256_file(out_csv),
        }

    # Reserve test partitions (untouched for model selection!)
    reserved: dict[str, Any] = {}
    for sp_name in ("test", "ood_test"):
        sp_path = P5_SPLITS / f"congestion_{sp_name}.csv"
        reserved[sp_name] = {
            "path": str(sp_path),
            "rows": int(len(pd.read_csv(sp_path))),
            "sha256": _sha256_file(sp_path),
            "status": "RESERVED_DO_NOT_USE_FOR_MODEL_SELECTION",
        }
    ood_mc_path = P5_V2_OOD / "ood_multiclass_dataset.csv"
    reserved["ood_multiclass"] = {
        "path": str(ood_mc_path),
        "rows": int(len(pd.read_csv(ood_mc_path))),
        "sha256": _sha256_file(ood_mc_path),
        "status": "RESERVED_DO_NOT_USE_FOR_MODEL_SELECTION",
    }

    manifest = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_split": "train_only (112 scenarios, 6,832 rows)",
        "nesting_verified": True,
        "nesting_relation": "train_250 ⊂ train_500 ⊂ train_1000 ⊂ train_2000 ⊂ train",
        "sampling_strategy": "Seeded (6100) round-robin across all 112 train scenarios stratified by quantile congestion class.",
        "subsets": subsets_meta,
        "reserved_test_partitions": reserved,
    }
    (P6_MAN / "matched_subset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _generate_missing_descriptive_figures(
    cong: pd.DataFrame,
    sens_df: pd.DataFrame,
    ood_mc: pd.DataFrame,
    sur_df: pd.DataFrame,
    pareto_summary: dict[str, Any],
    subset_manifest: dict[str, Any],
) -> list[str]:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})
    saved: list[str] = []

    # fig11: Quantile vs Operational Labels comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    agg = sens_df.groupby("class", as_index=False)[["quantile_count", "operational_count"]].sum()
    x = np.arange(len(agg))
    w = 0.36
    ax1.bar(x - w / 2, agg["quantile_count"], w, label="Quantile (train-fitted)", color="#00B4D8")
    ax1.bar(x + w / 2, agg["operational_count"], w, label="Operational (pilot SLA)", color="#9D4EDD")
    ax1.set_xticks(x); ax1.set_xticklabels(agg["class"]); ax1.set_ylabel("Row Count")
    ax1.set_title("Quantile vs Operational Label Counts (All Splits)"); ax1.legend()

    op_meta = json.loads((P5_V2_OP / "operational_label_metadata.json").read_text(encoding="utf-8"))
    cm = pd.DataFrame(op_meta["confusion_matrix_quantile_rows_vs_operational_cols"]).fillna(0).astype(int)
    cm = cm.reindex(index=["low", "moderate", "high"], columns=["low", "moderate", "high"], fill_value=0)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2)
    ax2.set_xlabel("Operational SLA Label"); ax2.set_ylabel("Quantile Label")
    ax2.set_title(f"Agreement={op_meta['overall_agreement_rate']*100:.1f}%, κ={op_meta['overall_cohen_kappa']:.3f}")
    saved.extend(_save_fig(fig, "fig11_quantile_vs_operational_labels"))

    # fig12: Extreme OOD vs Multi-Class OOD vs Train class distributions
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    comp = pd.concat([
        cong[cong["split"].isin(["train", "ood_test"])][["split", "future_congestion_level"]],
        ood_mc[["split", "future_congestion_level"]],
    ], ignore_index=True)
    ct = pd.crosstab(comp["split"], comp["future_congestion_level"], normalize="index") * 100.0
    for col in ("low", "moderate", "high"):
        if col not in ct.columns:
            ct[col] = 0.0
    ct[["low", "moderate", "high"]].plot(kind="bar", stacked=True, color=["#2EC4B6", "#FF9F1C", "#FF595E"], ax=ax)
    ax.set_ylabel("Percentage (%)"); ax.tick_params(axis="x", rotation=0)
    ax.set_title("Class Coverage: Train vs Extreme OOD vs Multi-Class OOD")
    saved.extend(_save_fig(fig, "fig12_ood_extreme_vs_multiclass"))

    # fig13: Surrogate vs Actual Simulator Validation (TPS, Latency, Traffic)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    specs = [
        ("actual_local_tps", "pred_surrogate_tps", "pred_v2_tps", "Local Throughput (TPS)"),
        ("actual_prop_ms", "pred_surrogate_prop_ms", "pred_v2_prop_ms", "Mean Propagation Latency (ms)"),
        ("actual_traffic_bytes_per_unit", "pred_traffic_bytes_per_unit", "pred_v2_traffic_per_unit", "Traffic Bytes / Unit"),
    ]
    for ax_i, (act_c, p1_c, p2_c, title) in zip(axes, specs):
        ax_i.scatter(sur_df[act_c], sur_df[p1_c], color="#FF595E", label="Surrogate v1", alpha=0.8, s=42)
        ax_i.scatter(sur_df[act_c], sur_df[p2_c], color="#2EC4B6", marker="^", label="v2 (dev-cal)", alpha=0.85, s=42)
        hi = max(sur_df[act_c].max(), sur_df[p1_c].max(), sur_df[p2_c].max()) * 1.05
        ax_i.plot([0, hi], [0, hi], "--", color="#6c757d", linewidth=1.2)
        ax_i.set_xlabel("Actual Simulator"); ax_i.set_ylabel("Surrogate Predicted")
        ax_i.set_title(title, fontsize=10); ax_i.legend(fontsize=8)
    saved.extend(_save_fig(fig, "fig13_surrogate_vs_actual_validation"))

    # fig14: Pareto frontier audit per action
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    pa = pd.DataFrame(pareto_summary["per_action_summary"]).sort_values("pareto_rate_pct", ascending=False)
    ax.bar(pa["action_id"], pa["pareto_rate_pct"], color="#00B4D8")
    ax.set_ylabel("Pareto-Optimal Rate (%)"); ax.set_ylim(0, 108)
    ax.tick_params(axis="x", rotation=25)
    ax.set_title("Per-Action Non-Dominated Pareto Rate Across 3,780 States")
    for i, val in enumerate(pa["pareto_rate_pct"]):
        ax.text(i, val + 1.5, f"{val:.1f}%", ha="center", fontsize=8.5)
    saved.extend(_save_fig(fig, "fig14_pareto_frontier_audit"))

    # fig15: Nested training subset balance & scenario coverage
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    sub_names = ["train_250", "train_500", "train_1000", "train_2000"]
    sub_scns = [subset_manifest["subsets"][k]["unique_scenarios"] for k in sub_names]
    ax1.bar(sub_names, sub_scns, color="#2EC4B6", width=0.55)
    ax1.axhline(112, linestyle="--", color="#FF595E", label="All train scenarios (112)")
    ax1.set_ylabel("Unique Train Scenarios"); ax1.set_title("Scenario Diversity in Nested Subsets"); ax1.legend()

    cls_df = pd.DataFrame({k: subset_manifest["subsets"][k]["class_counts"] for k in sub_names}).T
    cls_df[["low", "moderate", "high"]].plot(kind="bar", stacked=True, color=["#2EC4B6", "#FF9F1C", "#FF595E"], ax=ax2)
    ax2.set_ylabel("Rows"); ax2.tick_params(axis="x", rotation=0)
    ax2.set_title("Class Counts in Nested Subsets (Strictly Nested)")
    saved.extend(_save_fig(fig, "fig15_nested_subset_balance"))

    return saved


def _write_addendum_v2(audit: dict[str, Any]) -> None:
    lines = [
        "# Q-BlockOpt — Phase 5 Methodology Addendum v2 & Phase 6A Dataset Audit",
        "",
        f"**Generated UTC:** `{audit['generated_utc']}`  ",
        "**Original Phase 0–5 artifacts:** Preserved unmodified.  ",
        "> **Scope:** Dataset audit, methodological corrections, surrogate validation against real Phase 1–4 simulators,",
        "> operational SLA labelling, multi-class OOD generation, and nested training subset freezing.",
        "> **ZERO classical ML or Quantum ML models were trained during Phase 6A.**",
        "",
        "## 1. Phase 3 Historical Evidence Clarification",
        "",
        "- The `1,000` per-transaction rows in `results/phase3/v2_corrected/transaction_latency_targeted_v2.csv` are **targeted rerun evidence** (`ProcessPoolExecutor(max_workers=2)`, `seed=42`), **NOT** recovery of the full historical Phase 3 latency export.",
        "- Live child-process resource readings (`peak_parent_rss_mb=152.54`, `peak_child_rss_sum_mb=300.45`, `max_child_cpu_s=4.171875`) similarly represent a targeted rerun while workers were alive.",
        "",
        "## 2. Dataset Audit & Partition Independence",
        "",
        f"- Registry SHA-256 hashes verified: **`{audit['registry_verification']['all_verified']}`**",
        f"- Congestion Dataset A rows: **`{audit['counts']['congestion_rows']:,}`** across **`{audit['counts']['scenarios']}`** scenarios",
        f"- Action-Outcome Dataset B rows: **`{audit['counts']['action_outcome_rows']:,}`** across **`{audit['counterfactual_audit']['unique_pre_action_states']:,}`** unique pre-action states",
        f"- All independence & temporal causality checks passed: **`{audit['independence_and_leakage']['all_independence_checks_passed']}`**",
        "- `scenario_id`, `run_id`, `observation_id`, and counterfactual state keys have **zero** cross-split overlap across all splits.",
        "- **Honest seed-stream finding:** `train`, `val`, `test`, `ood_test`, and `ood_multiclass` (`9000+`) have **zero** seed overlap across every pair. However, **`pilot__train` shares `16` raw integer seed values** because `config/phase5.yaml` assigned `pilot.seed_start=900` (10 scenarios, stride 17 → up to `1059`), overlapping `train.seed_start=1000`. Because `pilot` is **never** used in training, CV, or testing, train/val/test/OOD integrity is unaffected; this overlap is explicitly recorded in `leakage_report.json` rather than silently altering frozen Phase 5 splits.",
        "- Workload profile category labels intentionally appear across splits so models generalise across unseen scenarios of each regime.",
        "- The frozen `test` (24 scenarios, 1,464 rows), `ood_test` (10 scenarios, 610 rows), and `ood_multiclass` (24 scenarios, 1,464 rows) partitions are locked with SHA-256 hashes and **reserved** (never used for model selection).",
        "",
        "## 3. Primary 6-Feature Alignment & CV Preprocessing Rule",
        "",
        "- Existing 18-feature classical arrays in `results/phase5/splits/X_classical_*.npy` are preserved as an **extended-feature experiment**.",
        "- Primary 6-feature classical & aligned quantum arrays live in `results/phase5/v2_corrected/six_feature/` with identical observation IDs, labels, and feature order: `transaction_arrival_rate`, `mempool_size`, `network_latency_ms`, `conflict_ratio`, `cpu_utilisation`, `bandwidth_utilisation`.",
        "- **Cross-validation rule for Phase 6:** Fit `StandardScaler` and `QuantumAnglePreprocessor` separately inside **each training fold** — do NOT reuse the global train scaler during CV.",
        "",
        "## 4. Label Sensitivity: Quantile vs Pilot-Calibrated Operational SLA",
        "",
        f"- Existing quantile labels preserved unchanged. Overall agreement: **`{audit['operational_labels']['overall_agreement_rate']*100:.2f}%`**, Cohen's κ = **`{audit['operational_labels']['overall_cohen_kappa']:.4f}`**.",
        f"- Operational rule (pilot-anchored, **no forced class balance**): LOW (`wait <= 25 ms AND growth <= 0`), HIGH (`wait >= 100 ms OR growth >= 100 txs`), MODERATE otherwise.",
        f"- Overall quantile counts: `{audit['operational_labels']['overall_quantile_counts']}`",
        f"- Overall operational counts: `{audit['operational_labels']['overall_operational_counts']}`",
        "",
        "## 5. Extreme OOD vs Additional Multi-Class OOD",
        "",
        "- Original `ood_test` (`10` scenarios, `610` rows, 100% `high`) preserved as an **extreme stress test**.",
        f"- New independent `ood_multiclass` (`{audit['ood_multiclass']['scenario_count']}` scenarios, `{audit['ood_multiclass']['row_count']:,}` rows, seed family `9000+`) saved to `results/phase5/v2_corrected/ood_multiclass/`.",
        f"- `ood_multiclass` quantile classes: `{audit['ood_multiclass']['quantile_class_distribution']}`",
        f"- `ood_multiclass` operational classes: `{audit['ood_multiclass']['operational_class_distribution']}`",
        "",
        "## 6. Counterfactual Pre-Action States & Ledger vs Surrogate Distinction",
        "",
        f"- All pre-action states equivalent across 8 actions: **`{audit['counterfactual_audit']['all_pre_action_states_equivalent']}`** (inconsistent: `{audit['counterfactual_audit']['inconsistent_pre_action_states']}`, action count mismatches: `{audit['counterfactual_audit']['action_count_mismatches']}`).",
        f"- Pre-action state manifest SHA-256: `{audit['counterfactual_audit']['pre_action_state_manifest_sha256']}`",
        "- **Important:** Dataset B evaluates **surrogate feasibility equations**, NOT full Ed25519 ledger state-transition execution. Cryptographic state consistency is verified only in real Phase 1–4 simulator executions.",
        "",
        "## 7. Surrogate Validation Against Real Phase 1–4 Simulators",
        "",
        f"- Real runs executed: `{audit['surrogate_validation']['dev_run_count']}` dev + `{audit['surrogate_validation']['holdout_run_count']}` holdout (all integrity OK: `{audit['surrogate_validation']['all_real_runs_integrity_ok']}`, supply conserved: `{audit['surrogate_validation']['all_real_runs_supply_conserved']}`).",
        f"- Baseline **holdout** MAPE: TPS=`{audit['surrogate_validation']['baseline_metrics']['holdout']['tps']['mape_pct']}%`, PropLatency=`{audit['surrogate_validation']['baseline_metrics']['holdout']['prop_ms']['mape_pct']}%`, Traffic/Unit=`{audit['surrogate_validation']['baseline_metrics']['holdout']['traffic_per_unit']['mape_pct']}%`, Compression=`{audit['surrogate_validation']['baseline_metrics']['holdout']['compression']['mape_pct']}%`, Delivery=`{audit['surrogate_validation']['baseline_metrics']['holdout']['delivery']['mape_pct']}%`.",
        f"- Dev-only recalibration triggered: **`{audit['surrogate_validation']['recalibration_triggered_on_dev']}`**, scale factors: `{audit['surrogate_validation']['v2_dev_only_scale_factors']}`.",
        f"- Corrected **v2 holdout** MAPE: TPS=`{audit['surrogate_validation']['v2_holdout_metrics']['tps']['mape_pct']}%`, PropLatency=`{audit['surrogate_validation']['v2_holdout_metrics']['prop_ms']['mape_pct']}%`, Traffic/Unit=`{audit['surrogate_validation']['v2_holdout_metrics']['traffic_per_unit']['mape_pct']}%`.",
        "",
        "## 8. Pareto Frontier Audit (15,153 Reported Rows)",
        "",
        f"- Recomputed per comparable `(scenario_id, window_id)` state (`{audit['pareto_audit']['unique_states_audited']:,}` states × 8 actions).",
        f"- Exact match vs reported flags: **`{audit['pareto_audit']['exact_match']}`** (original=`{audit['pareto_audit']['original_pareto_count']:,}`, recomputed=`{audit['pareto_audit']['recomputed_pareto_count']:,}`, mismatches=`{audit['pareto_audit']['mismatches_vs_original']}`).",
        f"- Mean frontier size: `{audit['pareto_audit']['mean_frontier_size_per_8_actions']}` / 8 actions (`{audit['pareto_audit']['pareto_share_pct']}%`). {audit['pareto_audit']['interpretation']}",
        "",
        "## 9. Frozen Nested Training Subsets",
        "",
        "- Strictly nested (`train_250 ⊂ train_500 ⊂ train_1000 ⊂ train_2000 ⊂ train`), scenario-diverse (all 112 train scenarios covered from 250 onward), recorded in `results/phase6/manifests/matched_subset_manifest.json`.",
    ]
    P5_ADDENDUM.parent.mkdir(parents=True, exist_ok=True)
    P5_ADDENDUM.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_phase6a_audit() -> dict[str, Any]:
    for d in (P5_V2, P5_V2_FIGS, P5_V2_SIX, P5_V2_OP, P5_V2_OOD, P5_V2_SUB, P6_AUDIT, P6_MAN):
        d.mkdir(parents=True, exist_ok=True)

    configs = load_phase5_configs()
    cong = pd.read_csv(P5_PROC / "congestion_dataset.csv")
    act = pd.read_csv(P5_PROC / "action_outcome_dataset.csv")
    scn = pd.read_csv(P5_SIM / "scenarios.csv")

    print("[Phase 6A] 1/7 Verifying dataset registry SHA-256 hashes...")
    reg_ver = _verify_registry_hashes()

    print("[Phase 6A] 2/7 Auditing independence, timestamps & leakage...")
    indep = _audit_independence_and_leakage(cong, act, scn)
    (P6_AUDIT / "leakage_report.json").write_text(json.dumps(indep, indent=2), encoding="utf-8")

    print("[Phase 6A] 3/7 Auditing counterfactual pre-action states & Pareto frontiers...")
    cf_audit = _audit_counterfactual_pre_action_states(act)
    pareto_audit, _ = _audit_pareto_frontiers(act)

    print("[Phase 6A] 4/7 Building aligned 6-feature classical & quantum arrays...")
    six_meta = _build_six_feature_aligned_datasets(cong)

    print("[Phase 6A] 5/7 Building pilot-calibrated operational SLA labels & multi-class OOD...")
    op_meta, sens_df = _build_operational_labels(cong)
    ood_mc, ood_manifest = _generate_additional_ood_multiclass(configs, op_meta)

    print("[Phase 6A] 6/7 Validating surrogate against real Phase 1-4 simulators...")
    sur_df, sur_summary = _validate_surrogate_against_real_simulators(configs)

    print("[Phase 6A] 7/7 Building nested training subsets, figures & addendum...")
    subset_manifest = _build_nested_training_subsets(cong)
    figs = _generate_missing_descriptive_figures(cong, sens_df, ood_mc, sur_df, pareto_audit, subset_manifest)

    audit = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "ml_training_performed": False,
        "phase3_evidence_note": (
            "The 1,000 rows in results/phase3/v2_corrected/transaction_latency_targeted_v2.csv "
            "are targeted rerun evidence (ProcessPoolExecutor max_workers=2, seed=42), "
            "NOT recovery of the full historical Phase 3 latency export."
        ),
        "counts": {
            "congestion_rows": int(len(cong)),
            "action_outcome_rows": int(len(act)),
            "scenarios": int(len(scn)),
        },
        "registry_verification": reg_ver,
        "independence_and_leakage": indep,
        "counterfactual_audit": cf_audit,
        "pareto_audit": pareto_audit,
        "six_feature_dataset": six_meta,
        "operational_labels": op_meta,
        "ood_multiclass": ood_manifest,
        "surrogate_validation": sur_summary,
        "nested_subsets": subset_manifest,
        "generated_figures": figs,
    }
    (P6_AUDIT / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    _write_addendum_v2(audit)
    print(f"[Phase 6A] DONE! registry_ok={reg_ver['all_verified']}, leakage_free={indep['all_independence_checks_passed']}, pareto_exact={pareto_audit['exact_match']}, pre_action_equiv={cf_audit['all_pre_action_states_equivalent']}, figs={len(figs)}")
    return audit


if __name__ == "__main__":
    run_phase6a_audit()
