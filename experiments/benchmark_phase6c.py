"""Phase 6C.3 Probability Calibration, Robustness, Dev Stress, Bootstrap CIs & Pareto Selection.

HARD CONSTRAINTS:
- Classical ML ONLY (zero quantum models).
- NEVER loads or evaluates reserved test, ood_test, or ood_multiclass partitions.
- Dev stress scenarios use independent seed namespace 30000+ (labelled DEV STRESS, NOT final OOD).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
import yaml

from classical_ml.calibration_eval import evaluate_calibrated_predictions, fit_group_safe_calibrated_model
from classical_ml.config import load_phase6_config
from classical_ml.dataset_loader import CLASS_ORDER, PRIMARY_FEATURES, load_development_data
from classical_ml.evaluation import compute_classification_metrics
from classical_ml.model_registry import save_model_artifact
from classical_ml.pareto_selection import build_recommendations, compute_classical_model_pareto
from classical_ml.robustness import apply_delayed_telemetry, apply_measurement_noise, apply_missing_telemetry
from classical_ml.statistical_eval import holm_bonferroni, paired_scenario_bootstrap_ci
from classical_ml.training import _safe_proba_and_scores, build_all_principal_models
from data_pipeline.action_space import load_action_space
from data_pipeline.config import load_phase5_configs
from data_pipeline.congestion_labeller import CongestionLabelThresholds, apply_congestion_labels
from data_pipeline.dataset_generator import simulate_scenario_windows
from data_pipeline.feature_extractor import extract_observation_features
from data_pipeline.observation_logger import build_non_overlapping_windows
from data_pipeline.scenario_generator import SimulationScenario

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_p6c_cfg() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "config" / "phase6c.yaml").read_text(encoding="utf-8"))


def _build_dev_stress_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate 16 independent dev stress scenarios (seed 30000+, NOT final OOD!)."""
    cfg6c = _load_p6c_cfg()
    p5_cfgs = load_phase5_configs()
    p5 = p5_cfgs["phase5"]
    calib = p5["calibration"]
    actions, _ = load_action_space(p5_cfgs["actions"])
    default_action = actions[2]

    seed_base = int(cfg6c["dev_stress"]["seed_start"])
    n_scn = int(cfg6c["dev_stress"]["scenarios"])
    dur_s = float(cfg6c["dev_stress"]["sim_duration_s"])

    # Unseen stress combinations (distinct from train grid AND reserved OOD 7000/9000!)
    rates = [600.0, 2750.0, 4800.0, 8800.0, 13500.0]
    bws = [2.0, 7.5, 18.0, 40.0]
    nodes_l = [12, 28, 60, 80]
    delays = [12.0, 38.0, 85.0, 160.0]
    wls = ["sudden_spike", "bursty", "recovery", "gradual_ramp"]
    topos = ["watts_strogatz", "barabasi_albert", "erdos_renyi", "ring"]

    rows: list[dict[str, Any]] = []
    scn_dicts: list[dict[str, Any]] = []
    for i in range(n_scn):
        s_root = seed_base + i * 37
        topo = topos[i % len(topos)]
        nodes = int(nodes_l[i % len(nodes_l)])
        scn = SimulationScenario(
            scenario_id=f"dev_stress_scn_{i:04d}",
            split="dev_stress",
            workload_profile=wls[(i + 1) % len(wls)],
            base_arrival_rate_tps=float(rates[i % len(rates)]),
            nodes=nodes,
            topology=topo,
            avg_degree=min(nodes - 1, 2 if topo == "ring" else 5),
            bandwidth_mbps=float(bws[(i * 3) % len(bws)]),
            base_delay_ms=float(delays[(i + 2) % len(delays)]),
            loss_prob=float([0.002, 0.015, 0.03][i % 3]),
            target_conflict_pct=float([15.0, 45.0, 80.0][i % 3]),
            seed_workload=s_root + 1,
            seed_topology=s_root + 2,
            seed_latency=s_root + 3,
            seed_loss=s_root + 4,
            seed_peer=s_root + 5,
            seed_arrival=s_root + 6,
            is_ood=True,
        )
        scn_dicts.append(scn.to_dict())
        raw_steps, sim_end = simulate_scenario_windows(scn, 1.0, dur_s, calib, default_action)
        paired, _ = build_non_overlapping_windows(raw_steps, window_s=1.0, horizon_s=1.0, sim_end_s=sim_end)
        prev_arr, prev_mp = None, None
        for pw in paired:
            feat = extract_observation_features(scn.scenario_id, f"{scn.scenario_id}_w1000ms", "dev_stress", default_action.action_id, pw, prev_arr, prev_mp)
            prev_arr = float(feat["transaction_arrival_rate"])
            prev_mp = float(feat["mempool_size"])
            rows.append(feat)

    sdf = pd.DataFrame(rows)
    # Apply FROZEN train quantile thresholds from Phase 5 metadata
    p5_meta = json.loads((PROJECT_ROOT / "results" / "phase5" / "aggregated" / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    th_d = p5_meta["congestion_thresholds_train_only"]
    th = CongestionLabelThresholds(
        wait_scale=th_d["wait_scale"], growth_scale=th_d["growth_scale"],
        low_max=th_d["low_max"], high_min=th_d["high_min"],
        w_wait=th_d["w_wait"], w_growth=th_d["w_growth"],
    )
    sdf = apply_congestion_labels(sdf, th)
    return sdf, {"scenarios": n_scn, "rows": int(len(sdf)), "seed_namespace": "30000+", "class_dist": sdf["future_congestion_level"].value_counts().to_dict()}


def run_phase6c_suite(run_tuning: bool = True) -> dict[str, Any]:
    cfg6 = load_phase6_config()
    cfg6c = _load_p6c_cfg()
    p = cfg6c["paths"]
    out_dir = PROJECT_ROOT / p["results_dir"]
    cal_dir = PROJECT_ROOT / p["models_dir"]
    man_dir = PROJECT_ROOT / p["manifests_dir"]
    rep_dir = PROJECT_ROOT / p["reports_dir"]
    for d in (out_dir, cal_dir, man_dir, rep_dir, PROJECT_ROOT / p["figures_dir"]):
        d.mkdir(parents=True, exist_ok=True)

    if run_tuning:
        from experiments.phase6c_tuning_ablation import (
            run_feature_ablation_and_extended18,
            run_matched_training_subsets,
            run_tuning_and_default_vs_tuned,
        )

        print("[Phase 6C] Running tuning, matched subsets, feature ablation & operational-label sensitivity...")
        run_tuning_and_default_vs_tuned()
        run_matched_training_subsets()
        run_feature_ablation_and_extended18()

    # Load TRAIN and VAL strictly (never reserved test!)
    data = load_development_data(feature_cols=PRIMARY_FEATURES, allowed_splits={"train", "val"})
    X_tr, y_tr, g_tr = data["X_train"], data["y_train"], data["groups_train"]
    X_va, y_va, g_va = data["X_val"], data["y_val"], data["groups_val"]
    val_df = data["val_df"]
    feat_scales = np.std(X_tr, axis=0)
    feat_scales = np.where(feat_scales > 1e-12, feat_scales, 1.0)
    base_models = build_all_principal_models(cfg6)

    # Fit/freeze uncalibrated development models & run group-safe Sigmoid + Isotonic calibration
    print("[Phase 6C] 1/5 Probability calibration (uncalibrated, group-safe sigmoid & isotonic)...")
    cal_rows: list[dict[str, Any]] = []
    cal_preds: list[dict[str, Any]] = []
    fitted_uncal: dict[str, object] = {}
    fitted_best_cal: dict[str, object] = {}
    uncal_val_preds: dict[str, np.ndarray] = {}

    for mname in cfg6c["calibration"]["models"]:
        pipe = base_models[mname]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X_tr, y_tr)
        fitted_uncal[mname] = pipe
        yp_u = pipe.predict(X_va)
        uncal_val_preds[mname] = yp_u
        proba_u, scores_u, est_cls = _safe_proba_and_scores(pipe, X_va)
        cal_rows.append(evaluate_calibrated_predictions(mname, "uncalibrated", y_va, yp_u, proba_u, scores_u, est_cls, 0.0, int(cfg6c["calibration"]["ece_bins"])))

        best_ll = float("inf")
        best_cal_obj = pipe
        for meth in cfg6c["calibration"]["methods"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cal_obj, cal_t = fit_group_safe_calibrated_model(pipe, X_tr, y_tr, g_tr, method=meth, n_splits=int(cfg6c["calibration"]["cv_splits"]))
            yp_c = cal_obj.predict(X_va)
            proba_c = cal_obj.predict_proba(X_va)
            row_c = evaluate_calibrated_predictions(mname, meth, y_va, yp_c, proba_c, None, cal_obj.classes_, cal_t, int(cfg6c["calibration"]["ece_bins"]))
            cal_rows.append(row_c)
            if row_c["log_loss"] is not None and row_c["log_loss"] < best_ll:
                best_ll = row_c["log_loss"]
                best_cal_obj = cal_obj
            # Save calibrated SVM & MLP (and all best calibrators)
            if mname == "svm_rbf" or meth == "sigmoid":
                save_model_artifact(cal_obj, cal_dir, f"{mname}_{meth}")
            cls_l = [str(c) for c in cal_obj.classes_]
            for i in range(len(val_df)):
                cal_preds.append({
                    "model": mname, "calibration": meth,
                    "observation_id": str(val_df["observation_id"].iloc[i]),
                    "y_true": str(y_va[i]), "y_pred": str(yp_c[i]),
                    **{f"prob_{c}": round(float(proba_c[i, cls_l.index(c)]), 6) for c in CLASS_ORDER},
                })
        fitted_best_cal[mname] = best_cal_obj

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(out_dir / "calibration_results.csv", index=False)
    pd.DataFrame(cal_preds).to_csv(out_dir / "calibration_predictions.csv", index=False)

    # 2. Measurement noise robustness (0, 1, 5, 10, 20%)
    print("[Phase 6C] 2/5 Measurement-noise robustness...")
    noise_rows: list[dict[str, Any]] = []
    seed_r = int(cfg6c["robustness"]["seed"])
    for lvl in cfg6c["robustness"]["noise_levels"]:
        X_n = apply_measurement_noise(X_va, float(lvl), feat_scales, seed=seed_r + int(lvl * 1000))
        for mname, pipe in fitted_uncal.items():
            yp = pipe.predict(X_n)
            m = compute_classification_metrics(y_va, yp)
            noise_rows.append({"model": mname, "noise_level_pct": round(float(lvl) * 100.0, 1), "macro_f1": m["macro_f1"], "high_recall": m["high_recall"], "accuracy": m["accuracy"]})
    noise_df = pd.DataFrame(noise_rows)
    noise_df.to_csv(out_dir / "robustness_results.csv", index=False)

    # 3. Missing telemetry (isolated & contiguous outage: 0, 5, 10, 20, 30%)
    print("[Phase 6C] 3/5 Missing telemetry robustness...")
    miss_rows: list[dict[str, Any]] = []
    for pat in cfg6c["robustness"]["missing_patterns"]:
        for mr in cfg6c["robustness"]["missing_rates"]:
            X_m, actual_r = apply_missing_telemetry(X_va, float(mr), pattern=pat, seed=seed_r + int(mr * 1000), scenarios=g_va)
            for mname, pipe in fitted_uncal.items():
                yp = pipe.predict(X_m)
                m = compute_classification_metrics(y_va, yp)
                miss_rows.append({"model": mname, "pattern": pat, "target_missing_pct": round(float(mr) * 100.0, 1), "actual_missing_pct": round(actual_r * 100.0, 2), "macro_f1": m["macro_f1"], "high_recall": m["high_recall"], "accuracy": m["accuracy"]})
    pd.DataFrame(miss_rows).to_csv(out_dir / "missing_telemetry_results.csv", index=False)

    # 4. Delayed telemetry (0, 1, 2, 3, 5 windows + common-observation subset!)
    print("[Phase 6C] 4/5 Delayed telemetry robustness...")
    delay_list = [int(d) for d in cfg6c["robustness"]["delay_windows"]]
    max_d = max(delay_list)
    _, common_mask, _ = apply_delayed_telemetry(val_df, max_d, PRIMARY_FEATURES)
    delay_rows: list[dict[str, Any]] = []
    for d in delay_list:
        X_d, valid_mask, _ = apply_delayed_telemetry(val_df, d, PRIMARY_FEATURES)
        for mname, pipe in fitted_uncal.items():
            yp = pipe.predict(X_d[valid_mask])
            m = compute_classification_metrics(y_va[valid_mask], yp)
            yp_c = pipe.predict(X_d[common_mask])
            m_c = compute_classification_metrics(y_va[common_mask], yp_c)
            delay_rows.append({
                "model": mname, "delay_windows": d,
                "valid_rows": int(valid_mask.sum()), "dropped_initial_rows": int((~valid_mask).sum()),
                "macro_f1": m["macro_f1"], "high_recall": m["high_recall"],
                "common_rows": int(common_mask.sum()), "common_macro_f1": m_c["macro_f1"],
            })
    pd.DataFrame(delay_rows).to_csv(out_dir / "delayed_telemetry_results.csv", index=False)

    # 5. Independent Development Stress Tests (seed 30000+, NOT final OOD!)
    print("[Phase 6C] 5/5 Development stress tests, bootstrap CIs & Pareto selection...")
    stress_df, stress_meta = _build_dev_stress_dataset()
    X_st = stress_df[list(PRIMARY_FEATURES)].to_numpy(dtype=float)
    y_st = stress_df["future_congestion_level"].to_numpy(dtype=str)
    stress_rows: list[dict[str, Any]] = []
    for mname, pipe in fitted_uncal.items():
        yp = pipe.predict(X_st)
        m = compute_classification_metrics(y_st, yp)
        stress_rows.append({"model": mname, "split_label": "dev_stress_seed30000", "stress_rows": int(len(stress_df)), "macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"], "high_recall": m["high_recall"], "accuracy": m["accuracy"]})
    pd.DataFrame(stress_rows).to_csv(out_dir / "development_stress_results.csv", index=False)

    # 6. Paired scenario-level bootstrap CIs (1,000 replicates, Holm-Bonferroni)
    pairs = [
        ("mlp_32_16", "gradient_boosting"),
        ("mlp_32_16", "random_forest"),
        ("mlp_32_16", "logistic_regression"),
        ("mlp_32_16", "svm_rbf"),
        ("mlp_32_16", "decision_tree"),
        ("gradient_boosting", "logistic_regression"),
        ("random_forest", "logistic_regression"),
        ("svm_rbf", "logistic_regression"),
    ]
    n_boot = int(cfg6c["experiment"]["bootstrap_replicates"])
    boot_rows = []
    for a, b in pairs:
        res_b = paired_scenario_bootstrap_ci(y_va, uncal_val_preds[a], uncal_val_preds[b], g_va, n_replicates=n_boot, seed=42)
        boot_rows.append({"model_a": a, "model_b": b, **res_b})
    p_adj = holm_bonferroni([r["p_value_bootstrap"] for r in boot_rows])
    for i, r in enumerate(boot_rows):
        r["p_value_holm"] = p_adj[i]
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(out_dir / "bootstrap_confidence_intervals.csv", index=False)
    boot_df[["model_a", "model_b", "macro_f1_a", "macro_f1_b", "diff_a_minus_b", "cohen_d_scenario", "p_value_bootstrap", "p_value_holm"]].to_csv(out_dir / "paired_model_comparison.csv", index=False)

    # 7. Classical Model Pareto Frontier & Development Recommendations
    comp_p6b = pd.read_csv(PROJECT_ROOT / "results" / "phase6" / "aggregated" / "model_comparison.csv")
    n10 = noise_df[noise_df["noise_level_pct"] == 10.0][["model", "macro_f1"]].rename(columns={"macro_f1": "noise10_macro_f1"})
    best_cal_ll = cal_df[cal_df["log_loss"].notna()].groupby("model", as_index=False)["log_loss"].min().rename(columns={"log_loss": "best_cal_log_loss"})
    p_in = comp_p6b[~comp_p6b["is_reference_baseline"]].merge(n10, on="model", how="left").merge(best_cal_ll, on="model", how="left")
    p_in["log_loss"] = p_in["best_cal_log_loss"].fillna(p_in["log_loss"])
    pareto_df = compute_classical_model_pareto(p_in)
    pareto_df.to_csv(out_dir / "classical_model_pareto.csv", index=False)
    recs = build_recommendations(pareto_df)
    (out_dir / "model_recommendations.json").write_text(json.dumps(recs, indent=2), encoding="utf-8")

    # Verify reserved test hashes remain untouched!
    man_sub = json.loads((PROJECT_ROOT / "results" / "phase6" / "manifests" / "matched_subset_manifest.json").read_text(encoding="utf-8"))
    reserved_ok = {k: (_sha256_file(Path(v["path"])) == v["sha256"]) for k, v in man_sub["reserved_test_partitions"].items()}

    # Artifact manifest
    art_names = [
        "calibration_results.csv", "calibration_predictions.csv", "robustness_results.csv",
        "missing_telemetry_results.csv", "delayed_telemetry_results.csv", "development_stress_results.csv",
        "paired_model_comparison.csv", "bootstrap_confidence_intervals.csv", "classical_model_pareto.csv",
        "default_vs_tuned.csv", "matched_subset_results.csv", "extended_18_feature_results.csv",
        "feature_ablation_results.csv", "operational_label_sensitivity.csv",
    ]
    art_map = {}
    for fn in art_names:
        fp = out_dir / fn
        if fp.exists():
            art_map[fn] = {"path": str(fp), "size_bytes": int(fp.stat().st_size), "sha256": _sha256_file(fp)}
    (man_dir / "phase6c_artifact_manifest.json").write_text(json.dumps({
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "quantum_models_trained": False,
        "reserved_tests_verified_untouched": reserved_ok,
        "dev_stress_meta": stress_meta,
        "artifacts": art_map,
    }, indent=2), encoding="utf-8")

    print(f"[Phase 6C] COMPLETE! Reserved tests untouched={all(reserved_ok.values())}, Pareto optimal={pareto_df.loc[pareto_df['is_pareto_optimal'], 'model'].tolist()}")
    return {"reserved_tests_untouched": reserved_ok, "recommendations": recs, "stress_meta": stress_meta}


def generate_phase6c_report() -> Path:
    r6c = PROJECT_ROOT / "results" / "phase6" / "phase6c"
    cal = pd.read_csv(r6c / "calibration_results.csv")
    dvt = pd.read_csv(r6c / "default_vs_tuned.csv") if (r6c / "default_vs_tuned.csv").exists() else pd.DataFrame()
    st = pd.read_csv(r6c / "development_stress_results.csv")
    boot = pd.read_csv(r6c / "bootstrap_confidence_intervals.csv")
    par = pd.read_csv(r6c / "classical_model_pareto.csv")
    recs = json.loads((r6c / "model_recommendations.json").read_text(encoding="utf-8"))
    man = json.loads((r6c / "manifests" / "phase6c_artifact_manifest.json").read_text(encoding="utf-8"))

    lines = [
        "# Q-BlockOpt — Phase 6C Report: Tuning, Ablation, Calibration & Robustness",
        "",
        f"**Generated UTC:** `{datetime.now(timezone.utc).isoformat()}`  ",
        "> **Scope:** Development & Validation ONLY (`train=6,832`, `val=1,464`, `dev_stress=30000+`).  ",
        "> **Reserved Final Test / OOD Partitions:** UNTOUCHED (`" + str(man["reserved_tests_verified_untouched"]) + "`).  ",
        "> **Quantum Models Trained:** NONE (`0`).  ",
        "> **Transparency Note:** Phase 6C.1/6C.2 artifacts were not previously present on HEAD `20a2db2`, so real tuning, matched subsets, 18-feature/ablation, and operational-label sensitivity were executed directly in this Phase 6C suite alongside all Phase 6C.3 experiments.",
        "",
        "## 1. Probability Calibration (Conventions: Brier ∈ [0,2], 10-Bin Equal-Width ECE)",
        "",
        "| Model | Calibration | Macro F1 | High Recall | ROC-AUC | Log Loss | Brier | ECE | Classwise ECE | Cal (s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in cal.iterrows():
        ll = f"{r['log_loss']:.4f}" if pd.notna(r["log_loss"]) else "null"
        br = f"{r['brier_multiclass']:.4f}" if pd.notna(r["brier_multiclass"]) else "null"
        ec = f"{r['ece']:.4f}" if pd.notna(r["ece"]) else "null"
        ce = f"{r['classwise_ece']:.4f}" if pd.notna(r["classwise_ece"]) else "null"
        lines.append(f"| `{r['model']}` | `{r['calibration']}` | {r['macro_f1']:.4f} | {r['high_recall']:.4f} | {r['roc_auc_ovr_macro']:.4f} | {ll} | {br} | {ec} | {ce} | {r['calibration_time_s']:.3f} |")

    if not dvt.empty:
        lines.extend(["", "## 2. Default vs Tuned Models (3-Fold StratifiedGroupKFold)", "", "| Model | Candidates | CV Best Macro F1 | Default Val | Tuned Val | Delta | Best Params |", "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |"])
        for _, r in dvt.iterrows():
            lines.append(f"| `{r['model']}` | {r['candidates_evaluated']} | {r['cv_best_macro_f1']:.4f} | {r['default_val_macro_f1']:.4f} | **{r['tuned_val_macro_f1']:.4f}** | {r['delta_macro_f1']:+.4f} | `{r['best_params_json']}` |")

    lines.extend(["", "## 3. Development Stress Shift (`seed 30000+`, NOT Final OOD)", "", "| Model | Stress Macro F1 | Balanced Acc | High Recall |", "| :--- | ---: | ---: | ---: |"])
    for _, r in st.sort_values("macro_f1", ascending=False).iterrows():
        lines.append(f"| `{r['model']}` | {r['macro_f1']:.4f} | {r['balanced_accuracy']:.4f} | {r['high_recall']:.4f} |")

    lines.extend(["", "## 4. Paired Scenario-Level Bootstrap 95% CIs (1,000 Replicates, Holm-Bonferroni)", "", "| Model A vs B | Diff (A−B) | 95% CI | Cohen's d | p (boot) | p (Holm) |", "| :--- | ---: | :--- | ---: | ---: | ---: |"])
    for _, r in boot.iterrows():
        lines.append(f"| `{r['model_a']}` vs `{r['model_b']}` | {r['diff_a_minus_b']:+.4f} | [{r['ci_95_low']:+.4f}, {r['ci_95_high']:+.4f}] | {r['cohen_d_scenario']:+.3f} | {r['p_value_bootstrap']:.4f} | {r['p_value_holm']:.4f} |")

    lines.extend(["", "## 5. Pareto Frontier & Development Recommendations", "", f"- Pareto-optimal models: **`{par.loc[par['is_pareto_optimal'], 'model'].tolist()}`**"])
    for role, info in recs.items():
        lines.append(f"- **`{role}`:** `{info['model']}` (val Macro F1={info['val_macro_f1']:.4f}, High Recall={info['val_high_recall']:.4f}, {info['single_latency_median_ms']:.3f} ms) — {info['rationale']}")

    rep_path = r6c / "reports" / "phase6c_report.md"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep_path
