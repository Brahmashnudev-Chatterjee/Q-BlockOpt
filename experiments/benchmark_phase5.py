"""Phase 5 dataset generation, validation, leakage audit, preprocessing & registry."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_pipeline.config import load_phase5_configs
from data_pipeline.data_cleaner import clean_dataset
from data_pipeline.data_validator import validate_action_outcome_dataset, validate_congestion_dataset
from data_pipeline.dataset_generator import generate_phase5_datasets
from data_pipeline.dataset_quality import compute_quality_report
from data_pipeline.dataset_registry import register_datasets
from data_pipeline.dataset_splitter import split_by_column, verify_disjoint_scenarios
from data_pipeline.feature_engineering import add_causal_interaction_features
from data_pipeline.leakage_detector import audit_no_leakage
from data_pipeline.preprocessing import fit_classical_preprocessor
from data_pipeline.quantum_preprocessing import fit_quantum_preprocessor
from data_pipeline.schema import ALL_INPUT_FEATURES, PRIMARY_QML_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_phase5_pipeline(quick: bool = False) -> dict[str, Any]:
    """Execute the full Phase 5 dataset pipeline (ZERO ML/QML model training)."""
    configs = load_phase5_configs()
    p5 = configs["phase5"]
    proc_dir = PROJECT_ROOT / p5["paths"]["processed_dir"]
    sim_dir = PROJECT_ROOT / p5["paths"]["simulation_dir"]
    out_dir = PROJECT_ROOT / p5["paths"]["output_dir"]
    reg_dir = PROJECT_ROOT / p5["paths"]["registry_dir"]
    splits_dir = PROJECT_ROOT / p5["paths"]["splits_dir"]
    for d in (proc_dir, sim_dir, out_dir / "aggregated", out_dir / "figures", out_dir / "logs", out_dir / "reports", reg_dir, splits_dir):
        d.mkdir(parents=True, exist_ok=True)

    max_scn = 4 if quick else None
    print("[Phase 5] Generating primary 1.0s observation/horizon datasets (calibrated physics)...")
    res = generate_phase5_datasets(configs, window_s_override=1.0, max_scenarios_per_split=max_scn, action_sample_stride=3)
    cong_raw = add_causal_interaction_features(res["congestion_df"])
    act_raw = res["action_outcome_df"]

    # Clean deterministically
    cong_df, clean_cong = clean_dataset(cong_raw, ["scenario_id", "window_id"], list(ALL_INPUT_FEATURES))
    act_df, clean_act = clean_dataset(act_raw, ["scenario_id", "window_id", "action_id"], ["outcome_tps", "outcome_latency_ms", "outcome_traffic_bytes"])

    # Validate schemas
    val_cong = validate_congestion_dataset(cong_df)
    val_act = validate_action_outcome_dataset(act_df)

    # Split disjointly & audit leakage
    splits = split_by_column(cong_df)
    split_check = verify_disjoint_scenarios(splits)
    leakage = audit_no_leakage(cong_df, list(ALL_INPUT_FEATURES), splits)

    # Fit preprocessors STRICTLY on TRAIN split only!
    train_df = splits.get("train", cong_df)
    c_prep = fit_classical_preprocessor(train_df, list(ALL_INPUT_FEATURES))
    q_prep = fit_quantum_preprocessor(train_df, list(PRIMARY_QML_FEATURES))

    # Save quantum-scaled 6-qubit arrays (ready for Phase 6, NO model trained yet!)
    q_scaled_summary = {}
    for sp_name, sp_df in splits.items():
        q_arr = q_prep.transform(sp_df)
        c_arr = c_prep.transform(sp_df)
        np.save(splits_dir / f"X_quantum_{sp_name}.npy", q_arr)
        np.save(splits_dir / f"X_classical_{sp_name}.npy", c_arr)
        sp_df.to_csv(splits_dir / f"congestion_{sp_name}.csv", index=False)
        q_scaled_summary[sp_name] = {
            "rows": int(q_arr.shape[0]),
            "q_min": round(float(q_arr.min()), 4),
            "q_max": round(float(q_arr.max()), 4),
        }

    # Export primary datasets
    cong_path = proc_dir / "congestion_dataset.csv"
    act_path = proc_dir / "action_outcome_dataset.csv"
    scn_path = sim_dir / "scenarios.csv"
    cong_df.to_csv(cong_path, index=False)
    act_df.to_csv(act_path, index=False)
    pd.DataFrame(res["scenarios"]).to_csv(scn_path, index=False)

    # Window sensitivity runs (0.5s, 2.0s, 5.0s) kept separately tagged!
    win_sens_rows: list[dict[str, Any]] = [{
        "window_s": 1.0, "rows": len(cong_df),
        "excluded": res["stats"]["excluded_windows"],
        "class_dist": cong_df["future_congestion_level"].value_counts().to_dict(),
    }]
    if not quick:
        print("[Phase 5] Running observation-window sensitivity (0.5s, 2.0s, 5.0s)...")
        for ws in p5["dataset"]["sensitivity_windows_s"]:
            s_res = generate_phase5_datasets(configs, window_s_override=float(ws), max_scenarios_per_split=6, action_sample_stride=100)
            s_df = s_res["congestion_df"]
            s_path = sim_dir / f"congestion_window_{str(ws).replace('.', 'p')}s.csv"
            s_df.to_csv(s_path, index=False)
            win_sens_rows.append({
                "window_s": float(ws), "rows": len(s_df),
                "excluded": s_res["stats"]["excluded_windows"],
                "class_dist": s_df["future_congestion_level"].value_counts().to_dict(),
            })
    pd.DataFrame([
        {"window_s": w["window_s"], "rows": w["rows"], "excluded": w["excluded"], **{f"class_{k}": v for k, v in w["class_dist"].items()}}
        for w in win_sens_rows
    ]).to_csv(out_dir / "aggregated" / "window_sensitivity.csv", index=False)

    # Quality report & SHA-256 dataset registry
    quality = compute_quality_report(cong_df, act_df)
    (out_dir / "aggregated" / "dataset_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    (out_dir / "aggregated" / "preprocessing_metadata.json").write_text(json.dumps({
        "congestion_thresholds_train_only": res["thresholds"],
        "classical_scaler_train_only": c_prep.to_metadata(),
        "quantum_angle_scaler_train_only": q_prep.to_metadata(),
        "quantum_split_ranges": q_scaled_summary,
    }, indent=2), encoding="utf-8")

    reg_path = register_datasets(
        reg_dir,
        {"congestion_dataset": cong_path, "action_outcome_dataset": act_path, "scenarios": scn_path},
        extra_metadata={"stats": res["stats"], "leakage": leakage, "validation": {"congestion": val_cong, "action_outcome": val_act}},
    )

    # Write Markdown report
    lines = [
        "# Q-BlockOpt — Phase 5 Report: ML Dataset Generation & Feature Engineering",
        "",
        f"**Generated UTC:** `{datetime.now(timezone.utc).isoformat()}`  ",
        "> **Scope:** Strictly dataset generation, feature engineering, future congestion labelling,",
        "> action-outcome evaluation, leakage auditing, and classical/quantum preprocessing.",
        "> **ZERO classical ML or Quantum ML models were trained during Phase 5.**",
        "",
        "## Dataset Targets vs. Achieved Counts",
        "",
        "| Metric | Target | Achieved |",
        "| :--- | ---: | ---: |",
        f"| Independent Scenarios | >= 150 | **{quality['unique_scenarios']}** |",
        f"| Congestion Prediction Rows (Dataset A) | >= 10,000 | **{quality['congestion_rows']:,}** |",
        f"| Action-Outcome Rows (Dataset B) | >= 20,000 | **{quality['action_outcome_rows']:,}** |",
        f"| Excluded Incomplete Trailing Windows | — | {res['stats']['excluded_windows']} |",
        f"| Pareto-Optimal Action Records | — | {quality['pareto_optimal_action_count']:,} |",
        "",
        "## Split Breakdown (Scenario-Disjoint)",
        "",
        "| Split | Scenarios | Rows |",
        "| :--- | ---: | ---: |",
    ]
    for sp, cnt in split_check["split_counts"].items():
        lines.append(f"| `{sp}` | {split_check['split_scenarios'][sp]} | {cnt:,} |")

    lines.extend([
        "",
        "## Class Distribution (TRAIN-Only Quantile Thresholds)",
        "",
        "| Class | Count | Percentage |",
        "| :--- | ---: | ---: |",
    ])
    for cls, cnt in quality["class_distribution"].items():
        lines.append(f"| `{cls}` | {cnt:,} | {quality['class_distribution_pct'][cls]:.2f}% |")

    lines.extend([
        "",
        "## Validation & Anti-Leakage Verification",
        f"- Congestion schema valid: `{val_cong['valid']}` (errors: `{val_cong['errors']}`)",
        f"- Action-outcome schema valid: `{val_act['valid']}` (errors: `{val_act['errors']}`)",
        f"- Leakage-free audit passed: **`{leakage['leakage_free']}`** (leaked cols: `{leakage['leaked_columns']}`, temporal violations: `{leakage['temporal_violations']}`, splits disjoint: `{leakage['splits_disjoint']}`)",
        f"- Cleaning summary (Dataset A): `{clean_cong}`",
        f"- Cleaning summary (Dataset B): `{clean_act}`",
        f"- Train-only congestion thresholds: `{res['thresholds']}`",
        f"- Quantum angle preprocessing: 6 features scaled to `[0, pi]` using train 1st–99th percentiles.",
    ])
    rep_path = out_dir / "reports" / "phase5_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "schema_version": "1.0",
        "ml_training_performed": False,
        "quick_mode": quick,
        "quality": quality,
        "cleaning": {"congestion": clean_cong, "action_outcome": clean_act},
        "validation": {"congestion": val_cong, "action_outcome": val_act},
        "leakage": leakage,
        "split_check": split_check,
        "thresholds": res["thresholds"],
        "registry_path": str(reg_path),
        "report_path": str(rep_path),
    }
    (out_dir / "aggregated" / "phase5_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Phase 5] Complete! Dataset A={len(cong_df):,} rows, Dataset B={len(act_df):,} rows, leakage_free={leakage['leakage_free']}")
    return summary
