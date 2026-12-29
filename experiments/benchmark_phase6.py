"""Phase 6B Classical ML Development Training & Evaluation Orchestrator.

HARD CONSTRAINTS:
- Classical ML ONLY (zero QSVM, VQC, or any quantum model).
- Uses TRAIN (6,832) and VAL (1,464) ONLY; NEVER touches test, ood_test, or ood_multiclass.
- Uses raw 6-feature inputs inside fold-safe scikit-learn Pipelines.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
from typing import Any
import warnings

import numpy as np
import pandas as pd
import psutil
import sklearn
import yaml

from classical_ml.baseline_models import CausalPersistencePredictor
from classical_ml.config import load_phase6_config
from classical_ml.dataset_loader import CLASS_ORDER, PRIMARY_FEATURES, load_development_data
from classical_ml.evaluation import compute_classification_metrics, compute_per_class_metrics
from classical_ml.feature_importance import extract_feature_importances
from classical_ml.model_registry import register_model, save_model_artifact
from classical_ml.resource_monitor import measure_fit_resources, measure_inference_latency
from classical_ml.training import _safe_proba_and_scores, build_all_principal_models, run_stratified_group_cv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _system_info() -> dict[str, Any]:
    return {
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_threads": psutil.cpu_count(logical=True),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "quantum_models_trained": False,
        "reserved_test_accessed": False,
    }


def run_phase6b_training(
    config_path: Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    cfg = load_phase6_config(config_path)
    p = cfg["paths"]
    res_dir = PROJECT_ROOT / p["results_dir"]
    models_dir = PROJECT_ROOT / p["models_dir"]
    agg_dir = PROJECT_ROOT / p["aggregated_dir"]
    raw_dir = PROJECT_ROOT / p["raw_dir"]
    pred_dir = PROJECT_ROOT / p["predictions_dir"]
    man_dir = PROJECT_ROOT / p["manifests_dir"]
    rep_dir = PROJECT_ROOT / p["reports_dir"]
    for d in (res_dir, models_dir, agg_dir, raw_dir, pred_dir, man_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Copy exact experiment config used
    cfg_src = config_path if config_path is not None else PROJECT_ROOT / "config" / "phase6.yaml"
    if cfg_src.resolve() != (res_dir / "experiment_config.yaml").resolve():
        shutil.copy2(cfg_src, res_dir / "experiment_config.yaml")

    # Enforce strict development-only data loading (raises PermissionError on reserved splits!)
    data = load_development_data(
        csv_path=PROJECT_ROOT / cfg["data"]["congestion_csv"],
        feature_cols=cfg["features"]["primary_6"],
        target_col=cfg["data"]["target_col_primary"],
        allowed_splits=set(cfg["data"]["allowed_splits"]),
    )
    train_df = data["train_df"]
    val_df = data["val_df"]
    X_train, y_train, g_train = data["X_train"], data["y_train"], data["groups_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    n_splits = 3 if quick else int(cfg["experiment"]["n_cv_splits"])

    if quick:
        # Take first 15 train scenarios and 5 val scenarios for fast smoke verification
        tr_scns = sorted(train_df["scenario_id"].unique())[:15]
        va_scns = sorted(val_df["scenario_id"].unique())[:5]
        tr_mask = train_df["scenario_id"].isin(tr_scns).to_numpy()
        va_mask = val_df["scenario_id"].isin(va_scns).to_numpy()
        train_df = train_df.loc[tr_mask].reset_index(drop=True)
        val_df = val_df.loc[va_mask].reset_index(drop=True)
        X_train, y_train, g_train = X_train[tr_mask], y_train[tr_mask], g_train[tr_mask]
        X_val, y_val = X_val[va_mask], y_val[va_mask]

    # Store training feature bounds for dashboard range warnings
    train_bounds = {
        col: [round(float(train_df[col].min()), 6), round(float(train_df[col].max()), 6)]
        for col in PRIMARY_FEATURES
    }
    (agg_dir / "train_feature_bounds.json").write_text(json.dumps(train_bounds, indent=2), encoding="utf-8")

    # 1. Causal Persistence Predictor (reference baseline #2)
    print(f"[Phase 6B] Evaluating causal persistence baseline (train={len(train_df)}, val={len(val_df)})...")
    cp = CausalPersistencePredictor().fit(y_train)
    cp_val_pred, cp_val_stats = cp.predict_df(val_df, target_col=cfg["data"]["target_col_primary"])
    cp_metrics = compute_classification_metrics(y_val, cp_val_pred)
    cp_row = {
        "model": "causal_persistence",
        "is_reference_baseline": True,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "n_iter": None,
        "convergence_warnings": 0,
        **cp_metrics,
    }
    metric_rows: list[dict[str, Any]] = [cp_row]
    per_class_rows: list[dict[str, Any]] = compute_per_class_metrics("causal_persistence", y_val, cp_val_pred)
    cv_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []
    fi_rows: list[dict[str, Any]] = []
    conv_log: dict[str, list[str]] = {"causal_persistence": []}
    for i in range(len(val_df)):
        pred_records.append({
            "model": "causal_persistence",
            "observation_id": str(val_df["observation_id"].iloc[i]),
            "scenario_id": str(val_df["scenario_id"].iloc[i]),
            "y_true": str(y_val[i]),
            "y_pred": str(cp_val_pred[i]),
            "prob_low": None, "prob_moderate": None, "prob_high": None,
            "score_low": None, "score_moderate": None, "score_high": None,
        })

    # 2. Dummy Majority + 6 Principal Classical Models
    models = build_all_principal_models(cfg)
    reg_path = man_dir / "model_registry.json"
    if reg_path.exists() and not quick:
        reg_path.unlink()

    bm = cfg["benchmark"]
    for name, pipe in models.items():
        print(f"[Phase 6B] Training & {n_splits}-fold StratifiedGroupKFold CV: {name}...")
        f_rows, cv_warns = run_stratified_group_cv(name, pipe, X_train, y_train, g_train, n_splits=n_splits)
        cv_rows.extend(f_rows)

        # Final development fit on COMPLETE training partition (never validation!)
        with warnings.catch_warnings(record=True) as fit_caught:
            warnings.simplefilter("always")
            fit_res = measure_fit_resources(pipe, X_train, y_train)
            fit_warns = [f"final_fit:{w.category.__name__}:{w.message}" for w in fit_caught]

        all_warns = cv_warns + fit_warns
        conv_log[name] = all_warns

        # Validation evaluation
        y_pred = pipe.predict(X_val)
        y_proba, y_scores, est_cls = _safe_proba_and_scores(pipe, X_val)
        m = compute_classification_metrics(y_val, y_pred, y_proba=y_proba, y_scores=y_scores, est_classes=est_cls)
        est = pipe.named_steps.get("model", pipe) if hasattr(pipe, "named_steps") else pipe
        n_iter = None
        if hasattr(est, "n_iter_"):
            raw_it = getattr(est, "n_iter_")
            n_iter = int(raw_it) if np.ndim(raw_it) == 0 else int(np.max(raw_it))

        metric_rows.append({
            "model": name,
            "is_reference_baseline": (name == "dummy_majority"),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "n_iter": n_iter,
            "convergence_warnings": len(all_warns),
            **m,
        })
        per_class_rows.extend(compute_per_class_metrics(name, y_val, y_pred))

        # Feature importances (where supported)
        for fi in extract_feature_importances(pipe, list(PRIMARY_FEATURES)):
            fi_rows.append({"model": name, **fi})

        # Inference latency & model artifact registration (skip saving inside quick smoke if desired)
        lat = measure_inference_latency(
            pipe,
            X_val,
            warmup=2 if quick else int(bm["warmup_calls"]),
            single_repeats=15 if quick else int(bm["single_inference_repeats"]),
            batch_repeats=5 if quick else int(bm["batch_inference_repeats"]),
        )
        save_dir = models_dir if not quick else (res_dir / "checkpoints" / "quick_models")
        art = save_model_artifact(pipe, save_dir, name)
        if not quick:
            register_model(reg_path, {
                **art,
                "dataset_sha256": data["source_sha256"],
                "features": list(PRIMARY_FEATURES),
                "class_order": list(CLASS_ORDER),
                "random_state": int(cfg["experiment"]["random_state"]),
                "sklearn_version": sklearn.__version__,
                "val_macro_f1": m["macro_f1"],
            })

        resource_rows.append({
            "model": name,
            **fit_res,
            **lat,
            "file_size_bytes": art["file_size_bytes"],
            "file_size_kb": art["file_size_kb"],
            "load_time_ms": art["load_time_ms"],
        })

        # Store aligned probability/decision-score predictions
        cls_list = [str(c) for c in est_cls] if est_cls is not None else []
        for i in range(len(val_df)):
            rec = {
                "model": name,
                "observation_id": str(val_df["observation_id"].iloc[i]),
                "scenario_id": str(val_df["scenario_id"].iloc[i]),
                "y_true": str(y_val[i]),
                "y_pred": str(y_pred[i]),
                "prob_low": None, "prob_moderate": None, "prob_high": None,
                "score_low": None, "score_moderate": None, "score_high": None,
            }
            if y_proba is not None and len(cls_list) == 3:
                for cls in CLASS_ORDER:
                    if cls in cls_list:
                        rec[f"prob_{cls}"] = round(float(y_proba[i, cls_list.index(cls)]), 6)
            elif y_scores is not None and np.asarray(y_scores).ndim == 2 and np.asarray(y_scores).shape[1] == 3:
                for cls in CLASS_ORDER:
                    if cls in cls_list:
                        rec[f"score_{cls}"] = round(float(y_scores[i, cls_list.index(cls)]), 6)
            pred_records.append(rec)

    # Export CSV/JSON artifacts
    metrics_df = pd.DataFrame(metric_rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    cv_df = pd.DataFrame(cv_rows)
    res_df = pd.DataFrame(resource_rows)
    pc_df = pd.DataFrame(per_class_rows)
    pred_df = pd.DataFrame(pred_records)
    comp_df = metrics_df.merge(res_df[["model", "train_wall_s", "peak_rss_mb", "single_latency_median_ms", "single_latency_p95_ms", "file_size_kb"]], on="model", how="left")

    suffix = "_quick" if quick else ""
    metrics_df.to_csv(agg_dir / f"default_model_metrics{suffix}.csv", index=False)
    cv_df.to_csv(raw_dir / f"grouped_cv_results{suffix}.csv", index=False)
    res_df.to_csv(agg_dir / f"resource_metrics{suffix}.csv", index=False)
    pc_df.to_csv(agg_dir / f"per_class_metrics{suffix}.csv", index=False)
    comp_df.to_csv(agg_dir / f"model_comparison{suffix}.csv", index=False)
    pred_df.to_csv(pred_dir / f"validation_predictions{suffix}.csv", index=False)
    if fi_rows:
        pd.DataFrame(fi_rows).to_csv(agg_dir / f"feature_importances{suffix}.csv", index=False)
    (agg_dir / f"convergence_warnings{suffix}.json").write_text(json.dumps(conv_log, indent=2), encoding="utf-8")
    (agg_dir / f"causal_persistence_stats{suffix}.json").write_text(json.dumps(cp_val_stats, indent=2), encoding="utf-8")
    sys_info = _system_info()
    (res_dir / "system_information.json").write_text(json.dumps(sys_info, indent=2), encoding="utf-8")

    # Artifact manifest with SHA-256 hashes (full run only)
    if not quick:
        art_files = {}
        for fpath in (
            agg_dir / "default_model_metrics.csv",
            raw_dir / "grouped_cv_results.csv",
            agg_dir / "resource_metrics.csv",
            agg_dir / "per_class_metrics.csv",
            agg_dir / "model_comparison.csv",
            pred_dir / "validation_predictions.csv",
            reg_path,
        ):
            if fpath.exists():
                art_files[fpath.name] = {"path": str(fpath), "size_bytes": int(fpath.stat().st_size), "sha256": _sha256_file(fpath)}
        (man_dir / "artifact_manifest.json").write_text(json.dumps({
            "schema_version": "1.0",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "quantum_models_trained": False,
            "reserved_test_accessed": False,
            "dataset_sha256": data["source_sha256"],
            "artifacts": art_files,
        }, indent=2), encoding="utf-8")

    print(f"[Phase 6B] Complete! Best val macro_f1={metrics_df['macro_f1'].iloc[0]:.4f} ({metrics_df['model'].iloc[0]})")
    return {
        "quick": quick,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "metrics": metrics_df.to_dict(orient="records"),
        "convergence_warnings_count": {k: len(v) for k, v in conv_log.items()},
        "causal_persistence_stats": cp_val_stats,
        "system_info": sys_info,
    }


if __name__ == "__main__":
    run_phase6b_training(quick=False)
