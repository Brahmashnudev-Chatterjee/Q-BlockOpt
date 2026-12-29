"""Phase 6C Tuning, Matched Training-Size, Extended 18-Feature, Ablation & Operational Label Sensitivity.

Note: Executed cleanly from Phase 6B commit ``20a2db2`` because no prior 6C.1/6C.2
artifacts existed in the repository. Zero reserved test access; zero quantum models.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from classical_ml.config import load_phase6_config
from classical_ml.dataset_loader import PRIMARY_FEATURES, load_development_data
from classical_ml.evaluation import compute_classification_metrics
from classical_ml.model_registry import save_model_artifact
from classical_ml.training import _safe_proba_and_scores, build_all_principal_models
from data_pipeline.schema import ALL_INPUT_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_p6c_cfg() -> dict[str, Any]:
    import yaml

    return yaml.safe_load((PROJECT_ROOT / "config" / "phase6c.yaml").read_text(encoding="utf-8"))


def run_tuning_and_default_vs_tuned() -> dict[str, Any]:
    cfg6 = load_phase6_config()
    cfg6c = _load_p6c_cfg()
    out_dir = PROJECT_ROOT / cfg6c["paths"]["results_dir"]
    tuned_dir = PROJECT_ROOT / cfg6c["paths"]["tuned_models_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tuned_dir.mkdir(parents=True, exist_ok=True)

    data = load_development_data(feature_cols=PRIMARY_FEATURES, allowed_splits={"train", "val"})
    X_tr, y_tr, g_tr = data["X_train"], data["y_train"], data["groups_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    base_models = build_all_principal_models(cfg6)
    def_df = pd.read_csv(PROJECT_ROOT / "results" / "phase6" / "aggregated" / "default_model_metrics.csv").set_index("model")

    n_splits = int(cfg6c["experiment"]["tuning_cv_splits"])
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    cv_splits = list(sgkf.split(X_tr, y_tr, g_tr))

    grids = cfg6c["tuning_grids"]
    tuned_rows: list[dict[str, Any]] = []
    search_summary: dict[str, Any] = {}
    best_params_map: dict[str, dict[str, Any]] = {}

    for mname, grid in grids.items():
        keys = list(grid.keys())
        combos = list(itertools.product(*(grid[k] for k in keys)))
        best_score = -1.0
        best_params: dict[str, Any] = {}
        best_std = 0.0

        for combo in combos:
            params = {f"model__{k}": v for k, v in zip(keys, combo)}
            if mname == "mlp_32_16" and isinstance(params.get("model__hidden_layer_sizes"), list):
                params["model__hidden_layer_sizes"] = tuple(params["model__hidden_layer_sizes"])
            scores = []
            for tr_i, va_i in cv_splits:
                pipe = clone(base_models[mname])
                pipe.set_params(**params)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe.fit(X_tr[tr_i], y_tr[tr_i])
                yp = pipe.predict(X_tr[va_i])
                scores.append(float(f1_score(y_tr[va_i], yp, average="macro", zero_division=0)))
            mean_s = float(np.mean(scores))
            if mean_s > best_score:
                best_score = mean_s
                best_std = float(np.std(scores))
                best_params = {k: (list(v) if isinstance(v, tuple) else v) for k, v in zip(keys, combo)}

        # Fit best model on full TRAIN split and evaluate on VAL split
        best_pipe = clone(base_models[mname])
        set_p = {f"model__{k}": (tuple(v) if isinstance(v, list) else v) for k, v in best_params.items()}
        best_pipe.set_params(**set_p)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            best_pipe.fit(X_tr, y_tr)
        yp_va = best_pipe.predict(X_va)
        proba, scores_va, est_cls = _safe_proba_and_scores(best_pipe, X_va)
        m_val = compute_classification_metrics(y_va, yp_va, y_proba=proba, y_scores=scores_va, est_classes=est_cls)
        save_model_artifact(best_pipe, tuned_dir, f"{mname}_tuned")

        def_f1 = float(def_df.loc[mname, "macro_f1"])
        def_hr = float(def_df.loc[mname, "high_recall"])
        tuned_rows.append({
            "model": mname,
            "candidates_evaluated": len(combos),
            "cv_splits": n_splits,
            "cv_best_macro_f1": round(best_score, 6),
            "cv_best_std": round(best_std, 6),
            "default_val_macro_f1": round(def_f1, 6),
            "tuned_val_macro_f1": m_val["macro_f1"],
            "delta_macro_f1": round(m_val["macro_f1"] - def_f1, 6),
            "default_val_high_recall": round(def_hr, 6),
            "tuned_val_high_recall": m_val["high_recall"],
            "best_params_json": json.dumps(best_params),
        })
        search_summary[mname] = {"candidates": len(combos), "total_fits": len(combos) * n_splits + 1}
        best_params_map[mname] = best_params

    tdf = pd.DataFrame(tuned_rows)
    tdf.to_csv(out_dir / "default_vs_tuned.csv", index=False)
    (out_dir / "best_hyperparameters.json").write_text(json.dumps({"search_summary": search_summary, "best_params": best_params_map}, indent=2), encoding="utf-8")
    return {"default_vs_tuned": tuned_rows, "search_summary": search_summary, "best_params": best_params_map}


def run_matched_training_subsets() -> pd.DataFrame:
    cfg6 = load_phase6_config()
    cfg6c = _load_p6c_cfg()
    out_dir = PROJECT_ROOT / cfg6c["paths"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_development_data(feature_cols=PRIMARY_FEATURES, allowed_splits={"train", "val"})
    tr_df = data["train_df"].set_index("observation_id")
    X_va, y_va = data["X_val"], data["y_val"]
    base_models = build_all_principal_models(cfg6)
    sub_dir = PROJECT_ROOT / "results" / "phase5" / "v2_corrected" / "subsets"

    rows: list[dict[str, Any]] = []
    subset_specs = [(250, sub_dir / "train_subset_250.csv"), (500, sub_dir / "train_subset_500.csv"), (1000, sub_dir / "train_subset_1000.csv"), (2000, sub_dir / "train_subset_2000.csv"), (len(tr_df), None)]
    for sz, path in subset_specs:
        if path is not None:
            ids = pd.read_csv(path)["observation_id"].tolist()
            sub = tr_df.loc[ids]
        else:
            sub = tr_df
        X_s = sub[list(PRIMARY_FEATURES)].to_numpy(dtype=float)
        y_s = sub["future_congestion_level"].to_numpy(dtype=str)
        n_scn = int(sub["scenario_id"].nunique())

        for mname in ("logistic_regression", "decision_tree", "random_forest", "svm_rbf", "gradient_boosting", "mlp_32_16"):
            pipe = clone(base_models[mname])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X_s, y_s)
            yp = pipe.predict(X_va)
            m = compute_classification_metrics(y_va, yp)
            rows.append({
                "model": mname,
                "train_size": int(sz),
                "unique_scenarios": n_scn,
                "val_macro_f1": m["macro_f1"],
                "val_accuracy": m["accuracy"],
                "val_high_recall": m["high_recall"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "matched_subset_results.csv", index=False)
    return df


def run_feature_ablation_and_extended18() -> dict[str, Any]:
    cfg6 = load_phase6_config()
    cfg6c = _load_p6c_cfg()
    out_dir = PROJECT_ROOT / cfg6c["paths"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    base_models = build_all_principal_models(cfg6)

    # 1. Extended 18-feature experiment (preserving 6-feature as primary)
    d18 = load_development_data(feature_cols=ALL_INPUT_FEATURES, allowed_splits={"train", "val"})
    d6 = load_development_data(feature_cols=PRIMARY_FEATURES, allowed_splits={"train", "val"})
    ext_rows: list[dict[str, Any]] = []
    for mname in ("logistic_regression", "random_forest", "svm_rbf", "gradient_boosting", "mlp_32_16"):
        for tag, d in (("6_features", d6), ("18_features", d18)):
            pipe = clone(base_models[mname])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(d["X_train"], d["y_train"])
            yp = pipe.predict(d["X_val"])
            m = compute_classification_metrics(d["y_val"], yp)
            ext_rows.append({"model": mname, "feature_set": tag, "n_features": len(d["feature_cols"]), "val_macro_f1": m["macro_f1"], "val_high_recall": m["high_recall"], "val_accuracy": m["accuracy"]})
    pd.DataFrame(ext_rows).to_csv(out_dir / "extended_18_feature_results.csv", index=False)

    # 2. Leave-one-feature-out ablation on 6 primary features using top 2 models (mlp_32_16 & gradient_boosting)
    ab_rows: list[dict[str, Any]] = []
    for mname in ("mlp_32_16", "gradient_boosting", "logistic_regression"):
        pipe_full = clone(base_models[mname])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe_full.fit(d6["X_train"], d6["y_train"])
        base_f1 = compute_classification_metrics(d6["y_val"], pipe_full.predict(d6["X_val"]))["macro_f1"]
        for drop_i, drop_col in enumerate(PRIMARY_FEATURES):
            keep = [j for j in range(len(PRIMARY_FEATURES)) if j != drop_i]
            pipe = clone(base_models[mname])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(d6["X_train"][:, keep], d6["y_train"])
            f1_drop = compute_classification_metrics(d6["y_val"], pipe.predict(d6["X_val"][:, keep]))["macro_f1"]
            ab_rows.append({
                "model": mname,
                "dropped_feature": drop_col,
                "base_val_macro_f1": base_f1,
                "ablated_val_macro_f1": f1_drop,
                "delta_macro_f1": round(f1_drop - base_f1, 6),
            })
    pd.DataFrame(ab_rows).to_csv(out_dir / "feature_ablation_results.csv", index=False)

    # 3. Operational-label sensitivity using independent pilot_v2_indep SLA thresholds!
    op_v2 = json.loads((PROJECT_ROOT / "results" / "phase5" / "v2_corrected" / "pilot_v2_indep" / "operational_label_v2_metadata.json").read_text(encoding="utf-8"))
    # Parse low/high wait thresholds directly from metadata
    low_w = float(op_v2["pilot_v2_wait_quantiles_ms"]["0.5"])
    high_w = float(op_v2["pilot_v2_wait_quantiles_ms"]["0.75"])
    op_rows: list[dict[str, Any]] = []
    for lbl_name, d_df in (("train", d6["train_df"]), ("val", d6["val_df"])):
        w = d_df["future_wait_time_ms"].to_numpy(dtype=float)
        g = d_df["future_queue_growth"].to_numpy(dtype=float)
        is_hi = (w >= round(high_w, 1)) | (g >= 100.0)
        is_lo = (~is_hi) & (w <= round(low_w, 1)) & (g <= 0.0)
        y_op = np.where(is_hi, "high", np.where(is_lo, "low", "moderate"))
        if lbl_name == "train":
            y_tr_op = y_op
        else:
            y_va_op = y_op
    for mname in ("logistic_regression", "random_forest", "svm_rbf", "gradient_boosting", "mlp_32_16"):
        pipe = clone(base_models[mname])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(d6["X_train"], y_tr_op)
        yp = pipe.predict(d6["X_val"])
        m = compute_classification_metrics(y_va_op, yp)
        op_rows.append({"model": mname, "label_scheme": "operational_pilot_v2_sla", "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"], "val_high_recall": m["high_recall"]})
    pd.DataFrame(op_rows).to_csv(out_dir / "operational_label_sensitivity.csv", index=False)

    return {"extended_rows": len(ext_rows), "ablation_rows": len(ab_rows), "operational_rows": len(op_rows)}
