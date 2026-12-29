"""Comprehensive tests for Q-BlockOpt Phase 6B Classical ML Development."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from classical_ml.baseline_models import CausalPersistencePredictor, build_majority_baseline
from classical_ml.calibration import build_group_safe_calibrator
from classical_ml.config import load_phase6_config
from classical_ml.dataset_loader import CLASS_ORDER, PRIMARY_FEATURES, load_development_data
from classical_ml.evaluation import compute_classification_metrics, compute_per_class_metrics
from classical_ml.feature_importance import extract_feature_importances
from classical_ml.inference import predict_single_observation
from classical_ml.learning_curves import compute_grouped_learning_curve
from classical_ml.model_registry import load_registered_model, register_model, save_model_artifact
from classical_ml.resource_monitor import measure_fit_resources, measure_inference_latency
from classical_ml.svm import build_svm
from classical_ml.training import build_all_principal_models, run_stratified_group_cv

ROOT = Path(__file__).resolve().parent.parent


def test_pretraining_corrections_and_lineage_verified() -> None:
    aud = ROOT / "results" / "phase6" / "audit"
    pre = json.loads((aud / "pretraining_corrections.json").read_text(encoding="utf-8"))
    seed_a = json.loads((aud / "seed_independence_audit.json").read_text(encoding="utf-8"))
    sur_l = json.loads((aud / "surrogate_dataset_lineage.json").read_text(encoding="utf-8"))
    assert pre["seed_independence_resolved"] is True
    assert pre["surrogate_propagation_completed"] is True
    assert pre["reserved_tests_untouched"] is True
    assert seed_a["pilot_v2_seed_overlap_with_all_existing"] == 0
    assert sur_l["original_dataset_b_preserved_unmodified"] is True
    assert Path(sur_l["corrected_dataset_b_path"]).exists()
    assert all(sur_l["reserved_test_partitions_verified_untouched"].values())


def test_dataset_loader_enforces_reserved_test_isolation_and_order() -> None:
    for forbidden in ("test", "ood_test", "ood_multiclass"):
        with pytest.raises(PermissionError, match="reserved"):
            load_development_data(allowed_splits={"train", forbidden})

    data = load_development_data()
    assert tuple(data["feature_cols"]) == PRIMARY_FEATURES
    assert len(data["train_df"]) == 6832
    assert len(data["val_df"]) == 1464
    assert set(data["train_df"]["split"].unique()) == {"train"}
    assert set(data["val_df"]["split"].unique()) == {"val"}
    assert set(data["groups_train"]).isdisjoint(set(data["groups_val"]))


def test_causal_persistence_respects_horizon_end() -> None:
    df = pd.DataFrame([
        {"scenario_id": "s1", "prediction_time_s": 1.0, "target_horizon_end_s": 2.0, "future_congestion_level": "high"},
        {"scenario_id": "s1", "prediction_time_s": 2.0, "target_horizon_end_s": 3.0, "future_congestion_level": "low"},
        {"scenario_id": "s1", "prediction_time_s": 3.0, "target_horizon_end_s": 4.0, "future_congestion_level": "moderate"},
        # Overlapping horizon test: row 1 horizon ends at 5.0 > row 2 prediction_time_s 3.0!
        {"scenario_id": "s2", "prediction_time_s": 1.0, "target_horizon_end_s": 5.0, "future_congestion_level": "high"},
        {"scenario_id": "s2", "prediction_time_s": 2.0, "target_horizon_end_s": 6.0, "future_congestion_level": "low"},
    ])
    cp = CausalPersistencePredictor().fit(np.array(["low", "low", "high"]))
    preds, stats = cp.predict_df(df)
    # s1: row0 fallback('low'), row1 uses row0('high'), row2 uses row1('low')
    assert list(preds[:3]) == ["low", "high", "low"]
    # s2: neither row has a completed prior horizon -> both fallback('low')
    assert list(preds[3:]) == ["low", "low"]
    assert stats["causal_reused_predictions"] == 2
    assert stats["fallback_first_window_predictions"] == 3


def test_models_cv_metrics_null_proba_and_reproducibility() -> None:
    cfg = load_phase6_config()
    rng = np.random.default_rng(42)
    X = rng.normal(size=(90, 6))
    y = np.array(["low"] * 30 + ["moderate"] * 30 + ["high"] * 30)
    rng.shuffle(y)
    groups = np.repeat([f"g{i}" for i in range(9)], 10)

    models = build_all_principal_models(cfg)
    assert set(models.keys()) == {
        "dummy_majority", "logistic_regression", "decision_tree",
        "random_forest", "svm_rbf", "gradient_boosting", "mlp_32_16",
    }

    # Verify fold-safe StratifiedGroupKFold with zero group overlap
    f_rows, _ = run_stratified_group_cv("logistic_regression", models["logistic_regression"], X, y, groups, n_splits=3)
    assert len(f_rows) == 3
    assert all(r["group_overlap"] == 0 for r in f_rows)

    # SVM probability=False -> log_loss and brier_multiclass MUST be None + reason populated
    svm = build_svm(cfg["models"]["svm"])
    svm.fit(X, y)
    yp = svm.predict(X)
    scores = svm.decision_function(X)
    est_cls = svm.named_steps["model"].classes_
    m_svm = compute_classification_metrics(y, yp, y_proba=None, y_scores=scores, est_classes=est_cls)
    assert m_svm["log_loss"] is None
    assert m_svm["brier_multiclass"] is None
    assert m_svm["unavailable_reason"] is not None
    assert m_svm["roc_auc_ovr_macro"] is not None

    # Reproducibility check & per-class metrics
    lr1 = build_all_principal_models(cfg)["logistic_regression"].fit(X, y)
    lr2 = build_all_principal_models(cfg)["logistic_regression"].fit(X, y)
    assert np.array_equal(lr1.predict(X), lr2.predict(X))
    pc = compute_per_class_metrics("logistic_regression", y, lr1.predict(X))
    assert [r["class"] for r in pc] == list(CLASS_ORDER)

    # Lexicographic log_loss sanity check (prob=1 on true class -> ~0 loss)
    ideal_p = np.zeros((len(y), 3))
    for i, lbl in enumerate(y):
        ideal_p[i, list(CLASS_ORDER).index(lbl)] = 1.0
    m_ideal = compute_classification_metrics(y, y, y_proba=ideal_p, est_classes=np.array(CLASS_ORDER))
    assert m_ideal["log_loss"] < 1e-6
    assert m_ideal["brier_multiclass"] < 1e-6

    # Feature importance, learning curve, calibration, resource monitor, inference
    fi = extract_feature_importances(lr1, list(PRIMARY_FEATURES))
    assert len(fi) == 6
    assert extract_feature_importances(build_majority_baseline().fit(X, y), list(PRIMARY_FEATURES)) == []

    lc = compute_grouped_learning_curve(models["logistic_regression"], X, y, groups, X, y, fractions=(0.5, 1.0))
    assert len(lc) == 2

    cal = build_group_safe_calibrator(build_svm(cfg["models"]["svm"]), groups, y, n_splits=3)
    cal.fit(X, y)
    assert cal.predict_proba(X[:5]).shape == (5, 3)

    fit_r = measure_fit_resources(build_all_principal_models(cfg)["logistic_regression"], X, y)
    assert fit_r["train_wall_s"] >= 0 and fit_r["peak_rss_mb"] > 0
    lat = measure_inference_latency(lr1, X[:20], warmup=2, single_repeats=10, batch_repeats=3)
    assert lat["single_latency_median_ms"] >= 0 and lat["estimator_only_median_ms"] is not None

    out = predict_single_observation(lr1, [100.0, 0.0, 0.0, 0.0, 0.0, 0.0], train_bounds={"transaction_arrival_rate": (0.0, 10.0)})
    assert out["predicted_class"] in CLASS_ORDER
    assert len(out["range_warnings"]) == 1
    assert out["probabilities"] is not None

    out_svm = predict_single_observation(svm, [0.0] * 6)
    assert out_svm["probabilities"] is None and out_svm["decision_scores"] is not None


def test_model_registry_sha256_and_tamper_detection(tmp_path: Path) -> None:
    cfg = load_phase6_config()
    X = np.random.default_rng(1).normal(size=(30, 6))
    y = np.array(["low", "moderate", "high"] * 10)
    pipe = build_all_principal_models(cfg)["logistic_regression"].fit(X, y)

    art = save_model_artifact(pipe, tmp_path / "models", "lr_test")
    reg_p = tmp_path / "model_registry.json"
    register_model(reg_p, art)
    loaded, info = load_registered_model(reg_p, "lr_test", verify_hash=True)
    assert np.array_equal(loaded.predict(X), pipe.predict(X))
    assert info["sha256"] == art["sha256"]

    # Tamper with artifact -> MUST fail SHA-256 verification
    Path(art["path"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_registered_model(reg_p, "lr_test", verify_hash=True)


def test_cli_train_classical_quick_and_validate() -> None:
    py = sys.executable
    r1 = subprocess.run([py, "main.py", "train-classical", "--quick"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r1.returncode == 0, r1.stderr
    r2 = subprocess.run([py, "main.py", "validate", "--phase", "6b"], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r2.returncode == 0, r2.stderr


def test_phase6b_dashboard_loads_all_pages() -> None:
    app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=25)
    app.run()
    assert not app.exception
    opts = app.sidebar.radio[0].options
    for name in (
        "Overview",
        "Phase 6 Classical ML Laboratory",
        "Development Model Comparison",
        "Validation Confusion Matrix Explorer",
        "Classical Inference Demonstration",
        "Phase 5 ML Dataset Explorer",
        "Network Communication Lab",
        "Parallel Execution Lab",
        "Layer 2 Rollup Laboratory",
    ):
        assert name in opts
    for page in ("Phase 6 Classical ML Laboratory", "Development Model Comparison", "Validation Confusion Matrix Explorer", "Classical Inference Demonstration"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception
