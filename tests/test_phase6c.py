"""Comprehensive tests for Q-BlockOpt Phase 6C (Calibration, Robustness, Bootstrap, Pareto, CLI & Dashboard)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from classical_ml.calibration_eval import compute_ece, evaluate_calibrated_predictions, fit_group_safe_calibrated_model
from classical_ml.dataset_loader import CLASS_ORDER, PRIMARY_FEATURES
from classical_ml.logistic_regression import build_logistic_regression
from classical_ml.pareto_selection import build_recommendations, compute_classical_model_pareto
from classical_ml.robustness import apply_delayed_telemetry, apply_measurement_noise, apply_missing_telemetry
from classical_ml.statistical_eval import holm_bonferroni, paired_scenario_bootstrap_ci

ROOT = Path(__file__).resolve().parent.parent


def test_group_safe_calibration_and_ece_brier() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(90, 6))
    y = np.array(["low"] * 30 + ["moderate"] * 30 + ["high"] * 30)
    rng.shuffle(y)
    groups = np.repeat([f"s{i}" for i in range(9)], 10)

    pipe = build_logistic_regression()
    cal, cal_t = fit_group_safe_calibrated_model(pipe, X, y, groups, method="sigmoid", n_splits=3)
    assert cal_t >= 0.0
    p = cal.predict_proba(X)
    assert p.shape == (90, 3)
    row = evaluate_calibrated_predictions("logistic_regression", "sigmoid", y, cal.predict(X), p, None, cal.classes_, cal_t)
    assert 0.0 <= row["ece"] <= 1.0
    assert 0.0 <= row["classwise_ece"] <= 1.0
    assert 0.0 <= row["brier_multiclass"] <= 2.0

    # Empty ECE safe
    assert compute_ece(np.array([]), np.zeros((0, 3))) == (0.0, 0.0)


def test_measurement_noise_preserves_physical_bounds() -> None:
    X = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [5000.0, 5000.0, 100.0, 1.0, 100.0, 3.0],
    ])
    scales = np.array([4000.0, 10000.0, 50.0, 0.4, 40.0, 0.5])
    # 0% noise is exact identity
    assert np.array_equal(apply_measurement_noise(X, 0.0, scales, seed=42), X)
    # 20% noise clips strictly to physical bounds
    Xn = apply_measurement_noise(X, 0.20, scales, seed=42)
    assert np.all(Xn[:, 0] >= 0.0) and np.all(Xn[:, 1] >= 0.0) and np.all(Xn[:, 2] >= 0.0)
    assert np.all((Xn[:, 3] >= 0.0) & (Xn[:, 3] <= 1.0))
    assert np.all((Xn[:, 4] >= 0.0) & (Xn[:, 4] <= 100.0))
    assert np.all((Xn[:, 5] >= 0.0) & (Xn[:, 5] <= 3.0))


def test_missing_telemetry_isolated_and_contiguous_with_frozen_imputer() -> None:
    X = np.ones((100, 6))
    scns = np.repeat(["s0", "s1", "s2", "s3"], 25)
    assert apply_missing_telemetry(X, 0.0, "isolated")[1] == 0.0

    Xm_iso, rate_iso = apply_missing_telemetry(X, 0.20, "isolated", seed=99)
    assert 0.12 <= rate_iso <= 0.28 and np.isnan(Xm_iso).any()

    Xm_blk, rate_blk = apply_missing_telemetry(X, 0.20, "contiguous_outage", seed=99, scenarios=scns)
    assert 0.15 <= rate_blk <= 0.25 and np.isnan(Xm_blk).any()

    # Frozen training-fitted pipeline imputes missing validation values without error
    rng = np.random.default_rng(1)
    X_tr = rng.normal(size=(60, 6))
    y_tr = np.array(["low", "moderate", "high"] * 20)
    pipe = build_logistic_regression().fit(X_tr, y_tr)
    yp = pipe.predict(Xm_iso[:20])
    assert len(yp) == 20 and all(c in CLASS_ORDER for c in yp)


def test_delayed_telemetry_never_uses_future_or_other_scenarios() -> None:
    rows = []
    for s_idx, sid in enumerate(["sA", "sB"]):
        for t in range(5):
            r = {"scenario_id": sid, "prediction_time_s": float(t)}
            for j, c in enumerate(PRIMARY_FEATURES):
                r[c] = float(s_idx * 100 + t * 10 + j)
            rows.append(r)
    df = pd.DataFrame(rows)
    Xd, valid, _ = apply_delayed_telemetry(df, delay_windows=2)
    # 2 scenarios x 2 initial unavailable windows = 4 invalid, 6 valid
    assert int(valid.sum()) == 6
    assert int((~valid).sum()) == 4
    # Row t=2 of sA MUST equal row t=0 of sA (0.0)
    assert Xd[2, 0] == 0.0
    # Row t=2 of sB (index 7) MUST equal row t=0 of sB (100.0), never sA!
    assert Xd[7, 0] == 100.0


def test_grouped_bootstrap_ci_holm_and_pareto() -> None:
    rng = np.random.default_rng(42)
    y = np.array(["low", "moderate", "high"] * 40)
    pa = y.copy()
    pb = rng.choice(list(CLASS_ORDER), size=len(y))
    scns = np.repeat([f"s{i}" for i in range(12)], 10)
    res = paired_scenario_bootstrap_ci(y, pa, pb, scns, n_replicates=200, seed=42)
    assert res["n_scenarios"] == 12
    assert res["diff_a_minus_b"] > 0.3
    assert res["ci_95_low"] > 0.0
    assert holm_bonferroni([0.01, 0.04, 0.2]) == [0.03, 0.08, 0.2]

    df = pd.DataFrame([
        {"model": "mlp_32_16", "macro_f1": 0.90, "high_recall": 0.97, "noise10_macro_f1": 0.88, "log_loss": 0.22, "single_latency_median_ms": 1.0, "train_wall_s": 3.0, "peak_rss_mb": 220.0, "file_size_kb": 37.0},
        {"model": "svm_rbf", "macro_f1": 0.87, "high_recall": 0.96, "noise10_macro_f1": 0.85, "log_loss": None, "single_latency_median_ms": 1.0, "train_wall_s": 0.4, "peak_rss_mb": 215.0, "file_size_kb": 170.0},
    ])
    pdf = compute_classical_model_pareto(df)
    assert "is_pareto_optimal" in pdf.columns
    assert bool(pdf["is_pareto_optimal"].any())
    recs = build_recommendations(pdf)
    assert set(recs.keys()) == {
        "general_congestion_prediction",
        "kernel_counterpart_for_qsvm",
        "neural_counterpart_for_vqc",
        "low_overhead_controller_inference",
    }


def test_phase6c_outputs_reserved_hashes_cli_and_dashboard() -> None:
    # Verify reserved test hashes remain completely intact
    man_sub = json.loads((ROOT / "results" / "phase6" / "manifests" / "matched_subset_manifest.json").read_text(encoding="utf-8"))
    for name, info in man_sub["reserved_test_partitions"].items():
        actual = hashlib.sha256(Path(info["path"]).read_bytes()).hexdigest()
        assert actual == info["sha256"], f"Reserved partition modified: {name}"

    r = subprocess.run([sys.executable, "main.py", "validate", "--phase", "6c"], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr

    app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=25)
    app.run()
    assert not app.exception
    opts = app.sidebar.radio[0].options
    for p in (
        "Hyperparameter Optimisation Laboratory",
        "Default versus Tuned Models",
        "Matched Training-Size Explorer",
        "Feature Importance and Ablation",
        "Probability Calibration",
        "Robustness Analysis",
        "Classical Model Pareto Frontier",
        "Phase 6 Classical ML Laboratory",
        "Phase 5 ML Dataset Explorer",
        "Network Communication Lab",
    ):
        assert p in opts
        app.sidebar.radio[0].set_value(p).run()
        assert not app.exception
