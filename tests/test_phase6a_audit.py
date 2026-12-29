"""Verification tests for Q-BlockOpt Phase 6A Dataset Audit & Methodological Corrections."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.schema import PRIMARY_QML_FEATURES

ROOT = Path(__file__).resolve().parent.parent
P5_SPLITS = ROOT / "results" / "phase5" / "splits"
P5_V2 = ROOT / "results" / "phase5" / "v2_corrected"
P6_AUDIT = ROOT / "results" / "phase6" / "audit"
P6_MAN = ROOT / "results" / "phase6" / "manifests"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_phase6a_required_outputs_and_no_ml_training() -> None:
    for p in (
        ROOT / "results" / "phase5" / "reports" / "methodology_addendum_v2.md",
        P6_AUDIT / "dataset_audit.json",
        P6_AUDIT / "surrogate_validation.csv",
        P6_AUDIT / "label_sensitivity.csv",
        P6_AUDIT / "pareto_validation.csv",
        P6_AUDIT / "leakage_report.json",
        P6_MAN / "matched_subset_manifest.json",
    ):
        assert p.exists(), f"Missing required Phase 6A output: {p}"

    audit = json.loads((P6_AUDIT / "dataset_audit.json").read_text(encoding="utf-8"))
    assert audit["ml_training_performed"] is False
    assert audit["registry_verification"]["all_verified"] is True
    assert audit["counts"] == {"congestion_rows": 10980, "action_outcome_rows": 30240, "scenarios": 180}
    assert audit["counterfactual_audit"]["all_pre_action_states_equivalent"] is True
    assert audit["counterfactual_audit"]["contains_executed_ledger_state_root"] is False
    assert audit["pareto_audit"]["exact_match"] is True
    assert audit["pareto_audit"]["recomputed_pareto_count"] == 15153
    assert "targeted rerun evidence" in audit["phase3_evidence_note"].lower()


def test_six_feature_alignment_and_18_feature_preserved() -> None:
    meta = json.loads((P5_V2 / "six_feature" / "six_feature_metadata.json").read_text(encoding="utf-8"))
    assert meta["feature_order"] == list(PRIMARY_QML_FEATURES)
    for sp in ("pilot", "train", "val", "test", "ood_test"):
        xc18 = np.load(P5_SPLITS / f"X_classical_{sp}.npy")
        xq_orig = np.load(P5_SPLITS / f"X_quantum_{sp}.npy")
        xc6 = np.load(P5_V2 / "six_feature" / f"X_classical6_{sp}.npy")
        xq6 = np.load(P5_V2 / "six_feature" / f"X_quantum6_{sp}.npy")
        yq = np.load(P5_V2 / "six_feature" / f"y_quantile_{sp}.npy", allow_pickle=True)
        ids = np.load(P5_V2 / "six_feature" / f"observation_ids_{sp}.npy", allow_pickle=True)
        assert xc18.shape[1] == 18
        assert xc6.shape == (len(ids), 6)
        assert xq6.shape == (len(ids), 6)
        assert len(yq) == len(ids)
        assert np.allclose(xq6, xq_orig, atol=1e-6)
        assert xq6.min() >= 0.0 and xq6.max() <= np.pi + 1e-6


def test_operational_labels_and_multiclass_ood() -> None:
    op_meta = json.loads((P5_V2 / "operational_labels" / "operational_label_metadata.json").read_text(encoding="utf-8"))
    assert op_meta["calibration_split"] == "pilot_only"
    assert op_meta["thresholds"]["balanced_forced"] is False
    for sp in ("pilot", "train", "val", "test", "ood_test"):
        y_op = np.load(P5_V2 / "operational_labels" / f"y_operational_{sp}.npy", allow_pickle=True)
        y_q = np.load(P5_V2 / "six_feature" / f"y_quantile_{sp}.npy", allow_pickle=True)
        assert len(y_op) == len(y_q)

    # Original extreme OOD preserved; new multi-class OOD covers all 3 classes
    ood_ext = pd.read_csv(P5_SPLITS / "congestion_ood_test.csv")
    assert len(ood_ext) == 610
    assert set(ood_ext["future_congestion_level"].unique()) == {"high"}

    ood_man = json.loads((P5_V2 / "ood_multiclass" / "ood_multiclass_manifest.json").read_text(encoding="utf-8"))
    assert ood_man["scenario_count"] == 24
    assert ood_man["row_count"] == 1464
    assert set(ood_man["quantile_class_distribution"].keys()) == {"low", "moderate", "high"}
    assert set(ood_man["operational_class_distribution"].keys()) == {"low", "moderate", "high"}
    assert _sha256_file(P5_V2 / "ood_multiclass" / "ood_multiclass_dataset.csv") == ood_man["dataset_sha256"]


def test_nested_subsets_strictly_nested_and_hashes_match() -> None:
    man = json.loads((P6_MAN / "matched_subset_manifest.json").read_text(encoding="utf-8"))
    assert man["nesting_verified"] is True
    prev: set[str] = set()
    for name in ("train_250", "train_500", "train_1000", "train_2000"):
        info = man["subsets"][name]
        p = Path(info["file_path"])
        assert _sha256_file(p) == info["file_sha256"]
        ids = pd.read_csv(p)["observation_id"].tolist()
        assert len(ids) == info["rows"]
        cur = set(ids)
        assert prev.issubset(cur)
        assert info["unique_scenarios"] == 112
        prev = cur
    for rname, rinfo in man["reserved_test_partitions"].items():
        assert rinfo["status"] == "RESERVED_DO_NOT_USE_FOR_MODEL_SELECTION"
        assert _sha256_file(Path(rinfo["path"])) == rinfo["sha256"], f"Reserved hash mismatch for {rname}"


def test_leakage_report_honestly_documents_pilot_seed_overlap() -> None:
    leak = json.loads((P6_AUDIT / "leakage_report.json").read_text(encoding="utf-8"))
    assert leak["timestamps_strictly_causal"] is True
    assert all(v == 0 for v in leak["run_id_overlaps"].values())
    assert all(v == 0 for v in leak["observation_id_overlaps"].values())
    assert all(v == 0 for v in leak["counterfactual_state_overlaps"].values())
    # Main ML splits have ZERO seed overlap
    for pair in ("train__val", "test__train", "test__val", "ood_test__train", "ood_test__val", "ood_test__test"):
        assert leak["seed_stream_overlaps"][pair] == 0
    # Transparently recorded pilot__train numerical overlap
    assert leak["seed_stream_overlaps"]["pilot__train"] == 16


def test_surrogate_validation_and_figures() -> None:
    audit = json.loads((P6_AUDIT / "dataset_audit.json").read_text(encoding="utf-8"))
    sv = audit["surrogate_validation"]
    assert sv["all_real_runs_integrity_ok"] is True
    assert sv["all_real_runs_supply_conserved"] is True
    assert sv["v2_holdout_metrics"]["traffic_per_unit"]["mape_pct"] < sv["baseline_metrics"]["holdout"]["traffic_per_unit"]["mape_pct"]
    assert sv["v2_holdout_metrics"]["prop_ms"]["mape_pct"] < sv["baseline_metrics"]["holdout"]["prop_ms"]["mape_pct"]

    for stem in (
        "fig11_quantile_vs_operational_labels",
        "fig12_ood_extreme_vs_multiclass",
        "fig13_surrogate_vs_actual_validation",
        "fig14_pareto_frontier_audit",
        "fig15_nested_subset_balance",
    ):
        assert (P5_V2 / "figures" / f"{stem}.png").exists()
        assert (P5_V2 / "figures" / f"{stem}.pdf").exists()
