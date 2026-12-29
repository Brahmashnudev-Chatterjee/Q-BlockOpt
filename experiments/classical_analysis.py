"""Phase 6B Classical ML Development Report Generator (no test-set access)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_phase6b_report() -> Path:
    r6 = PROJECT_ROOT / "results" / "phase6"
    agg = r6 / "aggregated"
    aud = r6 / "audit"

    comp = pd.read_csv(agg / "model_comparison.csv")
    cv = pd.read_csv(r6 / "raw" / "grouped_cv_results.csv")
    conv = json.loads((agg / "convergence_warnings.json").read_text(encoding="utf-8"))
    cp_stats = json.loads((agg / "causal_persistence_stats.json").read_text(encoding="utf-8"))
    seed_aud = json.loads((aud / "seed_independence_audit.json").read_text(encoding="utf-8"))
    sur_lin = json.loads((aud / "surrogate_dataset_lineage.json").read_text(encoding="utf-8"))
    sys_info = json.loads((r6 / "system_information.json").read_text(encoding="utf-8"))

    cv_sum = (
        cv.groupby("model", as_index=False)["macro_f1"]
        .agg(cv_mean="mean", cv_std="std")
        .sort_values("cv_mean", ascending=False)
    )

    lines = [
        "# Q-BlockOpt — Phase 6B Report: Classical Machine Learning Development",
        "",
        f"**Generated UTC:** `{datetime.now(timezone.utc).isoformat()}`  ",
        "> **Scope:** Development & Validation ONLY (`train=6,832`, `val=1,464`).  ",
        "> **Reserved Test Partitions (`test`, `ood_test`, `ood_multiclass`):** UNTOUCHED.  ",
        "> **Quantum Models Trained:** NONE (`0`).",
        "",
        "## 1. Pre-Training Corrections Summary",
        "",
        f"- Pilot/train integer seed overlap investigated: `{seed_aud['original_pilot_train_seed_overlap_count']}` raw seed values (`{seed_aud['identical_arrival_trace_fingerprints']}` identical arrival traces).",
        f"- Remediated via independent `pilot_v2_indep` (`20000+` namespace, `0` overlaps with all existing splits, `610` rows) in `results/phase5/v2_corrected/pilot_v2_indep/`.",
        f"- Surrogate recalibration propagated using **exact unrounded dev multipliers** (`tps_scale={sur_lin['exact_unrounded_dev_multipliers']['tps_scale']:.6f}`, `prop_scale={sur_lin['exact_unrounded_dev_multipliers']['prop_scale']:.6f}`, `traffic_scale={sur_lin['exact_unrounded_dev_multipliers']['traffic_scale']:.6f}`) into versioned `results/phase5/v2_corrected/surrogate_calibrated/action_outcome_dataset_v2.csv` (original Dataset B preserved untouched).",
        f"- Reserved test partition hashes untouched: `{sur_lin['reserved_test_partitions_verified_untouched']}`.",
        "",
        "## 2. Validation Results — All 8 Predictors (Development / Validation Split)",
        "",
        "| Model | Accuracy | Balanced Acc | Macro F1 | High Recall | MCC | ROC-AUC | Log Loss | Train (s) | Single Inf Med (ms) | Size (KB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in comp.iterrows():
        auc_s = f"{r['roc_auc_ovr_macro']:.4f}" if pd.notna(r.get("roc_auc_ovr_macro")) else "null"
        ll_s = f"{r['log_loss']:.4f}" if pd.notna(r.get("log_loss")) else "null"
        tr_s = f"{r['train_wall_s']:.3f}" if pd.notna(r.get("train_wall_s")) else "—"
        inf_s = f"{r['single_latency_median_ms']:.4f}" if pd.notna(r.get("single_latency_median_ms")) else "—"
        sz_s = f"{r['file_size_kb']:.1f}" if pd.notna(r.get("file_size_kb")) else "—"
        lines.append(
            f"| `{r['model']}` | {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | **{r['macro_f1']:.4f}** | "
            f"{r['high_recall']:.4f} | {r['mcc']:.4f} | {auc_s} | {ll_s} | {tr_s} | {inf_s} | {sz_s} |"
        )

    lines.extend([
        "",
        "## 3. 5-Fold StratifiedGroupKFold CV Summary (Scenario-Disjoint Folds)",
        "",
        "| Model | Mean Macro F1 | Std |",
        "| :--- | ---: | ---: |",
    ])
    for _, r in cv_sum.iterrows():
        lines.append(f"| `{r['model']}` | {r['cv_mean']:.4f} | {r['cv_std']:.4f} |")

    lines.extend([
        "",
        "## 4. Causal Persistence & Convergence Notes",
        f"- Causal persistence stats (val): `{cp_stats}` (first window(s) per scenario fall back to train majority class until prior target horizon completes).",
        f"- Convergence / runtime warnings by model: `{ {k: len(v) for k, v in conv.items()} }`.",
        f"- Hardware/Software: `{sys_info['os']}`, `Python {sys_info['python_version']}`, `scikit-learn {sys_info['sklearn_version']}`, `{sys_info['cpu_physical_cores']}C/{sys_info['cpu_logical_threads']}T`, `{sys_info['total_ram_gb']} GB RAM`.",
    ])

    out_path = r6 / "reports" / "phase6b_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
