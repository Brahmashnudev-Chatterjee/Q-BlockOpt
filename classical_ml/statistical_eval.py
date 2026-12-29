"""Scenario-grouped paired bootstrap confidence intervals and Holm-Bonferroni correction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def paired_scenario_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    scenarios: np.ndarray,
    n_replicates: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute grouped bootstrap 95% CI for ``macro_f1(A) - macro_f1(B)`` resampling SCENARIOS."""
    rng = np.random.default_rng(seed)
    uniq_scn = np.unique(scenarios)
    n_scn = len(uniq_scn)
    scn_to_idx = {s: np.where(scenarios == s)[0] for s in uniq_scn}

    obs_a = float(f1_score(y_true, pred_a, average="macro", zero_division=0))
    obs_b = float(f1_score(y_true, pred_b, average="macro", zero_division=0))
    obs_diff = obs_a - obs_b

    # Per-scenario differences for paired effect size (Cohen's d)
    scn_diffs = np.array([
        float(f1_score(y_true[scn_to_idx[s]], pred_a[scn_to_idx[s]], average="macro", zero_division=0))
        - float(f1_score(y_true[scn_to_idx[s]], pred_b[scn_to_idx[s]], average="macro", zero_division=0))
        for s in uniq_scn
    ], dtype=float)
    cohen_d = float(scn_diffs.mean() / max(1e-12, scn_diffs.std(ddof=1))) if n_scn > 1 else 0.0

    # Cluster bootstrap over scenario IDs
    diffs = np.empty(n_replicates, dtype=float)
    for r in range(n_replicates):
        sampled = rng.choice(uniq_scn, size=n_scn, replace=True)
        idx = np.concatenate([scn_to_idx[s] for s in sampled])
        fa = float(f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0))
        fb = float(f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0))
        diffs[r] = fa - fb

    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # Two-sided bootstrap p-value around 0
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "n_scenarios": int(n_scn),
        "n_replicates": int(n_replicates),
        "macro_f1_a": round(obs_a, 6),
        "macro_f1_b": round(obs_b, 6),
        "diff_a_minus_b": round(obs_diff, 6),
        "ci_95_low": round(lo, 6),
        "ci_95_high": round(hi, 6),
        "cohen_d_scenario": round(cohen_d, 4),
        "p_value_bootstrap": round(p_two, 5),
        "includes_zero": bool(lo <= 0.0 <= hi),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiple-comparison adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [round(float(x), 5) for x in adj]
