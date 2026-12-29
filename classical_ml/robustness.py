"""Robustness perturbations: physical-scale measurement noise, missing & delayed telemetry."""

from __future__ import annotations

import numpy as np
import pandas as pd

from classical_ml.dataset_loader import PRIMARY_FEATURES

# Physically meaningful feature bounds (nonnegative, conflict in [0,1], CPU in [0,100], BW util in [0,3])
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "transaction_arrival_rate": (0.0, 1e6),
    "mempool_size": (0.0, 2e6),
    "network_latency_ms": (0.0, 5e4),
    "conflict_ratio": (0.0, 1.0),
    "cpu_utilisation": (0.0, 100.0),
    "bandwidth_utilisation": (0.0, 3.0),
}


def apply_measurement_noise(
    X: np.ndarray,
    noise_level: float,
    feature_scales: np.ndarray,
    seed: int = 4201,
    feature_names: tuple[str, ...] = PRIMARY_FEATURES,
) -> np.ndarray:
    """Add reproducible Gaussian noise scaled to training feature stds & clip to physical bounds."""
    out = np.asarray(X, dtype=float).copy()
    if noise_level <= 0.0:
        return out
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_level, size=out.shape) * feature_scales[None, :]
    out = out + noise
    for j, col in enumerate(feature_names):
        lo, hi = FEATURE_BOUNDS[col]
        out[:, j] = np.clip(out[:, j], lo, hi)
    return out


def apply_missing_telemetry(
    X: np.ndarray,
    missing_rate: float,
    pattern: str = "isolated",
    seed: int = 4201,
    scenarios: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Inject NaNs using isolated random drops or contiguous multi-window telemetry outages.

    Does NOT impute — downstream scikit-learn Pipeline's training-fitted SimpleImputer handles NaNs!
    """
    out = np.asarray(X, dtype=float).copy()
    if missing_rate <= 0.0:
        return out, 0.0
    rng = np.random.default_rng(seed)
    n_rows, n_cols = out.shape

    if pattern == "isolated":
        mask = rng.random((n_rows, n_cols)) < missing_rate
        out[mask] = np.nan
    elif pattern == "contiguous_outage":
        # Drop contiguous 5-window telemetry blocks (all sensors down together or single sensor blocks)
        block_len = 5
        if scenarios is None:
            idx_groups = [np.arange(n_rows)]
        else:
            idx_groups = [np.where(scenarios == s)[0] for s in np.unique(scenarios)]
        target_cells = int(round(n_rows * n_cols * missing_rate))
        dropped = 0
        attempts = 0
        while dropped < target_cells and attempts < n_rows * 4:
            attempts += 1
            grp = idx_groups[int(rng.integers(0, len(idx_groups)))]
            if len(grp) < 2:
                continue
            start = int(rng.integers(0, len(grp)))
            span = grp[start : min(len(grp), start + block_len)]
            col = int(rng.integers(0, n_cols))
            new_nans = int(np.sum(~np.isnan(out[span, col])))
            if new_nans > 0:
                out[span, col] = np.nan
                dropped += new_nans
    else:
        raise ValueError(f"Unsupported missing pattern: {pattern!r}")

    actual_rate = float(np.isnan(out).mean())
    return out, round(actual_rate, 5)


def apply_delayed_telemetry(
    df: pd.DataFrame,
    delay_windows: int,
    feature_cols: tuple[str, ...] | list[str] = PRIMARY_FEATURES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift input features backward by ``delay_windows`` strictly WITHIN each scenario.

    Returns ``(X_delayed, valid_mask, scenario_ids)``. Never substitutes future values!
    Rows lacking sufficient prior history have ``valid_mask[i] == False``.
    """
    feat_list = list(feature_cols)
    X_out = np.full((len(df), len(feat_list)), np.nan, dtype=float)
    valid = np.zeros(len(df), dtype=bool)
    scn_arr = df["scenario_id"].to_numpy(dtype=str)

    if delay_windows == 0:
        return df[feat_list].to_numpy(dtype=float), np.ones(len(df), dtype=bool), scn_arr

    for _, grp in df.groupby("scenario_id", sort=False):
        ordered = grp.sort_values("prediction_time_s")
        idx = ordered.index.to_numpy()
        vals = ordered[feat_list].to_numpy(dtype=float)
        if len(vals) > delay_windows:
            X_out[idx[delay_windows:]] = vals[:-delay_windows]
            valid[idx[delay_windows:]] = True
    return X_out, valid, scn_arr
