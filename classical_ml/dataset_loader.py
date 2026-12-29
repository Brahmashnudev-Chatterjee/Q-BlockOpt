"""Strict development-only dataset loader enforcing reserved-test isolation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PRIMARY_FEATURES: tuple[str, ...] = (
    "transaction_arrival_rate",
    "mempool_size",
    "network_latency_ms",
    "conflict_ratio",
    "cpu_utilisation",
    "bandwidth_utilisation",
)

CLASS_ORDER: tuple[str, ...] = ("low", "moderate", "high")
ALLOWED_DEV_SPLITS: frozenset[str] = frozenset({"train", "val"})
RESERVED_SPLITS: frozenset[str] = frozenset({"test", "ood_test", "ood_multiclass"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_development_data(
    csv_path: Path | None = None,
    feature_cols: tuple[str, ...] | list[str] = PRIMARY_FEATURES,
    target_col: str = "future_congestion_level",
    allowed_splits: frozenset[str] | set[str] = ALLOWED_DEV_SPLITS,
) -> dict[str, Any]:
    """Load ONLY raw causal TRAIN and VAL observations (never reserved test partitions!).

    Raises ``PermissionError`` if any reserved split is requested.
    """
    requested = set(allowed_splits)
    forbidden = requested & RESERVED_SPLITS
    if forbidden:
        raise PermissionError(
            f"Phase 6B strictly forbids accessing reserved test partitions: {sorted(forbidden)}"
        )

    src = Path(csv_path) if csv_path is not None else PROJECT_ROOT / "datasets" / "processed" / "phase5" / "congestion_dataset.csv"
    df = pd.read_csv(src)

    # Filter strictly to allowed development partitions (train & val ONLY)
    dev_df = df[df["split"].isin(requested)].copy().reset_index(drop=True)
    feat_list = list(feature_cols)
    missing = [c for c in feat_list + [target_col, "scenario_id", "window_id"] if c not in dev_df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    train_df = dev_df[dev_df["split"] == "train"].copy().reset_index(drop=True)
    val_df = dev_df[dev_df["split"] == "val"].copy().reset_index(drop=True)

    # Double-check zero scenario overlap between train and val
    overlap = set(train_df["scenario_id"].unique()) & set(val_df["scenario_id"].unique())
    if overlap:
        raise ValueError(f"Train/val scenario overlap detected: {sorted(overlap)}")

    for part in (train_df, val_df):
        part["observation_id"] = part["scenario_id"].astype(str) + "_w" + part["window_id"].astype(str)

    return {
        "source_path": str(src),
        "source_sha256": sha256_file(src),
        "feature_cols": feat_list,
        "target_col": target_col,
        "class_order": list(CLASS_ORDER),
        "train_df": train_df,
        "val_df": val_df,
        "X_train": train_df[feat_list].to_numpy(dtype=float),
        "y_train": train_df[target_col].to_numpy(dtype=str),
        "groups_train": train_df["scenario_id"].to_numpy(dtype=str),
        "X_val": val_df[feat_list].to_numpy(dtype=float),
        "y_val": val_df[target_col].to_numpy(dtype=str),
        "groups_val": val_df["scenario_id"].to_numpy(dtype=str),
    }
