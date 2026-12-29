"""Six-qubit angle-encoding quantum preprocessing (fit STRICTLY on TRAIN split)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from data_pipeline.schema import PRIMARY_QML_FEATURES


@dataclass
class QuantumAnglePreprocessor:
    """Maps the 6 primary blockchain features cleanly into ``[0, pi]`` for RY angle encoding."""

    feature_cols: list[str]
    data_min: np.ndarray
    data_max: np.ndarray
    angle_low: float = 0.0
    angle_high: float = float(np.pi)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.feature_cols].to_numpy(dtype=float)
        span = np.maximum(1e-9, self.data_max - self.data_min)
        scaled = (x - self.data_min) / span
        # Clip OOD test extremes gracefully into [0, 1] before angle mapping
        clipped = np.clip(scaled, 0.0, 1.0)
        return self.angle_low + clipped * (self.angle_high - self.angle_low)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "n_qubits": len(self.feature_cols),
            "encoding": "AngleEmbedding(rotation='Y')",
            "feature_cols": self.feature_cols,
            "data_min": [round(float(x), 6) for x in self.data_min],
            "data_max": [round(float(x), 6) for x in self.data_max],
            "angle_range": [self.angle_low, round(self.angle_high, 6)],
        }


def fit_quantum_preprocessor(
    train_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
) -> QuantumAnglePreprocessor:
    """Fit robust percentile bounds strictly on ``train_df`` for angle encoding."""
    cols = list(feature_cols or PRIMARY_QML_FEATURES)
    x = train_df[cols].to_numpy(dtype=float)
    d_min = np.percentile(x, low_pct, axis=0)
    d_max = np.percentile(x, high_pct, axis=0)
    return QuantumAnglePreprocessor(feature_cols=cols, data_min=d_min, data_max=d_max)
