"""Classical ML preprocessing fit STRICTLY on the training split (zero leakage)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class ClassicalPreprocessor:
    """Frozen StandardScaler fitted exclusively on training rows."""

    feature_cols: list[str]
    scaler: StandardScaler

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(df[self.feature_cols].to_numpy(dtype=float))

    def to_metadata(self) -> dict[str, Any]:
        return {
            "feature_cols": self.feature_cols,
            "mean": [round(float(x), 6) for x in self.scaler.mean_],  # type: ignore[union-attr]
            "scale": [round(float(x), 6) for x in self.scaler.scale_],  # type: ignore[union-attr]
        }


def fit_classical_preprocessor(train_df: pd.DataFrame, feature_cols: list[str]) -> ClassicalPreprocessor:
    """Fit ``StandardScaler`` strictly on ``train_df``."""
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols].to_numpy(dtype=float))
    return ClassicalPreprocessor(feature_cols=list(feature_cols), scaler=scaler)
