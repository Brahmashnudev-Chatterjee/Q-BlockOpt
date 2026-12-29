"""Reference baseline predictors: Majority DummyClassifier & Causal Persistence."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from classical_ml.dataset_loader import CLASS_ORDER


def build_majority_baseline() -> DummyClassifier:
    """Majority-class baseline classifier (uses sklearn DummyClassifier)."""
    return DummyClassifier(strategy="most_frequent")


class CausalPersistencePredictor:
    """Strictly causal persistence baseline using ONLY congestion observable by prediction_time_s.

    Never reads any row's ``future_congestion_level`` until that prior row's
    FULL target horizon (``target_horizon_end_s``) has elapsed at or before the
    current row's ``prediction_time_s``!

    For the first observation(s) in each scenario where no prior target horizon
    has yet completed, predicts the training-split majority class (fallback).
    """

    def __init__(self, classes: tuple[str, ...] = CLASS_ORDER) -> None:
        self.classes_ = np.array(list(classes), dtype=object)
        self.fallback_class_: str = "low"

    def fit(self, y_train: np.ndarray) -> "CausalPersistencePredictor":
        vals, counts = np.unique(y_train, return_counts=True)
        self.fallback_class_ = str(vals[int(np.argmax(counts))])
        return self

    def predict_df(self, df: pd.DataFrame, target_col: str = "future_congestion_level") -> tuple[np.ndarray, dict[str, int]]:
        """Predict strictly causally across scenarios sorted by timestamp."""
        preds = np.full(len(df), self.fallback_class_, dtype=object)
        fallback_count = 0
        causal_reused_count = 0

        for _, grp in df.groupby("scenario_id", sort=False):
            ordered = grp.sort_values("prediction_time_s")
            indices = ordered.index.to_numpy()
            pred_times = ordered["prediction_time_s"].to_numpy(dtype=float)
            h_ends = ordered["target_horizon_end_s"].to_numpy(dtype=float)
            labels = ordered[target_col].to_numpy(dtype=str)

            last_completed_idx = -1
            for local_i, orig_idx in enumerate(indices):
                cur_t = pred_times[local_i]
                # Advance pointer ONLY while earlier rows' target_horizon_end_s <= cur_t
                while last_completed_idx + 1 < local_i and h_ends[last_completed_idx + 1] <= cur_t + 1e-9:
                    last_completed_idx += 1
                if last_completed_idx >= 0:
                    preds[orig_idx] = labels[last_completed_idx]
                    causal_reused_count += 1
                else:
                    preds[orig_idx] = self.fallback_class_
                    fallback_count += 1

        return preds.astype(str), {
            "causal_reused_predictions": causal_reused_count,
            "fallback_first_window_predictions": fallback_count,
        }
