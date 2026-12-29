"""Group-safe probability calibration utilities (for Phase 6C / optional SVM)."""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold


def build_group_safe_calibrator(
    base_estimator: object,
    groups: np.ndarray,
    y: np.ndarray,
    n_splits: int = 3,
    method: str = "sigmoid",
) -> CalibratedClassifierCV:
    """Wrap an estimator with StratifiedGroupKFold calibration (never non-grouped!)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    cv_splits = list(sgkf.split(np.zeros((len(y), 1)), y, groups))
    return CalibratedClassifierCV(estimator=base_estimator, method=method, cv=cv_splits)
