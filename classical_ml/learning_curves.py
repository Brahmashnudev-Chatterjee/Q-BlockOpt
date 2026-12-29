"""Grouped learning curve utilities over scenario-disjoint training folds."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score


def compute_grouped_learning_curve(
    pipeline_proto: object,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    fractions: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate macro F1 on fixed validation split as training scenario count grows."""
    rng = np.random.default_rng(random_state)
    uniq_groups = np.unique(groups_train)
    rng.shuffle(uniq_groups)
    rows: list[dict[str, Any]] = []
    for frac in fractions:
        k = max(3, int(round(len(uniq_groups) * frac)))
        chosen = set(uniq_groups[:k].tolist())
        mask = np.isin(groups_train, list(chosen))
        pipe = clone(pipeline_proto)
        pipe.fit(X_train[mask], y_train[mask])
        yp = pipe.predict(X_val)
        rows.append({
            "fraction": float(frac),
            "n_scenarios": k,
            "n_train_rows": int(mask.sum()),
            "val_macro_f1": round(float(f1_score(y_val, yp, average="macro", zero_division=0)), 6),
        })
    return rows
