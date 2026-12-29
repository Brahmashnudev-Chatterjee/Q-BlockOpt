"""Non-dominated Pareto frontier calculation for multi-objective evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_pareto_mask(
    df: pd.DataFrame,
    maximize_cols: list[str],
    minimize_cols: list[str],
) -> np.ndarray:
    """Return boolean array marking Pareto-optimal (non-dominated) rows."""
    n = len(df)
    if n == 0:
        return np.array([], dtype=bool)
    mask = np.ones(n, dtype=bool)
    vmax = df[maximize_cols].to_numpy(dtype=float) if maximize_cols else np.zeros((n, 0))
    vmin = df[minimize_cols].to_numpy(dtype=float) if minimize_cols else np.zeros((n, 0))

    for i in range(n):
        if not mask[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            ge_max = bool(np.all(vmax[j] >= vmax[i]))
            le_min = bool(np.all(vmin[j] <= vmin[i]))
            strict = bool(np.any(vmax[j] > vmax[i]) or np.any(vmin[j] < vmin[i]))
            if ge_max and le_min and strict:
                mask[i] = False
                break
    return mask
