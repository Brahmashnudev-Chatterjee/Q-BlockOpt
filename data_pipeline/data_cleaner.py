"""Deterministic data cleaner removing duplicates and non-finite records."""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_dataset(df: pd.DataFrame, dedup_keys: list[str], numeric_cols: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Deduplicate by key columns and drop any rows with NaN/inf numeric entries."""
    initial = len(df)
    out = df.drop_duplicates(subset=[c for c in dedup_keys if c in df.columns], keep="first").copy()
    after_dedup = len(out)
    present_num = [c for c in numeric_cols if c in out.columns]
    if present_num:
        vals = out[present_num].to_numpy(dtype=float)
        valid_mask = np.isfinite(vals).all(axis=1)
        out = out.loc[valid_mask].reset_index(drop=True)
    return out, {
        "initial_rows": initial,
        "duplicates_removed": initial - after_dedup,
        "non_finite_removed": after_dedup - len(out),
        "cleaned_rows": len(out),
    }
