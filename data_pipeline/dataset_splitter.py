"""Scenario-disjoint dataset splitter enforcing zero overlap across splits."""

from __future__ import annotations

from typing import Any

import pandas as pd


def split_by_column(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return dictionary mapping split name -> DataFrame subset."""
    return {str(name): grp.reset_index(drop=True) for name, grp in df.groupby("split", sort=True)}


def verify_disjoint_scenarios(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Verify no ``scenario_id`` appears in more than one split."""
    names = sorted(splits.keys())
    overlaps: dict[str, list[str]] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s1 = set(splits[names[i]]["scenario_id"].unique())
            s2 = set(splits[names[j]]["scenario_id"].unique())
            inter = sorted(s1 & s2)
            if inter:
                overlaps[f"{names[i]}__{names[j]}"] = inter
    return {
        "disjoint": len(overlaps) == 0,
        "split_counts": {k: int(len(v)) for k, v in splits.items()},
        "split_scenarios": {k: int(v["scenario_id"].nunique()) for k, v in splits.items()},
        "overlaps": overlaps,
    }
