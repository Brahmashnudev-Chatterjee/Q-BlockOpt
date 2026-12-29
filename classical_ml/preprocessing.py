"""Fold-safe scikit-learn preprocessing builders (imputation + optional scaling)."""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocessor(scale: bool = True) -> Pipeline:
    """Build a training-fitted preprocessor suitable for insertion inside a CV Pipeline."""
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def wrap_in_pipeline(estimator: object, scale: bool = True) -> Pipeline:
    """Wrap an estimator with fold-safe preprocessing."""
    return Pipeline([
        ("preprocess", build_preprocessor(scale=scale)),
        ("model", estimator),
    ])
