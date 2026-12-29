"""Tests for train-only classical StandardScaler preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_pipeline.preprocessing import fit_classical_preprocessor


def test_classical_preprocessor_fits_strictly_on_train() -> None:
    train_df = pd.DataFrame({"f1": [10.0, 20.0, 30.0], "f2": [1.0, 2.0, 3.0]})
    test_df = pd.DataFrame({"f1": [1000.0], "f2": [100.0]})
    prep = fit_classical_preprocessor(train_df, ["f1", "f2"])
    x_tr = prep.transform(train_df)
    assert np.allclose(x_tr.mean(axis=0), [0.0, 0.0], atol=1e-9)
    assert np.allclose(x_tr.std(axis=0), [1.0, 1.0], atol=1e-9)
    # Test extreme must NOT affect fitted mean
    meta = prep.to_metadata()
    assert meta["mean"] == [20.0, 2.0]
    x_te = prep.transform(test_df)
    assert x_te[0, 0] > 50.0
