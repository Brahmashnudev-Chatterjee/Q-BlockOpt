"""Tests for 6-qubit quantum angle-encoding preprocessing into [0, pi]."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_pipeline.quantum_preprocessing import fit_quantum_preprocessor
from data_pipeline.schema import PRIMARY_QML_FEATURES


def test_quantum_preprocessor_maps_and_clips_to_pi_range() -> None:
    rng = np.random.default_rng(123)
    train_df = pd.DataFrame({col: rng.uniform(0.0, 100.0, 200) for col in PRIMARY_QML_FEATURES})
    ood_df = pd.DataFrame({col: [-500.0, 50.0, 5000.0] for col in PRIMARY_QML_FEATURES})

    qprep = fit_quantum_preprocessor(train_df)
    x_tr = qprep.transform(train_df)
    x_ood = qprep.transform(ood_df)

    assert x_tr.shape == (200, 6)
    assert x_tr.min() >= 0.0 and x_tr.max() <= np.pi + 1e-9
    assert np.allclose(x_ood[0], 0.0)
    assert np.allclose(x_ood[2], np.pi)

    meta = qprep.to_metadata()
    assert meta["n_qubits"] == 6
    assert "AngleEmbedding" in meta["encoding"]
