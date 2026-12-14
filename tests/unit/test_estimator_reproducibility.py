"""T2.11 — T11 deterministic Random Forest training with configured seed."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.estimators import make_estimator


pytestmark = pytest.mark.unit


def test_t11_random_forest_fit_is_reproducible_with_same_config_seed():
    cfg = load_config()
    feature_names = tuple(cfg.ml["features"])
    values = np.arange(35 * len(feature_names), dtype=float).reshape(35, len(feature_names))
    X = pd.DataFrame(values, columns=feature_names)
    y = X["lag_1"].to_numpy() * 0.25 + X["lag_7"].to_numpy() * 0.5
    first = make_estimator("RandomForest", {}, seed=int(cfg.ml["seed"]))
    second = make_estimator("RandomForest", {}, seed=int(cfg.ml["seed"]))

    first.fit(X, y)
    second.fit(X, y)

    np.testing.assert_array_equal(first.predict(X), second.predict(X))
