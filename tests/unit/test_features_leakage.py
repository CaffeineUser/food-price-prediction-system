import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.feature_engineering import build_feature_frame
from tests.fixtures.synthetic import linear_trend

pytestmark = pytest.mark.leakage


def test_t01_known_feature_values_use_only_previous_observations():
    price = linear_trend(60)
    target_position = 40
    target_date = price.index[target_position]

    features = build_feature_frame(price)
    row = features.loc[target_date]

    assert row["lag_1"] == 39.0
    assert row["lag_7"] == 33.0
    assert row["lag_14"] == 26.0
    assert row["lag_30"] == 10.0
    assert row["rolling_mean_7"] == 36.0
    assert row["rolling_mean_14"] == 32.5
    assert row["rolling_std_7"] == pytest.approx(np.std(np.arange(33, 40), ddof=1))
    assert row["day_of_week"] == target_date.day_of_week
    assert row["month"] == target_date.month

    changed_target = price.copy(deep=True)
    changed_target.iloc[target_position] = 1_000_000_000.0
    changed_row = build_feature_frame(changed_target).loc[target_date]
    pd.testing.assert_series_equal(row, changed_row)


def test_t02_future_perturbation_does_not_change_features_at_cutoff():
    price = linear_trend(60)
    target_position = 40
    target_date = price.index[target_position]
    seed = load_config().ml["seed"]
    rng = np.random.default_rng(seed)

    perturbed = price.copy(deep=True)
    perturbed.iloc[target_position:] = rng.integers(
        1_000_000, 1_000_000_000, size=len(perturbed) - target_position
    )

    original_features = build_feature_frame(price).loc[target_date]
    perturbed_features = build_feature_frame(perturbed).loc[target_date]

    pd.testing.assert_series_equal(original_features, perturbed_features)
    assert price.iloc[target_position] == float(target_position)
