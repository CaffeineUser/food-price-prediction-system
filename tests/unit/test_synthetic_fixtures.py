import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from tests.fixtures.synthetic import (
    Lag1PlusOne,
    Lag7Value,
    NegativeOutput,
    controlled_gaps,
    linear_trend,
    random_walk,
)

pytestmark = pytest.mark.unit


def test_linear_trend_is_daily_y_equals_day_index():
    series = linear_trend(4)

    assert series.index.equals(pd.date_range("2020-01-01", periods=4, freq="D"))
    assert series.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_random_walk_is_repeatable_with_configured_seed():
    seed = load_config().ml["seed"]

    first = random_walk(20, seed=seed)
    second = random_walk(20, seed=seed)

    pd.testing.assert_series_equal(first, second)


def test_controlled_gaps_only_insert_nan_at_requested_positions():
    series = controlled_gaps(12, missing_positions=(2, 3, 9))

    assert np.flatnonzero(series.isna()).tolist() == [2, 3, 9]
    assert series.dropna().tolist() == [0.0, 1.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 11.0]


@pytest.mark.parametrize(
    "model,expected",
    [
        (Lag1PlusOne(), [11.0, 21.0]),
        (Lag7Value(), [7.0, 17.0]),
        (NegativeOutput(), [-1.0, -1.0]),
    ],
)
def test_dummy_predictors_match_their_documented_outputs(model, expected):
    features = pd.DataFrame({"lag_1": [10.0, 20.0], "lag_7": [7.0, 17.0]})

    np.testing.assert_array_equal(model.predict(features), expected)


def test_controlled_gaps_reject_out_of_range_position():
    with pytest.raises(ValueError, match="missing_positions"):
        controlled_gaps(3, missing_positions=(3,))
