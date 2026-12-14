import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    FEATURE_NAMES,
    MAX_LOOKBACK,
    build_feature_frame,
    make_supervised,
)
from tests.fixtures.synthetic import controlled_gaps, linear_trend

pytestmark = pytest.mark.unit


def test_feature_catalog_and_max_lookback_are_fixed():
    assert FEATURE_NAMES == [
        "lag_1", "lag_7", "lag_14", "lag_30", "rolling_mean_7",
        "rolling_mean_14", "rolling_std_7", "day_of_week", "month",
    ]
    assert MAX_LOOKBACK == 30


def test_build_feature_frame_returns_catalog_for_full_index():
    price = linear_trend(35)
    before = price.copy(deep=True)

    features = build_feature_frame(price)

    assert features.index.equals(price.index)
    assert features.columns.tolist() == FEATURE_NAMES
    assert features.iloc[29].isna().any()
    assert features.iloc[30].notna().all()
    assert features.loc[price.index[30], "lag_1"] == 29.0
    assert features.loc[price.index[30], "lag_30"] == 0.0
    assert features.loc[price.index[30], "rolling_mean_7"] == 26.0
    assert features.loc[price.index[30], "rolling_mean_14"] == 22.5
    assert features.loc[price.index[30], "rolling_std_7"] == pytest.approx(np.std(np.arange(23, 30), ddof=1))
    assert features.loc[price.index[30], "day_of_week"] == price.index[30].day_of_week
    assert features.loc[price.index[30], "month"] == price.index[30].month
    pd.testing.assert_series_equal(price, before)


@pytest.mark.parametrize("target_mode,expected_target", [("level", 30.0), ("diff_lag1", 1.0)])
def test_make_supervised_supports_level_and_diff_lag1(target_mode, expected_target):
    price = linear_trend(35)
    before = price.copy(deep=True)

    supervised, dropped = make_supervised(price, target_mode)

    assert supervised.columns.tolist() == [*FEATURE_NAMES, "target"]
    assert supervised.index.equals(price.index[30:])
    assert supervised.notna().all().all()
    assert dropped == 30
    assert supervised.iloc[0]["target"] == expected_target
    pd.testing.assert_series_equal(price, before)


def test_make_supervised_drops_gaps_and_every_row_with_incomplete_features():
    price = controlled_gaps(45, missing_positions=(32,))
    features = build_feature_frame(price)
    expected_eligible = (features.notna().all(axis=1) & price.notna())

    supervised, dropped = make_supervised(price, "level")

    assert supervised.index.equals(price.index[expected_eligible])
    assert dropped == int((~expected_eligible).sum())
    assert supervised.notna().all().all()


@pytest.mark.parametrize(
    "index",
    [
        pd.date_range("2024-01-01", periods=3, freq="D")[::-1],
        pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-02"]),
        pd.DatetimeIndex(["2024-01-01", "2024-01-03"]),
        pd.Index(["2024-01-01", "2024-01-02"]),
    ],
)
def test_build_feature_frame_rejects_invalid_date_indexes(index):
    price = pd.Series(range(len(index)), index=index, dtype="float64")

    with pytest.raises(AssertionError):
        build_feature_frame(price)


def test_make_supervised_rejects_unknown_target_mode():
    with pytest.raises(ValueError, match="target_mode"):
        make_supervised(linear_trend(35), "log")
