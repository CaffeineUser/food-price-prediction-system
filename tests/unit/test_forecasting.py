"""T2.6 — behavioral and leakage checks for recursive forecasting."""
import pandas as pd
import pytest

from src.errors import ForecastGuardError, FeatureUnavailableError, InsufficientHistoryError
from src.config import load_config
from src.feature_engineering import FEATURE_NAMES, build_feature_frame
from src.forecasting import recursive_forecast as _recursive_forecast
from src.schemas import ForecastSpec
from tests.fixtures.synthetic import Lag1PlusOne, Lag7Value, NegativeOutput, linear_trend


pytestmark = [pytest.mark.unit, pytest.mark.leakage]
_CFG = load_config()


def recursive_forecast(*args, **kwargs):
    return _recursive_forecast(*args, cfg=_CFG, **kwargs)


def spec(estimator, mode="level"):
    return ForecastSpec("synthetic", estimator, tuple(FEATURE_NAMES), mode, "unit", "dummy", "test-v1", None, None)


def test_t03_future_actuals_are_masked_before_forecast():
    full = linear_trend(70)
    origin = full.index[49]
    changed = full.copy()
    changed.loc[origin + pd.Timedelta(days=1):] = 1_000_000
    # Jalur evaluasi wajib hanya memberi aktual sampai origin kepada forecasting.
    original_result = recursive_forecast(full.loc[:origin].copy(), spec(Lag1PlusOne()))
    changed_result = recursive_forecast(changed.loc[:origin].copy(), spec(Lag1PlusOne()))
    assert original_result == changed_result


def test_t04_inference_feature_rows_match_shared_feature_builder():
    class RecordingPredictor:
        def __init__(self):
            self.rows = []

        def predict(self, X):
            self.rows.append(X.iloc[0].copy())
            return X["lag_1"].to_numpy()

    prices = linear_trend(50) + 100
    model = RecordingPredictor()
    recursive_forecast(prices, spec(model), horizon=7)
    expected_history = prices.copy()
    for row in model.rows:
        next_date = expected_history.index[-1] + pd.Timedelta(days=1)
        expected_history.loc[next_date] = float("nan")
        expected = build_feature_frame(expected_history).iloc[-1]
        pd.testing.assert_series_equal(row, expected.loc[list(FEATURE_NAMES)], check_names=False)
        expected_history.loc[next_date] = expected["lag_1"]


def test_t05_lookback_truncation_matches_full_history():
    prices = linear_trend(100) + 100
    short = prices.iloc[-45:]
    assert recursive_forecast(prices, spec(Lag1PlusOne())) == recursive_forecast(short, spec(Lag1PlusOne()))


def test_t06_lag1_plus_one_accumulates_seven_days():
    result = recursive_forecast(linear_trend(40) + 100, spec(Lag1PlusOne()))
    assert result.values == tuple(float(value) for value in range(140, 147))


def test_t06_rolling_mean_7_matches_independent_recursive_calculation():
    class RollingMeanPredictor:
        def predict(self, X):
            return X["rolling_mean_7"].to_numpy()

    prices = linear_trend(40) + 100
    simulated = list(prices.to_numpy(dtype=float))
    expected = []
    for _ in range(7):
        prediction = sum(simulated[-7:]) / 7
        expected.append(prediction)
        simulated.append(prediction)
    result = recursive_forecast(prices, spec(RollingMeanPredictor()))
    assert result.values == pytest.approx(expected)


def test_t06_diff_lag1_constant_delta_accumulates_from_last_price():
    class ConstantDelta:
        def predict(self, X):
            return [1.0]

    prices = linear_trend(40) + 100
    result = recursive_forecast(prices, spec(ConstantDelta(), mode="diff_lag1"))
    assert result.values == tuple(float(value) for value in range(140, 147))


def test_t06_lag7_uses_actual_values_within_supported_horizon():
    prices = linear_trend(40) + 100
    result = recursive_forecast(prices, spec(Lag7Value()))
    expected = tuple(float(value) for value in range(133, 140))
    assert result.values == expected


def test_t06_horizon_one_matches_first_value_of_horizon_seven():
    prices = linear_trend(40) + 100
    one = recursive_forecast(prices, spec(Lag1PlusOne()), horizon=1)
    seven = recursive_forecast(prices, spec(Lag1PlusOne()), horizon=7)
    assert one.values == seven.values[:1]


@pytest.mark.parametrize("horizon", [0, 8])
def test_t06_horizons_outside_supported_range_are_rejected(horizon):
    with pytest.raises(ValueError, match="horizon"):
        recursive_forecast(linear_trend(40) + 100, spec(Lag1PlusOne()), horizon=horizon)


def test_t07_input_history_is_not_modified():
    prices = linear_trend(40) + 100
    before = prices.copy(deep=True)
    recursive_forecast(prices, spec(Lag1PlusOne()))
    pd.testing.assert_series_equal(prices, before)


def test_t08_naive_returns_last_price_for_each_day():
    from src.estimators import NaiveEstimator

    prices = linear_trend(40) + 100
    result = recursive_forecast(prices, spec(NaiveEstimator()))
    assert result.values == (139.0,) * 7


@pytest.mark.parametrize("prices,error", [
    (linear_trend(29) + 100, InsufficientHistoryError),
    (pd.Series([100.0] * 40, index=pd.date_range("2020-01-01", periods=40)).mask(
        lambda s: s.index == s.index[-1], float("nan")), FeatureUnavailableError),
])
def test_t14_insufficient_or_missing_recent_history_is_rejected(prices, error):
    with pytest.raises(error):
        recursive_forecast(prices, spec(Lag1PlusOne()))


def test_t15_negative_forecast_is_rejected_by_guard():
    with pytest.raises(ForecastGuardError):
        recursive_forecast(linear_trend(40) + 100, spec(NegativeOutput()))
