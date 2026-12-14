"""T2.5 focused verification of guards and deterministic output."""
import pandas as pd
import pytest

from src.errors import ForecastGuardError
from src.config import load_config
from src.feature_engineering import FEATURE_NAMES
from src.forecasting import recursive_forecast as _recursive_forecast
from src.schemas import ForecastSpec


pytestmark = pytest.mark.unit
_CFG = load_config()


def recursive_forecast(*args, **kwargs):
    return _recursive_forecast(*args, cfg=_CFG, **kwargs)


class ConstantDelta:
    def predict(self, X):
        return [10.0]


def make_spec():
    return ForecastSpec("series", ConstantDelta(), tuple(FEATURE_NAMES), "diff_lag1", "kg",
                        "constant_delta", "test-v1", 100.0, 110.0)


def history():
    return pd.Series([100.0] * 35, index=pd.date_range("2026-01-01", periods=35))


def test_diff_lag1_range_flag_uses_reconstructed_price_not_delta():
    result = recursive_forecast(history(), make_spec(), horizon=1)
    assert result.values == (110.0,)
    assert result.flags == ("",)


@pytest.mark.parametrize("horizon", [0, 8, -1, 1.5, True])
def test_invalid_horizon_is_rejected_without_forecast(horizon):
    with pytest.raises(ValueError, match="horizon"):
        recursive_forecast(history(), make_spec(), horizon=horizon)


def test_forecast_is_deterministic_for_same_inputs():
    first = recursive_forecast(history(), make_spec())
    second = recursive_forecast(history(), make_spec())
    assert first == second


class AboveRangeDelta:
    def predict(self, X):
        return [20.0]


def test_reconstructed_price_above_training_range_is_flagged():
    spec = make_spec()
    spec = ForecastSpec(spec.series_id, AboveRangeDelta(), spec.feature_names, spec.target_mode, spec.unit,
                        spec.algorithm, spec.model_version, spec.train_price_min, spec.train_price_max)
    result = recursive_forecast(history(), spec, horizon=1)
    assert result.values == (120.0,)
    assert result.flags == ("out_of_train_range",)
