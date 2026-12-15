"""T2.9 — rolling-origin evaluation uses the shared recursive forecaster."""
import pandas as pd
import pytest

from src.config import load_config
from src.evaluate import check_suspicious_validation_results, rolling_origin_eval
from src.feature_engineering import FEATURE_NAMES
from src.schemas import ForecastSpec


pytestmark = pytest.mark.unit


class Naive:
    def predict(self, X):
        return X["lag_1"].to_numpy()


def make_spec():
    return ForecastSpec("synthetic", Naive(), tuple(FEATURE_NAMES), "level", "unit", "naive", "test-v1", None, None)


def make_price():
    index = pd.date_range("2026-01-01", periods=50, freq="D")
    return pd.Series(range(100, 150), index=index, dtype=float, name="price_idr")


def test_evaluation_calls_shared_forecaster_with_history_cut_at_each_origin(monkeypatch):
    from src import forecasting

    cfg = load_config()
    price = make_price()
    requested = pd.DatetimeIndex([price.index[0], price.index[34]])
    observed_calls = []
    original = forecasting.recursive_forecast

    def spy(history, spec, horizon=7, *, cfg):
        observed_calls.append(history.index[-1])
        assert history.index.max() <= requested[len(observed_calls) - 1]
        return original(history, spec, horizon, cfg=cfg)

    monkeypatch.setattr(forecasting, "recursive_forecast", spy)
    result = rolling_origin_eval(price, make_spec(), requested, cfg)

    assert observed_calls == list(requested)
    assert result.attrs["origins_requested"] == 2
    assert result.attrs["origins_used"] == 1
    assert result.attrs["origins_excluded"] == 1
    assert set(result.columns) == {"origin", "h", "y", "y_hat", "target_status"}


def test_imputed_and_missing_targets_are_excluded_per_pair():
    cfg = load_config()
    price = make_price()
    origin = price.index[34]
    imputed_date = origin + pd.Timedelta(days=2)
    missing_date = origin + pd.Timedelta(days=3)
    price.loc[missing_date] = float("nan")
    status = pd.Series("observed", index=price.index)
    status.loc[imputed_date] = "imputed_ffill"
    status.loc[missing_date] = "source_missing"

    result = rolling_origin_eval(price, make_spec(), pd.DatetimeIndex([origin]), cfg, target_status=status)

    assert len(result) == cfg.ml["horizon"] - 2
    assert not ((result["origin"] == origin) & result["h"].eq(2)).any()
    assert result["target_status"].eq("observed").all()
    assert result.attrs["pairs_excluded"] == 2


def test_imputed_target_can_be_retained_for_sensitivity():
    cfg = load_config()
    price = make_price()
    origin = price.index[34]
    status = pd.Series("observed", index=price.index)
    imputed_date = origin + pd.Timedelta(days=2)
    status.loc[imputed_date] = "imputed_ffill"

    result = rolling_origin_eval(price, make_spec(), pd.DatetimeIndex([origin]), cfg,
                                 target_status=status, exclude_imputed_targets=False)

    assert len(result) == cfg.ml["horizon"]
    assert result.loc[result["h"] == 2, "target_status"].item() == "imputed_ffill"
    assert result.attrs["pairs_excluded"] == 0


def test_suspicious_validation_alarm_uses_strict_configured_skill_and_horizon_rules():
    cfg = load_config()
    model = pd.DataFrame([
        {"series_id": "rice", "model": "LR", "split": "validation", "h": 1, "MAE": 75.0},
        {"series_id": "rice", "model": "LR", "split": "validation", "h": 7, "MAE": 120.0},
    ])
    naive = pd.DataFrame([
        {"series_id": "rice", "model": "naive", "split": "validation", "h": 1, "MAE": 100.0},
        {"series_id": "rice", "model": "naive", "split": "validation", "h": 7, "MAE": 180.0},
    ])

    report = check_suspicious_validation_results(model, naive, cfg)

    assert report["status"] == "clear"  # exactly 25% is not greater than the configured threshold
    assert report["results"][0]["skill_h1_vs_naive"] == 0.25
    assert report["results"][0]["alarms"] == []


def test_suspicious_validation_alarm_flags_high_h1_skill_and_nonincreasing_error():
    cfg = load_config()
    model = pd.DataFrame([
        {"series_id": "rice", "model": "LR", "split": "validation", "h": 1, "MAE": 70.0},
        {"series_id": "rice", "model": "LR", "split": "validation", "h": 7, "MAE": 65.0},
    ])
    naive = pd.DataFrame([
        {"series_id": "rice", "model": "naive", "split": "validation", "h": 1, "MAE": 100.0},
        {"series_id": "rice", "model": "naive", "split": "validation", "h": 7, "MAE": 180.0},
    ])

    report = check_suspicious_validation_results(model, naive, cfg)

    assert report["status"] == "investigation_required"
    assert report["results"][0]["alarms"] == [
        "h1_skill_vs_naive_above_threshold", "mae_does_not_increase_h1_to_h7"
    ]
    assert report["alarm_is_heuristic_not_proof"] is True


def test_suspicious_validation_alarm_refuses_test_split_metrics():
    cfg = load_config()
    model = pd.DataFrame([
        {"series_id": "rice", "model": "LR", "split": "test", "h": 1, "MAE": 70.0},
        {"series_id": "rice", "model": "LR", "split": "test", "h": 7, "MAE": 65.0},
    ])
    naive = pd.DataFrame([
        {"series_id": "rice", "model": "naive", "split": "test", "h": 1, "MAE": 100.0},
        {"series_id": "rice", "model": "naive", "split": "test", "h": 7, "MAE": 180.0},
    ])

    with pytest.raises(ValueError, match="validation saja"):
        check_suspicious_validation_results(model, naive, cfg)
