"""T2.10 — metric formulas, price-scale values, and naive classification."""
import math

import pandas as pd
import pytest

from src.config import load_config
from src.evaluate import classify_vs_naive, compute_metrics, rolling_origin_eval
from src.feature_engineering import FEATURE_NAMES
from src.schemas import ForecastSpec


pytestmark = pytest.mark.unit


def test_compute_metrics_matches_manual_horizon_macro_and_pooled_values():
    cfg = load_config()
    rows = [{"h": 1, "y": 10.0, "y_hat": 12.0}, {"h": 1, "y": 1.0, "y_hat": 4.0}]
    rows.extend({"h": h, "y": 10.0, "y_hat": 10.0} for h in range(2, 8))
    metrics = compute_metrics(pd.DataFrame(rows), cfg).set_index("h")

    assert metrics.loc[1, "n"] == 2
    assert metrics.loc[1, "MAE"] == 2.5
    assert metrics.loc[1, "RMSE"] == pytest.approx(math.sqrt(6.5))
    assert metrics.loc[1, "ME"] == 2.5
    assert metrics.loc[1, "MAPE"] == 20.0
    assert metrics.loc[1, "mape_dropped"] == 1
    assert metrics.loc["macro", "MAE"] == pytest.approx(2.5 / 7)
    assert metrics.loc["macro", "MAPE"] == pytest.approx(20.0 / 7)
    assert metrics.loc["pooled", "MAE"] == pytest.approx(5.0 / 8)
    assert metrics.loc["pooled", "MAPE"] == pytest.approx(20.0 / 7)
    assert metrics.loc["pooled", "mape_dropped"] == 1


def test_classification_uses_configured_macro_skill_thresholds():
    cfg = load_config()
    model = pd.DataFrame({"h": [*range(1, 8), "macro"], "MAE": [5.0] * 8})
    naive = pd.DataFrame({"h": [*range(1, 8), "macro"], "MAE": [10.0] * 8})
    result = classify_vs_naive(model, naive, cfg)

    assert result["skill_by_horizon"] == {h: 0.5 for h in range(1, 8)}
    assert result["skill_macro"] == 0.5
    assert result["category"] == "better_than_naive"


def test_classification_respects_ci_condition_for_better_than_naive():
    cfg = load_config()
    model = pd.DataFrame({"h": ["macro"], "MAE": [5.0]})
    naive = pd.DataFrame({"h": ["macro"], "MAE": [10.0]})
    result = classify_vs_naive(model, naive, cfg, ci_upper_delta_mae=1.0)
    assert result["category"] == "equivalent"


def test_zero_naive_macro_mae_is_reported_as_undetermined():
    cfg = load_config()
    model = pd.DataFrame({"h": ["macro"], "MAE": [0.0]})
    naive = pd.DataFrame({"h": ["macro"], "MAE": [0.0]})
    result = classify_vs_naive(model, naive, cfg)
    assert result["skill_macro"] is None
    assert result["category"] == "undetermined"


def test_diff_lag1_forecasts_are_in_price_units_before_metric_calculation():
    class ConstantDelta:
        def predict(self, X):
            return [5.0]

    cfg = load_config()
    index = pd.date_range("2026-01-01", periods=40, freq="D")
    price = pd.Series([100.0] * 39 + [120.0], index=index)
    origin = index[38]
    spec = ForecastSpec("synthetic", ConstantDelta(), tuple(FEATURE_NAMES), "diff_lag1", "unit",
                        "constant_delta", "test-v1", None, None)
    evaluated = rolling_origin_eval(price, spec, pd.DatetimeIndex([origin]), cfg)
    metrics = compute_metrics(evaluated, cfg)

    assert evaluated.loc[evaluated["h"] == 1, "y_hat"].item() == 105.0
    assert metrics.loc[metrics["h"] == 1, "MAE"].item() == 15.0
