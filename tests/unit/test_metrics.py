"""T2.11 — T10 metric correctness checks using small controlled examples."""
import math

import pandas as pd
import pytest

from src.config import load_config
from src.evaluate import compute_metrics, rolling_origin_eval
from src.feature_engineering import FEATURE_NAMES
from src.schemas import ForecastSpec


pytestmark = pytest.mark.unit


def test_t10_manual_metrics_and_mape_exclusion_at_epsilon():
    cfg = load_config()
    rows = pd.DataFrame({"h": [1, 1], "y": [10.0, 1.0], "y_hat": [12.0, 4.0]})
    result = compute_metrics(rows, cfg).set_index("h").loc[1]

    assert result["MAE"] == 2.5
    assert result["RMSE"] == pytest.approx(math.sqrt(6.5))
    assert result["ME"] == 2.5
    assert result["MAPE"] == 20.0
    assert result["mape_dropped"] == 1
    assert result["n_mape"] == 1


def test_k13_diff_lag1_metric_uses_reconstructed_rupiah_price():
    class DeltaModel:
        def predict(self, X):
            return [5.0]

    cfg = load_config()
    index = pd.date_range("2026-01-01", periods=40, freq="D")
    price = pd.Series([100.0] * 39 + [120.0], index=index)
    spec = ForecastSpec("synthetic", DeltaModel(), tuple(FEATURE_NAMES), "diff_lag1", "Rp/unit",
                        "delta-five", "test-v1", None, None)
    evaluated = rolling_origin_eval(price, spec, pd.DatetimeIndex([index[38]]), cfg)
    metrics = compute_metrics(evaluated, cfg).set_index("h")

    # Delta 5 is reconstructed to forecast price 105 before comparing with actual price 120.
    assert evaluated.loc[evaluated["h"] == 1, "y_hat"].item() == 105.0
    assert metrics.loc[1, "MAE"] == 15.0
