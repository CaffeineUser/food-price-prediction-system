"""TA-03: the application service and evaluator share identical forecasts."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.evaluate import rolling_origin_eval
from src.history import HistoryData
from src.registry import scan
from src.service import predict


pytestmark = pytest.mark.integration
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SERIES_ID = "beras_medium__sumut__konsumen_eceran"


def test_ta03_service_forecast_matches_rolling_origin_evaluator():
    cfg = load_config()
    store = scan(models_dir=FIXTURES / "models" / "valid", cfg=cfg)
    frame = pd.read_csv(FIXTURES / "prices_long_clean.csv", parse_dates=["date"])
    frame = frame.loc[frame["series_id"].eq(SERIES_ID)].sort_values("date")
    observed = frame.set_index("date")["price_idr"].astype("float64")
    origin = observed.index[-1]
    future_dates = pd.date_range(origin + pd.Timedelta(days=1), periods=int(cfg.ml["horizon"]), freq="D")
    future = pd.Series(np.linspace(float(observed.iloc[-1]) + 1, float(observed.iloc[-1]) + 7,
                                   len(future_dates)), index=future_dates, dtype="float64")
    full_price = pd.concat([observed, future])
    service_history = HistoryData(
        prices=observed, unit="kg", source_name="synthetic_fixture",
        retrieved_at="2026-12-18T00:00:00+07:00",
        data_spec_version=str(cfg.data_spec["data_spec_version"]),
    )
    bundle = store.get_bundle(SERIES_ID)
    evaluated = rolling_origin_eval(full_price, bundle.to_spec(), pd.DatetimeIndex([origin]), cfg)
    outcome = predict(
        "beras_medium", "sumut", store=store, cfg=cfg,
        history_loader=lambda series_id, *, cfg: service_history,
        clock=lambda: datetime(2026, 12, 18, tzinfo=timezone.utc),
    )

    assert outcome.ok
    expected = evaluated.sort_values("h")["y_hat"].to_numpy(dtype="float64")
    np.testing.assert_array_equal(np.asarray(outcome.response.forecast.values), expected)
