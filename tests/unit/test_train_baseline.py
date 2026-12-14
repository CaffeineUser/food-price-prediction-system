import pandas as pd
import pytest

from src.config import load_config
from src.errors import DataValidationError
from src.train import _close_context, _read_validation_history, create_run_context


pytestmark = pytest.mark.unit


def test_validation_history_does_not_parse_prices_after_validation_end(tmp_path):
    context = create_run_context(load_config(), tmp_path)
    try:
        context.prices_clean_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"date": day.strftime("%Y-%m-%d"), "series_id": "rice", "price_idr": "100", "obs_status": "observed"}
            for day in pd.date_range("2024-01-01", periods=31, freq="D")
        ]
        rows.append({"date": "2024-02-01", "series_id": "rice", "price_idr": "corrupt-test-value",
                     "obs_status": "observed"})
        pd.DataFrame(rows).to_csv(context.prices_clean_path, index=False)

        history = _read_validation_history(context, {"rice"}, pd.Timestamp("2024-01-31"))

        price, status = history["rice"]
        assert len(price) == 31
        assert price.index.max() == pd.Timestamp("2024-01-31")
        assert price.iloc[-1] == 100.0
        assert status.iloc[-1] == "observed"
    finally:
        _close_context(context)


def test_validation_history_rejects_non_increasing_dates_per_series(tmp_path):
    context = create_run_context(load_config(), tmp_path)
    try:
        context.prices_clean_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([
            {"date": "2024-01-01", "series_id": "rice", "price_idr": "100", "obs_status": "observed"},
            {"date": "2024-01-01", "series_id": "rice", "price_idr": "101", "obs_status": "observed"},
        ]).to_csv(context.prices_clean_path, index=False)

        with pytest.raises(DataValidationError, match="unik dan berurutan"):
            _read_validation_history(context, {"rice"}, pd.Timestamp("2024-01-01"))
    finally:
        _close_context(context)
