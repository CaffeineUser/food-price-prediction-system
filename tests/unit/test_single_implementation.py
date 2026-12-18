"""T2.12 TA-02 — one recursive implementation shared by evaluation."""
import ast
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src import forecasting
from src.config import load_config
from src.evaluate import rolling_origin_eval
from src.feature_engineering import FEATURE_NAMES
from src.history import HistoryData
from src.registry import scan
from src.schemas import ForecastSpec
from src.service import predict


pytestmark = pytest.mark.architecture


class Naive:
    def predict(self, X):
        return X["lag_1"].to_numpy()


def test_ta02_only_forecasting_module_defines_recursive_forecast():
    repo_root = Path(__file__).resolve().parents[2]
    source_root = repo_root / "src"
    paths = list(source_root.glob("*.py"))
    app_path = repo_root / "app.py"
    if app_path.is_file():
        paths.append(app_path)
    definitions = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        definitions.extend(path.name for node in ast.walk(tree)
                           if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and node.name == "recursive_forecast")
    assert definitions == ["forecasting.py"]


def test_ta02_evaluator_calls_shared_forecasting_function(monkeypatch):
    cfg = load_config()
    index = pd.date_range("2026-01-01", periods=45, freq="D")
    price = pd.Series(range(100, 145), index=index, dtype=float)
    origin = index[34]
    spec = ForecastSpec("synthetic", Naive(), tuple(FEATURE_NAMES), "level", "unit", "naive", "test-v1", None, None)
    calls = []
    shared = forecasting.recursive_forecast

    def spy(history, received_spec, horizon=7, *, cfg):
        calls.append((history.index[-1], received_spec, horizon, cfg))
        return shared(history, received_spec, horizon, cfg=cfg)

    monkeypatch.setattr(forecasting, "recursive_forecast", spy)
    result = rolling_origin_eval(price, spec, pd.DatetimeIndex([origin]), cfg)

    assert len(calls) == 1
    assert calls[0][0] == origin
    assert calls[0][1] is spec
    assert calls[0][2] == cfg.ml["horizon"]
    assert calls[0][3] is cfg
    assert len(result) == cfg.ml["horizon"]


def test_ta02_service_calls_shared_forecasting_function(monkeypatch):
    cfg = load_config()
    fixture_models = Path(__file__).resolve().parents[1] / "fixtures" / "models" / "valid"
    store = scan(models_dir=fixture_models, cfg=cfg)
    dates = pd.date_range("2026-10-20", periods=60, freq="D", name="date")
    prices = pd.Series(range(12000, 12060), index=dates, dtype="float64", name="price_idr")
    history = HistoryData(prices=prices, unit="kg", source_name="synthetic_fixture",
                          retrieved_at="2026-12-18T00:00:00+07:00",
                          data_spec_version=str(cfg.data_spec["data_spec_version"]))
    calls = []
    shared = forecasting.recursive_forecast

    def spy(history, spec, horizon=7, *, cfg):
        calls.append((history.index[-1], spec, horizon, cfg))
        return shared(history, spec, horizon, cfg=cfg)

    monkeypatch.setattr(forecasting, "recursive_forecast", spy)
    outcome = predict("beras_medium", "sumut", store=store, cfg=cfg,
                      history_loader=lambda series_id, *, cfg: history,
                      clock=lambda: datetime(2026, 12, 18, tzinfo=timezone.utc))

    assert outcome.ok
    assert len(calls) == 1
    assert calls[0][0] == history.prices.index[-1]
    assert calls[0][2] == cfg.ml["horizon"]
    assert calls[0][3] is cfg
