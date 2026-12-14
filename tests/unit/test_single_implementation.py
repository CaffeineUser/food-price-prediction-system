"""T2.12 TA-02 — one recursive implementation shared by evaluation."""
import ast
from pathlib import Path

import pandas as pd
import pytest

from src import forecasting
from src.config import load_config
from src.evaluate import rolling_origin_eval
from src.feature_engineering import FEATURE_NAMES
from src.schemas import ForecastSpec


pytestmark = pytest.mark.architecture


class Naive:
    def predict(self, X):
        return X["lag_1"].to_numpy()


def test_ta02_only_forecasting_module_defines_recursive_forecast():
    source_root = Path(__file__).resolve().parents[2] / "src"
    definitions = []
    for path in source_root.glob("*.py"):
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
