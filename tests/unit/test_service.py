"""T7.4 tests for selection, loading, model-history compatibility, and clock."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.errors import ArtifactMismatchError, InvalidSelectionError
from src.history import HistoryData
from src.registry import ModelStore, scan
from src.schemas import ErrorInfo, ModelBundle, PredictionOutcome
from src.service import predict, prepare_prediction


FIXTURE_MODELS = Path(__file__).resolve().parents[1] / "fixtures" / "models" / "valid"
SERIES_ID = "beras_medium__sumut__konsumen_eceran"


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def store():
    return scan(models_dir=FIXTURE_MODELS)


def _history(cfg, *, unit="kg", data_spec_version=None, end="2026-12-18"):
    dates = pd.date_range(end=end, periods=60, freq="D", name="date")
    prices = pd.Series(range(12000, 12060), index=dates, dtype="float64", name="price_idr")
    return HistoryData(prices=prices, unit=unit, source_name="synthetic_fixture",
                       retrieved_at="2026-12-18T00:00:00+07:00",
                       data_spec_version=data_spec_version or str(cfg.data_spec["data_spec_version"]))


def _loader_for(history):
    def load(series_id, *, cfg):
        assert series_id == SERIES_ID
        return history
    return load


class _ConstantPredictor:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return np.full(len(features), self.value, dtype="float64")


def _store_with(store, *, model=None, **metadata_changes):
    original = store.get_bundle(SERIES_ID)
    metadata = dict(original.metadata)
    metadata.update(metadata_changes)
    replacement = ModelBundle(model=model or original.model, metadata=metadata,
                              bundle_format_version=original.bundle_format_version)
    return ModelStore({SERIES_ID: replacement})


def test_prepare_prediction_resolves_selection_and_uses_cached_bundle(store, cfg):
    history = _history(cfg)
    context = prepare_prediction("beras_medium", "sumut", store=store, cfg=cfg,
                                 history_loader=_loader_for(history),
                                 clock=lambda: datetime(2026, 12, 17, 18, tzinfo=timezone.utc))

    assert context.series_id == SERIES_ID
    assert context.bundle is store.get_bundle(SERIES_ID)
    assert not hasattr(context.bundle.model, "fit")
    assert context.history is history
    assert context.origin_date == pd.Timestamp("2026-12-18")
    assert context.today.isoformat() == "2026-12-18"  # 18:00 UTC is midnight in Jakarta


@pytest.mark.parametrize("commodity,region,code", [
    ("", "sumut", "E-SEL-001"),
    ("../models", "sumut", "E-SEL-002"),
])
def test_prepare_prediction_rejects_unknown_user_selection(store, cfg, commodity, region, code):
    with pytest.raises(InvalidSelectionError) as error:
        prepare_prediction(commodity, region, store=store, cfg=cfg,
                           history_loader=_loader_for(_history(cfg)))
    assert error.value.code == code


@pytest.mark.parametrize("changes,history,expected", [
    ({"unit": "gram"}, None, "E-ART-004"),
    ({"feature_names": ["wrong_feature"]}, None, "E-ART-004"),
    ({}, "older", "E-ART-005"),
    ({"data_spec_version": "old-version"}, None, "E-ART-005"),
])
def test_prepare_prediction_rejects_model_history_mismatch(store, cfg, changes, history, expected):
    original = store.get_bundle(SERIES_ID)
    metadata = dict(original.metadata)
    metadata.update(changes)
    mismatched_store = ModelStore({SERIES_ID: ModelBundle(
        model=original.model, metadata=metadata, bundle_format_version=original.bundle_format_version)})
    current_history = _history(cfg, end="2026-10-31" if history == "older" else "2026-12-18")

    with pytest.raises(ArtifactMismatchError) as error:
        prepare_prediction("beras_medium", "sumut", store=mismatched_store, cfg=cfg,
                           history_loader=_loader_for(current_history))
    assert error.value.code == expected


def test_prepare_prediction_interprets_naive_clock_in_configured_timezone(store, cfg):
    context = prepare_prediction("beras_medium", "sumut", store=store, cfg=cfg,
                                 history_loader=_loader_for(_history(cfg)),
                                 clock=lambda: datetime(2026, 12, 18, 0, 30))

    assert context.today.isoformat() == "2026-12-18"


def test_predict_returns_response_with_context_metrics_and_metadata_warnings(store, cfg):
    store = _store_with(store, model=_ConstantPredictor(50000.0), beats_naive=False)
    history = _history(cfg)
    outcome = predict("beras_medium", "sumut", store=store, cfg=cfg,
                      history_loader=_loader_for(history),
                      clock=lambda: datetime(2026, 12, 18, tzinfo=timezone.utc))

    assert isinstance(outcome, PredictionOutcome) and outcome.ok
    response = outcome.response
    assert len(response.forecast.values) == 7
    assert response.forecast.values == (50000.0,) * 7  # warnings never clip values
    assert response.last_price == history.prices.iloc[-1]
    assert response.horizon_metrics == store.get_bundle(SERIES_ID).metadata["metrics_test"]
    assert response.model_info["algorithm"] == store.get_bundle(SERIES_ID).metadata["algorithm"]
    for key in ("baseline_naive_metrics", "eval", "metrics_source", "refit_scope"):
        assert response.model_info[key] == store.get_bundle(SERIES_ID).metadata[key]
    codes = [warning.code for warning in response.warnings]
    assert "W-JUMP" in codes
    assert "W-OUT-OF-RANGE" in codes
    assert "W-NOT-BEAT-NAIVE" in codes
    assert "W-MODEL-OLDER-THAN-DATA" in codes


@pytest.mark.parametrize("end,expected", [
    ("2026-12-10", "W-STALE"),
    ("2026-11-18", "W-STALE"),
    ("2026-11-17", "E-DATA-003"),
])
def test_predict_applies_configured_staleness_thresholds(store, cfg, end, expected):
    history = _history(cfg, end=end)
    outcome = predict("beras_medium", "sumut", store=store, cfg=cfg,
                      history_loader=_loader_for(history),
                      clock=lambda: datetime(2026, 12, 18, 12, tzinfo=timezone.utc))

    if expected.startswith("W-"):
        assert outcome.ok
        assert any(warning.code == expected for warning in outcome.response.warnings)
    else:
        assert not outcome.ok
        assert outcome.error.code == expected


def test_predict_converts_forecast_guard_into_error_outcome(store, cfg):
    store = _store_with(store, model=_ConstantPredictor(-1.0))
    outcome = predict("beras_medium", "sumut", store=store, cfg=cfg,
                      history_loader=_loader_for(_history(cfg)),
                      clock=lambda: datetime(2026, 12, 18, tzinfo=timezone.utc))

    assert not outcome.ok
    assert outcome.error.code == "E-FOR-001"


def test_predict_warns_when_runtime_library_versions_differ(monkeypatch, store, cfg):
    monkeypatch.setattr("src.service.current_library_versions", lambda: {"python": "different"})
    outcome = predict("beras_medium", "sumut", store=store, cfg=cfg,
                      history_loader=_loader_for(_history(cfg)),
                      clock=lambda: datetime(2026, 12, 18, tzinfo=timezone.utc))

    assert outcome.ok
    assert any(warning.code == "W-LIB-VERSION" for warning in outcome.response.warnings)


def test_predict_converts_unexpected_exception_to_safe_error(caplog, store, cfg):
    def fail_loader(series_id, *, cfg):
        raise RuntimeError("C:/private/path.py Traceback details")

    outcome = predict("beras_medium", "sumut", store=store, cfg=cfg,
                      history_loader=fail_loader,
                      clock=lambda: datetime(2026, 12, 18, tzinfo=timezone.utc))

    assert not outcome.ok
    assert outcome.error.code == "E-UNEXPECTED"
    assert outcome.error.incident_id and len(outcome.error.incident_id) == 6
    assert isinstance(outcome.error, ErrorInfo)
    for forbidden in ("/", "\\", "Traceback", ".py"):
        assert forbidden not in outcome.error.user_message
        assert forbidden not in outcome.error.hint
    assert "Traceback details" in caplog.text
