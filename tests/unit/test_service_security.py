"""T7.6 service security and deterministic response contracts."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
import numpy as np

from src.config import Config, load_config
from src.registry import ModelStore, scan
from src.schemas import ModelBundle
from src.service import predict


pytestmark = pytest.mark.unit
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
STORE = scan(models_dir=FIXTURES / "models" / "valid")
HISTORY = FIXTURES / "prices_long_clean.csv"
SERIES_ID = "beras_medium__sumut__konsumen_eceran"
FROZEN_CLOCK = lambda: datetime(2026, 12, 18, tzinfo=timezone.utc)


def _config_with_fixture_history():
    base = load_config()
    app = base.as_dict()["app"]
    app["paths"]["history_csv"] = str(HISTORY)
    return Config(data_spec=base.data_spec, ml=base.ml, app=app)


def _predict(commodity="beras_medium", region="sumut"):
    return predict(commodity, region, store=STORE, cfg=_config_with_fixture_history(),
                   clock=FROZEN_CLOCK)


class _ConstantPredictor:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return np.full(len(features), self.value, dtype="float64")


def test_ta09_service_path_traversal_is_rejected_before_history_access(monkeypatch):
    def forbidden_loader(*args, **kwargs):
        pytest.fail("history must not be accessed for an unregistered selection")

    monkeypatch.setattr("src.service.load_history", forbidden_loader)
    outcome = predict("../models", "sumut", store=STORE, cfg=_config_with_fixture_history(), clock=FROZEN_CLOCK)

    assert not outcome.ok
    assert outcome.error.code == "E-SEL-002"


def test_ta10_response_model_info_matches_bundle_metadata():
    metadata = STORE.get_bundle(SERIES_ID).metadata
    outcome = _predict()

    assert outcome.ok
    response = outcome.response
    for field in (
        "algorithm", "model_version", "trained_at", "strategy", "horizon", "data_end", "beats_naive",
        "library_versions", "source_name", "source_retrieved_at", "data_start", "commodity_id", "region_id",
        "price_level", "unit", "n_observed", "pct_missing", "n_imputed", "imputation_rule",
    ):
        assert response.model_info[field] == metadata[field]
    assert response.series_id == metadata["series_id"]
    assert response.unit == metadata["unit"]


def test_ta12_identical_input_and_clock_produce_identical_forecast():
    first = _predict()
    second = _predict()

    assert first.ok and second.ok
    assert first.response.forecast == second.response.forecast
    assert first.response.warnings == second.response.warnings


@pytest.mark.parametrize("bad_prediction", [0.0, -1.0, float("nan")])
def test_t14_t15_nonpositive_or_nonfinite_estimate_has_no_response(bad_prediction):
    original = STORE.get_bundle(SERIES_ID)
    altered = ModelBundle(model=_ConstantPredictor(bad_prediction), metadata=dict(original.metadata),
                          bundle_format_version=original.bundle_format_version)
    altered_store = ModelStore({SERIES_ID: altered})
    outcome = predict("beras_medium", "sumut", store=altered_store, cfg=_config_with_fixture_history(),
                      clock=FROZEN_CLOCK)

    assert not outcome.ok
    assert outcome.error.code == "E-FOR-001"
    assert outcome.error.user_message
