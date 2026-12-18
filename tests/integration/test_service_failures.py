"""T7.6 integration coverage for AC-F13 service failures using synthetic fixtures."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from src.config import Config, load_config
from src.registry import scan
from src.service import predict


pytestmark = pytest.mark.integration
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
MODELS = FIXTURES / "models"
SERIES_ID = "beras_medium__sumut__konsumen_eceran"
REFERENCE_CLOCK = datetime.fromisoformat("2026-12-18T12:00:00+07:00")


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def valid_store(config):
    return scan(models_dir=MODELS / "valid", cfg=config)


def _config_with_history(config, path: Path) -> Config:
    app = config.as_dict()["app"]
    app["paths"]["history_csv"] = str(path)
    return Config(data_spec=config.data_spec, ml=config.ml, app=app)


def _predict(config, store, history_path: Path, *, clock=REFERENCE_CLOCK):
    return predict("beras_medium", "sumut", store=store,
                   cfg=_config_with_history(config, history_path), clock=lambda: clock)


def _assert_safe_error(outcome, code: str) -> None:
    assert not outcome.ok
    assert outcome.error.code == code
    for forbidden in ("/", "\\", "Traceback", ".py"):
        assert forbidden not in outcome.error.user_message
        assert forbidden not in outcome.error.hint


def test_ac_f13_1_missing_history_returns_safe_data_error(config, valid_store, tmp_path):
    outcome = _predict(config, valid_store, tmp_path / "not-present.csv")
    _assert_safe_error(outcome, "E-DATA-001")


def test_ac_f13_2_short_history_returns_insufficient_data_error(config, valid_store):
    outcome = _predict(config, valid_store, FIXTURES / "prices_too_short.csv")
    _assert_safe_error(outcome, "E-DATA-002")


def test_ac_f13_3_stale_history_warns_at_8_days_and_blocks_at_31(config, valid_store):
    warning = _predict(config, valid_store, FIXTURES / "prices_stale_warning.csv")
    blocked = _predict(config, valid_store, FIXTURES / "prices_stale_block.csv")

    assert warning.ok
    assert any(item.code == "W-STALE" for item in warning.response.warnings)
    _assert_safe_error(blocked, "E-DATA-003")


def test_ac_f13_4_feature_window_gap_returns_safe_error(config, valid_store):
    outcome = _predict(config, valid_store, FIXTURES / "prices_feature_gap.csv")
    _assert_safe_error(outcome, "E-DATA-004")


def test_ac_f13_5_history_older_than_model_is_rejected(config, valid_store):
    outcome = _predict(config, valid_store, FIXTURES / "prices_older_than_model.csv")
    _assert_safe_error(outcome, "E-ART-005")


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("series_id_mismatch", "E-SEL-002"),
        ("feature_names_mismatch", "E-ART-004"),
    ],
)
def test_ac_f13_5_invalid_or_incompatible_model_is_not_predicted(config, variant, expected):
    store = scan(models_dir=MODELS / variant, cfg=config)
    outcome = _predict(config, store, FIXTURES / "prices_long_clean.csv")

    _assert_safe_error(outcome, expected)


@pytest.mark.parametrize("variant", ["missing", "hash_mismatch"])
def test_ac_f13_6_invalid_artifact_does_not_enter_service_registry(config, variant):
    store = scan(models_dir=MODELS / variant, cfg=config)
    outcome = _predict(config, store, FIXTURES / "prices_long_clean.csv")

    assert store.commodities() == ()
    _assert_safe_error(outcome, "E-SEL-002")


def test_ac_f13_7_unexpected_service_exception_returns_safe_incident(config, valid_store, caplog):
    def fail_history(series_id, *, cfg):
        raise RuntimeError("C:/private/data.csv Traceback detail")

    outcome = predict("beras_medium", "sumut", store=valid_store, cfg=config,
                      history_loader=fail_history, clock=lambda: REFERENCE_CLOCK)

    _assert_safe_error(outcome, "E-UNEXPECTED")
    assert outcome.error.incident_id and len(outcome.error.incident_id) == 6
    assert "Traceback detail" in caplog.text
