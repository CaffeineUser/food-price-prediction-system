"""T0.3 — tes unit src/errors.py (hierarki, atribut, katalog pesan non-teknis)."""

from __future__ import annotations

import pytest

from src import errors as E
from src.errors import (
    CATALOG,
    ERROR_CLASSES,
    FORBIDDEN_IN_USER_TEXT,
    FoodPriceError,
    OfflineError,
    PredictionRefused,
    Severity,
    render,
)

pytestmark = pytest.mark.unit

OFFLINE = {
    "ConfigError": 4, "DataValidationError": 2, "GateFailedError": 2,
    "LeakageTestFailedError": 3, "SelectionNotLockedError": 3, "LockViolationError": 3,
}
ONLINE = ["InvalidSelectionError", "HistoryNotFoundError", "InsufficientHistoryError", "StaleDataError",
          "FeatureUnavailableError", "ArtifactMissingError", "ArtifactCorruptError", "ArtifactMetadataError",
          "ArtifactMismatchError", "ForecastGuardError"]

# parameter contoh untuk setiap placeholder pesan
SAMPLE = {"min_days": 30, "available_days": 12, "last_date": "12 Okt 2026", "window_days": 30,
          "missing_range": "3-5 Des 2026", "incident_id": "a1b2c3", "days": 9, "day": 4,
          "data_end": "10 Des 2026"}


def _params(code):
    return {p: SAMPLE[p] for p in CATALOG[code].params}


# ----------------------------------------------------------------------------- hierarki
def test_hierarchy():
    for name in OFFLINE:
        cls = getattr(E, name)
        assert issubclass(cls, OfflineError) and issubclass(cls, FoodPriceError)
        assert not issubclass(cls, PredictionRefused)
    for name in ONLINE:
        cls = getattr(E, name)
        assert issubclass(cls, PredictionRefused) and issubclass(cls, FoodPriceError)
        assert not issubclass(cls, OfflineError)
    assert issubclass(OfflineError, FoodPriceError) and issubclass(PredictionRefused, FoodPriceError)
    assert issubclass(FoodPriceError, Exception)


def test_offline_exit_codes():
    for name, code in OFFLINE.items():
        assert getattr(E, name).exit_code == code


def test_config_error_still_importable_from_config_and_keeps_behavior():
    from src.config import ConfigError as FromConfig
    assert FromConfig is E.ConfigError
    exc = E.ConfigError("kunci wajib hilang: 'seed'", log_detail="detail")
    assert str(exc) == "kunci wajib hilang: 'seed'"
    assert exc.user_message == str(exc) and exc.code == "E-CONFIG" and exc.log_detail == "detail"
    assert exc.exit_code == 4 and exc.hint == ""


# ----------------------------------------------------------------------------- atribut
def test_base_attributes():
    exc = FoodPriceError("pesan", code="X-1", hint="saran", log_detail="teknis")
    assert (exc.code, exc.user_message, exc.hint, exc.log_detail) == ("X-1", "pesan", "saran", "teknis")
    assert str(exc) == "pesan"


def test_prediction_refused_attributes_and_rendering():
    exc = E.InsufficientHistoryError(log_detail="n=12", **_params("E-DATA-002"))
    assert exc.code == "E-DATA-002" and exc.severity is Severity.BLOCK
    assert "30" in exc.user_message and "12" in exc.user_message
    assert exc.hint and exc.log_detail == "n=12" and exc.params["available_days"] == 12
    assert str(exc) == exc.user_message


def test_two_code_classes_and_rejection_of_foreign_code():
    assert E.InvalidSelectionError().code == "E-SEL-001"
    assert E.InvalidSelectionError("E-SEL-002").code == "E-SEL-002"
    assert E.ArtifactMismatchError().code == "E-ART-004"
    assert E.ArtifactMismatchError("E-ART-005").code == "E-ART-005"
    with pytest.raises(ValueError):
        E.InvalidSelectionError("E-ART-001")


def test_missing_message_parameter_is_a_programming_error():
    with pytest.raises(KeyError):
        E.InsufficientHistoryError(min_days=30)          # available_days hilang
    with pytest.raises(KeyError):
        render("E-TIDAK-ADA")


# ----------------------------------------------------------------------------- katalog (DoD)
def test_every_online_error_code_has_class_code_and_nontechnical_message():
    blocking = [c for c, s in CATALOG.items() if c.startswith("E-")]
    assert "E-UNEXPECTED" in blocking
    for code in blocking:
        spec = CATALOG[code]
        assert spec.severity is Severity.BLOCK
        msg, hint = render(code, **_params(code))
        assert msg.strip() and hint.strip(), f"{code}: pesan dan saran wajib ada (apa yang salah + apa yang dapat dilakukan)"
        if code != "E-UNEXPECTED":                       # jaring terakhir tidak punya kelas
            cls = ERROR_CLASSES[code]
            assert code in cls.allowed_codes
            assert cls(code, **_params(code)).code == code
    assert set(ERROR_CLASSES) == set(blocking) - {"E-UNEXPECTED"}


def test_all_messages_free_of_technical_leakage():
    for code, spec in CATALOG.items():
        msg, hint = render(code, **_params(code))
        for text in (msg, hint):
            for bad in FORBIDDEN_IN_USER_TEXT:
                assert bad not in text, f"{code}: teks pengguna memuat {bad!r}: {text!r}"


def test_warning_codes_catalog():
    warnings = {c for c in CATALOG if c.startswith("W-")}
    assert warnings == {"W-STALE", "W-JUMP", "W-OUT-OF-RANGE", "W-NOT-BEAT-NAIVE", "W-LIB-VERSION",
                        "W-MODEL-OLDER-THAN-DATA"}
    for c in warnings:
        assert CATALOG[c].severity in (Severity.WARN, Severity.INFO)


def test_catalog_codes_match_architecture_table():
    expected = {"E-SEL-001", "E-SEL-002", "E-DATA-001", "E-DATA-002", "E-DATA-003", "E-DATA-004",
                "E-ART-001", "E-ART-002", "E-ART-003", "E-ART-004", "E-ART-005", "E-FOR-001", "E-UNEXPECTED",
                "W-STALE", "W-JUMP", "W-OUT-OF-RANGE", "W-NOT-BEAT-NAIVE", "W-LIB-VERSION",
                "W-MODEL-OLDER-THAN-DATA"}
    assert set(CATALOG) == expected


def test_unexpected_message_carries_incident_id():
    msg, hint = render("E-UNEXPECTED", incident_id="a1b2c3")
    assert "a1b2c3" in hint and msg
