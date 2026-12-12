"""T0.3 — tes unit src/schemas.py (invarian ForecastSpec, to_spec, immutabilitas)."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from src.config import load_config
from src.errors import ArtifactMetadataError, InsufficientHistoryError, Severity
from src.schemas import (
    ErrorInfo,
    ForecastResult,
    ForecastSpec,
    ModelBundle,
    PredictionOutcome,
    PredictionResponse,
    Warning,
)

pytestmark = pytest.mark.unit

CATALOG = tuple(load_config().ml["features"])


def make_spec(**over):
    kw = dict(series_id="beras_medium__sumut__konsumen_eceran", estimator=object(),
              feature_names=CATALOG, target_mode="level", unit="kg", algorithm="RandomForest",
              model_version="v0.1.0", train_price_min=13350.0, train_price_max=15228.0)
    kw.update(over)
    return ForecastSpec(**kw)


def make_metadata(**over):
    md = dict(series_id="beras_medium__sumut__konsumen_eceran", unit="kg", algorithm="RandomForest",
              model_version="v0.1.0", target_mode="diff_lag1", feature_names=list(CATALOG),
              train_price_min=13350.0, train_price_max=15228.0)
    md.update(over)
    return md


def make_result(**over):
    d = pd.date_range("2026-12-11", periods=3)
    kw = dict(series_id="s", origin_date=pd.Timestamp("2026-12-10"), dates=list(d), values=[1.0, 2.0, 3.0],
              flags=["", "", ""], model_version="v1", algorithm="naive", target_mode="level")
    kw.update(over)
    return ForecastResult(**kw)


# ----------------------------------------------------------------------------- ForecastSpec
def test_forecast_spec_fields_use_train_price_names():
    names = [f.name for f in dataclasses.fields(ForecastSpec)]
    assert names == ["series_id", "estimator", "feature_names", "target_mode", "unit", "algorithm",
                     "model_version", "train_price_min", "train_price_max"]
    assert not any(n.startswith("train_target") for n in names)


def test_valid_specs():
    assert make_spec().feature_names == CATALOG
    assert make_spec(train_price_min=None, train_price_max=None).train_price_min is None   # tanpa rentang
    assert make_spec(train_price_min=100, train_price_max=100)                              # min == max sah
    sub = tuple(n for n in CATALOG if n != "month")                                          # E2: tanpa month
    assert make_spec(feature_names=sub).feature_names == sub
    assert make_spec(feature_names=["lag_1"]).feature_names == ("lag_1",)                   # naive; list -> tuple
    assert make_spec(target_mode="diff_lag1")


@pytest.mark.parametrize("over,msg", [
    ({"train_price_min": None, "train_price_max": 100.0}, "sama-sama"),
    ({"train_price_min": 100.0, "train_price_max": None}, "sama-sama"),
    ({"train_price_min": 200.0, "train_price_max": 100.0}, "tidak boleh melebihi"),
    ({"train_price_min": 0.0, "train_price_max": 100.0}, "positif"),
    ({"train_price_min": -5.0, "train_price_max": 100.0}, "positif"),
    ({"train_price_min": float("nan"), "train_price_max": 100.0}, "positif"),
    ({"train_price_min": 1.0, "train_price_max": float("inf")}, "positif"),
    ({"train_price_min": True, "train_price_max": 100.0}, "positif"),
    ({"feature_names": ()}, "tidak boleh kosong"),
    ({"feature_names": ("lag_1", "lag_1")}, "duplikat"),
    ({"feature_names": ("lag_1", "fitur_tak_dikenal")}, "katalog"),
    ({"feature_names": ("lag_7", "lag_1")}, "berurutan"),
    ({"target_mode": "log"}, "target_mode"),
    ({"target_mode": "diff_lag1", "feature_names": ("lag_7", "month")}, "lag_1"),
    ({"series_id": ""}, "series_id"),
    ({"unit": " "}, "unit"),
])
def test_forecast_spec_invariants_reject(over, msg):
    with pytest.raises(ValueError, match=msg):
        make_spec(**over)


# ----------------------------------------------------------------------------- ModelBundle.to_spec
def test_to_spec_maps_metadata_including_price_range():
    model = object()
    spec = ModelBundle(model=model, metadata=make_metadata()).to_spec()
    assert isinstance(spec, ForecastSpec)
    assert spec.estimator is model
    assert spec.train_price_min == 13350.0 and spec.train_price_max == 15228.0
    assert spec.target_mode == "diff_lag1" and spec.feature_names == CATALOG
    assert (spec.series_id, spec.unit, spec.algorithm, spec.model_version) == (
        "beras_medium__sumut__konsumen_eceran", "kg", "RandomForest", "v0.1.0")


def test_to_spec_range_is_price_scale_not_delta_scale():
    """diff_lag1: nilai yang dipetakan adalah harga aktual (Rp), bukan selisih harian."""
    spec = ModelBundle(model=object(), metadata=make_metadata(target_mode="diff_lag1")).to_spec()
    assert spec.train_price_min > 1000 and spec.train_price_max > 1000


@pytest.mark.parametrize("drop", ["series_id", "unit", "algorithm", "model_version", "target_mode",
                                  "feature_names", "train_price_min", "train_price_max"])
def test_to_spec_missing_key_raises_artifact_metadata_error(drop):
    md = make_metadata(); del md[drop]
    with pytest.raises(ArtifactMetadataError) as ei:
        ModelBundle(model=object(), metadata=md).to_spec()
    assert ei.value.code == "E-ART-003" and drop in ei.value.log_detail


@pytest.mark.parametrize("over", [
    {"train_price_min": None, "train_price_max": None},     # null ditolak pada artefak model
    {"train_price_min": None},
    {"train_price_min": 0.0},
    {"train_price_min": 20000.0},                            # min > max
    {"target_mode": "log"},
    {"feature_names": ["lag_1", "bukan_fitur"]},
])
def test_to_spec_invalid_metadata_raises_artifact_metadata_error(over):
    with pytest.raises(ArtifactMetadataError):
        ModelBundle(model=object(), metadata=make_metadata(**over)).to_spec()


# ----------------------------------------------------------------------------- immutabilitas
def _instances():
    resp = PredictionResponse(series_id="s", commodity="Beras Medium", region="Sumatera Utara",
                              price_level="konsumen_eceran", unit="kg", origin_date=pd.Timestamp("2026-12-10"),
                              last_price=14007.0, forecast=make_result(),
                              history=[(pd.Timestamp("2026-12-09"), 14028.0)],
                              model_info={"algorithm": "x", "split": {"a": 1}},
                              horizon_metrics={"MAE": {"h1": 1.0}},
                              warnings=[Warning.from_code("W-JUMP", day=2)])
    err = ErrorInfo.unexpected("a1b2c3")
    return {
        "ForecastSpec": (make_spec(), "series_id"),
        "ForecastResult": (make_result(), "values"),
        "ModelBundle": (ModelBundle(model=object(), metadata=make_metadata()), "model"),
        "PredictionResponse": (resp, "last_price"),
        "PredictionOutcome": (PredictionOutcome.success(resp), "response"),
        "ErrorInfo": (err, "code"),
        "Warning": (Warning.from_code("W-OUT-OF-RANGE"), "message"),
    }


@pytest.mark.parametrize("name", ["ForecastSpec", "ForecastResult", "ModelBundle", "PredictionResponse",
                                  "PredictionOutcome", "ErrorInfo", "Warning"])
def test_dataclasses_are_frozen(name):
    obj, attr = _instances()[name]
    assert dataclasses.is_dataclass(obj) and type(obj).__dataclass_params__.frozen
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, attr, None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, "atribut_baru", 1)


def test_nested_containers_are_immutable():
    items = _instances()
    bundle = items["ModelBundle"][0]
    with pytest.raises(TypeError):
        bundle.metadata["unit"] = "butir"
    assert isinstance(bundle.metadata["feature_names"], tuple)
    resp = items["PredictionResponse"][0]
    with pytest.raises(TypeError):
        resp.model_info["split"]["a"] = 2
    with pytest.raises(TypeError):
        resp.horizon_metrics["MAE"]["h1"] = 9
    assert isinstance(resp.history, tuple) and isinstance(resp.warnings, tuple)
    res = items["ForecastResult"][0]
    assert isinstance(res.dates, tuple) and isinstance(res.values, tuple) and isinstance(res.flags, tuple)


def test_forecast_result_validation():
    with pytest.raises(ValueError, match="sama panjang"):
        make_result(values=[1.0])
    with pytest.raises(ValueError, match="minimal satu"):
        make_result(dates=[], values=[], flags=[])
    with pytest.raises(ValueError, match="target_mode"):
        make_result(target_mode="x")


# ----------------------------------------------------------------------------- outcome, error info, warning
def test_prediction_outcome_exactly_one_of_response_or_error():
    resp = _instances()["PredictionResponse"][0]
    ok = PredictionOutcome.success(resp)
    assert ok.ok and ok.response is resp and ok.error is None
    bad = PredictionOutcome.refused(ErrorInfo.unexpected("a1b2c3"))
    assert not bad.ok and bad.response is None and bad.error.code == "E-UNEXPECTED"
    with pytest.raises(ValueError):
        PredictionOutcome()
    with pytest.raises(ValueError):
        PredictionOutcome(response=resp, error=bad.error)


def test_error_info_from_error_and_unexpected():
    exc = InsufficientHistoryError(min_days=30, available_days=12, log_detail="rinci/teknis.py")
    info = ErrorInfo.from_error(exc)
    assert info.code == "E-DATA-002" and info.severity is Severity.BLOCK
    assert info.user_message == exc.user_message and info.hint == exc.hint
    assert "teknis" not in info.user_message + info.hint            # log_detail tidak bocor ke UI
    un = ErrorInfo.unexpected("a1b2c3")
    assert un.incident_id == "a1b2c3" and "a1b2c3" in un.hint


def test_warning_from_code():
    w = Warning.from_code("W-STALE", last_date="1 Des 2026", days=9)
    assert w.code == "W-STALE" and w.severity is Severity.WARN and "9" in w.message
    with pytest.raises(ValueError):
        Warning.from_code("E-ART-001")
    with pytest.raises(KeyError):
        Warning.from_code("W-STALE", last_date="x")
