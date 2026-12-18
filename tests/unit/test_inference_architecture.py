"""TA-04/05 and configured Random Forest inference behavior."""
from __future__ import annotations

import hashlib
import logging
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

import app
from src.artifacts import FrozenEstimator
from src.config import Config, load_config
from src.feature_engineering import FEATURE_NAMES, build_feature_frame
from src.history import HistoryData
from src.registry import ModelStore, scan
from src.schemas import ModelBundle
from src.service import predict
from tests.fixtures.build_inference_fixtures import _metadata as _fixture_metadata


pytestmark = pytest.mark.architecture
FIXTURE_MODELS = Path(__file__).resolve().parents[1] / "fixtures" / "models" / "valid"
SERIES_ID = "beras_medium__sumut__konsumen_eceran"
FROZEN_CLOCK = lambda: datetime(2026, 12, 18, tzinfo=timezone.utc)


def _valid_inputs():
    cfg = load_config()
    store = scan(models_dir=FIXTURE_MODELS, cfg=cfg)
    dates = pd.date_range("2026-10-20", periods=60, freq="D", name="date")
    prices = pd.Series(np.linspace(12000, 12400, len(dates)), index=dates, dtype="float64")
    history = HistoryData(prices=prices, unit="kg", source_name="synthetic_fixture",
                          retrieved_at="2026-12-18T00:00:00+07:00",
                          data_spec_version=str(cfg.data_spec["data_spec_version"]))
    loader = lambda series_id, *, cfg: history
    return cfg, store, loader


def test_ta04_service_prediction_succeeds_when_estimator_fit_is_disabled(monkeypatch):
    cfg, store, loader = _valid_inputs()
    estimator = store.get_bundle(SERIES_ID).model._FrozenEstimator__estimator

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("fit must never be called by online inference")

    monkeypatch.setattr(estimator, "fit", forbidden_fit)
    outcome = predict("beras_medium", "sumut", store=store, cfg=cfg,
                      history_loader=loader, clock=FROZEN_CLOCK)

    assert outcome.ok


def test_ta05_service_writes_only_under_logs_in_read_only_project_dirs(tmp_path):
    cfg, store, _ = _valid_inputs()
    root = tmp_path / "project"
    readonly_dirs = [root / name for name in ("data", "models", "processed", "reports")]
    logs_dir = root / "logs"
    for directory in [*readonly_dirs, logs_dir]:
        directory.mkdir(parents=True)
    sentinels = []
    for index, directory in enumerate(readonly_dirs):
        path = directory / f"sentinel_{index}.txt"
        path.write_text(f"keep-{index}", encoding="utf-8")
        sentinels.append(path)
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sentinels}
    for directory in readonly_dirs:
        os.chmod(directory, stat.S_IREAD | stat.S_IEXEC)

    logger = logging.getLogger(f"ta05-{tmp_path.name}")
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    handler = logging.FileHandler(logs_dir / "service.log", encoding="utf-8")
    logger.addHandler(handler)
    dates = pd.date_range("2026-09-19", periods=60, freq="D", name="date")
    history = HistoryData(prices=pd.Series(np.linspace(12000, 12400, len(dates)), index=dates),
                          unit="kg", source_name="synthetic_fixture",
                          retrieved_at="2026-12-18T00:00:00+07:00",
                          data_spec_version=str(cfg.data_spec["data_spec_version"]))
    try:
        outcome = predict("beras_medium", "sumut", store=store, cfg=cfg,
                          history_loader=lambda series_id, *, cfg: history,
                          clock=FROZEN_CLOCK, logger=logger)
        handler.flush()
        assert not outcome.ok and outcome.error.code == "E-DATA-003"
        assert (logs_dir / "service.log").is_file()
        assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sentinels} == before
        all_files = {path.resolve() for path in root.rglob("*") if path.is_file()}
        assert all_files == {*[path.resolve() for path in sentinels], (logs_dir / "service.log").resolve()}
    finally:
        logger.removeHandler(handler)
        handler.close()
        for directory in readonly_dirs:
            os.chmod(directory, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)


def test_configured_single_worker_random_forest_predictions_are_identical():
    cfg = load_config()
    features = pd.DataFrame({"lag_1": np.arange(40, dtype="float64"),
                             "lag_7": np.arange(40, dtype="float64") ** 2})
    target = 2 * features["lag_1"] + features["lag_7"]
    model = RandomForestRegressor(n_estimators=12, n_jobs=-1,
                                 random_state=int(cfg.ml["seed"])).fit(features, target)
    query = features.tail(8)
    parallel_predictions = model.predict(query)

    model.set_params(n_jobs=int(cfg.app["runtime"]["rf_predict_n_jobs"]))
    single_worker_predictions = model.predict(query)

    assert model.n_jobs == int(cfg.app["runtime"]["rf_predict_n_jobs"])
    np.testing.assert_array_equal(single_worker_predictions, parallel_predictions)


def _in_memory_store_and_history(cfg: Config, history_csv: Path) -> tuple[ModelStore, LinearRegression]:
    dates = pd.date_range("2026-10-20", periods=60, freq="D", name="date")
    prices = pd.Series(np.linspace(12000.0, 12400.0, len(dates)), index=dates, dtype="float64")
    features = build_feature_frame(prices).dropna()
    target = prices.loc[features.index]
    estimator = LinearRegression().fit(features, target)

    frame = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "series_id": SERIES_ID,
        "commodity_id": "beras_medium",
        "region_id": "sumut",
        "price_level": "konsumen_eceran",
        "unit": "kg",
        "price_idr": prices.to_numpy(),
        "obs_status": "observed",
        "is_imputed": False,
        "source_name": "synthetic_fixture",
        "retrieved_at": "2026-12-18T00:00:00+07:00",
    })
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(history_csv, index=False, encoding="utf-8")

    metadata = _fixture_metadata(cfg, prices)
    metadata["algorithm"] = "LinearRegression"
    metadata["data_end"] = "2026-12-18"
    bundle = ModelBundle(model=FrozenEstimator(estimator), metadata=metadata)
    return ModelStore({SERIES_ID: bundle}), estimator


def test_ta04_app_on_predict_succeeds_when_estimator_fit_is_disabled(monkeypatch, tmp_path):
    cfg = load_config()
    history_csv = tmp_path / "prices_long_clean.csv"
    store, estimator = _in_memory_store_and_history(cfg, history_csv)
    app_cfg = cfg.as_dict()["app"]
    app_cfg["paths"]["history_csv"] = str(history_csv)
    test_cfg = Config(data_spec=cfg.data_spec, ml=cfg.ml, app=app_cfg)

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("fit must never be called by app online inference")

    monkeypatch.setattr(estimator, "fit", forbidden_fit)
    monkeypatch.setattr(app.service, "_today", lambda clock, tz_name: pd.Timestamp("2026-12-18").date())
    outputs = app.on_predict(
        "beras_medium", "sumut", config=test_cfg, store=store,
        logger=logging.getLogger(f"ta04-app-{tmp_path.name}"),
    )
    assert outputs[1] != ""
    assert not outputs[2].empty


def test_ta05_app_handlers_write_only_under_logs_in_read_only_project_dirs(monkeypatch, tmp_path):
    cfg = load_config()
    root = tmp_path / "project"
    readonly_dirs = [root / "data", root / "models", root / "reports"]
    logs_dir = root / "logs"
    for directory in [*readonly_dirs, logs_dir]:
        directory.mkdir(parents=True)

    history_csv = root / "data" / "processed" / "prices_long_clean.csv"
    store, _ = _in_memory_store_and_history(cfg, history_csv)

    sentinels = [history_csv]
    for index, directory in enumerate(readonly_dirs):
        path = directory / f"sentinel_{index}.txt"
        path.write_text(f"keep-{index}", encoding="utf-8")
        sentinels.append(path)
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sentinels}

    for directory in [history_csv.parent, *readonly_dirs]:
        os.chmod(directory, stat.S_IREAD | stat.S_IEXEC)

    app_cfg = cfg.as_dict()["app"]
    app_cfg["paths"]["history_csv"] = str(history_csv)
    app_cfg["paths"]["log_dir"] = str(logs_dir)
    test_cfg = Config(data_spec=cfg.data_spec, ml=cfg.ml, app=app_cfg)

    app_logger = logging.getLogger("food_price.app")
    existing_handlers = list(app_logger.handlers)
    for existing in existing_handlers:
        app_logger.removeHandler(existing)

    monkeypatch.setattr(app.service, "_today", lambda clock, tz_name: pd.Timestamp("2026-12-18").date())
    try:
        configured_logger = app.setup_logging(test_cfg)
        app.build_app(config=test_cfg, store=store, history_available=True, logger=configured_logger)
        ok_outputs = app.on_predict("beras_medium", "sumut", config=test_cfg, store=store, logger=configured_logger)
        assert not ok_outputs[2].empty

        err_outputs = app.on_predict(None, None, config=test_cfg, store=store, logger=configured_logger)
        assert err_outputs[2].empty

        app.on_commodity_change("beras_medium", config=test_cfg, store=store, initial_banner="Siap.")
        app.on_region_change("beras_medium", "sumut", store=store, initial_banner="Siap.")

        for handler in configured_logger.handlers:
            handler.flush()

        assert (logs_dir / "app.log").is_file()
        assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in sentinels} == before
        all_files = {path.resolve() for path in root.rglob("*") if path.is_file()}
        assert all_files == {*[path.resolve() for path in sentinels], (logs_dir / "app.log").resolve()}
    finally:
        for handler in list(app_logger.handlers):
            app_logger.removeHandler(handler)
            handler.close()
        for existing in existing_handlers:
            app_logger.addHandler(existing)
        for directory in [history_csv.parent, *readonly_dirs]:
            os.chmod(directory, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
