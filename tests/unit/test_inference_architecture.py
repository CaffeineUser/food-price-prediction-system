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

from src.config import load_config
from src.history import HistoryData
from src.registry import scan
from src.service import predict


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
