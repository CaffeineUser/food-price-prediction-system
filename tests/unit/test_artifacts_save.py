"""T6.3 — metadata, atomic save, archive retention, and subprocess verification."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

import src.artifacts as artifacts
from src.config import load_config
from src.errors import (ArtifactCorruptError, ArtifactMetadataError, ArtifactMissingError,
                        ArtifactMismatchError)
from src.schemas import ModelBundle


pytestmark = pytest.mark.unit
_CFG = load_config()
_SERIES = "beras_medium__sumut__konsumen_eceran"


def _metrics():
    return {name: {**{str(h): 1.0 for h in range(1, 8)}, "macro": 1.0, "pooled": 1.0}
            for name in ("MAE", "RMSE", "MAPE", "ME")}


def _metadata(**changes):
    result = {
        "series_id": _SERIES, "commodity_id": "beras_medium", "region_id": "sumut",
        "price_level": "konsumen_eceran", "unit": str(_CFG.data_spec["scope"]["unit"]),
        "source_name": "kementan_panel",
        "source_retrieved_at": "2026-07-07", "data_start": "2024-01-01", "data_end": "2026-07-06",
        "n_observed": 900, "pct_missing": 0.01, "n_imputed": 2,
        "imputation_rule": "ffill_max_3_days", "feature_names": ["lag_1"],
        "algorithm": "LinearRegression", "hyperparameters": {}, "model_version": "v0.1.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "split": {"train_end": "2026-01-30", "val_end": "2026-07-06", "test_end": "2026-12-10"},
        "target_mode": "level", "strategy": "recursive_one_step", "horizon": int(_CFG.ml["horizon"]),
        "max_lookback_days": int(_CFG.ml["max_lookback_days"]), "train_price_min": 100.0,
        "ablation": {"E1": False, "E2": False, "E3": False},
        "missing_policy": {"ffill_limit_days": 3, "nan_tolerance_in_window": 0,
                            "exclude_imputed_targets": True, "n_imputed_days": 2,
                            "n_imputed_labels_excluded": 0},
        "train_price_max": 200.0, "random_state": int(_CFG.ml["seed"]),
        "library_versions": {key: "1.0" for key in ("python", "sklearn", "pandas", "numpy", "joblib")},
        "selection": {"chosen_reason": "test fixture"}, "beats_naive": True,
        "refit_scope": "train+val", "metrics_source": "train+val_protocol",
        "eval": {"n_origins": 151, "origin_start": "2026-07-06", "origin_end": "2026-12-03",
                 "exclude_imputed_targets": True, "n_per_horizon": {str(h): 151 for h in range(1, 8)}},
        "metrics_test": _metrics(), "baseline_naive_metrics": _metrics(),
        "data_spec_version": str(_CFG.data_spec["data_spec_version"]),
        "ml_spec_version": str(_CFG.ml["ml_spec_version"]),
        "min_history_days": int(_CFG.data_spec["inference"]["min_history_days"]),
        "max_staleness_days": int(_CFG.data_spec["inference"]["max_staleness_days_warn"]),
        "config_hash": _CFG.hash(),
    }
    result.update(changes)
    return result


def _bundle(version="v0.1.0"):
    model = LinearRegression().fit(pd.DataFrame({"lag_1": [100.0, 150.0, 200.0]}),
                                   [100.0, 150.0, 200.0])
    return ModelBundle(model=model, metadata=_metadata(model_version=version))


def _history():
    index = pd.date_range("2026-05-08", periods=60, freq="D", name="date")
    return pd.Series([100.0 + day * 0.25 for day in range(len(index))], index=index, dtype="float64")


def test_t12_validate_metadata_rejects_incomplete_and_mismatched_feature_contracts():
    artifacts.validate_metadata(_metadata(), _CFG)
    with pytest.raises(ArtifactMetadataError):
        artifacts.validate_metadata({key: value for key, value in _metadata().items() if key != "metrics_test"}, _CFG)
    with pytest.raises(ArtifactMetadataError):
        artifacts.validate_metadata(_metadata(train_price_min=None), _CFG)
    with pytest.raises(ArtifactMetadataError):
        artifacts.validate_metadata(_metadata(feature_names=["month", "lag_1"]), _CFG)


def test_save_bundle_writes_payload_and_sidecar_after_fresh_process_verification(tmp_path):
    path = artifacts.save_bundle(_bundle(), tmp_path, _history(), cfg=_CFG)
    sidecar_path = path.with_suffix(".meta.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    payload = artifacts.joblib.load(path)

    assert path.name == f"model_{_SERIES}.joblib"
    assert payload["bundle_format_version"] == artifacts.BUNDLE_FORMAT_VERSION
    assert payload["metadata"]["model_version"] == "v0.1.0"
    assert sidecar["joblib_sha256"] == artifacts._sha256(path)
    assert sidecar["joblib_size_bytes"] == path.stat().st_size
    assert sidecar["bundle_format_version"] == artifacts.BUNDLE_FORMAT_VERSION
    assert set(sidecar).issuperset(artifacts._SIDECAR_FIELDS)
    assert not list(tmp_path.glob(".tmp_*"))
    assert not list(tmp_path.glob(".save_lock_*"))


def test_save_bundle_archives_previous_version_as_a_pair(tmp_path):
    first = artifacts.save_bundle(_bundle("v0.1.0"), tmp_path, _history(), cfg=_CFG)
    artifacts.save_bundle(_bundle("v0.2.0"), tmp_path, _history(), cfg=_CFG)
    archived = tmp_path / "archive" / f"{_SERIES}__v0.1.0.joblib"
    archived_sidecar = archived.with_suffix(".meta.json")

    assert first.exists()
    assert artifacts.joblib.load(archived)["metadata"]["model_version"] == "v0.1.0"
    assert json.loads(archived_sidecar.read_text(encoding="utf-8"))["model_version"] == "v0.1.0"
    assert artifacts.joblib.load(first)["metadata"]["model_version"] == "v0.2.0"


def test_ta11_mid_save_failure_restores_previous_artifact_pair_and_cleans_temps(tmp_path, monkeypatch):
    path = artifacts.save_bundle(_bundle("v0.1.0"), tmp_path, _history(), cfg=_CFG)
    sidecar = path.with_suffix(".meta.json")
    original_model, original_sidecar = path.read_bytes(), sidecar.read_bytes()
    replace = artifacts.os.replace

    def fail_sidecar_once(source, destination):
        if str(destination) == str(sidecar):
            raise OSError("simulated sidecar publication failure")
        return replace(source, destination)

    monkeypatch.setattr(artifacts.os, "replace", fail_sidecar_once)
    with pytest.raises(OSError, match="simulated"):
        artifacts.save_bundle(_bundle("v0.2.0"), tmp_path, _history(), cfg=_CFG)

    assert path.read_bytes() == original_model
    assert sidecar.read_bytes() == original_sidecar
    assert not list(tmp_path.glob(".tmp_*"))
    assert not list(tmp_path.glob(".save_lock_*"))
    assert not list((tmp_path / "archive").glob("*"))


def test_verification_failure_keeps_existing_artifact_untouched(tmp_path, monkeypatch):
    path = artifacts.save_bundle(_bundle("v0.1.0"), tmp_path, _history(), cfg=_CFG)
    before = path.read_bytes()

    def fail_verification(*args, **kwargs):
        raise RuntimeError("simulated child verification failure")

    monkeypatch.setattr(artifacts, "_verify_in_new_process", fail_verification)
    with pytest.raises(RuntimeError, match="simulated child"):
        artifacts.save_bundle(_bundle("v0.2.0"), tmp_path, _history(), cfg=_CFG)
    assert path.read_bytes() == before
    assert artifacts.joblib.load(path)["metadata"]["model_version"] == "v0.1.0"
    assert not list(tmp_path.glob(".tmp_*"))
    assert not list(tmp_path.glob(".save_lock_*"))


def test_archive_failure_rolls_back_active_pair_and_partial_archive(tmp_path, monkeypatch):
    path = artifacts.save_bundle(_bundle("v0.1.0"), tmp_path, _history(), cfg=_CFG)
    sidecar = path.with_suffix(".meta.json")
    before_model, before_sidecar = path.read_bytes(), sidecar.read_bytes()
    archive_sidecar = tmp_path / "archive" / f"{_SERIES}__v0.1.0.meta.json"
    replace = artifacts.os.replace

    def fail_archive_sidecar_once(source, destination):
        if str(destination) == str(archive_sidecar):
            raise OSError("simulated archive sidecar failure")
        return replace(source, destination)

    monkeypatch.setattr(artifacts.os, "replace", fail_archive_sidecar_once)
    with pytest.raises(OSError, match="archive sidecar"):
        artifacts.save_bundle(_bundle("v0.2.0"), tmp_path, _history(), cfg=_CFG)

    assert path.read_bytes() == before_model
    assert sidecar.read_bytes() == before_sidecar
    assert not list((tmp_path / "archive").glob("*"))
    assert not list(tmp_path.glob(".tmp_*"))
    assert not list(tmp_path.glob(".save_lock_*"))


def test_load_bundle_returns_inference_only_model_bundle(tmp_path):
    path = artifacts.save_bundle(_bundle(), tmp_path, _history(), cfg=_CFG)

    loaded = artifacts.load_bundle(_SERIES, tmp_path, cfg=_CFG)

    assert isinstance(loaded, ModelBundle)
    assert isinstance(loaded.model, artifacts.FrozenEstimator)
    assert callable(loaded.model.predict)
    assert not hasattr(loaded.model, "fit")
    assert loaded.to_spec().estimator.predict(pd.DataFrame({"lag_1": [125.0]}))[0] == pytest.approx(125.0)
    with pytest.raises(AttributeError):
        loaded.model.extra = True
    assert path.exists()


def test_ta09_artifact_lookup_rejects_path_traversal_in_series_id(tmp_path):
    with pytest.raises(ArtifactMissingError) as missing:
        artifacts.load_bundle(_SERIES, tmp_path, cfg=_CFG)
    assert missing.value.code == "E-ART-001"

    with pytest.raises(ArtifactMismatchError) as invalid:
        artifacts.load_bundle("../outside", tmp_path, cfg=_CFG)
    assert invalid.value.code == "E-ART-004"

    with pytest.raises(ArtifactMismatchError) as escaped:
        artifacts._resolved_inside(tmp_path.parent / "outside.joblib", tmp_path)
    assert escaped.value.code == "E-ART-004"


def test_load_bundle_rejects_hash_mismatch_and_sidecar_metadata_mismatch(tmp_path):
    path = artifacts.save_bundle(_bundle(), tmp_path, _history(), cfg=_CFG)
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ArtifactCorruptError) as corrupt:
        artifacts.load_bundle(_SERIES, tmp_path, cfg=_CFG)
    assert corrupt.value.code == "E-ART-002"

    artifacts.save_bundle(_bundle(), tmp_path, _history(), cfg=_CFG)
    sidecar_path = path.with_suffix(".meta.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["model_version"] = "v9.9.9"
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(ArtifactMismatchError) as mismatch:
        artifacts.load_bundle(_SERIES, tmp_path, cfg=_CFG)
    assert mismatch.value.code == "E-ART-005"


def test_load_bundle_warns_on_library_version_difference(tmp_path, monkeypatch, caplog):
    artifacts.save_bundle(_bundle(), tmp_path, _history(), cfg=_CFG)
    monkeypatch.setattr(artifacts, "_library_versions", lambda: {"python": "other", "sklearn": "1.0",
                                                                  "pandas": "1.0", "numpy": "1.0",
                                                                  "joblib": "1.0"})

    artifacts.load_bundle(_SERIES, tmp_path, cfg=_CFG)

    assert "W-LIB-VERSION" in caplog.text


def test_load_bundle_applies_configured_single_worker_to_random_forest(tmp_path):
    model = RandomForestRegressor(n_estimators=2, n_jobs=-1, random_state=int(_CFG.ml["seed"]))
    model.fit(pd.DataFrame({"lag_1": [100.0, 150.0, 200.0]}), [100.0, 150.0, 200.0])
    bundle = ModelBundle(model=model, metadata=_metadata(algorithm="RandomForest",
                                                        hyperparameters={"n_estimators": 2, "n_jobs": -1}))
    artifacts.save_bundle(bundle, tmp_path, _history(), cfg=_CFG)

    loaded = artifacts.load_bundle(_SERIES, tmp_path, cfg=_CFG)

    assert loaded.model._FrozenEstimator__estimator.n_jobs == int(_CFG.app["runtime"]["rf_predict_n_jobs"])


def test_t13_forecast_matches_after_save_and_fresh_process_verification(tmp_path):
    from src.forecasting import recursive_forecast

    bundle = _bundle()
    history = _history()
    before = recursive_forecast(history, bundle.to_spec(), horizon=int(_CFG.ml["horizon"]), cfg=_CFG)

    artifacts.save_bundle(bundle, tmp_path, history, cfg=_CFG)
    restored = artifacts.load_bundle(_SERIES, tmp_path, cfg=_CFG)
    after = recursive_forecast(history, restored.to_spec(), horizon=int(_CFG.ml["horizon"]), cfg=_CFG)

    assert after.dates == before.dates
    assert after.values == pytest.approx(before.values, rel=0, abs=1e-12)
