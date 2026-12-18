"""Offline model-bundle validation and atomic persistence (T6.3)."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import Config, PROJECT_ROOT, load_config
from src.errors import (
    ArtifactCorruptError,
    ArtifactMetadataError,
    ArtifactMissingError,
    ArtifactMismatchError,
)
from src.feature_engineering import FEATURE_NAMES
from src.forecasting import recursive_forecast
from src.schemas import ModelBundle


BUNDLE_FORMAT_VERSION = 1
_SID_RE = re.compile(r"[a-z0-9_]+\Z")
_SEMVER_RE = re.compile(r"v\d+\.\d+\.\d+\Z")
_METRIC_NAMES = ("MAE", "RMSE", "MAPE", "ME")
_SIDECAR_FIELDS = (
    "series_id", "commodity_id", "region_id", "price_level", "unit", "model_version",
    "algorithm", "data_end", "trained_at", "beats_naive",
)
_REQUIRED_METADATA = frozenset({
    "series_id", "commodity_id", "region_id", "price_level", "unit", "source_name",
    "source_retrieved_at", "data_start", "data_end", "n_observed", "pct_missing", "n_imputed",
    "imputation_rule", "feature_names", "algorithm", "hyperparameters", "model_version",
    "trained_at", "split", "target_mode", "strategy", "horizon", "max_lookback_days",
    "ablation", "missing_policy", "train_price_min", "train_price_max", "random_state",
    "library_versions", "selection",
    "beats_naive", "refit_scope", "metrics_source", "eval", "metrics_test",
    "baseline_naive_metrics", "data_spec_version", "ml_spec_version", "min_history_days",
    "max_staleness_days", "config_hash",
})


class FrozenEstimator:
    """Inference-only facade that exposes prediction without estimator training methods."""

    __slots__ = ("__estimator",)

    def __init__(self, estimator: Any) -> None:
        if not callable(getattr(estimator, "predict", None)):
            raise ArtifactMetadataError(log_detail="artifact estimator tidak menyediakan predict")
        object.__setattr__(self, "_FrozenEstimator__estimator", estimator)

    def predict(self, features):
        return self.__estimator.predict(features)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FrozenEstimator bersifat read-only")


def current_library_versions() -> dict[str, str]:
    """Return the runtime versions used for artifact compatibility warnings."""
    return {
        "python": platform.python_version(), "sklearn": str(sklearn.__version__),
        "pandas": str(pd.__version__), "numpy": str(np.__version__), "joblib": str(joblib.__version__),
    }


def _library_versions() -> dict[str, str]:
    """Backward-compatible internal name used by training and artifact tests."""
    return current_library_versions()


def _resolved_inside(path: Path, root: Path) -> Path:
    """Resolve an artifact path and reject symlinks that escape the configured models root."""
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ArtifactMismatchError("E-ART-004", log_detail="artifact path resolves outside models_dir") from exc
    return resolved


def _invalid(detail: str) -> None:
    raise ArtifactMetadataError(log_detail=detail)


def _date_value(value: Any, name: str, *, timestamp: bool = False) -> datetime | date:
    if not isinstance(value, str) or not value.strip():
        _invalid(f"metadata.{name} harus berupa tanggal ISO")
    try:
        parsed = datetime.fromisoformat(value) if timestamp else date.fromisoformat(value)
    except ValueError as exc:
        raise ArtifactMetadataError(log_detail=f"metadata.{name} bukan tanggal ISO yang valid") from exc
    if timestamp and (parsed.tzinfo is None or parsed.utcoffset() is None):
        _invalid(f"metadata.{name} harus memuat zona waktu")
    return parsed


def _metric_table(value: Any, name: str) -> None:
    if not isinstance(value, Mapping):
        _invalid(f"metadata.{name} harus berupa pemetaan")
    required = {"1", "2", "3", "4", "5", "6", "7", "macro", "pooled"}
    for metric in _METRIC_NAMES:
        table = value.get(metric)
        if not isinstance(table, Mapping) or not required.issubset(table):
            _invalid(f"metadata.{name}.{metric} harus memiliki H1-H7, macro, dan pooled")
        for horizon, number in table.items():
            if number is None and metric == "MAPE":
                continue
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
                _invalid(f"metadata.{name}.{metric}[{horizon}] harus numerik dan finite")
            if metric != "ME" and number < 0:
                _invalid(f"metadata.{name}.{metric}[{horizon}] tidak boleh negatif")


def validate_metadata(metadata: Mapping[str, Any], cfg: Config | None = None) -> None:
    """Validate the combined data-spec and ML-spec model metadata contract."""
    if not isinstance(metadata, Mapping):
        _invalid("metadata harus berupa pemetaan")
    missing = sorted(_REQUIRED_METADATA - set(metadata))
    if missing:
        _invalid(f"metadata kehilangan kunci wajib: {missing}")
    config = cfg or load_config()

    for key in ("series_id", "commodity_id", "region_id", "price_level", "unit", "source_name",
                "imputation_rule", "algorithm", "data_spec_version", "ml_spec_version", "metrics_source"):
        if not isinstance(metadata[key], str) or not metadata[key].strip():
            _invalid(f"metadata.{key} harus berupa teks tidak kosong")
    if not _SID_RE.fullmatch(metadata["series_id"]):
        _invalid("metadata.series_id hanya boleh memuat huruf kecil, angka, dan underscore")
    if metadata["series_id"] != (f"{metadata['commodity_id']}__{metadata['region_id']}__"
                                 f"{metadata['price_level']}"):
        _invalid("metadata.series_id tidak sesuai commodity_id/region_id/price_level")
    if not isinstance(metadata["model_version"], str) or not _SEMVER_RE.fullmatch(metadata["model_version"]):
        _invalid("metadata.model_version harus memakai format vMAJOR.MINOR.PATCH")

    for key in ("source_retrieved_at", "data_start", "data_end", "split.train_end", "split.val_end",
                "split.test_end", "eval.origin_start", "eval.origin_end"):
        value = metadata
        for part in key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                _invalid(f"metadata kehilangan kunci wajib: {key}")
            value = value[part]
        _date_value(value, key, timestamp=(key == "source_retrieved_at" and "T" in str(value)))
    trained_at = _date_value(metadata["trained_at"], "trained_at", timestamp=True)
    if _date_value(metadata["data_start"], "data_start") > _date_value(metadata["data_end"], "data_end"):
        _invalid("metadata.data_start tidak boleh setelah data_end")

    for key in ("n_observed", "n_imputed", "random_state", "horizon", "max_lookback_days",
                "min_history_days", "max_staleness_days"):
        value = metadata[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            _invalid(f"metadata.{key} harus berupa integer non-negatif")
    pct_missing = metadata["pct_missing"]
    if (isinstance(pct_missing, bool) or not isinstance(pct_missing, (int, float))
            or not math.isfinite(pct_missing) or not 0 <= pct_missing <= 1):
        _invalid("metadata.pct_missing harus berada pada rentang 0..1")
    if (not isinstance(metadata["train_price_min"], (int, float))
            or isinstance(metadata["train_price_min"], bool)
            or not isinstance(metadata["train_price_max"], (int, float))
            or isinstance(metadata["train_price_max"], bool)
            or not math.isfinite(metadata["train_price_min"])
            or not math.isfinite(metadata["train_price_max"])
            or metadata["train_price_min"] <= 0
            or metadata["train_price_min"] > metadata["train_price_max"]):
        _invalid("metadata.train_price_min/max harus finite, positif, berpasangan, dan min <= max")
    if metadata["n_observed"] < 1:
        _invalid("metadata.n_observed harus positif")
    if not isinstance(metadata["beats_naive"], bool):
        _invalid("metadata.beats_naive harus bool")
    if metadata["refit_scope"] not in {"all", "train+val"}:
        _invalid("metadata.refit_scope harus 'all' atau 'train+val'")
    if metadata["strategy"] != "recursive_one_step":
        _invalid("metadata.strategy tidak didukung")
    if (metadata["data_spec_version"] != config.data_spec["data_spec_version"]
            or metadata["ml_spec_version"] != config.ml["ml_spec_version"]
            or metadata["config_hash"] != config.hash()
            or metadata["random_state"] != int(config.ml["seed"])
            or metadata["horizon"] != int(config.ml["horizon"])
            or metadata["max_lookback_days"] != int(config.ml["max_lookback_days"])
            or metadata["unit"] != str(config.data_spec["scope"]["unit"])
            or metadata["min_history_days"] != int(config.data_spec["inference"]["min_history_days"])
            or metadata["max_staleness_days"] != int(config.data_spec["inference"]["max_staleness_days_warn"])
            or any(metadata["split"][name] != str(config.ml["split"][name])
                   for name in ("train_end", "val_end", "test_end"))):
        _invalid("versi spesifikasi atau parameter inferensi metadata tidak cocok dengan konfigurasi aktif")
    if not re.fullmatch(r"[0-9a-f]{64}", str(metadata["config_hash"])):
        _invalid("metadata.config_hash harus berupa SHA-256 heksadesimal")

    features = metadata["feature_names"]
    if (not isinstance(features, (list, tuple)) or not features or len(set(features)) != len(features)
            or any(not isinstance(name, str) or name not in FEATURE_NAMES for name in features)
            or [name for name in FEATURE_NAMES if name in features] != list(features)):
        _invalid("metadata.feature_names harus subset unik dan terurut dari katalog fitur")
    if metadata["target_mode"] not in {"level", "diff_lag1"}:
        _invalid("metadata.target_mode tidak dikenal")
    if metadata["target_mode"] == "diff_lag1" and "lag_1" not in features:
        _invalid("metadata.target_mode diff_lag1 membutuhkan lag_1")
    if (not isinstance(metadata["hyperparameters"], Mapping) or not isinstance(metadata["selection"], Mapping)
            or not isinstance(metadata["ablation"], Mapping)
            or any(not isinstance(metadata["ablation"].get(key), bool) for key in ("E1", "E2", "E3"))
            or not isinstance(metadata["missing_policy"], Mapping)):
        _invalid("metadata.hyperparameters, ablation, missing_policy, atau selection tidak valid")
    missing_policy = metadata["missing_policy"]
    if (any(not isinstance(missing_policy.get(key), int) or isinstance(missing_policy.get(key), bool)
            or missing_policy[key] < 0 for key in (
                "ffill_limit_days", "nan_tolerance_in_window", "n_imputed_days",
                "n_imputed_labels_excluded"))
            or not isinstance(missing_policy.get("exclude_imputed_targets"), bool)):
        _invalid("metadata.missing_policy memiliki field hilang atau tipe yang salah")
    if not isinstance(metadata["split"], Mapping):
        _invalid("metadata.split harus berupa pemetaan")
    versions = metadata["library_versions"]
    if not isinstance(versions, Mapping) or any(
            not isinstance(versions.get(key), str) or not versions[key].strip()
            for key in ("python", "sklearn", "pandas", "numpy", "joblib")):
        _invalid("metadata.library_versions harus memuat versi python/sklearn/pandas/numpy/joblib")
    evaluation = metadata["eval"]
    if (not isinstance(evaluation, Mapping) or not isinstance(evaluation.get("n_origins"), int)
            or isinstance(evaluation.get("n_origins"), bool) or evaluation["n_origins"] < 1
            or not isinstance(evaluation.get("exclude_imputed_targets"), bool)
            or not isinstance(evaluation.get("n_per_horizon"), Mapping)):
        _invalid("metadata.eval tidak lengkap atau tipenya salah")
    if any(not isinstance(evaluation["n_per_horizon"].get(str(h)), int)
           or isinstance(evaluation["n_per_horizon"].get(str(h)), bool)
           or evaluation["n_per_horizon"][str(h)] < 0 for h in range(1, int(config.ml["horizon"]) + 1)):
        _invalid("metadata.eval.n_per_horizon harus memiliki hitungan integer untuk seluruh horizon")
    _metric_table(metadata["metrics_test"], "metrics_test")
    _metric_table(metadata["baseline_naive_metrics"], "baseline_naive_metrics")
    try:
        json.dumps(_plain(metadata), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ArtifactMetadataError(log_detail=f"metadata bukan JSON finite/serializable: {exc}") from exc
    # Apply the public ForecastSpec invariants at the artifact boundary as well.
    try:
        ModelBundle(model=object(), metadata=metadata).to_spec()
    except ValueError as exc:
        raise ArtifactMetadataError(log_detail=str(exc)) from exc
    del trained_at


def load_bundle(series_id: str, models_dir: str | Path | None = None, *, cfg: Config | None = None,
                logger: logging.Logger | None = None) -> ModelBundle:
    """Load a verified bundle using only a validated series ID and configured models directory.

    The caller supplies a domain identifier, never an artifact filename or arbitrary artifact path.
    A custom ``models_dir`` is intended for internal configuration and isolated tests.
    """
    if not isinstance(series_id, str) or not _SID_RE.fullmatch(series_id):
        raise ArtifactMismatchError("E-ART-004", log_detail="invalid series_id for artifact lookup")
    config = cfg or load_config()
    configured_dir = models_dir if models_dir is not None else config.app["paths"]["models_dir"]
    try:
        root = Path(configured_dir).expanduser()
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        root = root.resolve()
        artifact = _resolved_inside(root / f"model_{series_id}.joblib", root)
        sidecar_path = _resolved_inside(root / f"model_{series_id}.meta.json", root)
    except ArtifactMismatchError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise ArtifactMismatchError("E-ART-004", log_detail=f"invalid models directory: {exc}") from exc

    if not artifact.is_file():
        raise ArtifactMissingError(log_detail=f"model_{series_id}.joblib is missing")
    if not sidecar_path.is_file():
        raise ArtifactCorruptError(log_detail=f"model_{series_id}.meta.json is missing")

    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ArtifactCorruptError(log_detail=f"sidecar JSON is unreadable: {exc}") from exc
    required_sidecar = {*_SIDECAR_FIELDS, "joblib_sha256", "joblib_size_bytes", "bundle_format_version"}
    if not isinstance(sidecar, dict) or not required_sidecar.issubset(sidecar):
        raise ArtifactCorruptError(log_detail="sidecar is missing required fields")
    expected_hash = sidecar["joblib_sha256"]
    expected_size = sidecar["joblib_size_bytes"]
    if (not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash)
            or not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size < 1):
        raise ArtifactCorruptError(log_detail="sidecar checksum or size has an invalid type")
    try:
        actual_size = artifact.stat().st_size
        actual_hash = _sha256(artifact)
    except OSError as exc:
        raise ArtifactCorruptError(log_detail=f"artifact cannot be read: {exc}") from exc
    if actual_size != expected_size or actual_hash != expected_hash:
        raise ArtifactCorruptError(log_detail="artifact size or SHA-256 does not match sidecar")

    try:
        payload = joblib.load(artifact)
    except Exception as exc:
        raise ArtifactCorruptError(log_detail=f"joblib payload cannot be loaded: {exc}") from exc
    if (not isinstance(payload, dict)
            or not {"bundle_format_version", "model", "metadata"}.issubset(payload)
            or not isinstance(payload["metadata"], Mapping)):
        raise ArtifactCorruptError(log_detail="joblib payload does not follow the bundle schema")
    format_version = payload["bundle_format_version"]
    if (not isinstance(format_version, int) or isinstance(format_version, bool)
            or format_version != BUNDLE_FORMAT_VERSION):
        raise ArtifactMetadataError(log_detail=f"unsupported bundle_format_version={format_version!r}")
    if sidecar["bundle_format_version"] != format_version:
        raise ArtifactMismatchError("E-ART-005", log_detail="bundle format version differs between payload and sidecar")

    metadata = payload["metadata"]
    validate_metadata(metadata, config)
    if metadata["series_id"] != series_id:
        raise ArtifactMismatchError("E-ART-004", log_detail="metadata.series_id differs from requested series")
    sidecar_mismatches = [key for key in _SIDECAR_FIELDS if sidecar[key] != metadata[key]]
    if sidecar_mismatches:
        raise ArtifactMismatchError("E-ART-005",
                                    log_detail=f"sidecar metadata differs from bundle: {sidecar_mismatches}")

    recorded_versions = metadata["library_versions"]
    current_versions = _library_versions()
    changed_versions = {key: (recorded_versions[key], current_versions[key])
                        for key in current_versions if recorded_versions[key] != current_versions[key]}
    if changed_versions:
        (logger or logging.getLogger(__name__)).warning(
            "W-LIB-VERSION model library versions differ from runtime: %s", changed_versions)

    model = payload["model"]
    if metadata["algorithm"] in {"RandomForest", "RandomForestRegressor"}:
        try:
            model.set_params(n_jobs=int(config.app["runtime"]["rf_predict_n_jobs"]))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ArtifactMetadataError(log_detail=f"Random Forest estimator lacks configured n_jobs: {exc}") from exc
    try:
        # Validate full metadata to spec before wrapping so loader returns only an inference-ready bundle.
        ModelBundle(model=model, metadata=metadata, bundle_format_version=format_version).to_spec()
        frozen = FrozenEstimator(model)
        return ModelBundle(model=frozen, metadata=metadata, bundle_format_version=format_version)
    except ArtifactMetadataError:
        raise
    except (TypeError, ValueError) as exc:
        raise ArtifactMetadataError(log_detail=f"bundle cannot be converted to ForecastSpec: {exc}") from exc


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, content: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(content, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _verification_result(bundle_path: Path, history_path: Path, config_path: Path | None = None) -> dict[str, Any]:
    payload = joblib.load(bundle_path)
    bundle = ModelBundle(payload["model"], payload["metadata"], payload["bundle_format_version"])
    prices = json.loads(history_path.read_text(encoding="utf-8"))
    history = pd.Series([item[1] for item in prices],
                        index=pd.DatetimeIndex([item[0] for item in prices], name="date"), dtype="float64")
    config_payload = json.loads(config_path.read_text(encoding="utf-8")) if config_path else None
    if config_payload:
        config = Config(data_spec=config_payload["data_spec"], ml=config_payload["ml"], app=config_payload["app"])
    else:
        config = load_config()
    result = recursive_forecast(history, bundle.to_spec(), horizon=int(config.ml["horizon"]), cfg=config)
    return {"dates": [day.date().isoformat() for day in result.dates], "values": list(result.values)}


def _verify_in_new_process(bundle_path: Path, history: pd.Series, cfg: Config,
                           expected: dict[str, Any], scratch: Path) -> None:
    history_path, config_path = scratch / "verify_history.json", scratch / "verify_config.json"
    history_path.write_text(json.dumps(
        [[day.date().isoformat(), float(value)] for day, value in history.items()], allow_nan=False),
        encoding="utf-8")
    _write_json(config_path, cfg.as_dict())
    command = [sys.executable, "-m", "src.artifacts", "_verify_predictions",
               str(bundle_path), str(history_path), str(config_path)]
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False, capture_output=True, text=True,
                            encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"verifikasi subprocess artefak gagal: {result.stderr[-2000:]}")
    try:
        actual = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("subprocess verifikasi artefak menghasilkan JSON tidak valid") from exc
    if actual != expected:
        raise RuntimeError("prediksi 7 hari sesudah muat ulang berbeda dari model sebelum simpan")


def _archive_name(models_dir: Path, series_id: str, old_version: str) -> tuple[Path, Path]:
    archive_dir = models_dir / "archive"
    base = f"{series_id}__{old_version}"
    candidate = archive_dir / f"{base}.joblib"
    suffix = 2
    while candidate.exists() or candidate.with_suffix(".meta.json").exists():
        candidate = archive_dir / f"{base}__{suffix}.joblib"
        suffix += 1
    return candidate, candidate.with_suffix(".meta.json")


def save_bundle(bundle: ModelBundle, models_dir: str | Path, verification_history: pd.Series,
                *, cfg: Config | None = None) -> Path:
    """Save a validated model bundle atomically and verify predictions in a fresh process."""
    if not isinstance(bundle, ModelBundle):
        raise TypeError("bundle harus berupa ModelBundle")
    if bundle.bundle_format_version != BUNDLE_FORMAT_VERSION:
        _invalid("bundle_format_version tidak didukung")
    config = cfg or load_config()
    metadata = _plain(bundle.metadata)
    validate_metadata(metadata, config)
    if not isinstance(verification_history, pd.Series):
        raise TypeError("verification_history harus berupa pandas.Series")
    spec = bundle.to_spec()
    expected_result = recursive_forecast(verification_history, spec,
                                         horizon=int(config.ml["horizon"]), cfg=config)
    expected = {"dates": [day.date().isoformat() for day in expected_result.dates],
                "values": list(expected_result.values)}

    root = Path(models_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    series_id = metadata["series_id"]
    artifact_path = root / f"model_{series_id}.joblib"
    sidecar_path = root / f"model_{series_id}.meta.json"
    lock_path = root / f".save_lock_{series_id}"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"penyimpanan artefak untuk {series_id} sedang berlangsung") from exc
    os.close(lock_fd)

    try:
        with tempfile.TemporaryDirectory(prefix=f".tmp_{series_id}_", dir=root) as temp_name:
            scratch = Path(temp_name)
            staged_bundle = scratch / artifact_path.name
            staged_sidecar = scratch / sidecar_path.name
            payload = {"bundle_format_version": bundle.bundle_format_version,
                       "model": bundle.model, "metadata": metadata}
            joblib.dump(payload, staged_bundle, compress=3)
            sidecar = {key: metadata[key] for key in _SIDECAR_FIELDS}
            sidecar.update({"joblib_sha256": _sha256(staged_bundle),
                            "joblib_size_bytes": staged_bundle.stat().st_size,
                            "bundle_format_version": bundle.bundle_format_version})
            _write_json(staged_sidecar, sidecar)
            _verify_in_new_process(staged_bundle, verification_history, config, expected, scratch)

            old_paths = (artifact_path, sidecar_path)
            old_exists = tuple(path.exists() for path in old_paths)
            backups = (scratch / "old_model.backup", scratch / "old_sidecar.backup")
            for source, backup, exists in zip(old_paths, backups, old_exists):
                if exists:
                    shutil.copy2(source, backup)

            archive_paths: tuple[Path, Path] | None = None
            archive_temps: tuple[Path, Path] | None = None
            if any(old_exists):
                old_version = "legacy"
                if sidecar_path.is_file():
                    try:
                        old_version = str(json.loads(sidecar_path.read_text(encoding="utf-8"))["model_version"])
                    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError):
                        pass
                if not re.fullmatch(r"[A-Za-z0-9._-]+", old_version):
                    old_version = "legacy"
                archive_paths = _archive_name(root, series_id, old_version)
                archive_dir = archive_paths[0].parent
                archive_dir.mkdir(parents=True, exist_ok=True)
                archive_temps = (scratch / "archive_model.tmp", scratch / "archive_sidecar.tmp")
                for backup, archive_temp, exists in zip(backups, archive_temps, old_exists):
                    if exists:
                        shutil.copy2(backup, archive_temp)

            installed: list[Path] = []
            archived: list[Path] = []
            try:
                os.replace(staged_bundle, artifact_path)
                installed.append(artifact_path)
                os.replace(staged_sidecar, sidecar_path)
                installed.append(sidecar_path)
                if archive_paths and archive_temps:
                    for staged, destination, exists in zip(archive_temps, archive_paths, old_exists):
                        if exists:
                            os.replace(staged, destination)
                            archived.append(destination)
            except Exception:
                for path in archived:
                    path.unlink(missing_ok=True)
                for index, path in enumerate(old_paths):
                    if old_exists[index]:
                        shutil.copy2(backups[index], path)
                    elif path in installed:
                        path.unlink(missing_ok=True)
                raise
        return artifact_path
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "_verify_predictions":
    prediction = _verification_result(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    print(json.dumps(prediction, allow_nan=False, separators=(",", ":")))
