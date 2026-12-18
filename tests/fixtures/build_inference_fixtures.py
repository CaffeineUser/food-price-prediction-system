"""Build deterministic synthetic fixtures for the offline-to-inference boundary."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd

from src import artifacts
from src.config import load_config
from src.estimators import make_estimator
from src.feature_engineering import make_supervised
from src.schemas import ModelBundle


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
SERIES = "beras_medium__sumut__konsumen_eceran"
REFERENCE_DATE = pd.Timestamp("2026-12-18")
TRAIN_END = pd.Timestamp("2026-11-01")


def _price(end: pd.Timestamp, days: int) -> pd.Series:
    index = pd.date_range(end=end, periods=days, freq="D", name="date")
    steps = np.arange(days, dtype=float)
    return pd.Series(12000 + 5 * steps + 100 * np.sin(steps / 3), index=index, name="price_idr")


def _layer1(price: pd.Series, gap: int | None = None) -> pd.DataFrame:
    frame = pd.DataFrame({
        "date": price.index.strftime("%Y-%m-%d"),
        "commodity_id": "beras_medium", "commodity_name_source": "Beras Medium",
        "region_id": "sumut", "region_name_source": "Sumatera Utara",
        "price_level": "konsumen_eceran", "price_idr": price.to_numpy(), "unit": "kg",
        "obs_status": "observed", "is_imputed": False, "gap_length": 0,
        "source_name": "kementan_panel", "source_file": "synthetic_fixture.csv",
        "retrieved_at": "2026-12-18T00:00:00+07:00", "series_id": SERIES,
    })
    if gap is not None:
        frame.loc[gap, ["price_idr", "obs_status", "gap_length"]] = [np.nan, "source_missing", 1]
    return frame


def _metrics() -> dict:
    return {name: {**{str(h): 0.0 for h in range(1, 8)}, "macro": 0.0, "pooled": 0.0}
            for name in ("MAE", "RMSE", "MAPE", "ME")}


def _metadata(config, train: pd.Series) -> dict:
    end = TRAIN_END.date().isoformat()
    return {
        "series_id": SERIES, "commodity_id": "beras_medium", "region_id": "sumut",
        "price_level": "konsumen_eceran", "unit": str(config.data_spec["scope"]["unit"]),
        "source_name": "kementan_panel", "source_retrieved_at": f"{end}T00:00:00+07:00",
        "data_start": train.index.min().date().isoformat(), "data_end": end,
        "n_observed": int(train.notna().sum()), "pct_missing": 0.0, "n_imputed": 0,
        "imputation_rule": "ffill_max_3_days", "feature_names": list(config.ml["features"]),
        "algorithm": "RandomForest",
        "hyperparameters": dict(config.ml["models"]["random_forest"]["fixed"]),
        "model_version": "v0.0.1", "trained_at": "2026-11-02T00:00:00+07:00",
        "split": {key: str(config.ml["split"][key]) for key in ("train_end", "val_end", "test_end")},
        "target_mode": "level", "strategy": "recursive_one_step",
        "horizon": int(config.ml["horizon"]),
        "max_lookback_days": int(config.ml["max_lookback_days"]),
        "ablation": {"E1": False, "E2": False, "E3": False},
        "missing_policy": {
            "ffill_limit_days": int(config.ml["missing"]["ffill_limit_days"]),
            "nan_tolerance_in_window": int(config.ml["missing"]["nan_tolerance_in_window"]),
            "exclude_imputed_targets": bool(config.ml["missing"]["exclude_imputed_targets"]),
            "n_imputed_days": 0, "n_imputed_labels_excluded": 0,
        },
        "train_price_min": float(train.min()), "train_price_max": float(train.max()),
        "random_state": int(config.ml["seed"]), "library_versions": artifacts._library_versions(),
        "selection": {"chosen_reason": "fixture sintetis"}, "beats_naive": True,
        "refit_scope": "train+val", "metrics_source": "train+val",
        "eval": {"n_origins": 1, "origin_start": end, "origin_end": end,
                 "exclude_imputed_targets": True,
                 "n_per_horizon": {str(h): 1 for h in range(1, int(config.ml["horizon"]) + 1)}},
        "metrics_test": _metrics(), "baseline_naive_metrics": _metrics(),
        "data_spec_version": str(config.data_spec["data_spec_version"]),
        "ml_spec_version": str(config.ml["ml_spec_version"]),
        "min_history_days": int(config.data_spec["inference"]["min_history_days"]),
        "max_staleness_days": int(config.data_spec["inference"]["max_staleness_days_warn"]),
        "config_hash": config.hash(),
    }


def _refresh_sidecar(path: Path, metadata: dict | None = None) -> None:
    sidecar_path = path.with_suffix(".meta.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if metadata:
        sidecar.update({key: metadata[key] for key in artifacts._SIDECAR_FIELDS})
    sidecar["joblib_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    sidecar["joblib_size_bytes"] = path.stat().st_size
    sidecar_path.write_text(json.dumps(sidecar, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _variant(valid: Path, name: str, change) -> None:
    target = MODELS / name
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(valid, target)
    path = target / f"model_{SERIES}.joblib"
    payload = joblib.load(path)
    change(payload["metadata"])
    joblib.dump(payload, path, compress=3)
    _refresh_sidecar(path, payload["metadata"])


def build() -> None:
    config = load_config()
    MODELS.mkdir(parents=True, exist_ok=True)
    train = _price(TRAIN_END, int(config.ml["max_lookback_days"]) + 30)
    supervised, _ = make_supervised(train, "level")
    model = make_estimator("RandomForest", {}, int(config.ml["seed"]))
    model.fit(supervised.loc[:, config.ml["features"]], supervised["target"])
    model.set_params(n_jobs=int(config.app["runtime"]["rf_predict_n_jobs"]))
    valid = MODELS / "valid"
    shutil.rmtree(valid, ignore_errors=True)
    artifacts.save_bundle(ModelBundle(model, _metadata(config, train)), valid,
                          _price(REFERENCE_DATE, 60), cfg=config)

    corrupt = MODELS / "hash_mismatch"
    shutil.rmtree(corrupt, ignore_errors=True)
    shutil.copytree(valid, corrupt)
    with (corrupt / f"model_{SERIES}.joblib").open("ab") as stream:
        stream.write(b"synthetic hash mismatch\n")
    _variant(valid, "metadata_incomplete", lambda md: md.pop("metrics_test"))
    _variant(valid, "series_id_mismatch", lambda md: md.update(
        series_id="telur_ayam_ras__sumut__konsumen_eceran", commodity_id="telur_ayam_ras"))
    _variant(valid, "feature_names_mismatch", lambda md: md.update(feature_names=["lag_1"]))
    missing = MODELS / "missing"
    missing.mkdir(exist_ok=True)
    (missing / ".gitkeep").touch()

    _layer1(_price(REFERENCE_DATE, 60)).to_csv(ROOT / "prices_long_clean.csv", index=False)
    short_days = int(config.data_spec["inference"]["min_history_days"]) - 1
    _layer1(_price(REFERENCE_DATE, short_days)).to_csv(ROOT / "prices_too_short.csv", index=False)
    _layer1(_price(REFERENCE_DATE - pd.Timedelta(days=8), 60)).to_csv(
        ROOT / "prices_stale_warning.csv", index=False)
    _layer1(_price(REFERENCE_DATE - pd.Timedelta(days=31), 60)).to_csv(
        ROOT / "prices_stale_block.csv", index=False)
    gap = _price(REFERENCE_DATE, 60)
    _layer1(gap, len(gap) - 5).to_csv(ROOT / "prices_feature_gap.csv", index=False)
    _layer1(_price(TRAIN_END - pd.Timedelta(days=1), 60)).to_csv(
        ROOT / "prices_older_than_model.csv", index=False)

    scenarios = {
        "reference_clock": REFERENCE_DATE.date().isoformat(),
        "valid": {"history": "prices_long_clean.csv", "models_dir": "models/valid"},
        "AC-F13.1_dataset_missing": {"history": "prices_missing.csv", "expected": "E-DATA-001"},
        "AC-F13.2_insufficient_history": {"history": "prices_too_short.csv", "expected": "E-DATA-002"},
        "AC-F13.3_stale_warning_8_days": {"history": "prices_stale_warning.csv", "expected": "W-STALE"},
        "AC-F13.3_stale_block_31_days": {"history": "prices_stale_block.csv", "expected": "E-DATA-003"},
        "AC-F13.4_feature_gap": {"history": "prices_feature_gap.csv", "expected": "E-DATA-004"},
        "AC-F13.5_artifact_mismatch_series": {
            "models_dir": "models/series_id_mismatch", "loader_expected": "E-ART-004",
            "service_expected": "E-SEL-002"},
        "AC-F13.5_artifact_mismatch_features": {
            "models_dir": "models/feature_names_mismatch", "expected": "E-ART-004"},
        "AC-F13.5_history_older_than_model": {"history": "prices_older_than_model.csv", "expected": "E-ART-005"},
        "AC-F13.6_artifact_missing": {
            "models_dir": "models/missing", "loader_expected": "E-ART-001", "service_expected": "E-SEL-002"},
        "AC-F13.6_artifact_hash_mismatch": {
            "models_dir": "models/hash_mismatch", "loader_expected": "E-ART-002",
            "service_expected": "E-SEL-002"},
        "AC-F13.7_unexpected_exception": {"setup": "inject an unexpected exception in the service dependency"},
        "AC-F13.8_clear_previous_outputs": {"setup": "return success, then inject failure and assert cleared outputs"},
    }
    (ROOT / "inference_scenarios.json").write_text(
        json.dumps(scenarios, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
