"""Pemuat dan validator konfigurasi (T0.2; architecture.md §11, NFR-MNT-002).

Seluruh ambang berada di tiga berkas YAML; modul ini TIDAK memuat nilai ambang apa pun.
Yang ada di sini hanya aturan *bentuk* (kunci wajib, tipe, batas kewajaran struktural).

    cfg = load_config()
    cfg.ml["split"]["train_end"]      # akses baca-saja
    cfg.hash()                        # hash stabil dari ketiga konfigurasi efektif

``ConfigError`` didefinisikan di ``src/errors.py`` (``OfflineError``, kode keluar 4) dan diekspor ulang di sini.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import yaml

from src.errors import ConfigError  # noqa: F401 - diekspor ulang agar `from src.config import ConfigError` tetap berlaku

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_SPEC_PATH = PROJECT_ROOT / "data" / "data_spec_config.yaml"
DEFAULT_ML_PATH = PROJECT_ROOT / "config" / "ml_config.yaml"
DEFAULT_APP_PATH = PROJECT_ROOT / "config" / "app_config.yaml"


# --------------------------------------------------------------------------- aturan bentuk
# Rule = (kind, lo, hi, lo_open, hi_open). Batas hanya struktural (mis. >= 0, pecahan dalam (0,1]).
def _str():                       return ("str", None, None, False, False)
def _bool():                      return ("bool", None, None, False, False)
def _date():                      return ("date", None, None, False, False)
def _strlist():                   return ("strlist", None, None, False, False)
def _int(lo=None, hi=None):       return ("int", lo, hi, False, False)
def _num(lo=None, hi=None, lo_open=False, hi_open=False):
    return ("num", lo, hi, lo_open, hi_open)
def _grid():                      return ("grid", None, None, False, False)
def _fixed():                     return ("fixed", None, None, False, False)
def _tz():                        return ("tz", None, None, False, False)


DATA_SPEC_RULES: dict[str, tuple] = {
    "data_spec_version": _str(),
    "scope.primary_source_candidate": _str(),
    "scope.comparison_source_descriptive": _str(),
    "scope.region_id": _str(),
    "scope.region_name": _str(),
    "scope.price_level": _str(),
    "scope.unit": _str(),
    "scope.commodities": _strlist(),
    "price_level": _str(),
    "frequency": _str(),
    "ffill_limit_days": _int(0),
    "max_gap_days_before_segment": _int(1),
    "min_segment_days": _int(1),
    "gate.min_calendar_days": _int(1),
    "gate.max_pct_missing_raw": _num(0, 1),
    "gate.max_calendar_gap_days": _int(1),
    "gate.max_pct_imputed": _num(0, 1),
    "gate.min_train_rows": _int(1),
    "gate.min_test_rows": _int(1),
    "gate.v14_median_window_days": _int(1),
    "gate.v14_shift_warn_pct": _num(0, None, lo_open=True),
    "inference.min_history_days": _int(1),
    "inference.nan_tolerance_in_window": _int(0),
    "inference.max_staleness_days_warn": _int(0),
    "inference.max_staleness_days_block": _int(0),
    "outlier.daily_change_flag_pct": _num(0, None, lo_open=True),
    "outlier.constant_streak_warn_days": _int(1),
    "outlier.plausible_bounds_median_ratio.min_ratio": _num(0, None, lo_open=True),
    "outlier.plausible_bounds_median_ratio.max_ratio": _num(0, None, lo_open=True),
}

ML_RULES: dict[str, tuple] = {
    "ml_spec_version": _str(),
    "seed": _int(0),
    "horizon": _int(1),
    "strategy": _str(),
    "target_mode_candidates": _strlist(),
    "features": _strlist(),
    "max_lookback_days": _int(1),
    "min_history_days": _int(1),
    "missing.ffill_limit_days": _int(0),
    "missing.nan_tolerance_in_window": _int(0),
    "missing.exclude_imputed_targets": _bool(),
    "split.train_end": _date(),
    "split.val_end": _date(),
    "split.test_end": _date(),
    "split.test_frac": _num(0, 1, True, True),
    "split.val_frac": _num(0, 1, True, True),
    "split.min_test_days": _int(1),
    "split.min_val_days": _int(1),
    "split.origin_step_days": _int(1),
    "cv.folds": _int(2),
    "cv.block_days": _int(1),
    "ablation.E1_adopt_if_mae_leq": _num(0, 1, True, False),   # adopsi E1 hanya bila lebih baik
    "ablation.E2_E3_drop_if_mae_leq": _num(1, None),            # toleransi >= 1 (tidak lebih buruk)
    "eval.exclude_imputed_targets": _bool(),
    "eval.report_sensitivity_with_imputed": _bool(),
    "eval.mape_eps": _num(0, None, lo_open=True),
    "eval.bootstrap.enabled": _bool(),
    "eval.bootstrap.block_len": _int(1),
    "eval.bootstrap.n_boot": _int(1),
    "eval.bootstrap.seed": _int(0),
    "selection.beats_naive_min_skill": _num(0, 1, False, True),
    "selection.worse_than_naive_max_skill": _num(-1, 0, True, False),
    "selection.cv_folds": _int(2),
    "selection.cv_min_win_rate": _num(0, 1, True, False),
    "selection.horizon_tolerance_vs_naive": _num(1, None),
    "selection.tie_band_rel": _num(0, 1, False, True),
    "selection.tie_order": _strlist(),
    "models.random_forest.initial": _fixed(),
    "models.random_forest.fixed": _fixed(),
    "models.random_forest.grid": _grid(),
    "models.gradient_boosting.initial": _fixed(),
    "models.gradient_boosting.fixed": _fixed(),
    "models.gradient_boosting.grid": _grid(),
    "forecast_guards.reject_nonpositive": _bool(),
    "forecast_guards.suspicious_daily_change_pct": _num(0, None, lo_open=True),
    "leakage_alarm.h1_skill_vs_naive_gt": _num(0, 1, True, False),
}

APP_RULES: dict[str, tuple] = {
    "paths.models_dir": _str(),
    "paths.history_csv": _str(),
    "paths.log_dir": _str(),
    "ui.language": _str(),
    "ui.plot_history_days": _int(1),
    "ui.show_horizon_metrics": _bool(),
    "ui.launch.server_name": _str(),
    "ui.launch.server_port": _int(1, 65535),     # rentang port TCP (protokol), bukan ambang proyek
    "ui.launch.share": _bool(),
    "ui.queue.default_concurrency_limit": _int(1),
    "runtime.timezone": _tz(),
    "runtime.rf_predict_n_jobs": _int(1),
    "attribution.source_text": _str(),
}

_MISSING = object()


def _get(d: Mapping[str, Any], path: str) -> Any:
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_value(label: str, path: str, value: Any, rule: tuple) -> None:
    kind, lo, hi, lo_open, hi_open = rule
    where = f"{label}: '{path}'"

    def fail(msg: str) -> None:
        raise ConfigError(f"{where} {msg} (nilai: {value!r})")

    if kind == "str":
        if not isinstance(value, str) or not value.strip():
            fail("harus berupa teks tidak kosong")
    elif kind == "bool":
        if not isinstance(value, bool):
            fail("harus berupa boolean (true/false)")
    elif kind == "date":
        if not isinstance(value, str):
            fail("harus berupa teks tanggal ISO 'YYYY-MM-DD' (beri tanda kutip di YAML)")
        try:
            date.fromisoformat(value)
        except ValueError:
            fail("bukan tanggal ISO yang valid")
    elif kind == "strlist":
        if (not isinstance(value, list) or not value
                or not all(isinstance(x, str) and x.strip() for x in value)):
            fail("harus berupa daftar teks tidak kosong")
        if len(set(value)) != len(value):
            fail("tidak boleh memuat duplikat")
    elif kind in ("int", "num"):
        ok = _is_int(value) if kind == "int" else _is_num(value)
        if not ok:
            fail("harus berupa bilangan bulat" if kind == "int" else "harus berupa bilangan")
        if lo is not None and (value <= lo if lo_open else value < lo):
            fail(f"di bawah batas bawah ({'>' if lo_open else '>='} {lo})")
        if hi is not None and (value >= hi if hi_open else value > hi):
            fail(f"di atas batas atas ({'<' if hi_open else '<='} {hi})")
    elif kind == "fixed":
        if not isinstance(value, Mapping) or not value:
            fail("harus berupa pemetaan parameter tidak kosong")
    elif kind == "grid":
        if (not isinstance(value, Mapping) or not value
                or not all(isinstance(v, list) and v for v in value.values())):
            fail("harus berupa pemetaan parameter -> daftar nilai tidak kosong")
    elif kind == "tz":
        if not isinstance(value, str):
            fail("harus berupa nama zona waktu IANA")
        try:
            ZoneInfo(value)
        except Exception:
            fail("bukan zona waktu IANA yang dikenal")
    else:  # pragma: no cover - kesalahan pemrograman aturan
        raise AssertionError(f"jenis aturan tidak dikenal: {kind}")


def _validate(label: str, cfg: Mapping[str, Any], rules: dict[str, tuple]) -> None:
    for path, rule in rules.items():
        value = _get(cfg, path)
        if value is _MISSING:
            raise ConfigError(f"{label}: kunci wajib hilang: '{path}'")
        _check_value(label, path, value, rule)


def _validate_cross(data_spec: Mapping, ml: Mapping, app: Mapping) -> None:
    """Konsistensi struktural antarkonfigurasi (tanpa menyebut nilai ambang tertentu)."""
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ConfigError(f"Konfigurasi tidak konsisten: {msg}")

    s = ml["split"]
    need(date.fromisoformat(s["train_end"]) < date.fromisoformat(s["val_end"])
         < date.fromisoformat(s["test_end"]),
         "split.train_end < split.val_end < split.test_end harus berurutan menaik")
    need(data_spec["inference"]["max_staleness_days_warn"]
         <= data_spec["inference"]["max_staleness_days_block"],
         "inference.max_staleness_days_warn tidak boleh melebihi max_staleness_days_block")
    b = data_spec["outlier"]["plausible_bounds_median_ratio"]
    need(b["min_ratio"] < b["max_ratio"], "plausible_bounds min_ratio harus < max_ratio")
    need(ml["cv"]["folds"] == ml["selection"]["cv_folds"],
         "cv.folds harus sama dengan selection.cv_folds")
    need(ml["min_history_days"] == data_spec["inference"]["min_history_days"],
         "ml.min_history_days harus sama dengan data_spec inference.min_history_days")
    need(ml["missing"]["ffill_limit_days"] == data_spec["ffill_limit_days"],
         "ml.missing.ffill_limit_days harus sama dengan data_spec ffill_limit_days")
    need(ml["missing"]["nan_tolerance_in_window"] == data_spec["inference"]["nan_tolerance_in_window"],
         "ml.missing.nan_tolerance_in_window harus sama dengan data_spec inference.nan_tolerance_in_window")
    need(ml["missing"]["exclude_imputed_targets"] == ml["eval"]["exclude_imputed_targets"],
         "missing.exclude_imputed_targets harus sama dengan eval.exclude_imputed_targets")
    need(ml["forecast_guards"]["suspicious_daily_change_pct"]
         == data_spec["outlier"]["daily_change_flag_pct"],
         "forecast_guards.suspicious_daily_change_pct harus sama dengan data_spec outlier.daily_change_flag_pct")
    need(set(ml["target_mode_candidates"]) <= {"level", "diff_lag1"},
         "target_mode_candidates hanya boleh berisi 'level' dan/atau 'diff_lag1'")
    need(ml["selection"]["worse_than_naive_max_skill"] < ml["selection"]["beats_naive_min_skill"],
         "selection.worse_than_naive_max_skill harus < beats_naive_min_skill")


# --------------------------------------------------------------------------- objek Config
def _freeze(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


def _thaw(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _thaw(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_thaw(v) for v in obj]
    return obj


@dataclass(frozen=True)
class Config:
    """Konfigurasi efektif yang immutable (pemetaan baca-saja, daftar menjadi tuple)."""

    data_spec: Mapping[str, Any]
    ml: Mapping[str, Any]
    app: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Salinan biasa (mutabel) dari ketiga konfigurasi efektif."""
        return {"data_spec": _thaw(self.data_spec), "ml": _thaw(self.ml), "app": _thaw(self.app)}

    def hash(self) -> str:
        """SHA-256 heksadesimal atas JSON kanonik (kunci terurut) ketiga konfigurasi efektif.

        Bergantung pada isi, bukan pada urutan kunci, komentar, atau spasi berkas YAML.
        """
        canonical = json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=False,
                               separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_yaml(label: str, path: Path) -> dict[str, Any]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"{label}: berkas tidak dapat dibaca ({Path(path).name}): {exc.strerror or exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{label}: YAML tidak valid ({Path(path).name}): {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{label}: isi berkas harus berupa pemetaan YAML ({Path(path).name})")
    return data


def load_config(data_spec_path: Path | str | None = None,
                ml_path: Path | str | None = None,
                app_path: Path | str | None = None) -> Config:
    """Muat, validasi, dan bekukan ketiga konfigurasi. Melempar ``ConfigError`` bila tidak valid."""
    paths = {
        "data_spec_config.yaml": Path(data_spec_path or DEFAULT_DATA_SPEC_PATH),
        "ml_config.yaml": Path(ml_path or DEFAULT_ML_PATH),
        "app_config.yaml": Path(app_path or DEFAULT_APP_PATH),
    }
    data_spec = _read_yaml("data_spec_config.yaml", paths["data_spec_config.yaml"])
    ml = _read_yaml("ml_config.yaml", paths["ml_config.yaml"])
    app = _read_yaml("app_config.yaml", paths["app_config.yaml"])
    _validate("data_spec_config.yaml", data_spec, DATA_SPEC_RULES)
    _validate("ml_config.yaml", ml, ML_RULES)
    _validate("app_config.yaml", app, APP_RULES)
    _validate_cross(data_spec, ml, app)
    return Config(data_spec=_freeze(data_spec), ml=_freeze(ml), app=_freeze(app))


if __name__ == "__main__":  # pemeriksaan cepat: python -m src.config
    cfg = load_config()
    print("Konfigurasi valid. hash =", cfg.hash())
