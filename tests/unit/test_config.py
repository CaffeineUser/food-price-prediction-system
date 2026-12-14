"""T0.2 — tes unit untuk src/config.py (DoD: ConfigError jelas, hash stabil dan sensitif)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from src.config import (
    APP_RULES,
    DATA_SPEC_RULES,
    DEFAULT_APP_PATH,
    DEFAULT_DATA_SPEC_PATH,
    DEFAULT_ML_PATH,
    ML_RULES,
    Config,
    ConfigError,
    load_config,
)

pytestmark = pytest.mark.unit

FILES = {"data_spec": DEFAULT_DATA_SPEC_PATH, "ml": DEFAULT_ML_PATH, "app": DEFAULT_APP_PATH}
RULES = {"data_spec": DATA_SPEC_RULES, "ml": ML_RULES, "app": APP_RULES}


def _raw(which: str) -> dict:
    return yaml.safe_load(FILES[which].read_text(encoding="utf-8"))


def _set(d: dict, path: str, value) -> None:
    keys = path.split(".")
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value


def _del(d: dict, path: str) -> None:
    keys = path.split(".")
    for k in keys[:-1]:
        d = d[k]
    del d[keys[-1]]


def _load_with(tmp_path: Path, which: str, mutate) -> Config:
    """Salin ketiga berkas asli ke tmp_path, ubah satu, lalu muat."""
    raws = {k: _raw(k) for k in FILES}
    mutate(raws[which])
    paths = {}
    for k, data in raws.items():
        p = tmp_path / f"{k}.yaml"
        p.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        paths[k] = p
    return load_config(paths["data_spec"], paths["ml"], paths["app"])


# ----------------------------------------------------------------------------- valid
def test_valid_config_loads():
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.ml["split"]["train_end"] < cfg.ml["split"]["val_end"] < cfg.ml["split"]["test_end"]
    assert cfg.data_spec["scope"]["region_id"] == "sumut"
    assert cfg.app["runtime"]["timezone"] == "Asia/Jakarta"
    # daftar menjadi tuple
    assert isinstance(cfg.ml["features"], tuple)
    assert isinstance(cfg.ml["models"]["random_forest"]["grid"]["max_depth"], tuple)


def test_every_rule_path_exists_in_shipped_files():
    for which, rules in RULES.items():
        raw = _raw(which)
        for path in rules:
            cur = raw
            for part in path.split("."):
                assert part in cur, f"{which}: kunci '{path}' tidak ada di berkas"
                cur = cur[part]


def test_config_is_immutable():
    cfg = load_config()
    with pytest.raises(Exception):
        cfg.ml = {}                                   # dataclass frozen
    with pytest.raises(TypeError):
        cfg.ml["seed"] = 1                            # pemetaan baca-saja
    with pytest.raises(TypeError):
        cfg.ml["split"]["train_end"] = "2000-01-01"   # bersarang juga baca-saja
    with pytest.raises(AttributeError):
        cfg.ml["features"].append("x")                # tuple, bukan list
    # salinan biasa (as_dict) boleh diubah tanpa memengaruhi objek
    before = cfg.hash()
    d = cfg.as_dict()
    d["ml"]["seed"] = d["ml"]["seed"] + 1
    assert cfg.hash() == before


# ----------------------------------------------------------------------------- kunci hilang
@pytest.mark.parametrize("which", ["data_spec", "ml", "app"])
def test_every_required_key_missing_raises_config_error(tmp_path, which):
    for path in RULES[which]:
        with pytest.raises(ConfigError, match=re.escape(f"kunci wajib hilang: '{path}'")):
            _load_with(tmp_path, which, lambda d, p=path: _del(d, p))


def test_missing_file_raises_config_error(tmp_path):
    with pytest.raises(ConfigError, match="tidak dapat dibaca"):
        load_config(ml_path=tmp_path / "tidak_ada.yaml")


def test_malformed_yaml_raises_config_error(tmp_path):
    bad = tmp_path / "ml.yaml"
    bad.write_text("seed: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML tidak valid"):
        load_config(ml_path=bad)


def test_non_mapping_yaml_raises_config_error(tmp_path):
    bad = tmp_path / "ml.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="pemetaan YAML"):
        load_config(ml_path=bad)


# ----------------------------------------------------------------------------- di luar rentang
OUT_OF_RANGE = [
    ("data_spec", "ffill_limit_days", -1),
    ("data_spec", "ffill_limit_days", 1.5),
    ("data_spec", "gate.max_pct_missing_raw", 1.5),
    ("data_spec", "gate.max_pct_imputed", -0.1),
    ("data_spec", "gate.v14_median_window_days", 0),
    ("data_spec", "gate.v14_shift_warn_pct", 0),
    ("data_spec", "gate.min_train_rows", 0),
    ("data_spec", "outlier.daily_change_flag_pct", 0),
    ("data_spec", "inference.max_staleness_days_warn", True),          # bool bukan int
    ("data_spec", "scope.commodities", []),
    ("data_spec", "scope.commodities", ["a", "a"]),
    ("ml", "seed", -1),
    ("ml", "horizon", 0),
    ("ml", "horizon", "7"),
    ("ml", "split.val_end", "2026-13-40"),
    ("ml", "split.test_frac", 0),
    ("ml", "split.test_frac", 1),
    ("ml", "cv.folds", 1),
    ("ml", "ablation.E1_adopt_if_mae_leq", 1.5),
    ("ml", "ablation.E2_E3_drop_if_mae_leq", 0.9),
    ("ml", "eval.mape_eps", 0),
    ("ml", "selection.cv_min_win_rate", 1.2),
    ("ml", "selection.tie_band_rel", 1),
    ("ml", "models.random_forest.grid", {"max_depth": []}),
    ("ml", "forecast_guards.reject_nonpositive", "ya"),
    ("ml", "leakage_alarm.h1_skill_vs_naive_gt", 0),
    ("app", "ui.launch.server_port", 70000),
    ("app", "ui.launch.server_port", 0),
    ("app", "ui.plot_history_days", 0),
    ("app", "runtime.timezone", "Mars/Olympus"),
    ("app", "runtime.rf_predict_n_jobs", 0),
    ("app", "paths.models_dir", ""),
]


@pytest.mark.parametrize("which,path,bad", OUT_OF_RANGE)
def test_out_of_range_values_are_rejected(tmp_path, which, path, bad):
    with pytest.raises(ConfigError, match=re.escape(f"'{path}'")):
        _load_with(tmp_path, which, lambda d: _set(d, path, bad))


CROSS_CASES = [
    ("ml", "split.val_end", "2025-01-01", "berurutan"),                        # val_end < train_end
    ("ml", "cv.folds", 5, "cv.folds harus sama"),
    ("ml", "min_history_days", 31, "min_history_days harus sama"),
    ("ml", "missing.ffill_limit_days", 2, "ffill_limit_days harus sama"),
    ("ml", "eval.exclude_imputed_targets", False, "exclude_imputed_targets harus sama"),
    ("ml", "forecast_guards.suspicious_daily_change_pct", 0.40, "harus sama dengan data_spec"),
    ("ml", "target_mode_candidates", ["level", "log"], "target_mode_candidates"),
    ("data_spec", "inference.max_staleness_days_warn", 99, "max_staleness_days_warn"),
]


@pytest.mark.parametrize("which,path,bad,msg", CROSS_CASES)
def test_cross_file_inconsistency_is_rejected(tmp_path, which, path, bad, msg):
    with pytest.raises(ConfigError, match=msg):
        _load_with(tmp_path, which, lambda d: _set(d, path, bad))


# ----------------------------------------------------------------------------- hash
def test_hash_is_identical_across_calls_and_loads():
    a, b = load_config(), load_config()
    h = a.hash()
    assert re.fullmatch(r"[0-9a-f]{64}", h)
    assert a.hash() == h == a.hash() == b.hash()


def test_hash_changes_when_any_single_value_changes(tmp_path):
    base = load_config().hash()
    changes = [
        ("data_spec", "gate.min_train_rows", _raw("data_spec")["gate"]["min_train_rows"] + 1),
        ("ml", "seed", _raw("ml")["seed"] + 1),
        ("ml", "selection.tie_band_rel", 0.03),
        ("app", "ui.plot_history_days", _raw("app")["ui"]["plot_history_days"] + 1),
    ]
    for which, path, value in changes:
        cfg = _load_with(tmp_path, which, lambda d, p=path, v=value: _set(d, p, v))
        assert cfg.hash() != base, f"hash tidak berubah ketika {which}.{path} diubah"


def test_hash_ignores_key_order_and_formatting(tmp_path):
    base = load_config().hash()
    raws = {k: _raw(k) for k in FILES}
    paths = {}
    for k, data in raws.items():
        reordered = dict(reversed(list(data.items())))      # urutan kunci dibalik
        p = tmp_path / f"{k}.yaml"
        p.write_text("# komentar baru\n" + yaml.safe_dump(reordered, allow_unicode=True, sort_keys=False),
                     encoding="utf-8")
        paths[k] = p
    assert load_config(paths["data_spec"], paths["ml"], paths["app"]).hash() == base


def test_hash_changes_when_value_changes_in_each_file(tmp_path):
    base = load_config().hash()
    h_ml = _load_with(tmp_path, "ml", lambda d: _set(d, "seed", 7)).hash()
    h_ds = _load_with(tmp_path, "data_spec", lambda d: _set(d, "min_segment_days", 61)).hash()
    h_app = _load_with(tmp_path, "app", lambda d: _set(d, "ui.language", "en")).hash()
    assert len({base, h_ml, h_ds, h_app}) == 4


# ----------------------------------------------------------------------------- tanpa ambang di kode
def test_no_threshold_values_hardcoded_in_config_module():
    """config.py hanya memuat aturan bentuk; nilai ambang proyek tidak boleh ada di kode."""
    src = (Path(__file__).resolve().parents[2] / "src" / "config.py").read_text(encoding="utf-8")
    for needle in ("0.15", "0.98", "1.02", "0.75", "66", "731", "2026-01-30", "2026-07-06", "7860", "Asia/Jakarta"):
        assert needle not in src, f"nilai konfigurasi '{needle}' muncul di src/config.py"
