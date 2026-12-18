"""Read-only history loading, metadata, and mtime-cache behavior (T7.2)."""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path

import pandas as pd
import pytest

from src.config import Config, load_config
from src.errors import HistoryNotFoundError
from src.history import clear_history_cache, load_history


pytestmark = pytest.mark.unit
FIXTURES = Path(__file__).parents[1] / "fixtures"
SERIES = "beras_medium__sumut__konsumen_eceran"


def _config_for(path: Path) -> Config:
    config = load_config()
    app = config.as_dict()["app"]
    app["paths"]["history_csv"] = str(path)
    return replace(config, app=app)


@pytest.fixture(autouse=True)
def _reset_cache():
    clear_history_cache()
    yield
    clear_history_cache()


def test_load_history_returns_continuous_prices_and_source_metadata_without_writing():
    path = FIXTURES / "prices_long_clean.csv"
    before = path.read_bytes()

    result = load_history(SERIES, cfg=_config_for(path))

    assert isinstance(result.prices, pd.Series)
    assert result.prices.index.is_monotonic_increasing
    assert result.prices.index.is_unique
    assert result.prices.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()
    assert len(result.prices) == 60
    assert result.unit == "kg"
    assert result.source_name == "kementan_panel"
    assert result.retrieved_at == "2026-12-18T00:00:00+07:00"
    assert result.data_spec_version == str(load_config().data_spec["data_spec_version"])
    assert path.read_bytes() == before


def test_load_history_keeps_internal_gap_and_stops_at_latest_valid_day(tmp_path):
    frame = pd.read_csv(FIXTURES / "prices_feature_gap.csv")
    end = pd.Timestamp(frame["date"].max())
    frame.loc[frame.index[-1], ["obs_status", "is_imputed"]] = ["imputed_ffill", True]
    frame = pd.concat([frame, pd.DataFrame([{
        **frame.iloc[-1].to_dict(), "date": (end + pd.Timedelta(days=1)).date().isoformat(),
        "price_idr": float("nan"), "obs_status": "missing", "is_imputed": False,
        "retrieved_at": None,
    }])], ignore_index=True)
    path = tmp_path / "history.csv"
    frame.to_csv(path, index=False)

    result = load_history(SERIES, cfg=_config_for(path))

    assert result.prices.index.max() == end
    assert result.prices.isna().sum() == 1
    assert result.prices.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()


def test_load_history_reads_only_the_requested_series(tmp_path):
    frame = pd.read_csv(FIXTURES / "prices_long_clean.csv")
    other = frame.copy()
    other["series_id"] = "telur_ayam_ras__sumut__konsumen_eceran"
    other["price_idr"] = -1.0
    path = tmp_path / "history.csv"
    pd.concat([frame, other], ignore_index=True).to_csv(path, index=False)

    result = load_history(SERIES, cfg=_config_for(path))

    assert result.prices.gt(0).all()
    assert len(result.prices) == len(frame)


@pytest.mark.parametrize("series_id", [SERIES, "unknown__sumut__konsumen_eceran"])
def test_missing_file_or_series_raises_typed_history_error(tmp_path, series_id):
    with pytest.raises(HistoryNotFoundError) as error:
        load_history(series_id, cfg=_config_for(tmp_path / "absent.csv"))
    assert error.value.code == "E-DATA-001"


def test_unreadable_or_incomplete_csv_raises_typed_history_error(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text("not,a,layer1,schema\n1,2,3,4\n", encoding="utf-8")

    with pytest.raises(HistoryNotFoundError) as error:
        load_history(SERIES, cfg=_config_for(path))

    assert error.value.code == "E-DATA-001"


def test_history_file_is_reloaded_when_mtime_changes_without_restart(tmp_path):
    path = tmp_path / "history.csv"
    frame = pd.read_csv(FIXTURES / "prices_long_clean.csv")
    frame.to_csv(path, index=False)
    config = _config_for(path)
    first = load_history(SERIES, cfg=config)
    previous_mtime = path.stat().st_mtime_ns
    frame.loc[frame.index[-1], "price_idr"] += 123.0
    frame.to_csv(path, index=False)
    os.utime(path, ns=(previous_mtime + 2_000_000_000, previous_mtime + 2_000_000_000))

    refreshed = load_history(SERIES, cfg=config)

    assert refreshed.prices.iloc[-1] == pytest.approx(first.prices.iloc[-1] + 123.0)
