"""T8.7 automated UI/handler acceptance coverage using only synthetic fixtures."""
from __future__ import annotations

import html
from pathlib import Path
import logging
import re
import time

import pandas as pd
import pytest
from matplotlib._pylab_helpers import Gcf

import app
from src.config import Config, load_config
from src.errors import CATALOG, render as render_catalog
from src.registry import ModelBundle, ModelStore, scan
from src.schemas import ErrorInfo, PredictionOutcome
from src import presentation


pytestmark = pytest.mark.integration
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
MODELS = FIXTURES / "models" / "valid"
SERIES_ID = "beras_medium__sumut__konsumen_eceran"


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def valid_store(config):
    return scan(models_dir=MODELS, cfg=config)


def _with_history(config: Config, history_path: Path) -> Config:
    app_config = config.as_dict()["app"]
    app_config["paths"]["history_csv"] = str(history_path)
    return Config(data_spec=config.data_spec, ml=config.ml, app=app_config)


def _ready_outputs(config, store, history_path=FIXTURES / "prices_long_clean.csv"):
    return app.on_predict(
        "beras_medium", "sumut", config=_with_history(config, history_path), store=store,
        logger=logging.getLogger("test.app.handlers"),
    )


def _store_with_region(valid_store, *, region_id: str, series_id: str) -> ModelStore:
    original = valid_store.get_bundle(SERIES_ID)
    metadata = dict(original.metadata)
    metadata.update(series_id=series_id, region_id=region_id)
    extra = ModelBundle(model=original.model, metadata=metadata)
    return ModelStore({SERIES_ID: original, series_id: extra})


def test_dropdowns_use_only_registered_choices_and_single_region_is_fixed(config, valid_store):
    demo = app.build_app(config=config, store=valid_store, history_available=True)
    components = demo.get_config_file()["components"]
    commodity = next(component for component in components
                     if component["type"] == "dropdown" and component["props"].get("label") == "Komoditas")
    region = next(component for component in components
                  if component["type"] == "dropdown" and component["props"].get("label") == "Wilayah")
    fixed_region = next(component for component in components
                        if component["type"] == "markdown" and "Wilayah:" in component["props"].get("value", ""))
    assert [choice[1] for choice in commodity["props"]["choices"]] == ["beras_medium"]
    assert region["props"]["visible"] is False
    assert "Sumatera Utara" in fixed_region["props"]["value"]


def test_multiple_registered_regions_update_choices_and_clear_results(monkeypatch, config, valid_store):
    store = _store_with_region(
        valid_store, region_id="nasional", series_id="beras_medium__nasional__konsumen_eceran",
    )
    predict_calls = []
    monkeypatch.setattr(app.service, "predict", lambda *args, **kwargs: predict_calls.append(args))
    output = app.on_commodity_change(
        "beras_medium", config=config, store=store, initial_banner="Pilih komoditas.",
    )
    region_update, fixed_update, limitations, banner, summary, table, figure, info, metrics = output
    assert region_update["visible"] is True
    assert {choice[1] for choice in region_update["choices"]} == {"nasional", "sumut"}
    assert fixed_update["visible"] is False
    assert "Keterbatasan" not in limitations
    assert banner == "Pilih komoditas."
    assert summary == "" and table.empty and figure is None and info == "" and metrics == ""
    assert predict_calls == []


def test_empty_or_unknown_selection_returns_catalog_error_and_no_result(config, valid_store):
    for commodity, region, expected in ((None, None, "E-SEL-001"), ("unknown", "sumut", "E-SEL-002")):
        outputs = app.on_predict(
            commodity, region, config=_with_history(config, FIXTURES / "prices_long_clean.csv"),
            store=valid_store,
        )
        assert len(outputs) == 6
        assert expected in CATALOG
        assert outputs[0].startswith('<div class="fp-callout fp-error">')
        assert outputs[1] == "" and outputs[2].empty and outputs[3] is None
        assert outputs[4:] == ("", "")


def test_ui_error_banners_cover_every_block_catalog_entry_and_hide_technical_details(monkeypatch, config, valid_store):
    params = {
        "min_days": 30, "available_days": 12, "last_date": "2026-11-01",
        "window_days": 30, "missing_range": "01–02 Des 2026", "incident_id": "a1b2c3",
    }
    class Refused:
        ok = False

        def __init__(self, error):
            self.error = error

    forbidden_classes = [error_type.__name__ for error_type in __import__("src.errors", fromlist=["ERROR_CLASSES"]).ERROR_CLASSES.values()]
    for spec in CATALOG.values():
        if not spec.code.startswith("E-"):
            continue
        message, hint = render_catalog(spec.code, **{key: params[key] for key in spec.params})
        error = ErrorInfo(
            code=spec.code, severity=spec.severity, user_message=message, hint=hint,
            incident_id=params["incident_id"] if spec.code == "E-UNEXPECTED" else None,
        )
        monkeypatch.setattr(app.service, "predict", lambda *args, _error=error, **kwargs: Refused(_error))
        outputs = app.on_predict("beras_medium", "sumut", config=config, store=valid_store)
        assert len(outputs) == 6
        text = outputs[0]
        assert message in text
        assert hint in text
        visible_text = html.unescape(re.sub(r"<[^>]*>", "", text))
        for forbidden in ("/", "\\", "Traceback", ".py", *forbidden_classes):
            assert forbidden not in visible_text
        assert outputs[1] == "" and outputs[2].empty and outputs[3] is None
        assert outputs[4:] == ("", "")


def test_success_followed_by_failure_clears_all_previous_outputs(config, valid_store):
    success = _ready_outputs(config, valid_store)
    assert success[1] and not success[2].empty and success[3] is not None and success[4]
    failure = _ready_outputs(config, valid_store, FIXTURES / "prices_too_short.csv")
    assert "Data terlalu sedikit" in failure[0]
    assert failure[1] == "" and failure[2].empty and failure[3] is None
    assert failure[4:] == ("", "")


def test_request_after_error_succeeds_again(config, valid_store):
    failed = _ready_outputs(config, valid_store, FIXTURES / "prices_too_short.csv")
    assert failed[2].empty and failed[3] is None
    succeeded = _ready_outputs(config, valid_store)
    assert succeeded[1] and len(succeeded[2]) == 7 and succeeded[3] is not None


def test_stale_warning_keeps_result_but_blocking_staleness_clears_it(config, valid_store):
    warning = _ready_outputs(config, valid_store, FIXTURES / "prices_stale_warning.csv")
    assert "Data terakhir tertanggal" in warning[0]
    assert len(warning[2]) == 7 and warning[3] is not None
    blocked = _ready_outputs(config, valid_store, FIXTURES / "prices_stale_block.csv")
    assert "terlalu lama" in blocked[0]
    assert blocked[1] == "" and blocked[2].empty and blocked[3] is None


def test_summary_and_table_use_last_valid_fixture_observation(config, valid_store):
    source = pd.read_csv(FIXTURES / "prices_long_clean.csv")
    series = source.loc[source["series_id"].eq(SERIES_ID)].sort_values("date")
    last = series.iloc[-1]
    outputs = _ready_outputs(config, valid_store)
    expected_date = presentation.format_date_id(pd.Timestamp(last["date"]).date())
    expected_price = presentation.format_rupiah(float(last["price_idr"]), unit=str(last["unit"]))
    assert f"Data terakhir: {expected_date}" in outputs[1]
    assert f"Harga terakhir: {expected_price}" in outputs[1]
    assert len(outputs[2]) == 7
    assert outputs[2].iloc[0]["Tanggal"] == presentation.format_date_id(
        (pd.Timestamp(last["date"]) + pd.Timedelta(days=1)).date()
    )
    assert outputs[2].iloc[-1]["Tanggal"] == presentation.format_date_id(
        (pd.Timestamp(last["date"]) + pd.Timedelta(days=7)).date()
    )


def test_not_beating_naive_appears_in_banner_and_info(config, valid_store):
    original = valid_store.get_bundle(SERIES_ID)
    metadata = dict(original.metadata)
    metadata["beats_naive"] = False
    store = ModelStore({SERIES_ID: ModelBundle(model=original.model, metadata=metadata)})
    outputs = _ready_outputs(config, store)
    assert "tidak terbukti lebih baik" in outputs[0]
    assert "tidak terbukti lebih baik" in outputs[4]


def test_100_figures_do_not_register_pyplot_managers(config, valid_store):
    response = app.service.predict(
        "beras_medium", "sumut", store=valid_store,
        cfg=_with_history(config, FIXTURES / "prices_long_clean.csv"),
    ).response
    before = len(Gcf.get_all_fig_managers())
    for _ in range(100):
        presentation.render_figure(response, history_days=90)
    assert len(Gcf.get_all_fig_managers()) == before


def test_warm_prediction_and_render_meet_five_second_target(config, valid_store):
    _ready_outputs(config, valid_store)
    started = time.perf_counter()
    outputs = _ready_outputs(config, valid_store)
    elapsed = time.perf_counter() - started
    assert len(outputs[2]) == 7
    assert elapsed <= 5.0, f"warm predict-and-render took {elapsed:.3f}s"
