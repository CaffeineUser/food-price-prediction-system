"""T8.6 minimal local app and fixed handler contract checks."""
import logging

import gradio as gr
import pandas as pd
import pytest

import app
from src.config import load_config
from src.registry import ModelStore


pytestmark = pytest.mark.unit


def test_build_app_stays_available_with_empty_registry():
    demo = app.build_app(config=load_config(), store=ModelStore({}), history_available=True)
    assert isinstance(demo, gr.Blocks)
    config = demo.get_config_file()
    components = config["components"]
    button = next(component for component in components
                  if component["type"] == "button" and component["props"].get("value") == "Prediksi")
    banner = next(component for component in components
                  if component["type"] == "markdown" and "Tidak ada model yang tersedia" in component["props"].get("value", ""))
    assert button["props"]["interactive"] is False
    assert "fp-callout fp-info" in banner["props"]["value"]
    assert len(demo.fns) == 3
    click_events = [
        event for event in config["dependencies"]
        if event["targets"] and event["targets"][0][1] == "click"
    ]
    assert len(click_events) == 1
    assert click_events[0]["trigger_mode"] == "once"
    assert len(click_events[0]["outputs"]) == 6


def test_build_app_disables_prediction_when_history_is_unavailable():
    demo = app.build_app(config=load_config(), store=ModelStore({}), history_available=False)
    button = next(component for component in demo.get_config_file()["components"]
                  if component["type"] == "button" and component["props"].get("value") == "Prediksi")
    assert button["props"]["interactive"] is False


def test_on_predict_refusal_always_clears_all_six_outputs():
    outputs = app.on_predict(
        None, None, config=load_config(), store=ModelStore({}), logger=logging.getLogger("test.app"),
    )
    assert len(outputs) == 6
    banner, summary, table, figure, info, metrics = outputs
    assert "Komoditas belum dipilih." in banner
    assert summary == ""
    assert isinstance(table, pd.DataFrame) and table.empty
    assert list(table.columns) == ["Hari ke-", "Tanggal", "Estimasi harga", "Satuan"]
    assert figure is None
    assert info == ""
    assert metrics == ""


def test_on_predict_catches_rendering_failure_and_returns_safe_error(monkeypatch):
    class SuccessfulOutcome:
        ok = True
        response = object()

    monkeypatch.setattr(app.service, "predict", lambda *args, **kwargs: SuccessfulOutcome())
    monkeypatch.setattr(app.presentation, "render_banner", lambda response: (_ for _ in ()).throw(RuntimeError("private detail")))
    outputs = app.on_predict(
        "beras_medium", "sumut", config=load_config(), store=ModelStore({}),
        logger=logging.getLogger("test.app.render-failure"),
    )
    assert len(outputs) == 6
    assert "Terjadi kesalahan tak terduga." in outputs[0]
    assert "private detail" not in outputs[0]
    assert outputs[1] == "" and outputs[2].empty and outputs[3] is None
    assert outputs[4:] == ("", "")

