"""T8.3 Matplotlib OO chart contract."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.presentation import render_figure, render_table
from src.schemas import ForecastResult, PredictionResponse


pytestmark = pytest.mark.unit


@pytest.fixture
def response_with_history():
    origin = pd.Timestamp("2026-12-10")
    dates = pd.date_range(origin - pd.Timedelta(days=7), origin, freq="D")
    prices = [12000.0, 12100.0, np.nan, 12500.0, 13000.0, 13500.0, 14000.0, 14250.0]
    forecast = ForecastResult(
        series_id="beras_medium__sumut__konsumen_eceran",
        origin_date=origin,
        dates=tuple(pd.date_range(origin + pd.Timedelta(days=1), periods=7)),
        values=tuple(14250.4 + day for day in range(1, 8)),
        flags=("", "", "", "", "", "", ""),
        model_version="v1",
        algorithm="Random Forest",
        target_mode="level",
    )
    return PredictionResponse(
        series_id=forecast.series_id,
        commodity="beras_medium",
        region="sumatera_utara",
        price_level="konsumen_eceran",
        unit="kg",
        origin_date=origin,
        last_price=14250.0,
        forecast=forecast,
        history=tuple(zip(dates, prices)),
    )


def test_render_figure_uses_agg_oo_lines_gap_and_configured_history_window(response_with_history):
    figure = render_figure(response_with_history, history_days=7)
    assert isinstance(figure, Figure)
    assert isinstance(figure.canvas, FigureCanvasAgg)
    assert figure.get_facecolor() == (1.0, 1.0, 1.0, 1.0)

    axis = figure.axes[0]
    assert len(axis.lines) == 3
    actual, forecast, marker = axis.lines
    assert actual.get_linestyle() == "-"
    assert actual.get_marker() == "None"
    assert any(np.isnan(actual.get_ydata()))
    assert len(actual.get_xdata()) == 7
    assert forecast.get_linestyle() == "--"
    assert forecast.get_marker() == "o"
    assert forecast.get_ydata().tolist() == [14250, 14251, 14252, 14253, 14254, 14255, 14256, 14257]
    assert marker.get_label() == "Data terakhir"
    assert marker.get_linestyle() == ":"
    assert axis.get_title() == "Beras Medium — Sumatera Utara: harga aktual dan estimasi 7 hari"
    assert axis.get_xlabel() == "Tanggal"
    assert axis.get_ylabel() == "Harga (Rp/kg)"
    assert len(axis.get_xticks()) <= 6

    figure.canvas.draw()
    assert all("Des" in label.get_text() for label in axis.get_xticklabels() if label.get_text())
    assert all("." in label.get_text() or label.get_text().isdigit() for label in axis.get_yticklabels())
    assert "Grafik menampilkan harga aktual 04 Des 2026 s.d. 10 Des 2026" in figure.texts[0].get_text()
    assert "estimasi 11 Des 2026 s.d. 17 Des 2026" in figure.texts[0].get_text()

    table_values = render_table(response_with_history)["Estimasi harga"].tolist()
    assert table_values == [f"Rp {value:,}".replace(",", ".") for value in forecast.get_ydata()[1:]]


def test_render_figure_limits_history_by_calendar_days(response_with_history):
    figure = render_figure(response_with_history, history_days=3)
    assert len(figure.axes[0].lines[0].get_xdata()) == 3


@pytest.mark.parametrize("history_days", [0, -1, 1.5, True])
def test_render_figure_rejects_invalid_history_window(response_with_history, history_days):
    with pytest.raises(ValueError):
        render_figure(response_with_history, history_days=history_days)


def test_render_figure_source_does_not_import_pyplot():
    module = ast.parse(Path("src/presentation.py").read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(name == "matplotlib.pyplot" or name.startswith("matplotlib.pyplot.") for name in imported)

