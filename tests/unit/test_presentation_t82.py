"""T8.2 pure presentation renderers; no Gradio components are imported."""
from datetime import date

import pandas as pd
import pytest

from src.errors import InvalidSelectionError
from src.presentation import (
    callout_css,
    render_banner,
    render_error,
    render_limitations,
    render_summary,
    render_table,
)
from src.schemas import ErrorInfo, ForecastResult, PredictionResponse, Warning


pytestmark = pytest.mark.unit


@pytest.fixture
def response():
    origin = pd.Timestamp("2026-12-10")
    forecast = ForecastResult(
        series_id="beras_medium__sumut__konsumen_eceran",
        origin_date=origin,
        dates=tuple(pd.date_range(origin + pd.Timedelta(days=1), periods=7)),
        values=tuple(14250.0 + day for day in range(1, 8)),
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
    )


def test_render_banner_has_estimate_notice_and_orders_only_supported_warnings(response):
    response = PredictionResponse(
        series_id=response.series_id,
        commodity=response.commodity,
        region=response.region,
        price_level=response.price_level,
        unit=response.unit,
        origin_date=response.origin_date,
        last_price=response.last_price,
        forecast=response.forecast,
        warnings=(
            Warning.from_code("W-OUT-OF-RANGE"),
            Warning.from_code("W-JUMP", day=3),
            Warning.from_code("W-NOT-BEAT-NAIVE"),
            Warning.from_code("W-STALE", last_date="2026-12-01", days=9),
            Warning.from_code("W-LIB-VERSION"),
        ),
    )
    rendered = render_banner(response)
    assert "bukan harga aktual" in rendered
    assert "bukan harga resmi" in rendered.casefold()
    assert "bukan jaminan" in rendered.casefold()
    assert "Kesalahan dapat membesar" in rendered
    ordered = [rendered.index(code_text) for code_text in (
        "Data terakhir tertanggal", "tidak terbukti lebih baik", "hari ke-3", "di luar rentang",
    )]
    assert ordered == sorted(ordered)
    assert "Versi pustaka" not in rendered
    assert rendered.count("fp-callout fp-warn") == 4


def test_render_error_uses_error_catalog_fields_and_expected_callout():
    error = ErrorInfo.from_error(InvalidSelectionError("E-SEL-001"))
    rendered = render_error(error)
    assert "fp-callout fp-error" in rendered
    assert "⛔ Tidak dapat memprediksi" in rendered
    assert "Komoditas belum dipilih." in rendered
    assert "Yang dapat dilakukan:" in rendered
    assert "Pilih komoditas terlebih dahulu" in rendered
    assert "Traceback" not in rendered
    assert "E-SEL-001" not in rendered
    assert render_banner(error) == rendered


def test_render_summary_formats_last_observation_and_indonesian_age(response):
    rendered = render_summary(response, today=date(2026, 12, 14))
    assert "Beras Medium · Sumatera Utara · Harga Konsumen Eceran" in rendered
    assert "Data terakhir: 10 Des 2026" in rendered
    assert "Harga terakhir: Rp 14.250/kg" in rendered
    assert "4 hari yang lalu" in rendered


def test_render_table_returns_exactly_seven_formatted_rows(response):
    table = render_table(response)
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == ["Hari ke-", "Tanggal", "Estimasi harga", "Satuan"]
    assert len(table) == 7
    assert table["Hari ke-"].tolist() == list(range(1, 8))
    assert table["Tanggal"].tolist() == [
        "11 Des 2026", "12 Des 2026", "13 Des 2026", "14 Des 2026",
        "15 Des 2026", "16 Des 2026", "17 Des 2026",
    ]
    assert table.loc[0, "Estimasi harga"] == "Rp 14.251"
    assert table.loc[0, "Satuan"] == "Rp/kg"


def test_render_limitations_shows_conditional_item_only_when_imputed():
    without_imputation = render_limitations(n_imputed=0)
    with_imputation = render_limitations(n_imputed=2)
    assert len(without_imputation.splitlines()) == 7
    assert len(with_imputation.splitlines()) == 8
    assert "Hari tanpa laporan diisi" not in without_imputation
    assert "Hari tanpa laporan diisi" in with_imputation
    assert "7. Hari tanpa laporan diisi" in with_imputation
    assert "8. Aplikasi ini tidak memberikan saran membeli" in with_imputation
    assert "8. Aplikasi ini tidak memberikan saran membeli" in without_imputation


@pytest.mark.parametrize("n_imputed", [-1, 1.5, True])
def test_render_limitations_rejects_invalid_imputation_count(n_imputed):
    with pytest.raises(ValueError):
        render_limitations(n_imputed=n_imputed)


def test_callout_css_defines_info_warning_and_error_classes_with_non_color_cues():
    css = callout_css()
    assert ".fp-info" in css
    assert ".fp-warn" in css
    assert ".fp-error" in css
    assert "border-left" in css
    assert "padding:" in css


def test_renderers_do_not_emit_forbidden_ui_words(response):
    rendered = " ".join((
        render_banner(response),
        render_summary(response, today=date(2026, 12, 10)),
        render_limitations(n_imputed=0),
    )).casefold()
    for forbidden in ("akurat", "pasti", "dijamin", "sebaiknya beli", "sebaiknya jual", "rekomendasi", "prediksi tepat"):
        assert forbidden not in rendered

