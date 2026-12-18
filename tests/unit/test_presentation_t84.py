"""T8.4 metadata-driven model and data information renderer."""
import pandas as pd
import pytest

from src.errors import Severity
from src.presentation import render_info
from src.schemas import ForecastResult, PredictionResponse, Warning


pytestmark = pytest.mark.unit


@pytest.fixture
def info_response():
    origin = pd.Timestamp("2026-12-10")
    forecast = ForecastResult(
        series_id="beras_medium__sumut__konsumen_eceran",
        origin_date=origin,
        dates=tuple(pd.date_range(origin + pd.Timedelta(days=1), periods=7)),
        values=tuple(14250.0 + day for day in range(1, 8)),
        flags=("", "", "", "", "", "", ""),
        model_version="model-version-from-forecast",
        algorithm="algo-from-forecast",
        target_mode="level",
    )
    metadata = {
        "algorithm": "Metadata Regressor",
        "model_version": "v-meta-9",
        "trained_at": "2026-12-11T10:30:00+07:00",
        "strategy": "recursive_one_step",
        "horizon": 7,
        "data_end": "2026-12-10",
        "beats_naive": False,
        "library_versions": {
            "python": "3.12.4", "sklearn": "1.7.1", "pandas": "3.1.2",
            "numpy": "2.2.5", "joblib": "1.5.1",
        },
        "source_name": "kementan_panel",
        "source_retrieved_at": "2026-12-12",
        "data_start": "2025-01-01",
        "commodity_id": "beras_medium",
        "region_id": "sumatera_utara",
        "price_level": "konsumen_eceran",
        "unit": "kg",
        "n_observed": 12345,
        "pct_missing": 0.032,
        "n_imputed": 2,
        "imputation_rule": "ffill_max_3_days",
    }
    return PredictionResponse(
        series_id=forecast.series_id,
        commodity="ignored-response-value",
        region="ignored-response-value",
        price_level="ignored-response-value",
        unit="kg",
        origin_date=origin,
        last_price=14250.0,
        forecast=forecast,
        model_info=metadata,
        warnings=(
            Warning("W-LIB-VERSION", Severity.WARN, "Versi pustaka berbeda saat prediksi."),
            Warning("W-MODEL-OLDER-THAN-DATA", Severity.INFO, "Model dilatih dengan data sampai 09 Des 2026."),
        ),
    )


def test_render_info_shows_metadata_and_configured_source_attribution(info_response):
    rendered = render_info(
        info_response,
        attribution_source="Data: sumber atribusi dari konfigurasi aplikasi.",
    )
    assert "### Model" in rendered
    assert "### Data" in rendered
    assert "Metadata Regressor" in rendered
    assert "v-meta-9" in rendered
    assert "11 Des 2026" in rendered
    assert "Prediksi satu hari ke depan yang diulang berantai selama 7 hari" in rendered
    assert "**Data latih sampai:** 10 Des 2026" in rendered
    assert "tidak terbukti lebih baik daripada tebakan sederhana" in rendered
    assert "Python 3.12.4" in rendered
    assert "scikit-learn 1.7.1" in rendered
    assert "Kementan Panel" in rendered
    assert "Data: sumber atribusi dari konfigurasi aplikasi." in rendered
    assert "**Tanggal pengambilan data:** 12 Des 2026" in rendered
    assert "**Tanggal data terakhir:** 10 Des 2026" in rendered
    assert "**Periode data:** 01 Jan 2025 – 10 Des 2026" in rendered
    assert "Beras Medium / Sumatera Utara / Harga Konsumen Eceran" in rendered
    assert "**Satuan:** Rp/kg" in rendered
    assert "**Jumlah hari dengan data asli:** 12.345" in rendered
    assert "**Hari tanpa data:** 3,2%" in rendered
    assert "2 hari diisi dengan harga hari sebelumnya (maks. 3 hari berturut-turut)" in rendered
    assert "Versi pustaka berbeda saat prediksi." in rendered
    assert "Model dilatih dengan data sampai 09 Des 2026." in rendered


def test_render_info_omits_imputation_row_when_no_days_were_filled(info_response):
    metadata = dict(info_response.model_info)
    metadata["n_imputed"] = 0
    response = PredictionResponse(
        series_id=info_response.series_id,
        commodity=info_response.commodity,
        region=info_response.region,
        price_level=info_response.price_level,
        unit=info_response.unit,
        origin_date=info_response.origin_date,
        last_price=info_response.last_price,
        forecast=info_response.forecast,
        model_info=metadata,
    )
    rendered = render_info(response, attribution_source="Atribusi.")
    assert "Hari yang diisi" not in rendered
    assert "ffill_max_3_days" not in rendered


def test_render_info_uses_plain_language_for_positive_naive_comparison(info_response):
    metadata = dict(info_response.model_info)
    metadata["beats_naive"] = True
    response = PredictionResponse(
        series_id=info_response.series_id,
        commodity=info_response.commodity,
        region=info_response.region,
        price_level=info_response.price_level,
        unit=info_response.unit,
        origin_date=info_response.origin_date,
        last_price=info_response.last_price,
        forecast=info_response.forecast,
        model_info=metadata,
    )
    rendered = render_info(response, attribution_source="Atribusi.")
    assert "lebih baik daripada tebakan sederhana" in rendered
    assert "tidak terbukti" not in rendered


def test_render_info_does_not_invent_missing_metadata_values(info_response):
    metadata = dict(info_response.model_info)
    del metadata["source_name"]
    response = PredictionResponse(
        series_id=info_response.series_id,
        commodity=info_response.commodity,
        region=info_response.region,
        price_level=info_response.price_level,
        unit=info_response.unit,
        origin_date=info_response.origin_date,
        last_price=info_response.last_price,
        forecast=info_response.forecast,
        model_info=metadata,
    )
    with pytest.raises(KeyError, match="source_name"):
        render_info(response, attribution_source="Atribusi.")


def test_render_info_rejects_invalid_metadata_and_missing_attribution(info_response):
    with pytest.raises(ValueError, match="attribution_source"):
        render_info(info_response, attribution_source=" ")
    metadata = dict(info_response.model_info)
    metadata["pct_missing"] = 1.2
    response = PredictionResponse(
        series_id=info_response.series_id,
        commodity=info_response.commodity,
        region=info_response.region,
        price_level=info_response.price_level,
        unit=info_response.unit,
        origin_date=info_response.origin_date,
        last_price=info_response.last_price,
        forecast=info_response.forecast,
        model_info=metadata,
    )
    with pytest.raises(ValueError, match="proporsi 0..1"):
        render_info(response, attribution_source="Atribusi.")

