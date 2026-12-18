"""T8.5 optional test-metrics renderer."""
import pandas as pd
import pytest

from src.presentation import render_metrics
from src.schemas import ForecastResult, PredictionResponse


pytestmark = pytest.mark.unit


def _metric_map(*, mape_h1=None):
    result = {
        name: {**{str(h): float(scale * h) for h in range(1, 8)}, "macro": float(scale * 4), "pooled": 1.0}
        for name, scale in (("MAE", 1000), ("RMSE", 1200), ("MAPE", 1.2), ("ME", 0.0))
    }
    if mape_h1 is not None:
        result["MAPE"]["1"] = mape_h1
    return result


@pytest.fixture
def metrics_response():
    origin = pd.Timestamp("2026-12-10")
    forecast = ForecastResult(
        series_id="series", origin_date=origin,
        dates=tuple(pd.date_range(origin + pd.Timedelta(days=1), periods=7)),
        values=(1.0,) * 7, flags=("",) * 7, model_version="v1", algorithm="RF", target_mode="level",
    )
    return PredictionResponse(
        series_id="series", commodity="beras_medium", region="sumut", price_level="konsumen_eceran",
        unit="kg", origin_date=origin, last_price=100.0, forecast=forecast,
        horizon_metrics=_metric_map(mape_h1=1.25),
        model_info={
            "baseline_naive_metrics": _metric_map(),
            "eval": {"n_origins": 42, "origin_start": "2026-08-01", "origin_end": "2026-11-30"},
            "metrics_source": "train+val", "refit_scope": "train+val",
        },
    )


def test_render_metrics_shows_test_period_horizons_macro_and_naive(metrics_response):
    rendered = render_metrics(metrics_response)
    assert "periode uji: 01 Agu 2026 – 30 Nov 2026, 42 titik awal prediksi" in rendered
    assert "Bukan jaminan kinerja mendatang." in rendered
    assert "| Hari ke- | Kesalahan rata-rata model (MAE) | Kesalahan relatif (MAPE) | MAE tebakan sederhana |" in rendered
    assert "| 1 | Rp 1.000 | 1,3% | Rp 1.000 |" in rendered
    assert "| 7 | Rp 7.000 | 8,4% | Rp 7.000 |" in rendered
    assert "| Rata-rata | Rp 4.000 | 4,8% | Rp 4.000 |" in rendered
    assert "MAE = rata-rata selisih absolut" in rendered
    assert "Tebakan sederhana = harga hari berikutnya" in rendered
    assert "RMSE" not in rendered
    assert "ME)" not in rendered
    assert "Metrik berasal dari model" not in rendered


def test_render_metrics_notes_refit_on_more_data(metrics_response):
    metadata = dict(metrics_response.model_info)
    metadata["refit_scope"] = "all"
    response = PredictionResponse(
        series_id=metrics_response.series_id, commodity=metrics_response.commodity,
        region=metrics_response.region, price_level=metrics_response.price_level,
        unit=metrics_response.unit, origin_date=metrics_response.origin_date,
        last_price=metrics_response.last_price, forecast=metrics_response.forecast,
        horizon_metrics=metrics_response.horizon_metrics, model_info=metadata,
    )
    assert "Metrik berasal dari model yang diuji pada periode di atas; model aplikasi dilatih ulang dengan data lebih baru." in render_metrics(response)


def test_render_metrics_omits_refit_note_when_metrics_use_all_training_data(metrics_response):
    metadata = dict(metrics_response.model_info)
    metadata.update(refit_scope="all", metrics_source="all")
    response = PredictionResponse(
        series_id=metrics_response.series_id, commodity=metrics_response.commodity,
        region=metrics_response.region, price_level=metrics_response.price_level,
        unit=metrics_response.unit, origin_date=metrics_response.origin_date,
        last_price=metrics_response.last_price, forecast=metrics_response.forecast,
        horizon_metrics=metrics_response.horizon_metrics, model_info=metadata,
    )
    assert "Metrik berasal dari model yang diuji" not in render_metrics(response)


def test_render_metrics_is_empty_when_feature_is_disabled(metrics_response):
    response = PredictionResponse(
        series_id=metrics_response.series_id, commodity=metrics_response.commodity,
        region=metrics_response.region, price_level=metrics_response.price_level,
        unit=metrics_response.unit, origin_date=metrics_response.origin_date,
        last_price=metrics_response.last_price, forecast=metrics_response.forecast,
        horizon_metrics=None, model_info=metrics_response.model_info,
    )
    assert render_metrics(response) == ""


def test_render_metrics_preserves_missing_mape_without_fabricating_a_value(metrics_response):
    metrics = _metric_map(mape_h1=None)
    metrics["MAPE"]["1"] = None
    response = PredictionResponse(
        series_id=metrics_response.series_id, commodity=metrics_response.commodity,
        region=metrics_response.region, price_level=metrics_response.price_level,
        unit=metrics_response.unit, origin_date=metrics_response.origin_date,
        last_price=metrics_response.last_price, forecast=metrics_response.forecast,
        horizon_metrics=metrics, model_info=metrics_response.model_info,
    )
    assert "| 1 | Rp 1.000 | — | Rp 1.000 |" in render_metrics(response)


def test_render_metrics_rejects_incomplete_metadata(metrics_response):
    metadata = dict(metrics_response.model_info)
    del metadata["baseline_naive_metrics"]
    response = PredictionResponse(
        series_id=metrics_response.series_id, commodity=metrics_response.commodity,
        region=metrics_response.region, price_level=metrics_response.price_level,
        unit=metrics_response.unit, origin_date=metrics_response.origin_date,
        last_price=metrics_response.last_price, forecast=metrics_response.forecast,
        horizon_metrics=metrics_response.horizon_metrics, model_info=metadata,
    )
    with pytest.raises(KeyError, match="baseline_naive_metrics"):
        render_metrics(response)

