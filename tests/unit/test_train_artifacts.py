"""T6.5 metadata must remain tied to the locked final evaluation."""
from __future__ import annotations

import pandas as pd
import pytest

from src.errors import GateFailedError
from src.config import load_config
from src.train import _artifact_metric_table, _artifact_verification_history


pytestmark = pytest.mark.unit


def _metric_rows(model: str, category: str) -> list[dict[str, object]]:
    rows = []
    for horizon in [*(range(1, 8)), "macro", "pooled"]:
        rows.append({
            "series_id": "beras_medium__sumut__konsumen_eceran", "model": model,
            "sensitivity": "exclude_imputed", "h": horizon,
            "MAE": 10.0, "RMSE": 12.0, "MAPE": 0.1, "ME": -1.0,
            "n": 151 if isinstance(horizon, int) else 1057, "category_vs_naive": category,
        })
    return rows


def test_artifact_metric_table_extracts_all_horizons_from_locked_report():
    frame = pd.DataFrame(_metric_rows("RandomForest_rf_18", "better_than_naive"))

    metrics, counts, category = _artifact_metric_table(
        frame, "beras_medium__sumut__konsumen_eceran", "RandomForest_rf_18")

    assert metrics["MAE"] == {**{str(h): 10.0 for h in range(1, 8)}, "macro": 10.0, "pooled": 10.0}
    assert counts == {**{str(h): 151 for h in range(1, 8)}, "macro": 1057, "pooled": 1057}
    assert category == "better_than_naive"


def test_artifact_metric_table_rejects_missing_horizon_evidence():
    frame = pd.DataFrame(_metric_rows("RandomForest_rf_18", "better_than_naive")[:-1])

    with pytest.raises(GateFailedError, match="tidak lengkap"):
        _artifact_metric_table(frame, "beras_medium__sumut__konsumen_eceran", "RandomForest_rf_18")


def test_artifact_metric_table_accepts_naive_baseline_category():
    frame = pd.DataFrame(_metric_rows("naive", "baseline"))

    _, _, category = _artifact_metric_table(frame, "beras_medium__sumut__konsumen_eceran", "naive")

    assert category == "baseline"


def test_artifact_verification_history_uses_latest_finite_contiguous_window():
    index = pd.date_range("2026-01-01", periods=45, freq="D", name="date")
    history = pd.Series([float("nan"), *[100.0 + day for day in range(44)]], index=index)

    result = _artifact_verification_history(history, load_config())

    assert len(result) == 30
    assert result.index[-1] == index[-1]
    assert result.notna().all()
