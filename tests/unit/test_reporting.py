import pandas as pd

from src.reporting import _metric_key, _same_sensitivity


def test_metric_key_normalizes_horizon_and_aggregate_labels():
    assert [_metric_key(value) for value in (1, "2.0", "macro", "POOLED", "bad")] == [
        "1", "2", "macro", "pooled", "invalid"
    ]


def test_same_sensitivity_requires_identical_counts_and_metrics():
    metrics = pd.DataFrame(
        [
            {"series_id": "rice", "model": "naive", "_h": "1", "sensitivity": sensitivity,
             "n": 151, "n_mape": 151, "MAE": 2.0, "RMSE": 3.0, "MAPE": 0.1, "ME": 0.5}
            for sensitivity in ("exclude_imputed", "include_imputed")
        ]
    )
    assert _same_sensitivity(metrics)
    metrics.loc[metrics["sensitivity"].eq("include_imputed"), "n"] = 150
    assert not _same_sensitivity(metrics)
