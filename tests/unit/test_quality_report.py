import json

import pandas as pd
import pytest

from src.config import load_config
from src.quality import QualityReport, run_checks, write_quality_reports

pytestmark = pytest.mark.unit


def layer1(dates):
    n = len(dates)
    return pd.DataFrame({
        "date": dates, "series_id": "rice", "commodity_id": "rice",
        "commodity_name_source": "Rice", "region_id": "north",
        "region_name_source": "North", "price_level": "retail",
        "price_idr": [100.0] * n, "unit": "kg", "obs_status": "observed",
        "is_imputed": False, "gap_length": 0, "source_name": "source",
        "source_file": "rice.csv", "retrieved_at": "2026-12-10",
        "outlier_flag": False,
    })


def test_t37_projection_uses_full_catalog_and_configured_chronological_split():
    dates = pd.date_range("2025-01-01", "2026-12-10", freq="D")
    df = layer1(dates)
    before = df.copy(deep=True)
    result = run_checks(df, load_config())

    assert isinstance(result, QualityReport)
    rows = result.series_reports[0].eligible_rows
    assert rows["feature_catalog"] == list(load_config().ml["features"])
    assert rows["feature_target_rows"] == len(dates) - 30
    assert rows["eligible_label_rows"] == len(dates) - 30
    assert rows["train"] == int(((dates > pd.Timestamp("2025-01-30")) & (dates <= pd.Timestamp("2026-01-30"))).sum())
    assert rows["test"] == int(((dates > pd.Timestamp("2026-07-06")) & (dates <= pd.Timestamp("2026-12-10"))).sum())
    assert rows["train_margin"] == rows["train"] - rows["minimum_train"]
    assert rows["test_margin"] == rows["test"] - rows["minimum_test"]
    assert df.equals(before)


def test_t37_imputed_targets_excluded_from_eligible_label_counts():
    dates = pd.date_range("2025-01-01", "2026-12-10", freq="D")
    df = layer1(dates)
    df.loc[100, ["obs_status", "is_imputed"]] = ["imputed_ffill", True]
    report = run_checks(df, load_config()).series_reports[0]
    assert report.eligible_rows["feature_target_rows"] == len(dates) - 30
    assert report.eligible_rows["eligible_label_rows"] == len(dates) - 31


def test_t312_v14_evaluates_and_unavailable_gate_dependencies_still_fail_closed(tmp_path):
    df = layer1(pd.date_range("2025-01-01", "2026-12-10", freq="D"))
    series = run_checks(df, load_config()).series_reports[0]
    assert series.checks[13].status == "pass"
    assert series.checks[13].severity == "WARN"
    assert series.checks[13].details["candidate_window_count"] == 0
    assert series.gate_status == "FAIL"
    assert not any("V14" in reason for reason in series.decisions)

    paths = write_quality_reports(QualityReport((series,)), tmp_path)
    assert paths == (tmp_path / "quality_report_rice.json",)
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    assert payload["series_id"] == "rice"
    assert payload["gate_status"] == "FAIL"
    assert payload["eligible_rows"] == series.eligible_rows
    assert [check["check_id"] for check in payload["checks"]] == [f"V{i:02}" for i in range(1, 19)]
    first_bytes = paths[0].read_bytes()
    write_quality_reports(QualityReport((series,)), tmp_path)
    assert paths[0].read_bytes() == first_bytes


def test_t37_json_writer_rejects_unsafe_series_id(tmp_path):
    df = layer1(pd.date_range("2025-01-01", periods=2, freq="D"))
    df["series_id"] = "../unsafe"
    report = run_checks(df, load_config())
    with pytest.raises(ValueError, match="tidak aman"):
        write_quality_reports(report, tmp_path)
