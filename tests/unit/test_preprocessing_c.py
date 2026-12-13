"""T3.4 unit tests: deduplication, invalid prices, outlier flags, and step logs."""

from datetime import datetime, timezone

import pandas as pd
import pytest

from src.errors import DataValidationError
from src.preprocessing import (deduplicate_observations, flag_daily_outliers,
                               invalidate_nonpositive_prices, preprocess_c, validate_unique_date_series)

pytestmark = pytest.mark.unit


def frame(rows):
    return pd.DataFrame(rows, columns=["date", "series_id", "price_idr", "obs_status", "source_name",
                                      "source_file", "retrieved_at", "commodity_name_source"])


def row(day="2025-01-01", price=100.0, file="a.csv", retrieved="2025-01-02T00:00:00+00:00", label="Beras"):
    return [day, "beras_medium__sumut__konsumen_eceran", price, "observed", "kementan_panel", file,
            retrieved, label]


def test_identical_rows_collapse_and_log_counts_without_mutating_input():
    df = frame([row(), row()]); before = df.copy(deep=True)
    out, log = deduplicate_observations(df)
    assert len(out) == 1 and log["rows_removed"] == 1
    assert log["rows_before"] == 2 and log["rows_after"] == 1
    pd.testing.assert_frame_equal(df, before)


def test_equal_price_provenance_selects_latest_and_records_all_sources():
    df = frame([row(file="old.csv", retrieved="2025-01-02T00:00:00+00:00"),
                row(file="new.csv", retrieved="2025-01-03T00:00:00+00:00")])
    out, log = deduplicate_observations(df)
    assert out.loc[0, "source_file"] == "new.csv"
    assert len(log["provenance_merged"][0]["sources"]) == 2


def dedup_retrievals(first, second):
    return deduplicate_observations(frame([row(file="first.csv", retrieved=first),
                                          row(file="second.csv", retrieved=second)]))[0]


def dedup_retrieval_group(retrievals):
    return deduplicate_observations(frame([
        row(file=f"source-{i}.csv", retrieved=value) for i, value in enumerate(retrievals)
    ]))[0]


def test_date_only_provenance_dates_order_by_local_calendar_and_equal_dates_tie():
    assert dedup_retrievals("2025-01-02", "2025-01-03").loc[0, "source_file"] == "second.csv"
    with pytest.raises(DataValidationError):
        dedup_retrievals("2025-01-02", "2025-01-02")


@pytest.mark.parametrize("first,second", [
    ("2025-01-02T08:00:00", "2025-01-03T08:00:00+07:00"),
    ("2025-01-02T08:00:00", "2025-01-03T08:00:00"),
])
def test_naive_datetime_provenance_is_rejected(first, second):
    with pytest.raises(DataValidationError):
        dedup_retrievals(first, second)


def test_offset_aware_provenance_compares_absolute_instants():
    assert dedup_retrievals("2025-01-02T08:00:00+07:00", "2025-01-02T02:00:00+00:00").loc[
        0, "source_file"] == "second.csv"


def test_different_offsets_for_same_instant_are_a_tie():
    with pytest.raises(DataValidationError):
        dedup_retrievals("2025-01-02T08:00:00+07:00", "2025-01-02T01:00:00+00:00")


def test_date_only_and_offset_timestamp_same_wib_day_are_ambiguous():
    with pytest.raises(DataValidationError):
        dedup_retrievals("2025-01-02", "2025-01-01T18:00:00+00:00")


def test_date_only_and_offset_timestamp_different_wib_days_order_by_calendar_date():
    assert dedup_retrievals("2025-01-02", "2025-01-01T16:00:00+00:00").loc[
        0, "source_file"] == "first.csv"
    assert dedup_retrievals("2025-01-01", "2025-01-01T18:00:00+00:00").loc[
        0, "source_file"] == "second.csv"


def test_mixed_group_orders_two_same_wib_day_instants_and_selects_latest():
    out = dedup_retrieval_group(["2025-01-01", "2025-01-02T08:00:00+07:00", "2025-01-02T09:00:00+07:00"])
    assert out.loc[0, "source_file"] == "source-2.csv"


def test_three_offset_instants_on_same_local_date_are_ordered():
    out = dedup_retrieval_group(["2025-01-02T07:00:00+07:00", "2025-01-02T08:00:00+07:00",
                                 "2025-01-02T09:00:00+07:00"])
    assert out.loc[0, "source_file"] == "source-2.csv"


def test_three_offset_representations_of_same_instant_are_tie():
    with pytest.raises(DataValidationError):
        dedup_retrieval_group(["2025-01-02T08:00:00+07:00", "2025-01-02T01:00:00+00:00",
                               "2025-01-02T03:00:00+02:00"])


def test_date_only_and_multiple_offsets_on_same_wib_day_are_ambiguous():
    with pytest.raises(DataValidationError):
        dedup_retrieval_group(["2025-01-02", "2025-01-02T08:00:00+07:00",
                               "2025-01-02T09:00:00+07:00"])


def test_date_only_and_multiple_offsets_on_different_wib_days_are_ordered():
    out = dedup_retrieval_group(["2025-01-01", "2025-01-02T08:00:00+07:00",
                                 "2025-01-02T09:00:00+07:00"])
    assert out.loc[0, "source_file"] == "source-2.csv"


def test_multiple_date_only_values_only_tie_when_date_repeats():
    with pytest.raises(DataValidationError):
        dedup_retrieval_group(["2025-01-01", "2025-01-01", "2025-01-02"])


@pytest.mark.parametrize("second", [
    row(price=101.0, file="b.csv"),
    row(file="b.csv", retrieved="2025-01-02T00:00:00+00:00"),
    row(file="b.csv", retrieved="invalid"),
    row(file="b.csv", label="subkomoditas lain"),
])
def test_price_conflict_or_ambiguous_provenance_or_metadata_blocks(second):
    with pytest.raises(DataValidationError):
        deduplicate_observations(frame([row(), second]))


def test_null_safe_equal_nan_rows_can_merge_by_latest_provenance():
    df = frame([row(price=float("nan")), row(price=float("nan"), file="new.csv",
                                                  retrieved="2025-01-03T00:00:00+00:00")])
    out, _ = deduplicate_observations(df)
    assert len(out) == 1 and pd.isna(out.loc[0, "price_idr"])


def test_nonpositive_prices_become_nan_invalid_removed_and_are_not_deleted():
    df = frame([row(price=0), row(price=-3), row(price=10)])
    out, log = invalidate_nonpositive_prices(df)
    assert len(out) == 3 and out.price_idr.iloc[:2].isna().all()
    assert out.obs_status.iloc[:2].tolist() == ["invalid_removed"] * 2
    assert log["rows_marked_invalid"] == 2 and log["rows_removed"] == 0
    assert df.price_idr.tolist() == [0, -3, 10]


def test_unknown_nonnumeric_price_remains_fail_closed():
    with pytest.raises(DataValidationError, match="nonnumerik"):
        invalidate_nonpositive_prices(frame([row(price="teks")]))


def test_missing_numeric_price_gets_missing_status_without_becoming_invalid_removed():
    df = frame([row(price=float("nan"))])
    out, log = invalidate_nonpositive_prices(df)
    assert pd.isna(out.loc[0, "price_idr"]) and out.loc[0, "obs_status"] == "missing"
    assert log["rows_marked_invalid"] == 0


def test_outlier_adjacent_day_flag_keeps_price_while_gap_pair_is_logged():
    df = frame([row(day="2025-01-01", price=100), row(day="2025-01-02", price=200),
                row(day="2025-01-04", price=500)])
    out, log = flag_daily_outliers(df, 0.5)
    assert out.price_idr.tolist() == df.price_idr.tolist()
    assert out.outlier_flag.tolist() == [False, True, False]
    assert log["rows_flagged_outlier"] == 1 and log["pairs_not_evaluated_gap"] == 1
    assert log["rows_removed"] == 0


def test_unique_validator_blocks_duplicate_key():
    with pytest.raises(DataValidationError):
        validate_unique_date_series(frame([row(), row()]))


def test_orchestrator_step_logs_are_ordered_consistent_and_deterministic():
    df = frame([row(price=0), row(day="2025-01-02", price=100)])
    original = df.copy(deep=True)
    cfg = {"outlier": {"daily_change_flag_pct": 0.5}}
    first = preprocess_c(df, cfg); second = preprocess_c(df, cfg)
    assert [x["step"] for x in first.step_log] == ["deduplicate", "invalidate_nonpositive",
                                                    "flag_daily_outliers", "validate_unique"]
    assert first.frame.equals(second.frame) and first.step_log == second.step_log
    pd.testing.assert_frame_equal(df, original)
    assert all(x["rows_after"] == len(first.frame) for x in first.step_log)
    assert first.step_log[1]["rows_marked_invalid"] == 1
