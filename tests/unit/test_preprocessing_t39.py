"""T3.9 regression coverage for preprocessing contracts and anti-leakage rules."""

import ast
from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing import impute_approved_gaps, parse_date_column, parse_price_column

pytestmark = pytest.mark.unit


FIXTURE = Path(__file__).parents[1] / "fixtures" / "t39_preprocessing.csv"


def test_small_csv_fixture_parses_indonesian_month_and_indonesian_prices():
    raw = pd.read_csv(FIXTURE, dtype=str, keep_default_na=False)
    original = raw.copy(deep=True)

    dated = parse_date_column(raw, "tanggal_raw", "%d %B %Y", "2024-03-07")
    parsed = parse_price_column(dated)

    assert parsed.frame["date"].tolist() == list(pd.to_datetime(["2024-03-05", "2024-03-06", "2024-03-07"]))
    assert parsed.frame["price_idr"].tolist()[0] == 14250.0
    assert pd.isna(parsed.frame["price_idr"].iloc[1])
    assert parsed.frame["price_idr"].iloc[2] == 14500.0
    assert parsed.frame["tanggal_raw"].tolist() == raw["tanggal_raw"].tolist()
    assert parsed.frame["harga_raw"].tolist() == raw["harga_raw"].tolist()
    pd.testing.assert_frame_equal(raw, original)


@pytest.mark.parametrize("gap_length,expected_statuses", [
    (3, ["imputed_ffill"] * 3),
    (4, ["missing"] * 4),
])
def test_approved_forward_fill_obeys_per_gap_limit_three(gap_length, expected_statuses):
    dates = pd.date_range("2025-01-01", periods=gap_length + 2, freq="D")
    rows = [{"date": dates[0], "series_id": "target", "price_idr": 10.0, "obs_status": "observed",
             "is_imputed": False, "gap_length": 0, "source_file": "prior.csv", "retrieved_at": "prior"}]
    rows.extend({"date": day, "series_id": "target", "price_idr": float("nan"), "obs_status": "missing",
                 "is_imputed": False, "gap_length": gap_length, "source_file": None, "retrieved_at": None}
                for day in dates[1:-1])
    rows.append({"date": dates[-1], "series_id": "target", "price_idr": 100.0, "obs_status": "observed",
                 "is_imputed": False, "gap_length": 0, "source_file": "future.csv", "retrieved_at": "future"})
    frame = pd.DataFrame(rows)
    original = frame.copy(deep=True)

    result = impute_approved_gaps(frame, [{"series_id": "target", "dates": list(dates[1:-1]), "pattern": "A"}])

    assert result["obs_status"].iloc[1:-1].tolist() == expected_statuses
    if gap_length == 3:
        assert result["price_idr"].iloc[1:-1].tolist() == [10.0] * 3
        assert result["source_file"].iloc[1:-1].tolist() == ["prior.csv"] * 3
    else:
        assert result["price_idr"].iloc[1:-1].isna().all()
        assert result.attrs["imputation_rejections"][0]["reason"] == "empty_or_over_limit"
    pd.testing.assert_frame_equal(frame, original)


def test_preprocessing_has_no_interpolation_bfill_or_global_mean_price_fill():
    source_path = Path(__file__).parents[2] / "src" / "preprocessing.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    forbidden = {node.func.attr for node in calls if isinstance(node.func, ast.Attribute)} & {"interpolate", "bfill"}
    assert not forbidden

    def writes_price_idr(node):
        if isinstance(node, ast.Name):
            return node.id == "price_idr"
        if isinstance(node, ast.Attribute):
            return node.attr == "price_idr" or writes_price_idr(node.value)
        if isinstance(node, ast.Subscript):
            return writes_price_idr(node.value) or (isinstance(node.slice, ast.Constant) and
                                                     node.slice.value == "price_idr")
        if isinstance(node, (ast.Tuple, ast.List)):
            return any(writes_price_idr(item) for item in node.elts)
        return False

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if any(writes_price_idr(target) for target in targets):
                rhs_calls = [item for item in ast.walk(value) if isinstance(item, ast.Call)]
                assert not any(isinstance(call.func, ast.Attribute) and call.func.attr == "mean"
                               for call in rhs_calls)
