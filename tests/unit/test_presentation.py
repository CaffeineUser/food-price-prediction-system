"""T8.1 formatting contracts; no Gradio or OS locale required."""
from datetime import date, datetime
from decimal import Decimal

import pytest

from src.presentation import format_date_id, format_days_ago, format_percent, format_rupiah


pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        (14250, "kg", "Rp 14.250/kg"),
        (14250.49, "kg", "Rp 14.250/kg"),
        (14250.5, "kg", "Rp 14.251/kg"),
        (-14250.5, None, "Rp -14.251"),
        (Decimal("1000000.4"), None, "Rp 1.000.000"),
    ],
)
def test_format_rupiah_groups_thousands_and_rounds_display(value, unit, expected):
    assert format_rupiah(value, unit=unit) == expected


@pytest.mark.parametrize(
    ("month", "abbreviation"),
    list(enumerate(("Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"), 1)),
)
def test_format_date_uses_fixed_indonesian_month_names(month, abbreviation):
    assert format_date_id(date(2026, month, 3)) == f"03 {abbreviation} 2026"


def test_format_date_accepts_datetime_without_locale_dependencies():
    assert format_date_id(datetime(2026, 12, 10, 23, 59)) == "10 Des 2026"


@pytest.mark.parametrize(("value", "expected"), [(3.2, "3,2%"), (1.25, "1,3%"), (-2.34, "-2,3%")])
def test_format_percent_uses_comma_and_one_decimal(value, expected):
    assert format_percent(value) == expected


@pytest.mark.parametrize(("days", "expected"), [(0, "0 hari yang lalu"), (4, "4 hari yang lalu")])
def test_format_days_ago(days, expected):
    assert format_days_ago(days) == expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_numeric_formatters_reject_nonfinite_values(value):
    with pytest.raises(ValueError):
        format_rupiah(value)
    with pytest.raises(ValueError):
        format_percent(value)


def test_format_days_ago_rejects_future_dates_and_non_integer_values():
    with pytest.raises(ValueError):
        format_days_ago(-1)
    with pytest.raises(TypeError):
        format_days_ago(1.5)
