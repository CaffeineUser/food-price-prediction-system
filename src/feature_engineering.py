"""Single implementation of causal time-series features and supervised rows."""
from __future__ import annotations

import pandas as pd


FEATURE_NAMES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7",
    "day_of_week",
    "month",
]
MAX_LOOKBACK = 30


def _validate_price(price: pd.Series) -> None:
    if not isinstance(price, pd.Series):
        raise TypeError("price harus berupa pandas.Series")
    assert isinstance(price.index, pd.DatetimeIndex), "price harus memakai DatetimeIndex"
    assert price.index.is_monotonic_increasing, "indeks price harus terurut naik"
    assert price.index.is_unique, "indeks price harus unik"
    day_steps = price.index.to_series().diff().dropna()
    assert day_steps.eq(pd.Timedelta(days=1)).all(), "indeks price harus kontinu harian"


def build_feature_frame(price: pd.Series) -> pd.DataFrame:
    """Build all catalog features for every date without using that date's target."""
    _validate_price(price)
    series = price.astype("float64")
    past = series.shift(1)
    features = pd.DataFrame(index=series.index)
    features["lag_1"] = series.shift(1)
    features["lag_7"] = series.shift(7)
    features["lag_14"] = series.shift(14)
    features["lag_30"] = series.shift(30)
    features["rolling_mean_7"] = past.rolling(7, min_periods=7).mean()
    features["rolling_mean_14"] = past.rolling(14, min_periods=14).mean()
    features["rolling_std_7"] = past.rolling(7, min_periods=7).std(ddof=1)
    features["day_of_week"] = series.index.day_of_week
    features["month"] = series.index.month
    return features[FEATURE_NAMES]


def make_supervised(price: pd.Series, target_mode: str) -> tuple[pd.DataFrame, int]:
    """Return eligible feature/target rows and the number of rows dropped.

    Eligibility requires every catalog feature and the selected target to be
    non-null.  The returned frame has the nine features followed by ``target``.
    """
    if target_mode not in {"level", "diff_lag1"}:
        raise ValueError("target_mode harus 'level' atau 'diff_lag1'")

    features = build_feature_frame(price)
    series = price.astype("float64")
    if target_mode == "level":
        target = series.rename("target")
    else:
        target = (series - series.shift(1)).rename("target")

    combined = features.copy()
    combined["target"] = target
    eligible = combined.notna().all(axis=1)
    dropped_rows = int((~eligible).sum())
    return combined.loc[eligible].copy(), dropped_rows
