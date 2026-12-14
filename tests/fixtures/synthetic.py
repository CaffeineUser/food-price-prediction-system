"""Deterministic synthetic series and simple predictors for unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _daily_index(n_days: int, start: str = "2020-01-01") -> pd.DatetimeIndex:
    if not isinstance(n_days, int) or isinstance(n_days, bool) or n_days < 1:
        raise ValueError("n_days harus bilangan bulat positif")
    return pd.date_range(start=start, periods=n_days, freq="D")


def linear_trend(n_days: int = 365, *, start: str = "2020-01-01") -> pd.Series:
    """Return y(d)=d for d=0..n_days-1 on a continuous daily index."""
    index = _daily_index(n_days, start)
    return pd.Series(np.arange(n_days, dtype=float), index=index, name="y")


def random_walk(
    n_days: int = 365,
    *,
    seed: int,
    start: str = "2020-01-01",
) -> pd.Series:
    """Return a reproducible random walk; callers supply the configured seed."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed harus bilangan bulat dari konfigurasi")
    index = _daily_index(n_days, start)
    rng = np.random.default_rng(seed)
    values = 100.0 + rng.normal(size=n_days).cumsum()
    return pd.Series(values, index=index, name="y")


def controlled_gaps(
    n_days: int = 60,
    *,
    missing_positions: tuple[int, ...] = (7, 8, 30),
    start: str = "2020-01-01",
) -> pd.Series:
    """Return a linear series with NaN only at the requested zero-based positions."""
    index = _daily_index(n_days, start)
    positions = tuple(missing_positions)
    if any(not isinstance(pos, int) or isinstance(pos, bool) for pos in positions):
        raise ValueError("missing_positions harus berisi indeks bilangan bulat")
    if len(set(positions)) != len(positions) or any(pos < 0 or pos >= n_days for pos in positions):
        raise ValueError("missing_positions harus unik dan berada di dalam seri")

    values = np.arange(n_days, dtype=float)
    if positions:
        values[list(positions)] = np.nan
    return pd.Series(values, index=index, name="y")


class Lag1PlusOne:
    """Dummy level predictor returning lag_1 + 1 for each input row."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["lag_1"].to_numpy(dtype=float) + 1.0


class Lag7Value:
    """Dummy predictor that returns the input lag_7 unchanged."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["lag_7"].to_numpy(dtype=float)


class NegativeOutput:
    """Dummy predictor returning a negative value to exercise forecast guards."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), -1.0, dtype=float)
