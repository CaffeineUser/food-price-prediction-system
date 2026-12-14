"""Deterministic recursive forecasts using the training feature builder."""
from __future__ import annotations

import math

import pandas as pd

from src.config import Config
from src.errors import FeatureUnavailableError, ForecastGuardError, InsufficientHistoryError
from src.feature_engineering import MAX_LOOKBACK, build_feature_frame
from src.schemas import ForecastResult, ForecastSpec


def recursive_forecast(history: pd.Series, spec: ForecastSpec, horizon: int = 7, *, cfg: Config) -> ForecastResult:
    """Forecast up to seven calendar days recursively from observed history."""
    if not isinstance(spec, ForecastSpec):
        raise TypeError("spec harus berupa ForecastSpec")
    if not isinstance(cfg, Config):
        raise TypeError("cfg harus berupa Config")
    max_horizon = int(cfg.ml["horizon"])
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= max_horizon:
        raise ValueError("horizon harus bilangan bulat antara 1 dan 7")
    min_days = int(cfg.data_spec["inference"]["min_history_days"])
    if not isinstance(history, pd.Series) or not isinstance(history.index, pd.DatetimeIndex):
        raise TypeError("history harus berupa Series dengan DatetimeIndex")
    if len(history) < min_days:
        raise InsufficientHistoryError(min_days=min_days, available_days=len(history))
    idx = history.index
    if not idx.is_monotonic_increasing or not idx.is_unique or not idx.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("history harus memiliki indeks harian kontinu, terurut, dan unik")
    window = history.iloc[-min_days:]
    if window.isna().any():
        start, end = window.index[0].date(), window.index[-1].date()
        raise FeatureUnavailableError(window_days=min_days, missing_range=f"{start}–{end}")
    if not pd.api.types.is_numeric_dtype(history.dtype) or not window.map(lambda v: math.isfinite(float(v))).all():
        raise ValueError("history harus berisi harga numerik terhingga")

    hist = history.astype("float64").copy().iloc[-(MAX_LOOKBACK + 15):]
    origin = pd.Timestamp(hist.index[-1])
    values: list[float] = []
    dates: list[pd.Timestamp] = []
    flags: list[str] = []
    threshold = float(cfg.ml["forecast_guards"]["suspicious_daily_change_pct"])
    for step in range(1, horizon + 1):
        date = origin + pd.Timedelta(days=step)
        hist.loc[date] = float("nan")
        row = build_feature_frame(hist).iloc[-1]
        x = row.loc[list(spec.feature_names)]
        if x.isna().any():
            raise FeatureUnavailableError(window_days=min_days, missing_range=str(date.date()))
        raw = spec.estimator.predict(pd.DataFrame([x.to_dict()], columns=spec.feature_names))
        pred = float(raw[0])
        price = pred if spec.target_mode == "level" else float(row["lag_1"]) + pred
        if not math.isfinite(price):
            raise ForecastGuardError()
        if price <= 0:
            flags.append("negative")
            raise ForecastGuardError()
        day_flags = []
        if abs(price / float(row["lag_1"]) - 1) > threshold:
            day_flags.append("suspicious_jump")
        if spec.train_price_min is not None and not spec.train_price_min <= price <= spec.train_price_max:
            day_flags.append("out_of_train_range")
        values.append(price)
        dates.append(date)
        flags.append("|".join(day_flags))
        hist.loc[date] = price
    return ForecastResult(series_id=spec.series_id, origin_date=origin, dates=tuple(dates), values=tuple(values),
                          flags=tuple(flags), model_version=spec.model_version, algorithm=spec.algorithm,
                          target_mode=spec.target_mode)
