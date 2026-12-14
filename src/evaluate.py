"""Rolling-origin evaluation that shares the application's forecasting path."""
from __future__ import annotations

import pandas as pd

from src import forecasting
from src.errors import FeatureUnavailableError, InsufficientHistoryError
from src.schemas import ForecastSpec


EVALUATION_COLUMNS = ("origin", "h", "y", "y_hat", "target_status")


def rolling_origin_eval(
    price: pd.Series,
    spec: ForecastSpec,
    origins,
    cfg,
    *,
    target_status: pd.Series | None = None,
    exclude_imputed_targets: bool | None = None,
) -> pd.DataFrame:
    """Evaluate recursive forecasts at chronological origins.

    ``price`` contains the full daily actual series; only values through each
    origin are passed to forecasting. ``target_status`` aligns with ``price``
    and marks label dates such as ``observed`` or ``imputed_ffill``.
    """
    if not isinstance(price, pd.Series) or not isinstance(price.index, pd.DatetimeIndex):
        raise TypeError("price harus berupa pandas.Series dengan DatetimeIndex")
    if not isinstance(spec, ForecastSpec):
        raise TypeError("spec harus berupa ForecastSpec")
    if not price.index.is_monotonic_increasing or not price.index.is_unique:
        raise ValueError("indeks price harus terurut dan unik")
    if target_status is not None:
        if not isinstance(target_status, pd.Series) or not target_status.index.equals(price.index):
            raise ValueError("target_status harus berupa Series dengan indeks sama seperti price")
    if isinstance(origins, pd.DatetimeIndex):
        origin_dates = origins
    else:
        origin_dates = pd.DatetimeIndex(origins)
    if not origin_dates.is_monotonic_increasing or not origin_dates.is_unique:
        raise ValueError("origins harus terurut dan unik")

    ml_cfg = cfg.ml
    horizon = int(ml_cfg["horizon"])
    if exclude_imputed_targets is None:
        exclude_imputed_targets = bool(ml_cfg["eval"]["exclude_imputed_targets"])
    if not isinstance(exclude_imputed_targets, bool):
        raise TypeError("exclude_imputed_targets harus berupa bool")
    statuses = target_status if target_status is not None else pd.Series("observed", index=price.index)
    rows: list[dict] = []
    used_origins = 0
    excluded_origins = 0
    excluded_pairs = 0

    for origin in origin_dates:
        history = price.loc[:origin]
        try:
            result = forecasting.recursive_forecast(history, spec, horizon=horizon)
        except (InsufficientHistoryError, FeatureUnavailableError):
            excluded_origins += 1
            continue
        used_origins += 1
        for step, (date, prediction) in enumerate(zip(result.dates, result.values), start=1):
            actual = price.get(date, float("nan"))
            status = statuses.get(date, "missing")
            is_imputed = isinstance(status, str) and status == "imputed_ffill"
            if pd.isna(actual) or (exclude_imputed_targets and is_imputed):
                excluded_pairs += 1
                continue
            rows.append({
                "origin": origin,
                "h": step,
                "y": float(actual),
                "y_hat": float(prediction),
                "target_status": status,
            })

    frame = pd.DataFrame(rows, columns=EVALUATION_COLUMNS)
    frame.attrs["origins_requested"] = len(origin_dates)
    frame.attrs["origins_used"] = used_origins
    frame.attrs["origins_excluded"] = excluded_origins
    frame.attrs["pairs_excluded"] = excluded_pairs
    frame.attrs["exclude_imputed_targets"] = exclude_imputed_targets
    return frame
