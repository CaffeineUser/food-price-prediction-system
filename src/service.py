"""Inference orchestration, kept independent from the UI and training pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import logging
import threading
from typing import Callable
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd

from src import forecasting
from src.artifacts import current_library_versions
from src.config import Config, load_config
from src.errors import (
    ArtifactMismatchError,
    ForecastGuardError,
    PredictionRefused,
    StaleDataError,
)
from src.feature_engineering import FEATURE_NAMES
from src.history import HistoryData, load_history
from src.registry import ModelStore, scan
from src.schemas import ErrorInfo, ModelBundle, PredictionOutcome, PredictionResponse, Warning


Clock = Callable[[], datetime]
_STORE_LOCK = threading.RLock()
_STORE_CACHE_KEY: str | None = None
_STORE_CACHE: ModelStore | None = None


@dataclass(frozen=True)
class PredictionContext:
    """Validated inputs required by later prediction steps."""

    series_id: str
    commodity: str
    region: str
    history: HistoryData
    bundle: ModelBundle
    origin_date: pd.Timestamp
    today: date


def _today(clock: Clock | None, timezone_name: str) -> date:
    zone = ZoneInfo(timezone_name)
    current = clock() if clock is not None else datetime.now(tz=zone)
    if current.tzinfo is None or current.utcoffset() is None:
        current = current.replace(tzinfo=zone)
    return current.astimezone(zone).date()


def prepare_prediction(commodity: str, region: str, *, store: ModelStore,
                       cfg: Config | None = None,
                       history_loader: Callable[..., HistoryData] | None = None,
                       clock: Clock | None = None) -> PredictionContext:
    """Validate selection and synchronize the registered model with current history.

    ``store`` is the startup-scanned ModelStore, so this request path uses its
    already validated bundles and never derives a filesystem path from UI values.
    The caller can use this context for the forecast and response stages.
    """
    config = cfg or load_config()
    series_id = store.resolve(commodity, region)
    history = (history_loader or load_history)(series_id, cfg=config)
    bundle = store.get_bundle(series_id)
    metadata = bundle.metadata

    if metadata.get("series_id") != series_id:
        raise ArtifactMismatchError("E-ART-004", log_detail="model series_id differs from registered selection")
    if metadata.get("unit") != history.unit:
        raise ArtifactMismatchError("E-ART-004", log_detail="model unit differs from history unit")
    if tuple(metadata.get("feature_names", ())) != tuple(FEATURE_NAMES):
        raise ArtifactMismatchError("E-ART-004", log_detail="model feature_names differ from current feature contract")
    if metadata.get("data_spec_version") != history.data_spec_version:
        raise ArtifactMismatchError("E-ART-005", log_detail="model and history data_spec_version differ")

    origin_date = pd.Timestamp(history.prices.index[-1])
    model_end = pd.Timestamp(metadata["data_end"])
    if origin_date < model_end:
        raise ArtifactMismatchError("E-ART-005", log_detail="history ends before model metadata.data_end")

    return PredictionContext(
        series_id=series_id,
        commodity=commodity,
        region=region,
        history=history,
        bundle=bundle,
        origin_date=origin_date,
        today=_today(clock, str(config.app["runtime"]["timezone"])),
    )


def _model_store(config: Config, logger: logging.Logger) -> ModelStore:
    """Load and cache the validated registry once per effective configuration."""
    global _STORE_CACHE_KEY, _STORE_CACHE
    cache_key = config.hash()
    with _STORE_LOCK:
        if _STORE_CACHE is None or _STORE_CACHE_KEY != cache_key:
            _STORE_CACHE = scan(cfg=config, logger=logger)
            _STORE_CACHE_KEY = cache_key
        return _STORE_CACHE


def _response(context: PredictionContext, config: Config) -> PredictionResponse:
    metadata = context.bundle.metadata
    prices = context.history.prices.loc[:context.origin_date]
    warnings: list[Warning] = []
    age_days = (context.today - context.origin_date.date()).days
    if age_days > int(config.data_spec["inference"]["max_staleness_days_block"]):
        raise StaleDataError(last_date=context.origin_date.date().isoformat())
    if age_days > int(config.data_spec["inference"]["max_staleness_days_warn"]):
        warnings.append(Warning.from_code("W-STALE", last_date=context.origin_date.date().isoformat(),
                                          days=age_days))

    spec = context.bundle.to_spec()
    forecast = forecasting.recursive_forecast(prices, spec, cfg=config)
    if any(not pd.notna(value) or float(value) <= 0 for value in forecast.values):
        raise ForecastGuardError(log_detail="forecast result contains a non-finite or non-positive value")

    for step, flags in enumerate(forecast.flags, start=1):
        flag_set = set(filter(None, flags.split("|")))
        if "suspicious_jump" in flag_set:
            warnings.append(Warning.from_code("W-JUMP", day=step))
        if "out_of_train_range" in flag_set:
            warnings.append(Warning.from_code("W-OUT-OF-RANGE"))

    if not metadata["beats_naive"]:
        warnings.append(Warning.from_code("W-NOT-BEAT-NAIVE"))
    versions = current_library_versions()
    if any(metadata["library_versions"].get(name) != version for name, version in versions.items()):
        warnings.append(Warning.from_code("W-LIB-VERSION"))
    if context.origin_date.date() > pd.Timestamp(metadata["data_end"]).date():
        warnings.append(Warning.from_code("W-MODEL-OLDER-THAN-DATA", data_end=metadata["data_end"]))

    window_days = int(config.app["ui"]["plot_history_days"])
    window = prices.iloc[-window_days:]
    history_points = tuple((pd.Timestamp(day), float(value) if pd.notna(value) else float("nan"))
                           for day, value in window.items())
    model_info_keys = (
        "algorithm", "model_version", "trained_at", "strategy", "horizon", "data_end", "beats_naive",
        "library_versions", "source_name", "source_retrieved_at", "data_start", "commodity_id", "region_id",
        "price_level", "unit", "n_observed", "pct_missing", "n_imputed", "imputation_rule",
        "baseline_naive_metrics", "eval", "metrics_source", "refit_scope",
    )
    model_info = {key: metadata[key] for key in model_info_keys if key in metadata}
    horizon_metrics = metadata["metrics_test"] if config.app["ui"]["show_horizon_metrics"] else None
    return PredictionResponse(
        series_id=context.series_id,
        commodity=str(metadata["commodity_id"]),
        region=str(metadata["region_id"]),
        price_level=str(metadata["price_level"]),
        unit=context.history.unit,
        origin_date=context.origin_date,
        last_price=float(prices.iloc[-1]),
        forecast=forecast,
        history=history_points,
        model_info=model_info,
        horizon_metrics=horizon_metrics,
        warnings=tuple(warnings),
    )


def predict(commodity: str, region: str, *, store: ModelStore | None = None,
            cfg: Config | None = None, history_loader: Callable[..., HistoryData] | None = None,
            clock: Clock | None = None, logger: logging.Logger | None = None) -> PredictionOutcome:
    """Run inference and always return a success or a safe, user-facing error."""
    log = logger or logging.getLogger(__name__)
    try:
        config = cfg or load_config()
        registry = store or _model_store(config, log)
        context = prepare_prediction(commodity, region, store=registry, cfg=config,
                                     history_loader=history_loader, clock=clock)
        return PredictionOutcome.success(_response(context, config))
    except PredictionRefused as exc:
        log.warning("prediction_refused code=%s detail=%s", exc.code, exc.log_detail)
        return PredictionOutcome.refused(ErrorInfo.from_error(exc))
    except Exception:
        incident_id = uuid4().hex[:6]
        log.exception("prediction_unexpected incident_id=%s", incident_id)
        return PredictionOutcome.refused(ErrorInfo.unexpected(incident_id))


def unexpected_error(incident_id: str) -> ErrorInfo:
    """Create the catalog-backed safe message used when presentation rendering fails."""
    return ErrorInfo.unexpected(incident_id)
