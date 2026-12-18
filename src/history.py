"""Read-only loader for the processed price history used by inference."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading

import pandas as pd

from src.config import Config, PROJECT_ROOT, load_config
from src.errors import HistoryNotFoundError


_REQUIRED_COLUMNS = {
    "date", "series_id", "price_idr", "obs_status", "unit", "source_name", "retrieved_at",
}
_VALID_STATUSES = {"observed", "imputed_ffill"}
_CACHE_LOCK = threading.RLock()
_CACHED_KEY: tuple[Path, int] | None = None
_CACHED_FRAME: pd.DataFrame | None = None


@dataclass(frozen=True)
class HistoryData:
    """A continuous daily price series and the source metadata needed by inference."""

    prices: pd.Series
    unit: str
    source_name: str
    retrieved_at: str
    data_spec_version: str


def _history_path(config: Config) -> Path:
    configured = Path(str(config.app["paths"]["history_csv"])).expanduser()
    if not configured.is_absolute():
        configured = PROJECT_ROOT / configured
    return configured.resolve()


def _read_frame(path: Path) -> pd.DataFrame:
    global _CACHED_KEY, _CACHED_FRAME
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError as exc:
        raise HistoryNotFoundError(log_detail=f"history file unavailable: {path.name}: {exc}") from exc
    key = (path, mtime_ns)
    with _CACHE_LOCK:
        if key == _CACHED_KEY and _CACHED_FRAME is not None:
            return _CACHED_FRAME
        try:
            frame = pd.read_csv(
                path,
                usecols=lambda name: name in _REQUIRED_COLUMNS,
                dtype={"date": "string", "series_id": "string", "obs_status": "string",
                       "unit": "string", "source_name": "string", "retrieved_at": "string"},
            )
        except (OSError, UnicodeError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise HistoryNotFoundError(log_detail=f"history CSV unreadable: {path.name}: {exc}") from exc
        missing = _REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise HistoryNotFoundError(log_detail=f"history CSV schema incomplete: missing={sorted(missing)}")
        _CACHED_KEY, _CACHED_FRAME = key, frame
        return frame


def _one_value(rows: pd.DataFrame, column: str, series_id: str) -> str:
    values = rows[column].dropna().astype(str).unique()
    if len(values) != 1 or not values[0].strip():
        raise HistoryNotFoundError(log_detail=f"history metadata is missing or inconsistent: {series_id}/{column}")
    return str(values[0])


def load_history(series_id: str, *, cfg: Config | None = None) -> HistoryData:
    """Load one series through its latest observed/imputed date without altering source data.

    The CSV path comes only from application configuration. Missing calendar dates
    become NaN; no fill, preprocessing, or source-file writes are performed.
    """
    config = cfg or load_config()
    if not isinstance(series_id, str) or not series_id.strip():
        raise HistoryNotFoundError(log_detail="history lookup requires a non-empty series_id")
    path = _history_path(config)
    frame = _read_frame(path)
    rows = frame.loc[frame["series_id"].eq(series_id)].copy()
    if rows.empty:
        raise HistoryNotFoundError(log_detail=f"series not present in history: {series_id}")

    rows["date"] = pd.to_datetime(rows["date"], format="%Y-%m-%d", errors="coerce")
    if rows["date"].isna().any() or rows["date"].duplicated().any():
        raise HistoryNotFoundError(log_detail=f"history dates are invalid or duplicated: {series_id}")
    rows = rows.sort_values("date", kind="mergesort").set_index("date")
    prices = pd.to_numeric(rows["price_idr"], errors="coerce").astype("float64")
    valid = rows["obs_status"].astype(str).isin(_VALID_STATUSES) & prices.notna()
    if not valid.any():
        raise HistoryNotFoundError(log_detail=f"series has no valid daily prices: {series_id}")
    last_valid_date = rows.index[valid].max()
    rows, prices = rows.loc[:last_valid_date], prices.loc[:last_valid_date]
    valid = rows["obs_status"].astype(str).isin(_VALID_STATUSES)
    prices = prices.where(valid)

    calendar = pd.date_range(rows.index.min(), last_valid_date, freq="D", name="date")
    prices = prices.reindex(calendar).rename("price_idr")
    return HistoryData(
        prices=prices,
        unit=_one_value(rows, "unit", series_id),
        source_name=_one_value(rows, "source_name", series_id),
        retrieved_at=_one_value(rows, "retrieved_at", series_id),
        data_spec_version=str(config.data_spec["data_spec_version"]),
    )


def clear_history_cache() -> None:
    """Clear the process-local cache; intended for deterministic tests and shutdown hooks."""
    global _CACHED_KEY, _CACHED_FRAME
    with _CACHE_LOCK:
        _CACHED_KEY, _CACHED_FRAME = None, None
