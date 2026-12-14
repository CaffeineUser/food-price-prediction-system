"""Chronological train, validation, test, and expanding-window split helpers."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Literal

import pandas as pd

from src.errors import GateFailedError


@dataclass(frozen=True)
class SplitPlan:
    """Date labels assigned to each fixed chronological block."""

    train: pd.DatetimeIndex
    validation: pd.DatetimeIndex
    test: pd.DatetimeIndex
    train_end: pd.Timestamp
    val_end: pd.Timestamp
    test_end: pd.Timestamp
    horizon: int
    origin_step_days: int


@dataclass(frozen=True)
class Fold:
    """Expanding training labels and the next, non-overlapping evaluation block."""

    train: pd.DatetimeIndex
    evaluation: pd.DatetimeIndex
    train_end: pd.Timestamp
    evaluation_start: pd.Timestamp
    evaluation_end: pd.Timestamp


def _fail(message: str, detail: str = "") -> None:
    raise GateFailedError(message, code="E-GATE", log_detail=detail)


def _daily_index(index: pd.DatetimeIndex) -> None:
    if not index.is_monotonic_increasing or not index.is_unique:
        _fail("Gerbang 2 gagal: indeks target harus unik dan berurutan.")


def _date(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def make_split(index: pd.DatetimeIndex, cfg) -> SplitPlan:
    """Split eligible target dates at the absolute dates locked in ML config."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index harus berupa pandas.DatetimeIndex")
    if index.empty:
        _fail("Gerbang 2 gagal: tidak ada tanggal target untuk dibagi.")
    _daily_index(index)
    ml = cfg.ml
    split_cfg = ml["split"]
    train_end = _date(split_cfg["train_end"])
    val_end = _date(split_cfg["val_end"])
    test_end = _date(split_cfg["test_end"])
    if not train_end < val_end < test_end:
        _fail("Gerbang 2 gagal: tanggal batas split tidak berurutan.")

    dates = index.normalize()
    train = index[dates <= train_end]
    validation = index[(dates > train_end) & (dates <= val_end)]
    test = index[(dates > val_end) & (dates <= test_end)]

    last_calendar_date = min(dates.max(), test_end)
    n_cal = (last_calendar_date - dates.min()).days + 1
    min_test = max(ceil(float(split_cfg["test_frac"]) * n_cal), int(split_cfg["min_test_days"]))
    min_val = max(ceil(float(split_cfg["val_frac"]) * n_cal), int(split_cfg["min_val_days"]))
    min_train = int(cfg.data_spec["gate"]["min_train_rows"])
    failures = []
    if len(train) < min_train:
        failures.append(f"train={len(train)} < {min_train}")
    if len(validation) < min_val:
        failures.append(f"validation={len(validation)} < {min_val}")
    if len(test) < min_test:
        failures.append(f"test={len(test)} < {min_test}")
    if failures:
        _fail("Gerbang 2 gagal: ukuran blok split tidak memenuhi minimum.", "; ".join(failures))
    return SplitPlan(train, validation, test, train_end, val_end, test_end,
                     int(ml["horizon"]), int(split_cfg["origin_step_days"]))


def origins(plan: SplitPlan, block: Literal["validation", "test"] | str) -> pd.DatetimeIndex:
    """Return daily forecast origins whose entire seven-day target stays in block."""
    if not isinstance(plan, SplitPlan):
        raise TypeError("plan harus berupa SplitPlan")
    if block == "validation":
        start, end = plan.train_end, plan.val_end
    elif block == "test":
        start, end = plan.val_end, plan.test_end
    else:
        raise ValueError("block harus 'validation' atau 'test'")
    # Origin T may be the day immediately before the block; T+1..T+7 must fit.
    last_origin = end - pd.Timedelta(days=plan.horizon)
    return pd.date_range(start=start, end=last_origin, freq=pd.Timedelta(days=plan.origin_step_days))


def expanding_folds(index: pd.DatetimeIndex, cfg) -> tuple[Fold, ...]:
    """Build configured expanding-window folds ending at the locked validation end."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index harus berupa pandas.DatetimeIndex")
    if index.empty:
        _fail("Gerbang 2 gagal: tidak ada tanggal untuk membentuk lipatan CV.")
    _daily_index(index)
    split_cfg = cfg.ml["split"]
    cv_cfg = cfg.ml["cv"]
    val_end = _date(split_cfg["val_end"])
    fold_count = int(cv_cfg["folds"])
    block_days = int(cv_cfg["block_days"])
    min_val_days = int(split_cfg["min_val_days"])
    if fold_count < 1 or block_days < min_val_days:
        _fail("Gerbang 2 gagal: konfigurasi lipatan CV tidak memenuhi ukuran minimum.")
    dates = index.normalize()
    folds: list[Fold] = []
    for k in range(fold_count):
        evaluation_end = val_end - pd.Timedelta(days=(fold_count - k - 1) * block_days)
        train_end = evaluation_end - pd.Timedelta(days=block_days)
        evaluation_start = train_end + pd.Timedelta(days=1)
        train = index[dates <= train_end]
        evaluation = index[(dates >= evaluation_start) & (dates <= evaluation_end)]
        if len(train) < int(cfg.data_spec["gate"]["min_train_rows"]) or len(evaluation) < block_days:
            _fail("Gerbang 2 gagal: data tidak cukup untuk lipatan expanding-window.",
                  f"fold={k + 1}, train={len(train)}, evaluation={len(evaluation)}")
        folds.append(Fold(train, evaluation, train_end, evaluation_start, evaluation_end))
    return tuple(folds)
