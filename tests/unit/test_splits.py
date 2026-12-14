"""T09 chronological split checks, including persisted per-series target partitions."""
import json

import pandas as pd
import pytest

from src.config import load_config
from src.errors import GateFailedError
from src.splits import make_split, origins
from src.train import _close_context, create_run_context, verify_t09_real


pytestmark = [pytest.mark.unit, pytest.mark.leakage]


@pytest.fixture
def config():
    return load_config()


def test_t09_split_is_chronological_and_origins_stay_inside_target_blocks(config):
    index = pd.date_range("2024-01-31", "2026-12-10", freq="D")
    plan = make_split(index, config)

    assert plan.train.max() < plan.validation.min() < plan.test.min()
    assert (len(plan.train), len(plan.validation), len(plan.test)) == (731, 157, 157)
    for block_name, block_index in (("validation", plan.validation), ("test", plan.test)):
        block_origins = origins(plan, block_name)
        assert len(block_origins) == len(block_index) - config.ml["horizon"] + 1
        for origin in block_origins:
            target_dates = pd.date_range(origin + pd.Timedelta(days=1), periods=plan.horizon, freq="D")
            assert target_dates.isin(block_index).all()


def test_t09_too_short_series_is_rejected_at_gate_2(config):
    short_index = pd.date_range("2025-12-01", "2026-03-01", freq="D")
    with pytest.raises(GateFailedError):
        make_split(short_index, config)


def test_t09_persisted_targets_are_chronological_and_disjoint(config, tmp_path):
    context = create_run_context(config, tmp_path)
    try:
        calendar = pd.date_range("2024-01-31", "2026-12-10", freq="D", name="date")
        plan = make_split(calendar, config)
        context.processed_dir.mkdir(parents=True, exist_ok=True)
        series_id = "rice__north__retail"
        pd.DataFrame({"date": calendar.strftime("%Y-%m-%d")}).to_csv(
            context.processed_dir / f"features_{series_id}.csv", index=False
        )
        plan_payload = {
            "series_id": series_id,
            "config_hash": config.hash(),
            "train": {"start": plan.train.min().date().isoformat(), "end": plan.train_end.date().isoformat(),
                      "eligible_rows": len(plan.train)},
            "validation": {"start": plan.validation.min().date().isoformat(),
                           "end": plan.val_end.date().isoformat(), "eligible_rows": len(plan.validation),
                           "origins": len(origins(plan, "validation"))},
            "test": {"start": plan.test.min().date().isoformat(), "end": plan.test_end.date().isoformat(),
                     "eligible_rows": len(plan.test), "origins": len(origins(plan, "test"))},
        }
        (context.processed_dir / f"split_plan_{series_id}.json").write_text(
            json.dumps(plan_payload), encoding="utf-8"
        )

        result = verify_t09_real(context)

        assert result[series_id] == {
            "train_targets": 731, "validation_targets": 157, "test_targets": 157,
            "validation_origins": 151, "test_origins": 151,
        }
    finally:
        _close_context(context)


def test_t09_persisted_targets_reject_duplicates(config, tmp_path):
    context = create_run_context(config, tmp_path)
    try:
        series_id = "rice__north__retail"
        context.processed_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"date": ["2024-01-31", "2024-01-31"]}).to_csv(
            context.processed_dir / f"features_{series_id}.csv", index=False
        )
        (context.processed_dir / f"split_plan_{series_id}.json").write_text(
            json.dumps({"series_id": series_id}), encoding="utf-8"
        )

        with pytest.raises(GateFailedError, match="split kronologis tidak konsisten"):
            verify_t09_real(context)
    finally:
        _close_context(context)
