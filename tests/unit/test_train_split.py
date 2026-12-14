import json

import pandas as pd
import pytest

from src.config import load_config
from src.errors import GateFailedError
from src.feature_engineering import FEATURE_NAMES
from src.train import _close_context, create_run_context, stage_split


pytestmark = pytest.mark.unit


def _context(tmp_path):
    return create_run_context(load_config(), tmp_path)


def _write_inputs(context, train_rows=712):
    context.processed_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2024-01-01", "2026-12-10", freq="D")
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "series_id": "rice__north__retail"}).to_csv(
        context.prices_clean_path, index=False
    )
    split_cfg = context.config.ml["split"]
    train_end = pd.Timestamp(split_cfg["train_end"])
    target_start = dates.min() + pd.Timedelta(days=int(context.config.ml["max_lookback_days"]))
    all_train_dates = pd.date_range(target_start, train_end, freq="D")
    train_dates = all_train_dates if train_rows >= len(all_train_dates) else all_train_dates[
        [0, *range(len(all_train_dates) - train_rows + 1, len(all_train_dates))]
    ]
    val_dates = pd.date_range(train_end + pd.Timedelta(days=1), split_cfg["val_end"], freq="D")
    test_dates = pd.date_range(pd.Timestamp(split_cfg["val_end"]) + pd.Timedelta(days=1),
                               split_cfg["test_end"], freq="D")
    eligible = train_dates.append(val_dates).append(test_dates)
    feature_table = pd.DataFrame({"date": eligible.strftime("%Y-%m-%d"), "target": 100.0})
    for name in FEATURE_NAMES:
        feature_table[name] = 1.0
    feature_table.to_csv(
        context.processed_dir / "features_rice__north__retail.csv", index=False
    )


def test_stage_split_persists_deterministic_calendar_and_actual_eligible_counts(tmp_path):
    context = _context(tmp_path)
    try:
        _write_inputs(context)

        plans = stage_split(context)
        output = context.processed_dir / "split_plan_rice__north__retail.json"
        first = output.read_bytes()
        assert stage_split(context) == plans
        assert output.read_bytes() == first
        plan = json.loads(first)
        assert plan["config_hash"] == context.config.hash()
        assert plan["n_cal"] == 1045
        assert plan["train"] == {
            "start": "2024-01-31", "end": "2026-01-30", "calendar_days": 731, "eligible_rows": 712,
        }
        assert plan["validation"]["calendar_days"] == 157
        assert plan["validation"]["origins"] == 151
        assert plan["test"]["calendar_days"] == 157
        assert plan["test"]["origins"] == 151
        decision = (tmp_path / "data" / "DECISIONS.md").read_text(encoding="utf-8")
        assert "config_hash=" in decision
        assert "712" in decision
        assert "T20 diperbarui" in decision
    finally:
        _close_context(context)


def test_stage_split_rejects_insufficient_eligible_training_rows_without_publishing(tmp_path):
    context = _context(tmp_path)
    try:
        _write_inputs(context, train_rows=199)

        with pytest.raises(GateFailedError, match="seri di bawah minimum"):
            stage_split(context)

        assert not list(context.processed_dir.glob("split_plan_*.json"))
        assert not (tmp_path / "data" / "DECISIONS.md").exists()
        log_text = (context.run_logs_dir / f"{context.run_id}.log").read_text(encoding="utf-8")
        assert "train eligible rows=199 < 200" in log_text
    finally:
        _close_context(context)


def test_split_cli_runs_gate_2_stage(tmp_path, monkeypatch):
    import src.train as train

    context = _context(tmp_path)
    try:
        _write_inputs(context)
        monkeypatch.setattr(train, "create_run_context", lambda: context)
        assert train.main(["split"]) == 0
        assert (context.processed_dir / "split_plan_rice__north__retail.json").is_file()
    finally:
        _close_context(context)
