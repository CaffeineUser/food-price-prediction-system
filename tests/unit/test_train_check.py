import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.config import load_config
from src.errors import GateFailedError, LeakageTestFailedError
from src.feature_engineering import FEATURE_NAMES
from src.train import (
    _close_context,
    create_run_context,
    require_select_prerequisites,
    stage_check,
    stage_split,
)


pytestmark = pytest.mark.unit


def _prepared_context(tmp_path):
    context = create_run_context(load_config(), tmp_path)
    context.processed_dir.mkdir(parents=True, exist_ok=True)
    calendar = pd.date_range("2024-01-01", "2026-12-10", freq="D")
    pd.DataFrame({"date": calendar.strftime("%Y-%m-%d"), "series_id": "rice__north__retail"}).to_csv(
        context.prices_clean_path, index=False
    )
    targets = pd.date_range("2024-01-31", "2026-12-10", freq="D")
    features = pd.DataFrame({"date": targets.strftime("%Y-%m-%d"), "target": 100.0})
    for name in FEATURE_NAMES:
        features[name] = 1.0
    features.to_csv(context.processed_dir / "features_rice__north__retail.csv", index=False)
    stage_split(context)
    return context


def test_check_persists_current_pass_and_select_prerequisites_accept(tmp_path, monkeypatch):
    import src.train as train

    context = _prepared_context(tmp_path)
    try:
        monkeypatch.setattr(train.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))

        result = stage_check(context)
        gate_path = context.run_logs_dir / "gate3_check.json"

        assert result["status"] == "passed"
        assert json.loads(gate_path.read_text(encoding="utf-8"))["real_t09"]["rice__north__retail"][
            "validation_targets"
        ] == 157
        assert require_select_prerequisites(context)["status"] == "passed"
    finally:
        _close_context(context)


def test_select_prerequisites_reject_missing_or_failed_gate3(tmp_path, monkeypatch):
    import src.train as train

    context = _prepared_context(tmp_path)
    try:
        with pytest.raises(LeakageTestFailedError, match="Gerbang 3 belum lulus"):
            require_select_prerequisites(context)

        monkeypatch.setattr(train.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1))
        with pytest.raises(LeakageTestFailedError, match="tes leakage tidak lulus"):
            stage_check(context)
        with pytest.raises(LeakageTestFailedError, match="tidak lulus atau sudah kedaluwarsa"):
            require_select_prerequisites(context)
    finally:
        _close_context(context)


def test_select_prerequisites_reject_stale_gate3_fingerprint_or_config(tmp_path):
    context = _prepared_context(tmp_path)
    try:
        gate_path = context.run_logs_dir / "gate3_check.json"
        valid_status = {
            "status": "passed",
            "config_hash": context.config.hash(),
            "source_fingerprint": "current-source-fingerprint",
        }
        for field in ("config_hash", "source_fingerprint"):
            stale_status = {**valid_status, field: "stale-evidence"}
            gate_path.write_text(json.dumps(stale_status), encoding="utf-8")
            with pytest.raises(LeakageTestFailedError, match="kedaluwarsa"):
                require_select_prerequisites(context)
    finally:
        _close_context(context)


def test_select_prerequisites_reject_missing_split_decision(tmp_path):
    context = create_run_context(load_config(), tmp_path)
    try:
        with pytest.raises(GateFailedError, match="entri split T4.2"):
            require_select_prerequisites(context)
    finally:
        _close_context(context)


def test_select_cli_rejects_missing_gate_evidence(tmp_path, monkeypatch):
    import src.train as train

    without_split = create_run_context(load_config(), tmp_path / "without-split")
    try:
        monkeypatch.setattr(train, "create_run_context", lambda: without_split)
        assert train.main(["select"]) == 2
    finally:
        _close_context(without_split)

    with_split = _prepared_context(tmp_path / "with-split")
    try:
        monkeypatch.setattr(train, "create_run_context", lambda: with_split)
        assert train.main(["select"]) == 3
    finally:
        _close_context(with_split)
