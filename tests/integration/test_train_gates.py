import json

import pytest

from src.config import Config, load_config
from src.train import create_run_context, main


pytestmark = pytest.mark.integration


def _context(tmp_path, config):
    context = create_run_context(config=config, project_root=tmp_path)
    context.processed_dir.mkdir(parents=True, exist_ok=True)
    (context.processed_dir / "split_plan_rice.json").write_text("{}", encoding="utf-8")
    report_dir = context.project_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "series_id": "rice",
        "locked": True,
        "config_hash": load_config().hash(),
        "selection": {"selected_model": "LinearRegression"},
    }
    (report_dir / "model_selection_rice.json").write_text(
        json.dumps(report), encoding="utf-8"
    )
    return context


def test_final_rejects_selection_before_lock(monkeypatch, tmp_path, capsys):
    import src.train as train

    config = load_config()
    context = _context(tmp_path, config)
    report_path = context.project_root / "reports" / "model_selection_rice.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["locked"] = False
    report_path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(train, "create_run_context", lambda: context)

    assert main(["final"]) == 3
    assert "E-SELECTION-NOT-LOCKED" in capsys.readouterr().err


def test_final_rejects_locked_selection_after_threshold_change(monkeypatch, tmp_path, capsys):
    import src.train as train

    original = load_config()
    changed_ml = original.as_dict()["ml"]
    changed_ml["selection"]["tie_band_rel"] += 0.001
    changed = Config(data_spec=original.data_spec, ml=changed_ml, app=original.app)
    assert changed.hash() != original.hash()
    context = _context(tmp_path, changed)
    monkeypatch.setattr(train, "create_run_context", lambda: context)

    assert main(["final"]) == 3
    assert "E-LOCK-VIOLATION" in capsys.readouterr().err
