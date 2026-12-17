import pandas as pd
import pytest

from src.config import load_config
from src.train import _close_context, _select_candidates, create_run_context, stage_model_selection


pytestmark = pytest.mark.unit


def _metrics(mae):
    values = {str(h): float(mae) for h in range(1, 8)}
    values.update({"macro": float(mae), "pooled": float(mae)})
    return {
        "MAE": values,
        "RMSE": {key: value * 1.2 for key, value in values.items()},
        "MAPE": {key: value / 100 for key, value in values.items()},
        "ME": {key: 0.0 for key in values},
        "n": {key: 151 if key.isdigit() else 1057 for key in values},
    }


def _candidate(model, algorithm, mae, variant="E2_no_month"):
    return {
        "model": model,
        "algorithm": algorithm,
        "config": "initial",
        "ablation_variant": variant,
        "target_mode": "level",
        "feature_names": ["lag_1"],
        "parameters": {},
        "metrics": _metrics(mae),
    }


def _cv(candidate, *, win_rate=0.5, k4b=True):
    return pd.DataFrame([
        {
            "model": candidate["model"], "fold": fold, "target_mode": candidate["target_mode"],
            "ablation_variant": candidate["ablation_variant"], "feature_names": '["lag_1"]',
            "K4a_win_rate": win_rate, "K4b_pass": k4b,
        }
        for fold in range(1, 5)
    ])


def test_selection_keeps_k2_winner_when_all_k4_fail_and_reports_failures():
    candidate = _candidate("LinearRegression_Bstar", "LinearRegression", 90.0)

    result = _select_candidates([candidate], _metrics(100.0), _cv(candidate, win_rate=0.5, k4b=False),
                                type("Context", (), {"config": load_config()})())

    assert result["selected_model"] == candidate["model"]
    assert result["beats_naive"] is True
    assert result["K4_pass"] is False
    report_candidate = result["candidates"][0]
    assert report_candidate["K4a"]["pass"] is False
    assert report_candidate["K4b"]["pass"] is False
    assert report_candidate["K2"]["category"] == "better_than_naive"
    assert result["selection_basis"] == "K2_pass_but_no_candidate_passes_K4"


def test_selection_reports_beats_naive_false_and_uses_complexity_tie_break():
    linear = _candidate("LinearRegression_Bstar", "LinearRegression", 100.0)
    forest = _candidate("RandomForest_rf_01", "RandomForest", 99.0)
    cv = pd.concat([_cv(linear, win_rate=0.75), _cv(forest, win_rate=0.75)], ignore_index=True)
    result = _select_candidates([linear, forest], _metrics(95.0), cv,
                                type("Context", (), {"config": load_config()})())

    # Neither candidate beats naive by the configured 5%; K6 prefers LR within 2%.
    assert result["selected_model"] == linear["model"]
    assert result["beats_naive"] is False
    assert result["no_ML_beats_naive"] is True
    assert result["selection_basis"] == "no_K2_pass_best_MAE_among_K4_pass"
    assert result["K4_pass"] is True
    assert result["K5_summary"]["selected_model"] == linear["model"]


def test_k4_passers_take_precedence_over_a_lower_mae_k4_failure():
    best_mae = _candidate("RandomForest_rf_01", "RandomForest", 90.0)
    stable = _candidate("LinearRegression_Bstar", "LinearRegression", 95.0)
    cv = pd.concat([
        _cv(best_mae, win_rate=0.5, k4b=False),
        _cv(stable, win_rate=0.75, k4b=True),
    ], ignore_index=True)

    result = _select_candidates([best_mae, stable], _metrics(110.0), cv,
                                type("Context", (), {"config": load_config()})())

    assert result["selected_model"] == stable["model"]
    assert result["selection_basis"] == "K2_and_K4_pass"
    assert result["K4_pass"] is True


def test_stage_model_selection_writes_unlocked_report_with_each_candidate_criterion(tmp_path, monkeypatch):
    import json
    import src.train as train

    config = load_config()
    context = create_run_context(config, tmp_path)
    series_id = "rice"
    context.processed_dir.mkdir(parents=True, exist_ok=True)
    (context.processed_dir / f"split_plan_{series_id}.json").write_text("{}", encoding="utf-8")
    report_dir = tmp_path / "reports"
    gate = {"source_fingerprint": "current-gate-fingerprint"}
    features = ("lag_1",)
    bstar = {
        series_id: {
            algorithm: {"variant": "Bstar", "target_mode": "level", "feature_names": features}
            for algorithm in ("LinearRegression", "RandomForest", "GradientBoosting")
        }
    }
    monkeypatch.setattr(train, "require_select_prerequisites", lambda _: gate)
    monkeypatch.setattr(train, "_require_clear_validation_alarm", lambda *args: (pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(train, "_require_ablation_decisions", lambda *args: bstar)

    def metric_rows(model, config_name, mae, *, selected=False, algorithm=None):
        rows = []
        for h in [*range(1, 8), "macro", "pooled"]:
            n = 151 if isinstance(h, int) else 1057
            row = {
                "series_id": series_id, "model": model, "config": config_name,
                "split": "validation", "h": h, "n": n,
                "MAE": mae, "RMSE": mae * 1.2, "MAPE": mae / 100, "ME": 0.0,
                "config_hash": config.hash(),
            }
            if algorithm == "LinearRegression":
                row.update({"variant": "Bstar", "selected": selected, "target_mode": "level",
                            "feature_names": '["lag_1"]'})
            elif algorithm is not None:
                row.update({"ablation_variant": "Bstar", "target_mode": "level",
                            "feature_names": '["lag_1"]'})
                if algorithm == "RandomForest":
                    row.update({"max_depth": 6, "min_samples_leaf": 3, "max_features": 1.0})
                elif algorithm == "GradientBoosting":
                    row.update({"n_estimators": 200, "learning_rate": 0.03, "max_depth": 3})
            rows.append(row)
        return rows

    pd.DataFrame(metric_rows("naive", "default", 100.0)).to_csv(
        report_dir / "baseline_validation.csv", index=False)
    pd.DataFrame(metric_rows("LinearRegression", "Bstar", 90.0, selected=True,
                             algorithm="LinearRegression")).to_csv(
        report_dir / f"tuning_{series_id}.csv", index=False)

    cv_rows = []
    for model, algorithm, config_name, mae, depth in (
        ("RandomForest", "RandomForest", "rf_01", 92.0, 6),
        ("GradientBoosting", "GradientBoosting", "gb_01", 88.0, 3),
    ):
        rows = metric_rows(algorithm, config_name, mae, algorithm=algorithm)
        for row in rows:
            row.update({"model": algorithm, "ablation_variant": "Bstar", "max_depth": depth})
        path = report_dir / f"tuning_{'rf' if model == 'RandomForest' else 'gb'}_{series_id}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        cv_name = f"{model}_{config_name}"
        cv_rows.extend({
            "series_id": series_id, "model": cv_name, "fold": fold, "target_mode": "level",
            "ablation_variant": "Bstar", "feature_names": '["lag_1"]',
            "K4a_win_rate": 0.75, "K4b_pass": True,
        } for fold in range(1, 5))
    cv_rows.extend({
        "series_id": series_id, "model": "LinearRegression_Bstar", "fold": fold,
        "target_mode": "level", "ablation_variant": "Bstar", "feature_names": '["lag_1"]',
        "K4a_win_rate": 0.75, "K4b_pass": True,
    } for fold in range(1, 5))
    pd.DataFrame(cv_rows).to_csv(report_dir / "cv_stability.csv", index=False)
    (report_dir / "cv_stability_summary.json").write_text(json.dumps({
        "config_hash": config.hash(), "split": "train_plus_validation_only", "folds": 4,
        "gate3_source_fingerprint": gate["source_fingerprint"], "series": {series_id: {"folds": 4}},
    }), encoding="utf-8")

    try:
        result = stage_model_selection(context)
        report = json.loads((report_dir / f"model_selection_{series_id}.json").read_text(encoding="utf-8"))
        assert result[series_id]["selected_model"] == "GradientBoosting_gb_01"
        assert report["locked"] is False
        assert len(report["selection"]["candidates"]) == 3
        assert all({"K1", "K2", "K3", "K4a", "K4b", "K5", "K6"}.issubset(row)
                   for row in report["selection"]["candidates"])
    finally:
        _close_context(context)

