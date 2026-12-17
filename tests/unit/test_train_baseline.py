import json

import pandas as pd
import pytest

from src.config import load_config
from src.errors import DataValidationError, GateFailedError
from src.feature_engineering import FEATURE_NAMES
from src.train import _close_context, _read_validation_history, create_run_context, stage_select


pytestmark = pytest.mark.unit


def _write_ablation_bstar_report(context, series_id, gate_fingerprint):
    reports = context.project_root / "reports"
    models = {
        "LinearRegression": ("E2_no_month", "level", tuple(name for name in FEATURE_NAMES if name != "month")),
        "RandomForest": ("E2_no_month", "level", tuple(name for name in FEATURE_NAMES if name != "month")),
        "GradientBoosting": ("E1_diff_lag1", "diff_lag1", tuple(FEATURE_NAMES)),
    }
    selected_rows = []
    summary = {
        "status": "completed", "config_hash": context.config.hash(), "seed": context.seed,
        "gate3_source_fingerprint": gate_fingerprint, "split": "validation",
        "train_end": context.config.ml["split"]["train_end"],
        "val_end": context.config.ml["split"]["val_end"], "series": {series_id: {}},
    }
    for model, (variant, target_mode, features) in models.items():
        selected_rows.append({
            "series_id": series_id, "model": model, "variant": variant, "split": "validation",
            "target_mode": target_mode, "feature_names": json.dumps(features), "selected": True,
            "config_hash": context.config.hash(),
        })
        summary["series"][series_id][model] = {
            "selected_variant": variant, "selected_target_mode": target_mode,
            "selected_feature_names": list(features),
        }
    pd.DataFrame(selected_rows).to_csv(reports / f"tuning_{series_id}.csv", index=False)
    (reports / "ablation_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_validation_history_does_not_parse_prices_after_validation_end(tmp_path):
    context = create_run_context(load_config(), tmp_path)
    try:
        context.prices_clean_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"date": day.strftime("%Y-%m-%d"), "series_id": "rice", "price_idr": "100", "obs_status": "observed"}
            for day in pd.date_range("2024-01-01", periods=31, freq="D")
        ]
        rows.append({"date": "2024-02-01", "series_id": "rice", "price_idr": "corrupt-test-value",
                     "obs_status": "observed"})
        pd.DataFrame(rows).to_csv(context.prices_clean_path, index=False)

        history = _read_validation_history(context, {"rice"}, pd.Timestamp("2024-01-31"))

        price, status = history["rice"]
        assert len(price) == 31
        assert price.index.max() == pd.Timestamp("2024-01-31")
        assert price.iloc[-1] == 100.0
        assert status.iloc[-1] == "observed"
    finally:
        _close_context(context)


def test_validation_history_rejects_non_increasing_dates_per_series(tmp_path):
    context = create_run_context(load_config(), tmp_path)
    try:
        context.prices_clean_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([
            {"date": "2024-01-01", "series_id": "rice", "price_idr": "100", "obs_status": "observed"},
            {"date": "2024-01-01", "series_id": "rice", "price_idr": "101", "obs_status": "observed"},
        ]).to_csv(context.prices_clean_path, index=False)

        with pytest.raises(DataValidationError, match="unik dan berurutan"):
            _read_validation_history(context, {"rice"}, pd.Timestamp("2024-01-01"))
    finally:
        _close_context(context)


def test_stage_select_is_deterministic_and_passes_only_validation_history(tmp_path, monkeypatch):
    import src.train as train

    context = create_run_context(load_config(), tmp_path)
    series_id = "rice__north__retail"
    ml = context.config.ml
    train_start = pd.Timestamp("2024-01-31")
    train_end = pd.Timestamp(ml["split"]["train_end"])
    val_start = train_end + pd.Timedelta(days=1)
    val_end = pd.Timestamp(ml["split"]["val_end"])
    test_start = val_end + pd.Timedelta(days=1)
    test_end = pd.Timestamp(ml["split"]["test_end"])
    horizon = int(ml["horizon"])
    step_days = int(ml["split"]["origin_step_days"])
    validation_origins = pd.date_range(train_end, val_end - pd.Timedelta(days=horizon), freq=f"{step_days}D")
    training_dates = pd.date_range(train_start, train_end, freq="D")[:712]
    context.processed_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "series_id": series_id,
        "config_hash": context.config.hash(),
        "train": {"start": train_start.date().isoformat(), "end": train_end.date().isoformat(),
                  "eligible_rows": len(training_dates)},
        "validation": {"start": val_start.date().isoformat(), "end": val_end.date().isoformat(),
                       "origins": len(validation_origins)},
        "test": {"start": test_start.date().isoformat(), "end": test_end.date().isoformat()},
        "horizon": horizon,
        "origin_step_days": step_days,
    }
    (context.processed_dir / f"split_plan_{series_id}.json").write_text(
        json.dumps(plan), encoding="utf-8"
    )
    dates = pd.date_range(train_start, test_end, freq="D")
    rows = []
    for i, day in enumerate(dates):
        in_validation = day <= val_end
        rows.append({
            "date": day.strftime("%Y-%m-%d"),
            "series_id": series_id,
            "price_idr": str(100.0 + i) if in_validation else "invalid-test-target",
            "obs_status": "observed",
        })
    pd.DataFrame(rows).to_csv(context.prices_clean_path, index=False)
    feature_rows = []
    for i, day in enumerate(training_dates):
        feature_row = {"date": day.strftime("%Y-%m-%d"), "target": 100.0 + i / 10}
        feature_row.update({name: float(1 + i % 5 + j) for j, name in enumerate(FEATURE_NAMES)})
        feature_row["day_of_week"] = day.day_of_week
        feature_row["month"] = day.month
        feature_rows.append(feature_row)
    post_train_row = {"date": (train_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                      "target": "invalid-validation-target"}
    post_train_row.update({name: "invalid-validation-feature" for name in FEATURE_NAMES})
    feature_rows.append(post_train_row)
    pd.DataFrame(feature_rows).to_csv(context.processed_dir / f"features_{series_id}.csv", index=False)

    fake_metrics = {"clear": False}

    def fake_evaluator(price, spec, origins, cfg, *, target_status, exclude_imputed_targets):
        assert price.index.max() == val_end
        if spec.model_version.startswith("T5.5-"):
            assert spec.feature_names == tuple(name for name in FEATURE_NAMES if name != "month")
            assert spec.target_mode == "level"
        if spec.model_version.startswith("T5.6-"):
            assert spec.feature_names == tuple(FEATURE_NAMES)
            assert spec.target_mode == "diff_lag1"
        if spec.algorithm == "RandomForest":
            assert spec.estimator.n_jobs == cfg.app["runtime"]["rf_predict_n_jobs"]
        result_rows = []
        for origin in origins:
            for step in range(1, horizon + 1):
                target_date = origin + pd.Timedelta(days=step)
                if spec.algorithm == "naive":
                    prediction = price.loc[origin]
                elif fake_metrics["clear"]:
                    prediction = price.loc[origin] + 2 * (step - 1)
                else:
                    prediction = price.loc[target_date - pd.Timedelta(days=7)]
                result_rows.append({
                    "origin": origin,
                    "h": step,
                    "y": price.loc[target_date],
                    "y_hat": prediction,
                    "target_status": target_status.loc[target_date],
                })
        result = pd.DataFrame(result_rows)
        result.attrs.update({"origins_used": len(origins), "origins_excluded": 0, "pairs_excluded": 0})
        return result

    monkeypatch.setattr(train, "require_select_prerequisites", lambda _: {
        "checked_at": "2020-01-01T00:00:00+00:00", "source_fingerprint": "stable-source-fingerprint"
    })
    monkeypatch.setattr(train, "rolling_origin_eval", fake_evaluator)
    try:
        with pytest.raises(GateFailedError, match="Alarm hasil validasi aktif"):
            stage_select(context)
        csv_path = tmp_path / "reports" / "baseline_validation.csv"
        json_path = tmp_path / "reports" / "baseline_validation_sanity.json"
        model_csv_path = tmp_path / "reports" / "model_validation.csv"
        alarm_path = tmp_path / "reports" / "leakage_alarm_validation.json"
        first_outputs = (csv_path.read_bytes(), json_path.read_bytes(), model_csv_path.read_bytes(),
                         alarm_path.read_bytes())
        summary = json.loads(first_outputs[1])
        alarm_report = json.loads(first_outputs[3])

        with pytest.raises(GateFailedError, match="Alarm hasil validasi aktif"):
            stage_select(context)

        assert (csv_path.read_bytes(), json_path.read_bytes(), model_csv_path.read_bytes(),
                alarm_path.read_bytes()) == first_outputs
        assert summary["seed"] == context.config.ml["seed"]
        assert summary["origins_requested_per_series"] == len(validation_origins)
        assert "gate3_checked_at" not in summary
        assert set(summary["series"][series_id]["naive"]["n_h"].values()) == {len(validation_origins)}
        model_metrics = pd.read_csv(model_csv_path)
        assert set(model_metrics["model"]) == {"LinearRegression", "RandomForest", "GradientBoosting"}
        assert model_metrics.groupby("model")["n_train"].nunique().eq(1).all()
        assert model_metrics.groupby("model")["origins_requested"].nunique().eq(1).all()
        assert alarm_report["split"] == "validation"
        assert alarm_report["status"] == "investigation_required"
        assert len(alarm_report["results"]) == 3
        assert summary["leakage_alarm_status"] == alarm_report["status"]
        with pytest.raises(GateFailedError, match="bukti seleksi/alarm"):
            train.stage_tune_random_forest(context)
        run_log = (context.run_logs_dir / f"{context.run_id}.log").read_text(encoding="utf-8")
        assert run_log.count("model_fit run_id=") == 6
        assert "fit_seconds=" in run_log

        fake_metrics["clear"] = True
        stage_select(context)
        assert json.loads(alarm_path.read_text(encoding="utf-8"))["status"] == "clear"
        _write_ablation_bstar_report(context, series_id, "stable-source-fingerprint")

        rf_fit_inputs = []
        class FakeForest:
            def __init__(self, params):
                self.params = params
                self.n_jobs = -1

            def fit(self, X, y):
                rf_fit_inputs.append((tuple(X.columns), y.copy()))
                return self

            def set_params(self, **params):
                for name, value in params.items():
                    setattr(self, name, value)
                return self

        factory_calls = []

        def fake_factory(name, params, seed):
            assert name == "RandomForest"
            assert seed == context.config.ml["seed"]
            factory_calls.append(dict(params))
            return FakeForest(dict(params))

        monkeypatch.setattr(train, "make_estimator", fake_factory)
        train.stage_tune_random_forest(context)
        tuning_path = tmp_path / "reports" / f"tuning_rf_{series_id}.csv"
        first_tuning = tuning_path.read_bytes()
        tuning = pd.read_csv(tuning_path)
        train.stage_tune_random_forest(context)

        assert tuning_path.read_bytes() == first_tuning
        assert len(factory_calls) == 36
        assert len(tuning) == 18 * (horizon + 2)
        assert tuning["config"].nunique() == 18
        assert tuning.groupby("config")["mae_macro"].nunique().eq(1).all()
        assert set(tuning["h"].astype(str)) == {*(str(step) for step in range(1, horizon + 1)), "macro", "pooled"}
        assert tuning.groupby("config")["n_train"].first().eq(712).all()
        assert tuning.groupby("config")["origins_used"].first().eq(len(validation_origins)).all()
        assert set(tuning["target_mode"]) == {"level"}
        assert set(tuning["ablation_variant"]) == {"E2_no_month"}
        assert set(tuning["feature_names"]) == {json.dumps(tuple(name for name in FEATURE_NAMES if name != "month"),
                                                           separators=(",", ":"))}
        assert len(rf_fit_inputs) == 36
        assert all(columns == tuple(name for name in FEATURE_NAMES if name != "month")
                   for columns, _ in rf_fit_inputs)

        gb_factory_calls = []
        gb_fit_inputs = []

        class FakeBoosting:
            def __init__(self, params):
                self.params = params

            def fit(self, X, y):
                gb_fit_inputs.append((tuple(X.columns), y.copy()))
                return self

        def fake_gb_factory(name, params, seed):
            assert name == "GradientBoosting"
            assert seed == context.config.ml["seed"]
            assert "n_iter_no_change" not in params
            assert "validation_fraction" not in params
            gb_factory_calls.append(dict(params))
            return FakeBoosting(dict(params))

        monkeypatch.setattr(train, "make_estimator", fake_gb_factory)
        train.stage_tune_gradient_boosting(context)
        gb_path = tmp_path / "reports" / f"tuning_gb_{series_id}.csv"
        first_gb_output = gb_path.read_bytes()
        gb_tuning = pd.read_csv(gb_path)
        train.stage_tune_gradient_boosting(context)

        assert gb_path.read_bytes() == first_gb_output
        assert len(gb_factory_calls) == 24
        assert len(gb_tuning) == 12 * (horizon + 2)
        assert gb_tuning["config"].nunique() == 12
        assert gb_tuning.groupby("config")["mae_macro"].nunique().eq(1).all()
        assert set(gb_tuning["h"].astype(str)) == {
            *(str(step) for step in range(1, horizon + 1)), "macro", "pooled"
        }
        assert gb_tuning.groupby("config")["n_train"].first().eq(712).all()
        assert gb_tuning.groupby("config")["origins_used"].first().eq(len(validation_origins)).all()
        expected_train_features = pd.read_csv(context.processed_dir / f"features_{series_id}.csv")
        expected_train_features = expected_train_features.loc[
            pd.to_datetime(expected_train_features["date"]) <= train_end
        ]
        expected_diff = (pd.to_numeric(expected_train_features["target"])
                         - pd.to_numeric(expected_train_features["lag_1"])).to_numpy()
        assert set(gb_tuning["target_mode"]) == {"diff_lag1"}
        assert set(gb_tuning["ablation_variant"]) == {"E1_diff_lag1"}
        assert len(gb_fit_inputs) == 24
        assert all(columns == tuple(FEATURE_NAMES) and (y.to_numpy() == expected_diff).all()
                   for columns, y in gb_fit_inputs)
    finally:
        _close_context(context)
