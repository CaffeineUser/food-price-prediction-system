import pandas as pd
import pytest

from src.config import load_config
from src.errors import DataValidationError
from src.feature_engineering import FEATURE_NAMES
from src.train import _close_context, create_run_context, stage_features


pytestmark = pytest.mark.unit


def _context(tmp_path):
    return create_run_context(load_config(), tmp_path)


def _layer1_frame(series_id="rice__north__retail", imputed_day=35):
    dates = pd.date_range("2024-01-01", periods=42, freq="D")
    statuses = ["observed"] * len(dates)
    statuses[imputed_day] = "imputed_ffill"
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "price_idr": [100.0 + day for day in range(len(dates))],
        "obs_status": statuses,
        "is_imputed": [status == "imputed_ffill" for status in statuses],
        "series_id": series_id,
    })


def test_stage_features_writes_non_nan_observed_targets_and_sensitivity_flag(tmp_path):
    context = _context(tmp_path)
    try:
        context.processed_dir.mkdir(parents=True, exist_ok=True)
        layer1 = pd.concat([
            _layer1_frame(),
            _layer1_frame("egg__north__retail", imputed_day=40),
        ], ignore_index=True)
        layer1.to_csv(context.prices_clean_path, index=False)

        summaries = stage_features(context)

        rice = pd.read_csv(context.processed_dir / "features_rice__north__retail.csv")
        egg = pd.read_csv(context.processed_dir / "features_egg__north__retail.csv")
        assert list(rice.columns) == ["date", "target", *FEATURE_NAMES, "any_imputed_in_window"]
        assert not rice.isna().any().any()
        assert not egg.isna().any().any()
        assert "2024-02-05" not in set(rice["date"])  # imputed target is excluded
        row_after_imputation = rice.loc[rice["date"].eq("2024-02-06")].iloc[0]
        assert row_after_imputation["lag_1"] == 135.0  # imputed value remains usable as past context
        assert bool(row_after_imputation["any_imputed_in_window"])
        assert "any_imputed_in_window" not in FEATURE_NAMES

        summary = summaries["rice__north__retail"]
        assert summary == {
            "input_rows": 42,
            "dropped_rows": 31,
            "dropped_observed_target_incomplete_features": 30,
            "dropped_non_observed_target": 1,
            "dropped_target_status": {"imputed_ffill": 1},
            "saved_rows": 11,
        }
        log_path = context.run_logs_dir / f"{context.run_id}.log"
        log_text = log_path.read_text(encoding="utf-8")
        assert "dropped_observed_target_incomplete_features" in log_text
        assert "dropped_target_status" in log_text

        first_bytes = (context.processed_dir / "features_rice__north__retail.csv").read_bytes()
        stage_features(context)
        assert (context.processed_dir / "features_rice__north__retail.csv").read_bytes() == first_bytes
    finally:
        _close_context(context)


def test_stage_features_rejects_missing_layer1_columns(tmp_path):
    context = _context(tmp_path)
    try:
        context.prices_clean_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"date": ["2024-01-01"], "price_idr": [1.0]}).to_csv(
            context.prices_clean_path, index=False
        )
        with pytest.raises(DataValidationError, match="Skema Lapisan 1 tidak lengkap"):
            stage_features(context)
        assert not list(context.processed_dir.glob("features_*.csv"))
    finally:
        _close_context(context)


def test_features_cli_runs_layer2_stage(tmp_path, monkeypatch):
    import src.train as train

    context = _context(tmp_path)
    try:
        context.processed_dir.mkdir(parents=True, exist_ok=True)
        _layer1_frame().to_csv(context.prices_clean_path, index=False)
        monkeypatch.setattr(train, "create_run_context", lambda: context)
        assert train.main(["features"]) == 0
        assert (context.processed_dir / "features_rice__north__retail.csv").is_file()
    finally:
        _close_context(context)
