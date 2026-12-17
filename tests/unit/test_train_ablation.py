import pandas as pd
import pytest

from src.config import load_config
from src.errors import GateFailedError
from src.feature_engineering import FEATURE_NAMES
from src.train import (
    _adopt_e1,
    _choose_feature_ablation,
    _close_context,
    _evaluate_ablation_candidate,
    create_run_context,
)


pytestmark = pytest.mark.unit


def test_e1_uses_inclusive_configured_relative_mae_threshold():
    assert _adopt_e1(98.0, 100.0, 0.98)
    assert not _adopt_e1(98.01, 100.0, 0.98)


@pytest.mark.parametrize(
    ("e2", "e3", "e23", "expected", "e23_pass"),
    [
        (102.0, 103.0, None, "E2_no_month", None),
        (103.0, 102.0, None, "E3_no_day_of_week", None),
        (102.0, 101.0, 101.5, "E23_no_month_day_of_week", True),
        (101.0, 102.0, 103.0, "E2_no_month", False),
        (100.0, 100.0, 103.0, "B1", False),
        (103.0, 103.0, None, "B1", None),
    ],
)
def test_e2_e3_follow_ordered_combination_and_simplification_policy(e2, e3, e23, expected, e23_pass):
    result = _choose_feature_ablation(100.0, e2, e3, e23, 1.02)

    assert result["selected"] == expected
    assert result["E23_pass"] is e23_pass


def test_e2_e3_both_passing_require_combined_candidate_result():
    with pytest.raises(GateFailedError, match="Varian gabungan"):
        _choose_feature_ablation(100.0, 100.0, 101.0, None, 1.02)


def test_diff_lag1_candidate_trains_on_changes_and_keeps_feature_subset(tmp_path, monkeypatch):
    import src.train as train

    context = create_run_context(load_config(), tmp_path)
    feature_names = tuple(name for name in FEATURE_NAMES if name != "month")
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    targets = pd.Series(range(1_000, 1_050), index=dates, dtype="float64")
    train_frame = pd.DataFrame(index=dates[:35])
    train_frame["target"] = targets.loc[train_frame.index]
    train_frame["lag_1"] = train_frame["target"] - 2.0
    for name in FEATURE_NAMES:
        if name not in train_frame:
            train_frame[name] = 1.0
    captured = {}

    class FakeEstimator:
        def fit(self, X, y):
            captured["columns"] = tuple(X.columns)
            captured["target"] = y.copy()
            return self

    monkeypatch.setattr(train, "make_estimator", lambda algorithm, params, seed: FakeEstimator())

    def fake_evaluator(price, spec, origins, cfg, *, target_status, exclude_imputed_targets):
        captured["spec"] = spec
        rows = []
        for origin in origins:
            for h in range(1, 8):
                target_date = origin + pd.Timedelta(days=h)
                if target_status.loc[target_date] == "imputed_ffill" and exclude_imputed_targets:
                    continue
                rows.append({"origin": origin, "h": h, "y": float(price.loc[target_date]),
                             "y_hat": float(price.loc[target_date])})
        result = pd.DataFrame(rows)
        result.attrs.update({"origins_used": len(origins), "origins_excluded": 0, "pairs_excluded": 2})
        return result

    monkeypatch.setattr(train, "rolling_origin_eval", fake_evaluator)
    validation_origins = dates[35:37]
    imputed_target = validation_origins[0] + pd.Timedelta(days=3)
    expected_pairs = pd.DataFrame([
        {"origin": origin, "h": h} for origin in validation_origins for h in range(1, 8)
        if origin + pd.Timedelta(days=h) != imputed_target
    ]).sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True)
    expected_n = expected_pairs.groupby("h").size().reindex(range(1, 8), fill_value=0).astype("int64")
    expected_n.index.name = "h"
    status = pd.Series("observed", index=dates)
    status.loc[imputed_target] = "imputed_ffill"

    try:
        try:
            metrics, pairs_excluded = _evaluate_ablation_candidate(
                context, series_id="rice", algorithm="GradientBoosting", variant="E1_diff_lag1",
                target_mode="diff_lag1", feature_names=feature_names, params={}, train_frame=train_frame,
                price=targets, status=status, validation_origins=validation_origins,
                expected_n=expected_n, expected_pairs=expected_pairs, expected_pairs_excluded=2,
            )
        except GateFailedError as exc:
            pytest.fail(exc.log_detail or exc.user_message)
        assert captured["columns"] == feature_names
        assert captured["target"].eq(2.0).all()
        assert captured["spec"].target_mode == "diff_lag1"
        assert captured["spec"].feature_names == feature_names
        assert captured["spec"].train_price_min == 1_000.0
        assert captured["spec"].train_price_max == 1_034.0
        assert metrics.loc[metrics.h.eq(2), "n"].iloc[0] == 1
        assert metrics.loc[metrics.h.eq(3), "n"].iloc[0] == 1
        assert metrics.loc[metrics.h.eq("macro"), "MAE"].iloc[0] == 0.0
        assert pairs_excluded == 2
    finally:
        _close_context(context)
