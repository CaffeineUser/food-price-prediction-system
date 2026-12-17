import json
from itertools import product

import pandas as pd
import pytest

from src.config import load_config
from src.errors import GateFailedError
from src.feature_engineering import FEATURE_NAMES
from src.train import _cv_tuned_candidates, _summarize_cv_stability


pytestmark = pytest.mark.unit


def _record(model, fold, macro, h1, h2):
    return {"series_id": "rice", "model": model, "fold": fold, "MAE_macro": macro,
            "MAE_h1": h1, "MAE_h2": h2}


def test_cv_stability_uses_same_fold_naive_and_configured_thresholds():
    results = pd.DataFrame([
        _record("naive", 1, 10.0, 10.0, 10.0),
        _record("naive", 2, 10.0, 10.0, 10.0),
        _record("naive", 3, 10.0, 10.0, 10.0),
        _record("naive", 4, 10.0, 10.0, 10.0),
        _record("candidate_pass", 1, 9.0, 9.0, 9.0),
        _record("candidate_pass", 2, 9.0, 11.0, 10.0),
        _record("candidate_pass", 3, 9.0, 11.0, 10.0),
        _record("candidate_pass", 4, 10.0, 11.0, 10.0),
        _record("candidate_fail", 1, 9.0, 9.0, 12.0),
        _record("candidate_fail", 2, 9.0, 9.0, 12.0),
        _record("candidate_fail", 3, 11.0, 12.0, 12.0),
        _record("candidate_fail", 4, 11.0, 12.0, 12.0),
    ])

    report = _summarize_cv_stability(results, {"rice"}, horizon=2,
                                     win_threshold=0.75, horizon_tolerance=1.10)
    passing = report.loc[report.model.eq("candidate_pass")].sort_values("fold")
    failing = report.loc[report.model.eq("candidate_fail")].sort_values("fold")

    assert passing.K4a_win.tolist() == [True, True, True, False]
    assert passing.K4a_win_rate.tolist() == [0.75] * 4
    assert passing.K4a_pass.tolist() == [True] * 4
    assert passing.K4b_h1_pass.tolist() == [True] * 4  # equality at 1.10x is accepted
    assert passing.K4b_pass.tolist() == [True] * 4
    assert failing.K4a_win.tolist() == [True, True, False, False]
    assert failing.K4b_h2_pass.tolist() == [False] * 4
    assert failing.K4b_pass.tolist() == [False] * 4


def test_cv_stability_rejects_candidate_missing_a_fold():
    results = pd.DataFrame([
        _record("naive", 1, 10.0, 10.0, 10.0),
        _record("naive", 2, 10.0, 10.0, 10.0),
        _record("candidate", 1, 9.0, 9.0, 9.0),
    ])

    with pytest.raises(GateFailedError, match="Lipatan kandidat CV tidak lengkap"):
        _summarize_cv_stability(results, {"rice"}, horizon=2,
                                win_threshold=0.75, horizon_tolerance=1.10)


def test_cv_tuned_candidates_keep_selected_bstar_contract():
    config = load_config()
    model_config = config.ml["models"]["random_forest"]
    features = tuple(name for name in FEATURE_NAMES if name not in {"day_of_week", "month"})
    bstar = {"variant": "E23_no_month_day_of_week", "target_mode": "diff_lag1", "feature_names": features}
    rows = []
    names = tuple(model_config["grid"])
    for index, values in enumerate(product(*(model_config["grid"][name] for name in names)), start=1):
        row = {name: value for name, value in zip(names, values)}
        row.update({"series_id": "rice", "model": "RandomForest", "split": "validation",
                    "config": f"rf_{index:02d}", "h": "macro", "target_mode": "diff_lag1",
                    "feature_names": json.dumps(features),
                    "ablation_variant": bstar["variant"]})
        rows.append(row)

    candidates = _cv_tuned_candidates(pd.DataFrame(rows), series_id="rice", algorithm="RandomForest",
                                     model_config=model_config, bstar=bstar)

    assert len(candidates) == 18
    assert all(candidate["target_mode"] == "diff_lag1" for candidate in candidates)
    assert all(candidate["feature_names"] == features for candidate in candidates)
    assert all(candidate["ablation_variant"] == "E23_no_month_day_of_week" for candidate in candidates)


def test_cv_tuned_candidates_reject_stale_b0_tuning_report():
    config = load_config()
    model_config = config.ml["models"]["gradient_boosting"]
    bstar = {"variant": "E1_diff_lag1", "target_mode": "diff_lag1", "feature_names": tuple(FEATURE_NAMES)}
    rows = []
    names = tuple(model_config["grid"])
    for index, values in enumerate(product(*(model_config["grid"][name] for name in names)), start=1):
        row = {name: value for name, value in zip(names, values)}
        row.update({"series_id": "pepper", "model": "GradientBoosting", "split": "validation",
                    "config": f"gb_{index:02d}", "h": "macro", "target_mode": "level",
                    "feature_names": json.dumps(FEATURE_NAMES),
                    "ablation_variant": "B0"})
        rows.append(row)

    with pytest.raises(GateFailedError, match=r"tidak memakai keputusan B\* T5.8"):
        _cv_tuned_candidates(pd.DataFrame(rows), series_id="pepper", algorithm="GradientBoosting",
                             model_config=model_config, bstar=bstar)
