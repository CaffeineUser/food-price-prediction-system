import pandas as pd
import pytest

from src.errors import GateFailedError
from src.train import _summarize_cv_stability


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
