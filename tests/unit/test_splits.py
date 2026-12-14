"""T2.8 — synthetic chronological split checks (T09)."""
import pandas as pd
import pytest

from src.config import load_config
from src.errors import GateFailedError
from src.splits import make_split, origins


pytestmark = pytest.mark.unit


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
