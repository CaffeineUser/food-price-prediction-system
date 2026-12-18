"""Check synthetic fixture integrity for downstream inference tasks."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.artifacts import load_bundle
from src.config import load_config
from src.errors import (ArtifactCorruptError, ArtifactMetadataError, ArtifactMissingError,
                        ArtifactMismatchError)


pytestmark = pytest.mark.unit
FIXTURES = Path(__file__).parents[1] / "fixtures"
MODELS = FIXTURES / "models"
SERIES = "beras_medium__sumut__konsumen_eceran"
CONFIG = load_config()


def test_valid_synthetic_random_forest_fixture_loads_with_complete_metadata():
    bundle = load_bundle(SERIES, MODELS / "valid", cfg=CONFIG)

    assert bundle.metadata["series_id"] == SERIES
    assert bundle.metadata["algorithm"] == "RandomForest"
    assert bundle.metadata["config_hash"] == CONFIG.hash()
    assert bundle.metadata["metrics_test"]
    assert bundle.metadata["baseline_naive_metrics"]


@pytest.mark.parametrize(
    ("variant", "error"),
    [
        ("metadata_incomplete", ArtifactMetadataError),
        ("series_id_mismatch", ArtifactMismatchError),
        ("hash_mismatch", ArtifactCorruptError),
        ("missing", ArtifactMissingError),
    ],
)
def test_broken_artifact_fixtures_raise_typed_errors(variant, error):
    with pytest.raises(error):
        load_bundle(SERIES, MODELS / variant, cfg=CONFIG)


def test_feature_mismatch_fixture_has_valid_bundle_but_different_feature_contract():
    bundle = load_bundle(SERIES, MODELS / "feature_names_mismatch", cfg=CONFIG)

    assert tuple(bundle.metadata["feature_names"]) == ("lag_1",)
    assert bundle.metadata["feature_names"] != CONFIG.ml["features"]


def test_history_fixtures_cover_f13_scenarios_and_use_only_synthetic_rows():
    scenarios = json.loads((FIXTURES / "inference_scenarios.json").read_text(encoding="utf-8"))
    assert {f"AC-F13.{number}" for number in range(1, 9)}.issubset(
        {key.split("_", 1)[0] for key in scenarios if key.startswith("AC-")}
    )
    for filename in (
        "prices_long_clean.csv", "prices_too_short.csv", "prices_stale_warning.csv",
        "prices_stale_block.csv", "prices_feature_gap.csv", "prices_older_than_model.csv",
    ):
        frame = pd.read_csv(FIXTURES / filename)
        assert set(frame["series_id"].astype(str)) == {SERIES}
        assert frame["source_file"].astype(str).eq("synthetic_fixture.csv").all()
        assert pd.to_datetime(frame["date"]).is_monotonic_increasing

    valid = pd.read_csv(FIXTURES / "prices_long_clean.csv")
    short = pd.read_csv(FIXTURES / "prices_too_short.csv")
    gap = pd.read_csv(FIXTURES / "prices_feature_gap.csv")
    assert valid["price_idr"].notna().all()
    assert len(short) == int(CONFIG.data_spec["inference"]["min_history_days"]) - 1
    assert gap["price_idr"].isna().sum() == 1
    assert scenarios["reference_clock"] == "2026-12-18"
