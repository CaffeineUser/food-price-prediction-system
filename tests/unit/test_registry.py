"""T7.3: UI registry contains only validated model bundles."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.errors import InvalidSelectionError
from src.registry import scan


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "models"
SERIES_ID = "beras_medium__sumut__konsumen_eceran"


def _copy_bundle(source_name: str, destination: Path) -> None:
    source = FIXTURES / source_name
    for path in source.glob("model_*"):
        shutil.copy2(path, destination / path.name)


def test_registry_loads_valid_bundle_and_resolves_ids(tmp_path):
    _copy_bundle("valid", tmp_path)

    store = scan(models_dir=tmp_path)

    assert store.commodities() == ("beras_medium",)
    assert store.regions("beras_medium") == ("sumut",)
    assert store.resolve("beras_medium", "sumut") == SERIES_ID
    assert store.get_bundle(SERIES_ID).metadata["series_id"] == SERIES_ID


def test_registry_excludes_and_logs_bad_artifact_but_keeps_valid_one(tmp_path, caplog):
    _copy_bundle("valid", tmp_path)
    invalid_series = "cabai_merah_keriting__sumut__konsumen_eceran"
    shutil.copy2(tmp_path / f"model_{SERIES_ID}.joblib", tmp_path / f"model_{invalid_series}.joblib")
    shutil.copy2(tmp_path / f"model_{SERIES_ID}.meta.json", tmp_path / f"model_{invalid_series}.meta.json")

    with caplog.at_level("WARNING"):
        store = scan(models_dir=tmp_path)

    assert store.commodities() == ("beras_medium",)
    assert "model_registry_rejected" in caplog.text
    assert "metadata.series_id differs from requested series" in caplog.text


def test_registry_ignores_archive_and_nested_artifacts(tmp_path):
    _copy_bundle("valid", tmp_path)
    archive = tmp_path / "archive"
    archive.mkdir()
    _copy_bundle("metadata_incomplete", archive)

    store = scan(models_dir=tmp_path)

    assert tuple(store.bundles) == (SERIES_ID,)


def test_registry_rejects_missing_and_unknown_selections(tmp_path):
    _copy_bundle("valid", tmp_path)
    store = scan(models_dir=tmp_path)

    with pytest.raises(InvalidSelectionError) as missing:
        store.resolve("", "sumut")
    assert missing.value.code == "E-SEL-001"

    with pytest.raises(InvalidSelectionError) as unknown:
        store.resolve("../models", "sumut")
    assert unknown.value.code == "E-SEL-002"

    with pytest.raises(InvalidSelectionError) as unknown_commodity:
        store.regions("../models")
    assert unknown_commodity.value.code == "E-SEL-002"


def test_registry_with_no_models_is_empty(tmp_path):
    store = scan(models_dir=tmp_path)

    assert store.commodities() == ()
    assert dict(store.bundles) == {}
