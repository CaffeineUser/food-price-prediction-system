"""Discover and validate inference bundles for the UI."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from src.artifacts import load_bundle
from src.config import Config, PROJECT_ROOT, load_config
from src.errors import InvalidSelectionError, PredictionRefused
from src.schemas import ModelBundle


@dataclass(frozen=True)
class ModelStore:
    """Validated, read-only model bundles indexed by series and UI selection."""

    bundles: Mapping[str, ModelBundle]
    _selection_to_series: Mapping[tuple[str, str], str] = field(init=False, repr=False)
    _regions_by_commodity: Mapping[str, tuple[str, ...]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        bundles = dict(self.bundles)
        selection_to_series: dict[tuple[str, str], str] = {}
        regions: dict[str, set[str]] = {}
        for series_id, bundle in bundles.items():
            commodity = str(bundle.metadata["commodity_id"])
            region = str(bundle.metadata["region_id"])
            key = (commodity, region)
            if key in selection_to_series:
                raise ValueError(f"duplicate model selection: {key}")
            selection_to_series[key] = series_id
            regions.setdefault(commodity, set()).add(region)
        object.__setattr__(self, "bundles", MappingProxyType(bundles))
        object.__setattr__(self, "_selection_to_series", MappingProxyType(selection_to_series))
        object.__setattr__(self, "_regions_by_commodity", MappingProxyType(
            {commodity: tuple(sorted(values)) for commodity, values in regions.items()}))

    def commodities(self) -> tuple[str, ...]:
        """Return canonical commodity IDs that have a validated bundle."""
        return tuple(sorted(self._regions_by_commodity))

    def regions(self, commodity: str) -> tuple[str, ...]:
        """Return valid region IDs for a known commodity."""
        if commodity is None or not str(commodity).strip():
            raise InvalidSelectionError("E-SEL-001")
        try:
            return self._regions_by_commodity[str(commodity)]
        except KeyError:
            raise InvalidSelectionError("E-SEL-002") from None

    def resolve(self, commodity: str, region: str) -> str:
        """Resolve only a registered selection; user values never form filesystem paths."""
        if commodity is None or region is None or not str(commodity).strip() or not str(region).strip():
            raise InvalidSelectionError("E-SEL-001")
        try:
            return self._selection_to_series[(str(commodity), str(region))]
        except KeyError:
            raise InvalidSelectionError("E-SEL-002") from None

    def get_bundle(self, series_id: str) -> ModelBundle:
        """Return a cached validated bundle or reject an unregistered ID."""
        try:
            return self.bundles[series_id]
        except KeyError:
            raise InvalidSelectionError("E-SEL-002") from None


def scan(*, models_dir: str | Path | None = None, cfg: Config | None = None,
         logger: logging.Logger | None = None) -> ModelStore:
    """Validate root-level model bundles and exclude invalid ones with a warning."""
    config = cfg or load_config()
    root = Path(models_dir if models_dir is not None else config.app["paths"]["models_dir"]).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    root = root.resolve()
    log = logger or logging.getLogger(__name__)
    bundles: dict[str, ModelBundle] = {}
    try:
        artifacts = sorted(root.glob("model_*.joblib"))
    except OSError as exc:
        log.warning("model_registry_scan_failed path=%s reason=%s", root.name, exc)
        return ModelStore({})

    for artifact in artifacts:
        series_id = artifact.name[len("model_"):-len(".joblib")]
        try:
            bundle = load_bundle(series_id, models_dir=root, cfg=config, logger=log)
            bundles[series_id] = bundle
        except (PredictionRefused, OSError, ValueError) as exc:
            detail = getattr(exc, "log_detail", "") or str(exc)
            log.warning("model_registry_rejected series_id=%s reason=%s", series_id, detail)
    return ModelStore(bundles)
