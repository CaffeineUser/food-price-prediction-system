"""Tipe data lintas modul (T0.3): dataclass frozen tanpa perilaku selain validasi invarian sederhana.

Acuan: architecture.md §4.3, §6.2, §9.2, §10.2-10.4 dan ml-specification.md v0.2.1 §6.2.
Tidak ada pelatihan, fitur, atau forecasting di sini.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import pandas as pd

from src.config import load_config
from src.errors import (
    CATALOG,
    UNEXPECTED_CODE,
    ArtifactMetadataError,
    PredictionRefused,
    Severity,
    render,
)

#: Mode target yang dikenal kontrak (ml-spec §3.2): bagian dari kontrak, bukan ambang.
TARGET_MODES = ("level", "diff_lag1")


def _freeze(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


@lru_cache(maxsize=1)
def _feature_catalog() -> tuple[str, ...]:
    """Katalog fitur dari ``ml_config.yaml`` (ml-spec §4.1); tidak ditulis tetap di kode."""
    return tuple(load_config().ml["features"])


def _positive_finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


# --------------------------------------------------------------------------- ForecastSpec
@dataclass(frozen=True)
class ForecastSpec:
    """Masukan ``recursive_forecast`` (OA-01; ml-spec v0.2.1 §6.2).

    ``train_price_min/max`` = min/max harga AKTUAL (Rp/unit) pada label latih, apa pun ``target_mode``.
    Keduanya ``None`` (spec tanpa informasi rentang, mis. naive/dummy uji) atau keduanya ada dengan
    ``0 < min <= max``. Pelanggaran invarian melempar ``ValueError``.
    """

    series_id: str
    estimator: Any                           # objek dengan predict(DataFrame) -> ndarray
    feature_names: tuple[str, ...]           # subset terurut dari katalog fitur
    target_mode: str                         # "level" | "diff_lag1"
    unit: str
    algorithm: str
    model_version: str
    train_price_min: float | None
    train_price_max: float | None

    def __post_init__(self) -> None:
        names = tuple(self.feature_names)
        object.__setattr__(self, "feature_names", names)
        for field_name in ("series_id", "unit", "algorithm", "model_version"):
            v = getattr(self, field_name)
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"ForecastSpec.{field_name} harus berupa teks tidak kosong")
        if not names:
            raise ValueError("ForecastSpec.feature_names tidak boleh kosong")
        if len(set(names)) != len(names):
            raise ValueError("ForecastSpec.feature_names tidak boleh memuat duplikat")
        catalog = _feature_catalog()
        unknown = [n for n in names if n not in catalog]
        if unknown:
            raise ValueError(f"ForecastSpec.feature_names bukan bagian dari katalog fitur: {unknown}")
        if [n for n in catalog if n in names] != list(names):
            raise ValueError("ForecastSpec.feature_names harus berurutan sesuai katalog fitur")
        if self.target_mode not in TARGET_MODES:
            raise ValueError(f"ForecastSpec.target_mode harus salah satu dari {TARGET_MODES}")
        if self.target_mode == "diff_lag1" and "lag_1" not in names:
            raise ValueError("target_mode 'diff_lag1' mewajibkan 'lag_1' pada feature_names")
        lo, hi = self.train_price_min, self.train_price_max
        if (lo is None) != (hi is None):
            raise ValueError("train_price_min dan train_price_max harus sama-sama None atau sama-sama ada")
        if lo is not None:
            if not (_positive_finite(lo) and _positive_finite(hi)):
                raise ValueError("train_price_min/max harus berupa bilangan positif yang terhingga")
            if lo > hi:
                raise ValueError("train_price_min tidak boleh melebihi train_price_max")


# --------------------------------------------------------------------------- ForecastResult
@dataclass(frozen=True)
class ForecastResult:
    series_id: str
    origin_date: pd.Timestamp                # T
    dates: tuple[pd.Timestamp, ...]          # T+1 ... T+horizon
    values: tuple[float, ...]                # estimasi (Rp/unit)
    flags: tuple[str, ...]                   # per langkah: "", "negative", "suspicious_jump", "out_of_train_range"
    model_version: str
    algorithm: str
    target_mode: str

    def __post_init__(self) -> None:
        for name in ("dates", "values", "flags"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.dates:
            raise ValueError("ForecastResult harus memuat minimal satu langkah")
        if not (len(self.dates) == len(self.values) == len(self.flags)):
            raise ValueError("ForecastResult: dates, values, dan flags harus sama panjang")
        if self.target_mode not in TARGET_MODES:
            raise ValueError(f"ForecastResult.target_mode harus salah satu dari {TARGET_MODES}")


# --------------------------------------------------------------------------- ModelBundle
@dataclass(frozen=True)
class ModelBundle:
    """Artefak termuat dan tervalidasi (architecture §9.2). ``metadata`` dibekukan (baca-saja)."""

    model: Any
    metadata: Mapping[str, Any]
    bundle_format_version: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _freeze(self.metadata))

    def to_spec(self) -> ForecastSpec:
        """Petakan metadata artefak ke ``ForecastSpec`` (ml-spec v0.2.1 §6.2).

        Artefak model hasil training WAJIB memiliki ``train_price_min/max`` positif dengan ``min <= max``;
        ``None`` ditolak di sini (``None`` berpasangan hanya sah pada spec buatan di memori).
        Metadata tidak lengkap/tidak valid -> ``ArtifactMetadataError`` (E-ART-003).
        """
        md = self.metadata
        required = ("series_id", "unit", "algorithm", "model_version", "target_mode", "feature_names",
                    "train_price_min", "train_price_max")
        missing = [k for k in required if k not in md]
        if missing:
            raise ArtifactMetadataError(log_detail=f"metadata tidak memuat kunci: {missing}")
        if md["train_price_min"] is None or md["train_price_max"] is None:
            raise ArtifactMetadataError(
                log_detail="train_price_min/max bernilai null pada artefak model (wajib nilai aktual positif)")
        try:
            return ForecastSpec(
                series_id=md["series_id"], estimator=self.model,
                feature_names=tuple(md["feature_names"]), target_mode=md["target_mode"],
                unit=md["unit"], algorithm=md["algorithm"], model_version=md["model_version"],
                train_price_min=md["train_price_min"], train_price_max=md["train_price_max"])
        except ValueError as exc:
            raise ArtifactMetadataError(log_detail=f"metadata tidak valid: {exc}") from exc


# --------------------------------------------------------------------------- Warning / ErrorInfo
@dataclass(frozen=True)
class Warning:  # noqa: A001 - nama mengikuti arsitektur; menimpa builtin hanya di modul ini
    """Peringatan yang tidak menyembunyikan hasil (``W-*``, architecture §10.3)."""

    code: str
    severity: Severity
    message: str

    @classmethod
    def from_code(cls, code: str, **params: object) -> "Warning":
        spec = CATALOG[code]
        if not code.startswith("W-"):
            raise ValueError(f"{code!r} bukan kode peringatan (W-*)")
        message, _ = render(code, **params)
        return cls(code=code, severity=spec.severity, message=message)


@dataclass(frozen=True)
class ErrorInfo:
    """Galat yang siap ditampilkan: pesan non-teknis + saran. Tanpa jalur berkas atau traceback."""

    code: str
    severity: Severity
    user_message: str
    hint: str
    incident_id: str | None = None

    @classmethod
    def from_error(cls, exc: PredictionRefused) -> "ErrorInfo":
        return cls(code=exc.code, severity=exc.severity, user_message=exc.user_message, hint=exc.hint)

    @classmethod
    def unexpected(cls, incident_id: str) -> "ErrorInfo":
        message, hint = render(UNEXPECTED_CODE, incident_id=incident_id)
        return cls(code=UNEXPECTED_CODE, severity=CATALOG[UNEXPECTED_CODE].severity,
                   user_message=message, hint=hint, incident_id=incident_id)


# --------------------------------------------------------------------------- PredictionResponse / Outcome
@dataclass(frozen=True)
class PredictionResponse:
    """Data murni untuk UI (architecture §6.2 langkah 12). Tanpa komponen Gradio atau HTML."""

    series_id: str
    commodity: str
    region: str
    price_level: str
    unit: str
    origin_date: pd.Timestamp                                  # T = tanggal data terakhir yang valid
    last_price: float
    forecast: ForecastResult
    history: tuple[tuple[pd.Timestamp, float], ...] = ()       # jendela grafik (tanggal, harga aktual)
    model_info: Mapping[str, Any] = field(default_factory=dict)       # dari metadata artefak
    horizon_metrics: Mapping[str, Any] | None = None           # metrics_test per horizon (opsional)
    warnings: tuple[Warning, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "history", tuple(tuple(p) for p in self.history))
        object.__setattr__(self, "model_info", _freeze(self.model_info))
        if self.horizon_metrics is not None:
            object.__setattr__(self, "horizon_metrics", _freeze(self.horizon_metrics))
        object.__setattr__(self, "warnings", tuple(self.warnings))


@dataclass(frozen=True)
class PredictionOutcome:
    """Hasil ``service.predict``: tepat salah satu dari ``response`` (ok) atau ``error`` (refused)."""

    response: PredictionResponse | None = None
    error: ErrorInfo | None = None

    def __post_init__(self) -> None:
        if (self.response is None) == (self.error is None):
            raise ValueError("PredictionOutcome harus memuat tepat satu dari response atau error")

    @property
    def ok(self) -> bool:
        return self.response is not None

    @classmethod
    def success(cls, response: PredictionResponse) -> "PredictionOutcome":
        return cls(response=response)

    @classmethod
    def refused(cls, error: ErrorInfo) -> "PredictionOutcome":
        return cls(error=error)
