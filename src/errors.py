"""Hierarki eksepsi bertipe dan katalog pesan pengguna (T0.3; architecture.md §10.2-10.3).

Aturan (architecture §10.1):
* Eksepsi bertipe, bukan string; setiap kondisi gagal F-13 punya kelas dan kode stabil.
* Teks pesan pengguna ada di SATU tempat: ``CATALOG`` di bawah. Pesan bersifat non-teknis dan memuat
  apa yang salah (``user_message``) serta apa yang dapat dilakukan (``hint``); tidak boleh memuat jalur
  berkas, ``Traceback``, atau nama modul. Rincian teknis hanya masuk ``log_detail`` (ke log, bukan UI).
* Modul inti hanya melempar; konversi ke pesan UI dilakukan ``service.predict`` (di luar T0.3).

Catatan: arsitektur menetapkan kode untuk bidang online (E-*/W-*) dan kode keluar untuk bidang offline,
tetapi tidak menetapkan kode teks untuk kelas offline. Kode ``E-CONFIG`` dst. di bawah adalah penamaan
stabil tambahan T0.3 (bukan kode UI).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class Severity(str, Enum):
    BLOCK = "BLOCK"   # tolak, tanpa angka
    WARN = "WARN"     # tampilkan hasil dengan peringatan menonjol
    INFO = "INFO"     # catatan biasa


@dataclass(frozen=True)
class MessageSpec:
    code: str
    severity: Severity
    message: str                      # boleh memuat {placeholder}
    hint: str = ""                    # saran tindakan; boleh memuat {placeholder}
    log_level: str = "INFO"           # tingkat log yang dianjurkan (architecture §10.3)
    params: tuple[str, ...] = ()      # placeholder wajib saat render


_CONTACT = "Hubungi pengelola aplikasi."

_SPECS: tuple[MessageSpec, ...] = (
    # ---- pilihan pengguna
    MessageSpec("E-SEL-001", Severity.BLOCK, "Komoditas belum dipilih.",
                "Pilih komoditas terlebih dahulu, lalu tekan Prediksi.", "INFO"),
    MessageSpec("E-SEL-002", Severity.BLOCK, "Pilihan tidak dikenali.",
                "Pilih dari daftar yang tersedia.", "WARN"),
    # ---- data riwayat
    MessageSpec("E-DATA-001", Severity.BLOCK, "Data harga untuk pilihan ini tidak ditemukan.",
                _CONTACT, "ERROR"),
    MessageSpec("E-DATA-002", Severity.BLOCK,
                "Data terlalu sedikit: dibutuhkan minimal {min_days} hari berurutan, tersedia {available_days} hari.",
                "Tunggu sampai data bertambah. " + _CONTACT, "WARN", ("min_days", "available_days")),
    MessageSpec("E-DATA-003", Severity.BLOCK,
                "Data harga terakhir tertanggal {last_date} sehingga terlalu lama untuk diprediksi.",
                "Data perlu diperbarui oleh pengelola aplikasi.", "WARN", ("last_date",)),
    MessageSpec("E-DATA-004", Severity.BLOCK,
                "Prediksi tidak dapat dibuat karena ada hari tanpa data harga dalam {window_days} hari terakhir "
                "(mis. {missing_range}).",
                "Data perlu dilengkapi. " + _CONTACT, "WARN", ("window_days", "missing_range")),
    # ---- artefak model
    MessageSpec("E-ART-001", Severity.BLOCK, "Model untuk pilihan ini belum tersedia.", _CONTACT, "ERROR"),
    MessageSpec("E-ART-002", Severity.BLOCK, "Model tidak dapat dimuat.", _CONTACT, "ERROR"),
    MessageSpec("E-ART-003", Severity.BLOCK, "Informasi model tidak lengkap sehingga model tidak dipakai.",
                _CONTACT, "ERROR"),
    MessageSpec("E-ART-004", Severity.BLOCK, "Model tidak sesuai dengan komoditas dan wilayah yang dipilih.",
                "Pilih ulang komoditas. Jika tetap gagal, hubungi pengelola aplikasi.", "ERROR"),
    MessageSpec("E-ART-005", Severity.BLOCK, "Data dan model tidak sinkron.", _CONTACT, "ERROR"),
    # ---- pagar keluaran
    MessageSpec("E-FOR-001", Severity.BLOCK,
                "Model menghasilkan nilai yang tidak masuk akal sehingga hasilnya tidak ditampilkan.",
                "Coba lagi nanti. Jika tetap terjadi, hubungi pengelola aplikasi.", "ERROR"),
    # ---- jaring terakhir
    MessageSpec("E-UNEXPECTED", Severity.BLOCK, "Terjadi kesalahan tak terduga.",
                "Silakan coba lagi. Kode referensi: {incident_id}.", "ERROR", ("incident_id",)),
    # ---- peringatan (tidak menyembunyikan hasil)
    MessageSpec("W-STALE", Severity.WARN,
                "Data terakhir tertanggal {last_date} ({days} hari lalu). Estimasi berbasis data yang sudah usang.",
                "", "INFO", ("last_date", "days")),
    MessageSpec("W-JUMP", Severity.WARN,
                "Ada perubahan harga harian yang sangat besar pada estimasi (hari ke-{day}). "
                "Tafsirkan dengan hati-hati.", "", "INFO", ("day",)),
    MessageSpec("W-OUT-OF-RANGE", Severity.WARN,
                "Estimasi berada di luar rentang harga yang pernah dipelajari model.", "", "INFO"),
    MessageSpec("W-NOT-BEAT-NAIVE", Severity.WARN,
                "Pada pengujian, model ini tidak terbukti lebih baik daripada tebakan sederhana "
                "(harga besok sama dengan harga hari ini).", "", "INFO"),
    MessageSpec("W-LIB-VERSION", Severity.WARN,
                "Versi pustaka saat prediksi berbeda dari saat model dilatih.", "", "WARN"),
    MessageSpec("W-MODEL-OLDER-THAN-DATA", Severity.INFO,
                "Model dilatih dengan data sampai {data_end}; data terbaru dipakai sebagai masukan.",
                "", "INFO", ("data_end",)),
)

CATALOG: Mapping[str, MessageSpec] = {s.code: s for s in _SPECS}

# Pesan pengguna tidak boleh membocorkan detail teknis (FR-ERR-007, NFR-USA-005; TA-08).
FORBIDDEN_IN_USER_TEXT: tuple[str, ...] = ("/", "\\", "Traceback", ".py")

UNEXPECTED_CODE = "E-UNEXPECTED"


def render(code: str, **params: object) -> tuple[str, str]:
    """Kembalikan ``(user_message, hint)`` untuk ``code``. Placeholder wajib harus diberikan."""
    try:
        spec = CATALOG[code]
    except KeyError:
        raise KeyError(f"kode pesan tidak dikenal: {code!r}") from None
    missing = [p for p in spec.params if p not in params]
    if missing:
        raise KeyError(f"{code}: parameter pesan wajib hilang: {', '.join(missing)}")
    return spec.message.format(**params), spec.hint.format(**params)


# --------------------------------------------------------------------------- hierarki eksepsi
class FoodPriceError(Exception):
    """Dasar: membawa ``code``, ``user_message``, ``hint``, dan ``log_detail`` (hanya untuk log)."""

    default_code: str = UNEXPECTED_CODE

    def __init__(self, user_message: str, *, code: str | None = None, hint: str = "",
                 log_detail: str = "") -> None:
        super().__init__(user_message)
        self.code = code or self.default_code
        self.user_message = user_message
        self.hint = hint
        self.log_detail = log_detail


class OfflineError(FoodPriceError):
    """Bidang offline: berakhir sebagai kode keluar proses (``exit_code``). Pesan ditulis pemanggil."""

    exit_code: int = 1


class ConfigError(OfflineError):
    default_code = "E-CONFIG"
    exit_code = 4


class DataValidationError(OfflineError):      # pemeriksaan V01-V18 berstatus BLOCK
    default_code = "E-DATA-VALIDATION"
    exit_code = 2


class GateFailedError(OfflineError):          # Gerbang 0/1/2
    default_code = "E-GATE"
    exit_code = 2


class LeakageTestFailedError(OfflineError):   # Gerbang 3
    default_code = "E-LEAKAGE"
    exit_code = 3


class SelectionNotLockedError(OfflineError):  # Gerbang 4
    default_code = "E-SELECTION-NOT-LOCKED"
    exit_code = 3


class LockViolationError(OfflineError):       # Gerbang 4
    default_code = "E-LOCK-VIOLATION"
    exit_code = 3


class PredictionRefused(FoodPriceError):
    """Bidang online: kondisi gagal yang menjadi pesan UI. Pesan diambil dari ``CATALOG``."""

    allowed_codes: tuple[str, ...] = ()

    def __init__(self, code: str | None = None, *, log_detail: str = "", **params: object) -> None:
        code = code or self.default_code
        if code not in self.allowed_codes:
            raise ValueError(f"{type(self).__name__} tidak menerima kode {code!r}; "
                             f"yang diizinkan: {', '.join(self.allowed_codes)}")
        message, hint = render(code, **params)
        super().__init__(message, code=code, hint=hint, log_detail=log_detail)
        self.params = dict(params)
        self.severity = CATALOG[code].severity


class InvalidSelectionError(PredictionRefused):
    default_code = "E-SEL-001"
    allowed_codes = ("E-SEL-001", "E-SEL-002")


class HistoryNotFoundError(PredictionRefused):
    default_code = "E-DATA-001"
    allowed_codes = ("E-DATA-001",)


class InsufficientHistoryError(PredictionRefused):
    default_code = "E-DATA-002"
    allowed_codes = ("E-DATA-002",)


class StaleDataError(PredictionRefused):
    default_code = "E-DATA-003"
    allowed_codes = ("E-DATA-003",)


class FeatureUnavailableError(PredictionRefused):
    default_code = "E-DATA-004"
    allowed_codes = ("E-DATA-004",)


class ArtifactMissingError(PredictionRefused):
    default_code = "E-ART-001"
    allowed_codes = ("E-ART-001",)


class ArtifactCorruptError(PredictionRefused):
    default_code = "E-ART-002"
    allowed_codes = ("E-ART-002",)


class ArtifactMetadataError(PredictionRefused):
    default_code = "E-ART-003"
    allowed_codes = ("E-ART-003",)


class ArtifactMismatchError(PredictionRefused):
    default_code = "E-ART-004"                 # seri/fitur/unit; E-ART-005 = ketidaksinkronan data-model
    allowed_codes = ("E-ART-004", "E-ART-005")


class ForecastGuardError(PredictionRefused):
    default_code = "E-FOR-001"
    allowed_codes = ("E-FOR-001",)


#: Setiap kode galat online (E-*) dan kelas yang melemparnya. E-UNEXPECTED tidak punya kelas
#: (jaring terakhir untuk ``Exception`` apa pun, ditangani ``service``/``app``).
ERROR_CLASSES: Mapping[str, type[PredictionRefused]] = {
    code: cls
    for cls in (InvalidSelectionError, HistoryNotFoundError, InsufficientHistoryError, StaleDataError,
                FeatureUnavailableError, ArtifactMissingError, ArtifactCorruptError,
                ArtifactMetadataError, ArtifactMismatchError, ForecastGuardError)
    for code in cls.allowed_codes
}
