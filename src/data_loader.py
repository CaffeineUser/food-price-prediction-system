"""T3.1 — Ingest offline: pendaftaran dan pembacaan berkas mentah (architecture.md §4, data-spec §2.3-2.4).

Dua jalur yang sengaja dipisah:

* **Menulis** — ``register_raw_file()``: satu-satunya fungsi yang boleh menambah berkas dan baris
  ``data/raw/MANIFEST.csv``. Dipanggil hanya oleh tindakan eksplisit (keputusan KK-04), tidak pernah
  otomatis oleh ``train prepare``.
* **Membaca** — ``load_raw_manifest()`` dan ``load_raw_dataset()``: tanpa efek samping; sha256 diverifikasi
  sebelum data dikembalikan.

Aturan: isi berkas raw tidak pernah diubah atau ditimpa; manifest hanya bertambah (append-only) dan
ditulis atomik; berkas raw datar di ``data/raw/``. Modul ini tidak boleh diimpor ``app``/``service`` (DR-01).
Definisi ``row_count`` dan ``valid_obs_count`` sengaja identik dengan ``scripts/verify_raw_manifest.py``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Mapping

import pandas as pd

from src.errors import DataValidationError

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
MANIFEST_NAME = "MANIFEST.csv"

# Skema manifest: kontrak data-spec §2.4 (22 kolom, urutan tetap). Bukan parameter yang dapat disetel.
MANIFEST_COLUMNS: tuple[str, ...] = (
    "file_name", "source_name", "source_label", "source_url", "commodity", "region", "price_level", "unit",
    "date_start_requested", "date_end_requested", "date_start_actual", "date_end_actual",
    "last_valid_obs_date", "date_range", "row_count", "valid_obs_count", "retrieved_at", "retrieved_by",
    "method", "file_size_bytes", "sha256", "notes",
)
METHODS: frozenset[str] = frozenset({"download", "api", "scrape", "manual"})

# Metadata yang diisi pemanggil (sisanya dihitung dari berkas). ``notes`` opsional.
REQUIRED_PROVENANCE: tuple[str, ...] = (
    "source_name", "source_label", "source_url", "commodity", "region", "price_level", "unit",
    "date_start_requested", "date_end_requested", "retrieved_at", "retrieved_by", "method",
)

# Kolom format panjang (satu baris = satu tanggal x satu komoditas).
LONG_COLUMNS: tuple[str, ...] = ("tanggal", "komoditas", "wilayah", "tingkat_harga", "harga_rp_kg")
DATE_COL = "tanggal"
PRICE_COL = "harga_rp_kg"

# Identitas seri (keputusan KK-04): dua berkas hanya dibandingkan bila identitas ini sama.
SERIES_KEY: tuple[str, ...] = ("source_name", "commodity", "region", "price_level")
# Metadata provenance <-> kolom berkas CSV yang harus cocok persis dan seragam (data-spec §2.4).
IDENTITY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("commodity", "komoditas"), ("region", "wilayah"), ("price_level", "tingkat_harga"),
    ("unit", "satuan"), ("source_label", "sumber"),
)
INT_COLUMNS: tuple[str, ...] = ("row_count", "valid_obs_count", "file_size_bytes")
DATE_COLUMNS: tuple[str, ...] = ("date_start_requested", "date_end_requested", "date_start_actual",
                                 "date_end_actual", "last_valid_obs_date")
COMMODITY_MAPPING = "commodity_mapping.csv"
REGION_MAPPING = "region_mapping.csv"
_SHA_RE = re.compile(r"[0-9a-fA-F]{64}")
_INT_RE = re.compile(r"[0-9]+", re.ASCII)
VARIANT_TAG = "__ambil-"          # konvensi nama data-spec §2.3: {stem}__ambil-{YYYYMMDD_HHMMSS}.csv

RawFormat = Literal["long", "wide"]


@dataclass(frozen=True)
class RawRegistration:
    file_name: str
    status: Literal["registered", "registered_variant", "registered_overlap", "already_registered"]
    sha256: str
    related_file: str | None = None      # berkas lama (identik/beririsan) bila status varian atau overlap


# --------------------------------------------------------------------------- utilitas internal
def _fail(message: str, code: str, detail: str = "") -> DataValidationError:
    return DataValidationError(message, code=code, log_detail=detail)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_header(path: Path) -> list[str]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return next(csv.reader(handle), [])
    except (OSError, UnicodeDecodeError) as exc:
        raise _fail(f"Berkas '{path.name}' tidak dapat dibaca sebagai CSV UTF-8.", "E-RAW-FORMAT", str(exc)) from exc


def _iso(value: str, label: str) -> date:
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise _fail(f"{label} bukan tanggal ISO (YYYY-MM-DD): {value!r}.", "E-RAW-METADATA") from exc


# --------------------------------------------------------------------------- deteksi format
def detect_raw_format(path: Path | str) -> RawFormat:
    """Kembalikan ``"long"`` atau ``"wide"`` dari header; tolak format lain (``DataValidationError``).

    long : memuat seluruh ``LONG_COLUMNS``.
    wide : ada kolom ``tanggal``, tanpa ``komoditas``/``harga_rp_kg``, dan >= 2 kolom lain (satu kolom per seri).
    """
    path = Path(path)
    if not path.is_file():
        raise _fail(f"Berkas '{path.name}' tidak ditemukan.", "E-RAW-FORMAT")
    header = [h.strip() for h in _read_header(path)]
    if set(LONG_COLUMNS) <= set(header):
        return "long"
    if (DATE_COL in header and "komoditas" not in header and PRICE_COL not in header
            and len([h for h in header if h and h != DATE_COL]) >= 2):
        return "wide"
    raise _fail(f"Format berkas '{path.name}' tidak dikenal (bukan format panjang maupun lebar).",
                "E-RAW-FORMAT", f"header={header}")


def _scan_long(path: Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Turunan + himpunan nilai identitas dari isi berkas format panjang.

    Definisi ``row_count``/``valid_obs_count`` sama dengan verify_raw_manifest.py.
    """
    row_count = valid = 0
    dates: list[str] = []
    valid_dates: list[str] = []
    identity: dict[str, set[str]] = {col: set() for _, col in IDENTITY_COLUMNS}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            row_count += 1
            for col in identity:
                identity[col].add((row.get(col) or "").strip())
            day = _iso(row.get(DATE_COL) or "", f"Kolom {DATE_COL} baris {row_count}").isoformat()
            dates.append(day)
            if row.get(PRICE_COL) not in ("", None):
                valid += 1
                valid_dates.append(day)
    if not row_count:
        raise _fail(f"Berkas '{path.name}' tidak memiliki baris data.", "E-RAW-FORMAT")
    if not valid:
        raise _fail(f"Berkas '{path.name}' tidak memiliki observasi harga valid.", "E-RAW-FORMAT")
    start, end = min(dates), max(dates)
    derived = {
        "date_start_actual": start, "date_end_actual": end, "last_valid_obs_date": max(valid_dates),
        "date_range": f"{start}..{end}", "row_count": str(row_count), "valid_obs_count": str(valid),
    }
    return derived, identity


# --------------------------------------------------------------------------- nama berkas dan path
def _check_file_name(name: str) -> str:
    """Nama berkas raw harus nama dasar polos: tanpa pemisah path, drive, atau ``..`` (raw datar, KK-04)."""
    if (not name or name != name.strip() or name in (".", "..") or "/" in name or "\\" in name
            or ":" in name or "\x00" in name or Path(name).name != name):
        raise _fail("Nama berkas tidak valid: path tidak diizinkan.", "E-RAW-PATH", repr(name))
    return name


def _path_in_raw(raw_dir: Path, name: str) -> Path:
    """Jalur berkas yang hasil ``resolve()``-nya dijamin tepat berada di ``raw_dir`` (menolak symlink keluar)."""
    _check_file_name(name)
    root = raw_dir.resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise _fail("Nama berkas tidak valid: jalur keluar dari direktori raw.", "E-RAW-PATH", f"{name!r} -> {path}")
    return path


# --------------------------------------------------------------------------- membaca (tanpa efek samping)
def _validate_entry(entry: Mapping[str | None, object], line: int) -> None:
    """Validasi satu baris manifest: kelengkapan, SHA-256, angka, tanggal, enum, dan nama berkas."""
    def bad(msg: str) -> DataValidationError:
        return _fail(f"MANIFEST.csv baris {line}: {msg}.", "E-RAW-MANIFEST")

    if None in entry:
        raise bad("jumlah kolom berlebih")
    for col in MANIFEST_COLUMNS:
        value = entry[col]
        if value is None:
            raise bad(f"kolom '{col}' tidak ada (baris tidak lengkap)")
        if col != "notes" and not str(value).strip():
            raise bad(f"kolom '{col}' kosong")
    e = {col: str(entry[col]).strip() for col in MANIFEST_COLUMNS}
    _check_file_name(str(entry["file_name"]))
    if not _SHA_RE.fullmatch(e["sha256"]):
        raise bad("sha256 bukan 64 karakter heksadesimal")
    for col in INT_COLUMNS:
        if not _INT_RE.fullmatch(e[col]):
            raise bad(f"kolom '{col}' bukan bilangan bulat tak negatif")
    if int(e["valid_obs_count"]) > int(e["row_count"]):
        raise bad("valid_obs_count melebihi row_count")
    parsed = {}
    for col in DATE_COLUMNS:
        try:
            parsed[col] = date.fromisoformat(e[col])
        except ValueError:
            raise bad(f"kolom '{col}' bukan tanggal ISO") from None
    if parsed["date_start_actual"] > parsed["date_end_actual"]:
        raise bad("date_start_actual setelah date_end_actual")
    if e["date_range"] != f"{e['date_start_actual']}..{e['date_end_actual']}":
        raise bad("date_range tidak konsisten dengan tanggal aktual")
    if e["method"] not in METHODS:
        raise bad("method tidak dikenal")
    try:
        datetime.fromisoformat(e["retrieved_at"])
    except ValueError:
        raise bad("retrieved_at bukan datetime ISO 8601") from None


def load_raw_manifest(raw_dir: Path | str = RAW_DIR) -> list[dict[str, str]]:
    """Baca ``MANIFEST.csv`` dan validasi setiap baris. Semua kegagalan berupa ``DataValidationError``."""
    manifest_path = Path(raw_dir) / MANIFEST_NAME
    if not manifest_path.is_file():
        raise _fail("MANIFEST.csv tidak ditemukan.", "E-RAW-MANIFEST", str(manifest_path))
    try:
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
                raise _fail("Kolom MANIFEST.csv tidak sesuai skema data-spec §2.4.", "E-RAW-MANIFEST",
                            f"kolom={reader.fieldnames}")
            entries = []
            for entry in reader:
                _validate_entry(entry, reader.line_num)
                entries.append(entry)
    except (csv.Error, UnicodeDecodeError) as exc:
        raise _fail("MANIFEST.csv tidak dapat dibaca sebagai CSV UTF-8.", "E-RAW-MANIFEST", str(exc)) from exc
    names = [e["file_name"] for e in entries]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise _fail("MANIFEST.csv memuat nama berkas ganda.", "E-RAW-MANIFEST", ", ".join(dupes))
    return entries


def _series(entry: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(entry[k] for k in SERIES_KEY)


def _range(entry: Mapping[str, str]) -> tuple[date, date]:
    return date.fromisoformat(entry["date_start_actual"]), date.fromisoformat(entry["date_end_actual"])


def unresolved_variants(entries: list[dict[str, str]]) -> dict[tuple[str, ...], tuple[str, ...]]:
    """Kelompok berkas yang belum diputuskan: seri sama dengan rentang identik (varian) atau beririsan (overlap).

    Berkas yang beririsan secara berantai (A~B, B~C) berada dalam satu kelompok. Kunci hasil:
    identitas seri + (awal, akhir) kelompok. Versi aktif tidak pernah dipilih di sini; ditetapkan manusia.
    """
    by_series: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for entry in entries:
        by_series.setdefault(_series(entry), []).append(entry)
    groups: dict[tuple[str, ...], tuple[str, ...]] = {}
    for series, items in by_series.items():
        items = sorted(items, key=_range)
        current, g_start, g_end = [items[0]], *_range(items[0])
        for entry in items[1:] + [None]:                       # None = sentinel penutup kelompok terakhir
            if entry is not None and _range(entry)[0] <= g_end:
                current.append(entry)
                g_end = max(g_end, _range(entry)[1])
                continue
            if len(current) > 1:
                groups[series + (g_start.isoformat(), g_end.isoformat())] = tuple(e["file_name"] for e in current)
            if entry is not None:
                current, (g_start, g_end) = [entry], _range(entry)
    return groups


def load_raw_dataset(file_name: str, raw_dir: Path | str = RAW_DIR, *,
                     allow_undecided_variant: bool = False) -> pd.DataFrame:
    """Muat SATU berkas raw sebagai teks (``dtype=str``), setelah memeriksa sha256 dan row_count (V01).

    Tidak pernah menggabungkan berkas. Berkas dalam kelompok varian/overlap yang belum diputuskan ditolak
    kecuali pemanggil menyatakan secara eksplisit ``allow_undecided_variant=True``.
    """
    raw_dir = Path(raw_dir)
    _check_file_name(file_name)
    entries = load_raw_manifest(raw_dir)
    entry = next((e for e in entries if e["file_name"] == file_name), None)
    if entry is None:
        raise _fail(f"Berkas '{file_name}' tidak terdaftar di MANIFEST.csv.", "E-RAW-MANIFEST")
    path = _path_in_raw(raw_dir, file_name)
    if not path.is_file():
        raise _fail(f"Berkas '{file_name}' tidak ada di disk.", "E-RAW-INTEGRITY")
    try:
        actual = _sha256(path)
    except OSError as exc:
        raise _fail(f"Berkas '{file_name}' tidak dapat dibaca.", "E-RAW-INTEGRITY", str(exc)) from exc
    if actual != entry["sha256"].lower():
        raise _fail(f"sha256 berkas '{file_name}' tidak cocok dengan manifest.", "E-RAW-INTEGRITY",
                    f"actual={actual} expected={entry['sha256']}")
    if not allow_undecided_variant:
        for names in unresolved_variants(entries).values():
            if file_name in names:
                raise _fail(f"Berkas '{file_name}' termasuk varian/overlap yang belum diputuskan "
                            f"({', '.join(names)}). Catat keputusan di DECISIONS.md.", "E-RAW-VARIANT")
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, OSError) as exc:
        raise _fail(f"Berkas '{file_name}' tidak dapat diparse sebagai CSV.", "E-RAW-FORMAT", str(exc)) from exc
    if len(frame) != int(entry["row_count"]):
        raise _fail(f"row_count berkas '{file_name}' tidak cocok dengan manifest.", "E-RAW-INTEGRITY",
                    f"actual={len(frame)} expected={entry['row_count']}")
    return frame


# --------------------------------------------------------------------------- menulis (eksplisit)
def _validate_provenance(provenance: Mapping[str, str]) -> dict[str, str]:
    missing = [k for k in REQUIRED_PROVENANCE if not str(provenance.get(k, "")).strip()]
    if missing:
        raise _fail(f"Metadata pendaftaran belum lengkap: {', '.join(missing)}.", "E-RAW-METADATA")
    values = {k: str(provenance[k]).strip() for k in REQUIRED_PROVENANCE}
    values["notes"] = str(provenance.get("notes", "")).strip()
    if values["method"] not in METHODS:
        raise _fail(f"method harus salah satu dari {sorted(METHODS)}.", "E-RAW-METADATA")
    _iso(values["date_start_requested"], "date_start_requested")
    _iso(values["date_end_requested"], "date_end_requested")
    try:
        datetime.fromisoformat(values["retrieved_at"])
    except ValueError as exc:
        raise _fail("retrieved_at bukan datetime ISO 8601.", "E-RAW-METADATA") from exc
    return values


def _read_mapping(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            columns = set(reader.fieldnames or ())
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise _fail(f"Berkas mapping '{path.name}' tidak dapat dibaca; metadata tidak dapat divalidasi.",
                    "E-RAW-MAPPING", str(exc)) from exc
    if not set(required) <= columns:
        raise _fail(f"Berkas mapping '{path.name}' tidak memuat kolom {list(required)}.", "E-RAW-MAPPING")
    return rows


def _check_against_mapping(values: Mapping[str, str], mapping_dir: Path) -> None:
    """Sumber, komoditas, tingkat harga, satuan, dan wilayah harus ada di mapping resmi (OD-02, OD-04)."""
    source = values["source_name"]
    rows = [r for r in _read_mapping(mapping_dir / COMMODITY_MAPPING,
                                     ("source_name", "commodity_name_source", "price_level_source", "raw_unit"))
            if r["source_name"] == source]
    steps = (("commodity_name_source", "commodity", "komoditas"), ("price_level_source", "price_level", "tingkat harga"),
             ("raw_unit", "unit", "satuan"))
    if not rows:
        raise _fail(f"source_name '{source}' tidak dikenal di {COMMODITY_MAPPING}.", "E-RAW-MAPPING")
    for column, key, label in steps:
        rows = [r for r in rows if r[column] == values[key]]
        if not rows:
            raise _fail(f"{label.capitalize()} '{values[key]}' tidak terdaftar untuk sumber '{source}' di mapping.",
                        "E-RAW-MAPPING")
    regions = _read_mapping(mapping_dir / REGION_MAPPING, ("source_name", "region_name_source"))
    if not any(r["source_name"] == source and r["region_name_source"] == values["region"] for r in regions):
        raise _fail(f"Wilayah '{values['region']}' tidak terdaftar untuk sumber '{source}' di mapping.", "E-RAW-MAPPING")


def _check_identity(values: Mapping[str, str], identity: Mapping[str, set[str]], file_name: str) -> None:
    """Isi CSV harus satu identitas seri dan cocok persis dengan metadata provenance."""
    for key, column in IDENTITY_COLUMNS:
        found = identity[column]
        if len(found) != 1:
            raise _fail(f"Berkas '{file_name}' mencampur beberapa nilai kolom '{column}' ({len(found)} nilai).",
                        "E-RAW-METADATA", f"{column}={sorted(found)[:5]}")
        (actual,) = found
        if actual != values[key]:
            raise _fail(f"Metadata '{key}' ('{values[key]}') tidak cocok dengan kolom '{column}' berkas ('{actual}').",
                        "E-RAW-METADATA")


def _verify_registered_on_disk(raw_dir: Path, entry: Mapping[str, str]) -> None:
    """Registrasi ulang hanya sah bila berkas di ``raw_dir`` masih ada dan hash-nya sama. Tanpa pemulihan."""
    name = entry["file_name"]
    path = _path_in_raw(raw_dir, name)
    if not path.is_file():
        raise _fail(f"Berkas '{name}' terdaftar di manifest tetapi tidak ada di disk; pemulihan otomatis tidak dilakukan.",
                    "E-RAW-INTEGRITY")
    actual = _sha256(path)
    if actual != entry["sha256"].lower():
        raise _fail(f"Berkas '{name}' di disk berbeda dari manifest (sha256 tidak cocok); tidak ditimpa otomatis.",
                    "E-RAW-INTEGRITY", f"actual={actual} expected={entry['sha256']}")


def _append_manifest_row(manifest_path: Path, row: Mapping[str, str]) -> None:
    """Tambah satu baris di akhir manifest: tulis salinan lengkap ke berkas sementara lalu ``os.replace``.

    Atomik: manifest lama utuh bila langkah mana pun gagal. Byte baris lama tidak diubah.
    """
    old = manifest_path.read_bytes()
    eol = "\r\n" if b"\r\n" in old else "\n"
    buffer = io.StringIO(newline="")
    csv.DictWriter(buffer, fieldnames=MANIFEST_COLUMNS, lineterminator=eol).writerow(row)
    new = old + (b"" if old.endswith(b"\n") else eol.encode()) + buffer.getvalue().encode("utf-8")
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    handle = tmp.open("xb")                     # "xb": sisa .tmp lama menjadi galat, bukan ditimpa/dihapus diam-diam
    try:
        with handle:
            handle.write(new)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, manifest_path)
    except BaseException:
        tmp.unlink(missing_ok=True)             # hanya .tmp yang dibuat panggilan ini
        raise


def _copy_exclusive(source: Path, dest: Path) -> None:
    """Salin byte-per-byte dengan mode ``"xb"``. Berkas yang dihapus saat gagal hanya yang dibuat di sini."""
    try:
        dst = dest.open("xb")
    except FileExistsError as exc:
        raise _fail(f"Berkas '{dest.name}' sudah ada; penimpaan ditolak.", "E-RAW-NAME-CONFLICT") from exc
    try:                                         # dst sudah terbukti dibuat oleh panggilan ini
        with dst, source.open("rb") as src:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


def register_raw_file(source_path: Path | str, provenance: Mapping[str, str], *,
                      raw_dir: Path | str = RAW_DIR, mapping_dir: Path | str | None = None) -> RawRegistration:
    """Daftarkan satu berkas mentah format panjang ke ``raw_dir`` dan ``MANIFEST.csv`` (KK-04).

    ``mapping_dir`` (bawaan: induk ``raw_dir``, yaitu ``data/``) memuat ``commodity_mapping.csv`` dan
    ``region_mapping.csv`` untuk memvalidasi metadata.

    * ``already_registered`` — nama dan sha256 sama dengan entri manifest DAN berkas di ``raw_dir`` masih ada
      dengan hash yang sama: tidak ada yang ditulis. Berkas hilang/berbeda -> ``DataValidationError``.
    * ``registered_variant`` — seri sama, rentang tanggal aktual identik, sha256 berbeda.
    * ``registered_overlap`` — seri sama, rentang berbeda tetapi beririsan.
    * ``registered`` — berkas baru tanpa irisan. Seri berbeda (sumber/komoditas/wilayah/tingkat harga) tidak pernah
      dibandingkan.

    Varian dan overlap (bila dari luar ``raw_dir``) dinamai ``{stem}__ambil-{YYYYMMDD_HHMMSS}.csv`` dan diberi
    catatan; versi aktif TIDAK dipilih dan tidak ada berkas digabung. Semua validasi dijalankan sebelum ada yang
    ditulis. Berkas yang sudah di ``raw_dir`` (keluaran ``fetch_datasets.py``) tidak disalin ulang, hanya dicatat.
    """
    source = Path(source_path)
    raw = Path(raw_dir)
    mapping = Path(mapping_dir) if mapping_dir is not None else raw.parent
    values = _validate_provenance(provenance)
    _check_against_mapping(values, mapping)
    fmt = detect_raw_format(source)
    if fmt != "long":
        raise _fail(f"Pendaftaran format '{fmt}' belum didukung; hanya format panjang.", "E-RAW-FORMAT")
    derived, identity = _scan_long(source)
    _check_identity(values, identity, source.name)

    entries = load_raw_manifest(raw)
    by_name = {e["file_name"]: e for e in entries}
    in_place = source.resolve().parent == raw.resolve()
    sha = _sha256(source)

    # 1. isi identik dengan entri yang ada
    same_content = next((e for e in entries if e["sha256"].lower() == sha), None)
    if same_content is not None:
        if same_content["file_name"] == source.name:
            _verify_registered_on_disk(raw, same_content)
            return RawRegistration(source.name, "already_registered", sha)
        raise _fail(f"Isi berkas '{source.name}' identik dengan '{same_content['file_name']}' yang sudah terdaftar.",
                    "E-RAW-DUPLICATE")
    if in_place and source.name in by_name:
        raise _fail(f"Berkas '{source.name}' berubah sejak didaftarkan (sha256 tidak cocok).", "E-RAW-INTEGRITY")

    # 2. identik / beririsan hanya terhadap seri yang sama
    start, end = date.fromisoformat(derived["date_start_actual"]), date.fromisoformat(derived["date_end_actual"])
    series = tuple(values[k] for k in SERIES_KEY)
    identical: list[str] = []
    overlapping: list[str] = []
    for entry in entries:
        if _series(entry) != series:
            continue
        other_start, other_end = _range(entry)
        if (other_start, other_end) == (start, end):
            identical.append(entry["file_name"])
        elif other_start <= end and start <= other_end:
            overlapping.append(entry["file_name"])
    related = identical + overlapping
    status = "registered_variant" if identical else "registered_overlap" if overlapping else "registered"

    # 3. nama tujuan; bentrok nama tanpa irisan ditolak
    dest_name = source.name
    if related and not in_place:
        tag = datetime.fromisoformat(values["retrieved_at"]).strftime("%Y%m%d_%H%M%S")
        dest_name = f"{source.stem}{VARIANT_TAG}{tag}{source.suffix}"
    _check_file_name(dest_name)
    if dest_name in by_name or (not in_place and (raw / dest_name).exists()):
        raise _fail(f"Nama berkas '{dest_name}' sudah dipakai; penimpaan ditolak.", "E-RAW-NAME-CONFLICT")

    notes = values["notes"]
    if related:
        parts = []
        if identical:
            parts.append(f"VARIAN periode sama dengan {', '.join(identical)}; sha256 {sha[:8]} berbeda")
        if overlapping:
            parts.append(f"TUMPANG-TINDIH dengan {', '.join(overlapping)} "
                         f"(rentang {derived['date_range']} beririsan)")
        extra = "; ".join(parts) + "; versi aktif belum diputuskan (catat di DECISIONS.md)"
        notes = f"{notes}; {extra}" if notes else extra

    row = {**values, **derived, "file_name": dest_name, "file_size_bytes": str(source.stat().st_size),
           "sha256": sha, "notes": notes}

    # 4. tulis: salin eksklusif, lalu tambah manifest secara atomik; gagal -> buang salinan baru ini saja
    created: Path | None = None             # hanya berkas yang dibuat oleh panggilan ini yang boleh dibuang
    try:
        if not in_place:
            _copy_exclusive(source, raw / dest_name)
            created = raw / dest_name
            if _sha256(created) != sha:
                raise _fail(f"Salinan '{dest_name}' tidak identik dengan sumber.", "E-RAW-INTEGRITY")
        _append_manifest_row(raw / MANIFEST_NAME, row)
    except BaseException:
        if created is not None:
            created.unlink(missing_ok=True)
        raise
    return RawRegistration(dest_name, status, sha, related[0] if related else None)
