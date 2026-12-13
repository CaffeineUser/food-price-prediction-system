"""T3.2 — Preprocessing A: normalisasi kolom, normalisasi teks, parse tanggal (data-spec §9 langkah 2-4, §5.1).

Semua fungsi MURNI: menerima DataFrame dan mengembalikan DataFrame baru; tidak ada I/O berkas, tidak ada
tanggal sistem, dan DataFrame masukan tidak pernah diubah. Masukan berasal dari ``data_loader.load_raw_dataset``
(``dtype=str``). Langkah sengaja terpisah agar masing-masing mudah dipahami dan diuji:

1. ``normalize_column_names``  — nama kolom saja; nilai tidak disentuh.
2. ``map_columns_to_layer1``   — nama kolom sumber -> nama field Lapisan 1 yang pasti (data-spec §4.2).
3. ``normalize_text``          — kerapian teks nilai (spasi, NBSP); tidak memetakan komoditas/wilayah (T3.3).
4. ``parse_date_column``       — tanggal dengan FORMAT EKSPLISIT, dinormalisasi ke tengah malam; gagal parse,
   tahun di luar rentang, atau melewati ``retrieved_at`` menghentikan pipeline dengan ``DataValidationError``
   (V03), tidak pernah menjadi ``NaT`` yang dibuang diam-diam.

Keputusan pemilik proyek (DECISIONS.md, T3.2 koreksi): pencocokan nama komoditas/wilayah memakai ``casefold()``
sebagai KUNCI (dilakukan di T3.3); label asli/kanonis tidak ditimpa di sini.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from numbers import Integral
from typing import Iterable, Sequence

import pandas as pd

from src.errors import DataValidationError

# Zona waktu data (data-spec §5.1: Asia/Jakarta, WIB tetap UTC+7 tanpa DST).
WIB = timezone(timedelta(hours=7))

# Tabel nama bulan Indonesia (data-spec §5.1) beserta ejaan singkatan yang lazim; huruf besar/kecil diabaikan.
INDONESIAN_MONTHS: dict[str, int] = {
    "jan": 1, "januari": 1, "feb": 2, "februari": 2, "mar": 3, "maret": 3, "apr": 4, "april": 4,
    "mei": 5, "jun": 6, "juni": 6, "jul": 7, "juli": 7, "agu": 8, "agt": 8, "agustus": 8,
    "sep": 9, "sept": 9, "september": 9, "okt": 10, "oktober": 10, "nov": 11, "november": 11,
    "des": 12, "desember": 12,
}

# Pemetaan nama kolom sumber -> field Lapisan 1 (data-spec §4.1 dan §4.2) yang berupa penggantian nama murni.
# Kolom lain TIDAK dipetakan di sini karena nilainya turunan mapping/manifest (T3.3) atau tidak punya padanan.
RAW_TO_LAYER1: dict[str, str] = {
    "komoditas": "commodity_name_source",     # "Nama persis di sumber"
    "wilayah": "region_name_source",          # "Nama persis di sumber"
}

# Karakter tak terlihat yang dibuang: U+200B..U+200D (zero-width space/non-joiner/joiner), U+2060 (word joiner),
# U+FEFF (BOM / zero-width no-break space). Ditulis sebagai escape agar terbaca saat review.
_INVISIBLE = re.compile("[\u200b-\u200d\u2060\ufeff]")
_WHITESPACE = re.compile(r"\s+")                          # \s Unicode mencakup NBSP (\u00a0) dan spasi sejenis
_WORD = re.compile(r"[A-Za-z]+")
_DATE_ONLY = re.compile(r"\d{4}-\d{2}-\d{2}")


def _fail(message: str, code: str, detail: str = "") -> DataValidationError:
    return DataValidationError(message, code=code, log_detail=detail)


# --------------------------------------------------------------------------- 1. nama kolom
def _normalize_name(name: object) -> str:
    text = unicodedata.normalize("NFKD", str(name))              # NFKD: NBSP -> spasi, huruf beraksen terurai
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _INVISIBLE.sub("", text).lower()
    return _WHITESPACE.sub(" ", text).strip().replace(" ", "_")


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Seragamkan nama kolom: huruf kecil, tanpa diakritik, spasi (termasuk NBSP) -> ``_``, spasi tepi dibuang.

    Nama kosong atau bentrok setelah normalisasi (mis. ``"Harga Rp"`` dan ``"harga_rp"``) ditolak, bukan digabung.
    """
    new_names = [_normalize_name(c) for c in df.columns]
    empty = [str(c) for c, n in zip(df.columns, new_names) if not n]
    if empty:
        raise _fail(f"Nama kolom kosong setelah normalisasi: {empty}.", "E-PRE-COLUMNS")
    groups: dict[str, list[str]] = {}
    for original, new in zip(df.columns, new_names):
        groups.setdefault(new, []).append(str(original))
    clashes = {new: olds for new, olds in groups.items() if len(olds) > 1}
    if clashes:
        shown = "; ".join(f"{olds} -> '{new}'" for new, olds in clashes.items())
        raise _fail(f"Nama kolom duplikat setelah normalisasi: {shown}.", "E-PRE-COLUMNS")
    out = df.copy()
    out.columns = new_names
    return out


# --------------------------------------------------------------------------- 2. skema Lapisan 1
def map_columns_to_layer1(df: pd.DataFrame) -> pd.DataFrame:
    """Ganti nama kolom sumber yang padanannya pasti di Lapisan 1 (``RAW_TO_LAYER1``); kolom lain dibiarkan.

    Dijalankan SETELAH ``normalize_column_names``. Tidak mengubah nilai. Bentrok dengan kolom yang sudah ada
    dengan nama sasaran ditolak.
    """
    present = {src: dst for src, dst in RAW_TO_LAYER1.items() if src in df.columns}
    clashes = [dst for dst in present.values() if dst in df.columns]
    if clashes:
        raise _fail(f"Kolom sasaran Lapisan 1 sudah ada: {clashes}; tidak ditimpa.", "E-PRE-COLUMNS")
    return df.rename(columns=present)


# --------------------------------------------------------------------------- 3. teks nilai
def _clean_value(value: object, casefold: bool) -> object:
    if not isinstance(value, str):
        return value                                             # NaN/None dibiarkan; bukan tugas langkah ini
    text = _INVISIBLE.sub("", unicodedata.normalize("NFC", value))
    text = _WHITESPACE.sub(" ", text).strip()
    return text.casefold() if casefold else text


def _as_collection(value: object, name: str) -> list:
    """Koleksi nama kolom; string tunggal ditolak karena akan terbaca per karakter."""
    if isinstance(value, (str, bytes)):
        raise _fail(f"Argumen '{name}' harus koleksi nama kolom (list/tuple/set), bukan string tunggal {value!r}.",
                    "E-PRE-COLUMNS")
    try:
        return list(value)
    except TypeError:
        raise _fail(f"Argumen '{name}' harus koleksi nama kolom, diterima {type(value).__name__}.",
                    "E-PRE-COLUMNS") from None


def normalize_text(df: pd.DataFrame, *, columns: Sequence[str] | None = None,
                   casefold: Iterable[str] = ()) -> pd.DataFrame:
    """Rapikan teks nilai: NBSP/spasi sejenis -> spasi, spasi berlebih dan tepi dibuang, karakter tak terlihat dibuang.

    ``columns`` (bawaan: semua kolom). ``casefold`` = kolom yang nilainya diubah dengan ``str.casefold()``; bawaannya
    TIDAK ada, karena label asli dipertahankan dan pencocokan komoditas/wilayah memakai kunci ``casefold`` di T3.3.
    Isi nilai tidak diubah selain itu (tanda baca, angka, dan huruf besar/kecil tetap).
    """
    targets = list(df.columns) if columns is None else _as_collection(columns, "columns")
    fold = set(_as_collection(casefold, "casefold"))
    unknown = [c for c in [*targets, *fold] if c not in df.columns]
    if unknown:
        raise _fail(f"Kolom tidak ditemukan untuk normalisasi teks: {unknown}.", "E-PRE-COLUMNS")
    out = df.copy()
    for col in targets:
        out[col] = df[col].map(lambda v, f=(col in fold): _clean_value(v, f))
    for col in fold - set(targets):
        out[col] = df[col].map(lambda v: _clean_value(v, True))
    return out


# --------------------------------------------------------------------------- 4. tanggal
def _is_missing(value: object) -> bool:
    return value is None or value is pd.NaT or value is pd.NA or (isinstance(value, float) and value != value)


def _retrieved_date(retrieved_at: object) -> date:
    """Tanggal kalender WIB pengambilan data dari metadata sumber. Tidak pernah memakai tanggal sistem.

    Diterima: ``YYYY-MM-DD`` (tanggal kalender Asia/Jakarta); datetime/ISO-8601 DENGAN offset (dikonversi ke WIB);
    objek ``date``. Ditolak: missing (None/NaN/NaT), datetime tanpa zona waktu, dan nilai tak valid.
    """
    if _is_missing(retrieved_at):
        raise _fail("retrieved_at kosong/missing (None, NaN, atau NaT); tanggal masa depan tidak dapat divalidasi.",
                    "E-PRE-DATE")
    value = retrieved_at
    if isinstance(value, str):
        text = value.strip()
        if _DATE_ONLY.fullmatch(text):
            try:
                return date.fromisoformat(text)
            except ValueError:
                raise _fail(f"retrieved_at bukan tanggal kalender yang valid: {retrieved_at!r}.", "E-PRE-DATE") from None
        try:
            value = datetime.fromisoformat(text)
        except ValueError:
            raise _fail(f"retrieved_at bukan ISO 8601: {retrieved_at!r}.", "E-PRE-DATE") from None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise _fail(f"retrieved_at memuat waktu tetapi tanpa zona waktu: {retrieved_at!r}. "
                        "Berikan offset (mis. +07:00) atau hanya tanggal YYYY-MM-DD.", "E-PRE-DATE")
        return value.astimezone(WIB).date()
    if isinstance(value, date):
        return value
    raise _fail(f"retrieved_at harus str ISO 8601, datetime ber-zona, atau date; diterima {type(retrieved_at).__name__}.",
                "E-PRE-DATE")


def _check_format(date_format: object) -> str:
    """Format harus eksplisit dan memuat hari, bulan, dan tahun penuh (mencegah tanggal 'tertebak')."""
    if not isinstance(date_format, str) or not date_format.strip():
        raise _fail("Format tanggal eksplisit wajib diberikan (mis. '%d/%m/%Y').", "E-PRE-DATE")
    has_month = "%m" in date_format or "%b" in date_format or "%B" in date_format
    if not ("%d" in date_format and "%Y" in date_format and has_month):
        raise _fail(f"Format tanggal '{date_format}' harus memuat %d, bulan (%m/%b/%B), dan %Y.", "E-PRE-DATE")
    return date_format


def _check_max_examples(max_examples: object) -> int:
    if isinstance(max_examples, bool) or not isinstance(max_examples, Integral) or max_examples < 1:
        raise _fail(f"max_examples harus bilangan bulat >= 1, diterima {max_examples!r}.", "E-PRE-DATE")
    return int(max_examples)


def _months_to_numbers(values: pd.Series) -> pd.Series:
    """Ganti nama bulan Indonesia (Jan..Des, Agu/Agt, Okt, lengkap atau singkat) menjadi angka dua digit."""
    def swap(match: re.Match) -> str:
        number = INDONESIAN_MONTHS.get(match.group(0).lower())
        return f"{number:02d}" if number else match.group(0)     # kata tak dikenal dibiarkan -> gagal parse (dilaporkan)
    return values.map(lambda v: _WORD.sub(swap, v) if isinstance(v, str) else v)


def parse_date_column(df: pd.DataFrame, column: str, date_format: str, retrieved_at: object, *,
                      output_column: str = "date", max_examples: int = 5) -> pd.DataFrame:
    """Parse ``column`` dengan ``date_format`` eksplisit menjadi ``output_column`` (``datetime64[ns]``, tengah malam).

    * Kolom mentah ``column`` dipertahankan apa adanya (keterlacakan). Komponen jam (mis. ``%H:%M``) dibuang
      lewat normalisasi ke tengah malam SEBELUM validasi masa depan.
    * ``%b``/``%B`` dibaca sebagai nama bulan Indonesia; selain itu format dipakai persis seperti ditulis.
    * Semua baris bermasalah dilaporkan dalam SATU ``DataValidationError`` (``E-PRE-DATE``): kosong/gagal parse,
      tahun di luar rentang ``datetime64[ns]``, atau tanggal setelah hari ``retrieved_at`` (hari yang sama sah).
      Setiap kategori memuat jumlah dan paling banyak ``max_examples`` contoh (nomor baris, indeks, nilai mentah).
    """
    limit = _check_max_examples(max_examples)
    if not df.columns.is_unique:
        dupes = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
        raise _fail(f"Nama kolom duplikat pada DataFrame: {dupes}. Jalankan normalize_column_names dan perbaiki dulu.",
                    "E-PRE-COLUMNS")
    if column not in df.columns:
        raise _fail(f"Kolom tanggal '{column}' tidak ditemukan.", "E-PRE-COLUMNS")
    if output_column in df.columns:
        raise _fail(f"Kolom keluaran '{output_column}' sudah ada; tidak ditimpa.", "E-PRE-COLUMNS")
    fmt = _check_format(date_format)
    cutoff = _retrieved_date(retrieved_at)

    raw = df[column]
    text = _months_to_numbers(raw) if ("%b" in fmt or "%B" in fmt) else raw
    parsed = pd.to_datetime(text, format=fmt.replace("%B", "%m").replace("%b", "%m"), errors="coerce", exact=True)
    midnight = parsed.dt.normalize()

    failed = parsed.isna()
    out_of_range = ~failed & ((midnight < pd.Timestamp.min) | (midnight > pd.Timestamp.max))
    future = ~failed & ~out_of_range & (midnight > pd.Timestamp(cutoff))     # hari yang sama dengan retrieved_at sah

    def describe(mask: pd.Series) -> str:
        positions = mask.to_numpy().nonzero()[0][:limit]               # posisi 0-based baris bermasalah
        labels = [raw.index[p].item() if hasattr(raw.index[p], "item") else raw.index[p] for p in positions]
        return "; ".join(f"baris {p + 1} (indeks {label!r}): {raw.iloc[p]!r}" for p, label in zip(positions, labels))

    problems = []
    if failed.any():
        problems.append(f"{int(failed.sum())} dari {len(raw)} nilai di kolom '{column}' gagal diparse dengan format "
                        f"'{date_format}' (kosong atau tidak valid). Contoh: {describe(failed)}.")
    if out_of_range.any():
        problems.append(f"{int(out_of_range.sum())} tanggal di kolom '{column}' berada di luar rentang tahun yang didukung "
                        f"({pd.Timestamp.min.date().isoformat()}..{pd.Timestamp.max.date().isoformat()}). "
                        f"Contoh: {describe(out_of_range)}.")
    if future.any():
        problems.append(f"{int(future.sum())} tanggal di kolom '{column}' melewati retrieved_at ({cutoff.isoformat()}). "
                        f"Contoh: {describe(future)}.")
    if problems:
        raise _fail(" ".join(problems), "E-PRE-DATE")
    out = df.copy()
    out[output_column] = midnight.astype("datetime64[ns]")
    return out
