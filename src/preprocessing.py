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
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Iterable, Mapping, Sequence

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


# --------------------------------------------------------------------------- 5. harga
PRICE_MISSING_TOKENS = frozenset(("", "-", "–", "n/a", "na", "null"))
_PRICE_NUMBER = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


@dataclass(frozen=True)
class PriceWarning:
    """Peringatan parsing yang dapat ditelusuri ke nilai dan baris sumber."""

    code: str
    message: str
    examples: tuple[str, ...]


@dataclass(frozen=True)
class PriceParseResult:
    frame: pd.DataFrame
    warnings: tuple[PriceWarning, ...]


@dataclass(frozen=True)
class ScopeFilterReport:
    rows_before: int
    rows_after: int
    rows_excluded: int
    excluded_by_reason: Mapping[str, int]


@dataclass(frozen=True)
class ScopeFilterResult:
    frame: pd.DataFrame
    report: ScopeFilterReport


@dataclass(frozen=True)
class PreprocessingResult:
    frame: pd.DataFrame
    step_log: tuple[Mapping[str, Any], ...]


def deduplicate_observations(df: pd.DataFrame, *, provenance_columns: Sequence[str] =
                             ("source_name", "source_file", "retrieved_at")) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    """Deduplicate exact/equal-price observations; conflicting prices or ambiguous provenance block."""
    key = ("date", "series_id")
    required = (*key, "price_idr", *provenance_columns)
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise _fail(f"Kolom deduplikasi tidak ditemukan: {missing}.", "E-PRE-DEDUPE")
    if df[list(key)].isna().any().any():
        raise _fail("Kunci deduplikasi date/series_id tidak boleh kosong.", "E-PRE-DEDUPE")
    before = len(df)
    rows: list[pd.Series] = []
    merged: list[dict[str, Any]] = []
    removed = 0
    for identity, group in df.groupby(list(key), sort=False, dropna=False):
        if len(group) == 1:
            rows.append(group.iloc[0].copy())
            continue
        if group.drop_duplicates().shape[0] == 1:
            rows.append(group.iloc[0].copy())
            removed += len(group) - 1
            continue
        prices = group["price_idr"]
        all_missing = prices.isna().all()
        same_price = all_missing or prices.nunique(dropna=False) == 1
        non_provenance = [c for c in df.columns if c not in provenance_columns]
        if not same_price or group[non_provenance].drop_duplicates().shape[0] != 1:
            raise _fail(f"Duplikat konflik pada date/series_id={identity!r}; harga atau metadata non-provenance berbeda.",
                        "E-PRE-DEDUPE")
        if "retrieved_at" not in provenance_columns:
            raise _fail(f"Provenance retrieved_at tidak tersedia untuk duplikat {identity!r}.", "E-PRE-DEDUPE")
        parsed_times = [_classify_retrieved_at(value) for value in group["retrieved_at"]]
        if any(value is None for value in parsed_times):
            raise _fail(f"Provenance retrieved_at ambigu/tidak valid pada date/series_id={identity!r}.",
                        "E-PRE-DEDUPE")
        kinds = {value[0] for value in parsed_times}
        if kinds == {"date"}:
            comparable = [value[1] for value in parsed_times]
        elif kinds == {"instant"}:
            comparable = [value[1] for value in parsed_times]
        else:
            date_only_days = {value[1] for value in parsed_times if value[0] == "date"}
            instant_days = {value[1].astimezone(WIB).date() for value in parsed_times if value[0] == "instant"}
            if date_only_days & instant_days:
                raise _fail(f"Provenance tanggal-only dan timestamp ber-offset berada pada hari WIB yang sama; "
                            f"urutan tidak dapat ditentukan untuk {identity!r}.", "E-PRE-DEDUPE")
            # Mixed types can only be ordered across different local days; within the instant type retain
            # sub-day ordering so repeated local dates do not create false ties.
            comparable = [(value[1], 0) if value[0] == "date" else
                          (value[1].astimezone(WIB).date(), value[1].astimezone(WIB).time())
                          for value in parsed_times]
        if len(set(comparable)) != len(comparable):
            raise _fail(f"Provenance retrieved_at tie pada date/series_id={identity!r}.", "E-PRE-DEDUPE")
        winner_pos = max(range(len(comparable)), key=comparable.__getitem__)
        winner = group.iloc[winner_pos].copy()
        rows.append(winner)
        removed += len(group) - 1
        merged.append({"identity": identity, "selected": {c: winner[c] for c in provenance_columns},
                       "sources": group[list(provenance_columns)].to_dict(orient="records")})
    out = pd.DataFrame(rows, columns=df.columns).reset_index(drop=True)
    log = {"step": "deduplicate", "rows_before": before, "rows_after": len(out), "rows_removed": removed,
           "rows_marked_invalid": 0, "rows_flagged_outlier": 0, "pairs_not_evaluated_gap": 0,
           "counts_by_reason": {"identical_or_same_price_provenance": removed}, "examples": [],
           "provenance_merged": merged}
    return out, log


_DATE_ONLY_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _classify_retrieved_at(value: object) -> tuple[str, object] | None:
    """Classify date-only local calendar values separately from offset-aware instants."""
    if _is_missing(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if _DATE_ONLY_ISO.fullmatch(text):
            try:
                return "date", date.fromisoformat(text)
            except ValueError:
                return None
        try:
            value = datetime.fromisoformat(text)
        except ValueError:
            return None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return None
        return "instant", value.astimezone(timezone.utc)
    if isinstance(value, date):
        return "date", value
    return None


def invalidate_nonpositive_prices(df: pd.DataFrame) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    """Convert numeric prices <= 0 to NaN/invalid_removed, keeping rows and source values."""
    if "price_idr" not in df:
        raise _fail("Kolom price_idr wajib untuk validasi harga.", "E-PRE-PRICE")
    before = len(df)
    numeric = pd.to_numeric(df["price_idr"], errors="coerce")
    malformed = df["price_idr"].notna() & numeric.isna()
    if malformed.any():
        details = [f"baris {pos + 1} (indeks {df.index[pos]!r}): {df.iloc[pos]['price_idr']!r}"
                   for pos in malformed.to_numpy().nonzero()[0]]
        raise _fail("Nilai price_idr nonnumerik; parser T3.3 seharusnya menghentikan pipeline. "
                    + "; ".join(details) + ".", "E-PRE-PRICE")
    if "harga_raw" not in df.columns:
        if df["price_idr"].isna().any():
            raise _fail("Kolom harga_raw wajib untuk membuktikan asal price_idr NaN.", "E-PRE-PRICE")
        raw_missing = pd.Series(False, index=df.index)
    else:
        raw = df["harga_raw"]
        raw_tokens = raw.map(lambda value: "" if _is_missing(value) else str(value).strip().casefold())
        raw_missing = raw_tokens.isin(PRICE_MISSING_TOKENS)
        mismatch = raw_missing.ne(df["price_idr"].isna())
        if mismatch.any():
            details = [f"baris {pos + 1} (indeks {df.index[pos]!r}): harga_raw={raw.iloc[pos]!r}, "
                       f"price_idr={df.iloc[pos]['price_idr']!r}"
                       for pos in mismatch.to_numpy().nonzero()[0]]
            raise _fail("harga_raw dan price_idr tidak konsisten atau asal missing tidak dikenal. "
                        + "; ".join(details) + ".", "E-PRE-PRICE")
    invalid = numeric.le(0) & df["price_idr"].notna()
    out = df.copy()
    if "obs_status" not in out:
        out["obs_status"] = "observed"
    missing_price = out["price_idr"].isna()
    out.loc[missing_price & raw_missing & out["obs_status"].eq("observed"), "obs_status"] = "source_missing"
    examples = []
    for pos in invalid.to_numpy().nonzero()[0]:
        examples.append({"row": pos + 1, "index": df.index[pos], "price_idr": df.iloc[pos]["price_idr"]})
    out["price_idr"] = numeric.astype("float64")
    out.loc[invalid, "price_idr"] = float("nan")
    out.loc[invalid, "obs_status"] = "invalid_removed"
    count = int(invalid.sum())
    return out, {"step": "invalidate_nonpositive", "rows_before": before, "rows_after": len(out),
                 "rows_removed": 0, "rows_marked_invalid": count, "rows_flagged_outlier": 0,
                 "pairs_not_evaluated_gap": 0, "counts_by_reason": {"price_le_zero": count},
                 "examples": examples, "provenance_merged": []}


def flag_daily_outliers(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    """Flag absolute daily percent changes only across adjacent calendar dates; never alter prices."""
    required = ("date", "series_id", "price_idr")
    if any(c not in df for c in required):
        raise _fail(f"Kolom outlier wajib: {required}.", "E-PRE-OUTLIER")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or threshold <= 0:
        raise _fail("Threshold outlier harus angka positif dari konfigurasi.", "E-PRE-OUTLIER")
    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        raise _fail("Kolom date memuat nilai yang tidak valid untuk deteksi outlier.", "E-PRE-OUTLIER")
    out = df.copy()
    if "outlier_flag" in out:
        raise _fail("Kolom outlier_flag sudah ada; tidak ditimpa.", "E-PRE-OUTLIER")
    out["outlier_flag"] = False
    flagged: list[int] = []
    gaps = 0
    for _, positions in out.groupby("series_id", sort=False).groups.items():
        ordered = sorted(positions, key=lambda p: dates.loc[p])
        for prev_pos, curr_pos in zip(ordered, ordered[1:]):
            delta_days = (dates.loc[curr_pos] - dates.loc[prev_pos]).days
            prev, curr = out.loc[prev_pos, "price_idr"], out.loc[curr_pos, "price_idr"]
            if delta_days > 1:
                gaps += 1
                continue
            if delta_days != 1 or pd.isna(prev) or pd.isna(curr) or prev <= 0:
                continue
            if abs((curr - prev) / prev) > threshold:
                out.loc[curr_pos, "outlier_flag"] = True
                flagged.append(curr_pos)
    return out, {"step": "flag_daily_outliers", "rows_before": len(df), "rows_after": len(out),
                 "rows_removed": 0, "rows_marked_invalid": 0, "rows_flagged_outlier": len(flagged),
                 "pairs_not_evaluated_gap": gaps, "counts_by_reason": {"daily_change_threshold": len(flagged)},
                 "examples": [{"row": pos + 1, "index": df.index[pos]} for pos in flagged],
                 "provenance_merged": []}


def validate_unique_date_series(df: pd.DataFrame) -> Mapping[str, Any]:
    """Block if (date, series_id) is not unique."""
    key = ["date", "series_id"]
    missing = [c for c in key if c not in df]
    if missing:
        raise _fail(f"Kolom kunci keunikan tidak ditemukan: {missing}.", "E-PRE-DEDUPE")
    duplicated = df.duplicated(key, keep=False)
    if duplicated.any():
        examples = df.loc[duplicated, key].to_dict(orient="records")
        raise _fail(f"Kunci (date, series_id) masih duplikat setelah deduplikasi: {examples}.", "E-PRE-DEDUPE")
    return {"step": "validate_unique", "rows_before": len(df), "rows_after": len(df), "rows_removed": 0,
            "rows_marked_invalid": 0, "rows_flagged_outlier": 0, "pairs_not_evaluated_gap": 0,
            "counts_by_reason": {}, "examples": [], "provenance_merged": []}


def reindex_daily_by_series(df: pd.DataFrame, frequency: str = "D") -> pd.DataFrame:
    """Create missing calendar rows within each series' observed date bounds; preserve all source rows."""
    required = {"date", "series_id", "price_idr", "obs_status"}
    if not required.issubset(df.columns):
        raise _fail(f"Kolom reindex wajib: {sorted(required)}.", "E-PRE-GAP")
    if df[["date", "series_id"]].isna().any().any() or df.duplicated(["date", "series_id"]).any():
        raise _fail("Kunci (date, series_id) harus lengkap dan unik sebelum reindex.", "E-PRE-GAP")
    try:
        dates = pd.to_datetime(df["date"], errors="raise").dt.normalize().astype("datetime64[ns]")
        calendars = {sid: pd.date_range(dates.loc[idx].min(), dates.loc[idx].max(), freq=frequency)
                     for sid, idx in df.groupby("series_id", sort=False).groups.items()}
    except (ValueError, TypeError) as exc:
        raise _fail(f"Tanggal/frekuensi reindex tidak valid: {exc}.", "E-PRE-GAP") from None
    source = df.copy(deep=True)
    source["date"] = dates
    result = []
    for sid, calendar in calendars.items():
        group = source.loc[source["series_id"].eq(sid)].set_index("date")
        expanded = group.reindex(calendar)
        synthetic = ~expanded.index.isin(group.index)
        expanded["series_id"] = sid
        expanded.loc[synthetic, "price_idr"] = float("nan")
        expanded.loc[synthetic, "obs_status"] = "missing"
        if "is_imputed" in expanded:
            expanded.loc[synthetic, "is_imputed"] = False
        for col in ("source_file", "retrieved_at"):
            if col in expanded:
                expanded.loc[synthetic, col] = None
        if "is_imputed" in expanded:
            expanded["is_imputed"] = expanded["is_imputed"].fillna(False).astype(bool)
        expanded.index.name = "date"
        result.append(expanded.reset_index())
    out = pd.concat(result, ignore_index=True) if result else source.copy()
    return out[df.columns.tolist() + (["gap_length"] if "gap_length" in out and "gap_length" not in df else [])]


def diagnose_gaps(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Diagnose calendar-missing runs and assign their original gap_length before imputation."""
    required = {"date", "series_id", "obs_status"}
    if not required.issubset(df.columns):
        raise _fail(f"Kolom diagnosis gap wajib: {sorted(required)}.", "E-PRE-GAP")
    if df.duplicated(["date", "series_id"]).any():
        raise _fail("Kunci (date, series_id) harus unik untuk diagnosis gap.", "E-PRE-GAP")
    out = df.copy(deep=True)
    out["date"] = pd.to_datetime(out["date"], errors="raise").dt.normalize()
    if "gap_length" not in out:
        out["gap_length"] = 0
    out["gap_length"] = 0
    summaries = []
    keys = [c for c in ("region_id", "source_name") if c in out]
    for sid, idx in out.groupby("series_id", sort=False).groups.items():
        g = out.loc[idx].sort_values("date")
        missing = g["obs_status"].eq("missing")
        runs, sizes = [], []
        run = []
        prev = None
        for row_idx, rec in g.iterrows():
            if bool(rec["obs_status"] == "missing") and (prev is None or (rec["date"]-prev).days == 1):
                run.append(row_idx)
            else:
                if run: runs.append(run); sizes.append(len(run))
                run = [row_idx] if rec["obs_status"] == "missing" else []
            prev = rec["date"]
        if run: runs.append(run); sizes.append(len(run))
        for run_ids, size in zip(runs, sizes): out.loc[run_ids, "gap_length"] = size
        days = len(g); weekends = int(g.loc[missing, "date"].dt.day_of_week.ge(5).sum())
        rec = {"series_id": sid, "date_start": g.date.min(), "date_end": g.date.max(),
               "calendar_days": days, "missing_numerator": int(missing.sum()), "missing_denominator": days,
               "pct_missing": float(missing.mean()) if days else 0.0,
               "source_missing": int(g.obs_status.eq("source_missing").sum()),
               "invalid_removed": int(g.obs_status.eq("invalid_removed").sum()), "gap_count": len(sizes),
               "gap_median": float(pd.Series(sizes).median()) if sizes else 0.0,
               "gap_p90": float(pd.Series(sizes).quantile(.9)) if sizes else 0.0,
               "gap_max": max(sizes, default=0), "weekend_missing": weekends,
               "weekend_missing_share": weekends / int(missing.sum()) if missing.sum() else 0.0,
               "missing_by_month": g.loc[missing].groupby(g.loc[missing, "date"].dt.strftime("%Y-%m")).size().to_dict(),
               "holiday_diagnosis": "unavailable"}
        summaries.append(rec)
    for rec in summaries:
        peers = [p for p in summaries if p["series_id"] != rec["series_id"] and
                 all(rec[k] == p[k] for k in keys if k in rec and k in p)]
        rec["overlapping_missing_dates"] = {p["series_id"]: sorted(set(out.loc[out.series_id.eq(rec["series_id"]) & out.obs_status.eq("missing"), "date"]) & set(out.loc[out.series_id.eq(p["series_id"]) & out.obs_status.eq("missing"), "date"])) for p in peers}
    return out, summaries


def classify_gap_patterns(df: pd.DataFrame, *, approved_holidays: Sequence[object] = (),
                          source_weekend_schedules: Mapping[str, bool] | None = None) -> list[dict[str, Any]]:
    """Classify missing runs causally as A/B/unclassified; weekend recurrence needs three ISO weeks."""
    date_holidays = {pd.Timestamp(d).normalize() for d in approved_holidays}
    schedules = source_weekend_schedules or {}
    classified = []
    for sid, group in df.groupby("series_id", sort=False):
        g = group.sort_values("date").reset_index(drop=True)
        missing_positions = [i for i, status in enumerate(g.obs_status) if status == "missing"]
        runs = []
        for pos in missing_positions:
            if not runs or pos != runs[-1][-1] + 1: runs.append([pos])
            else: runs[-1].append(pos)
        seen_signatures: dict[tuple[int, ...], set[tuple[int, int]]] = {}
        for run in runs:
            dates = [pd.Timestamp(g.loc[i, "date"]).normalize() for i in run]
            left, right = run[0]-1, run[-1]+1
            bounded = left >= 0 and right < len(g) and g.loc[left, "obs_status"] == "observed" and g.loc[right, "obs_status"] == "observed"
            weekend_only = all(d.day_of_week >= 5 for d in dates)
            signature = tuple(d.day_of_week for d in dates)
            week = dates[0].isocalendar()
            wk = (int(week.year), int(week.week))
            prior = seen_signatures.setdefault(signature, set())
            recurrence = wk not in prior
            if bounded and weekend_only and recurrence and len(prior) >= 2:
                pattern = "B"
            elif bounded and all(d in date_holidays for d in dates):
                pattern = "B"
            elif bounded and weekend_only and schedules.get(str(g.loc[run[0], "source_name"]), False):
                pattern = "B"
            elif bounded and len(dates) <= 3 and all(d.day_of_week < 5 for d in dates) and not any(d in date_holidays for d in dates) and recurrence and len(prior) == 0:
                pattern = "A"
            else:
                pattern = "unclassified"
            prior.add(wk)
            classified.append({"series_id": sid, "dates": dates, "pattern": pattern})
    return classified


def impute_approved_gaps(df: pd.DataFrame, gaps: Sequence[Mapping[str, Any]], *, limit: int = 3) -> pd.DataFrame:
    """Causally forward-fill only approved, bounded gap runs; preserve original gap_length and provenance."""
    out = df.copy(deep=True)
    if "date" not in out or "series_id" not in out or "obs_status" not in out or "price_idr" not in out:
        raise _fail("Kolom wajib untuk imputasi gap tidak lengkap.", "E-PRE-GAP")
    out["date"] = pd.to_datetime(out["date"], errors="raise").dt.normalize()
    rejected = []
    for gap in gaps:
        dates = [pd.Timestamp(d).normalize() for d in gap.get("dates", ())]
        reason = None
        if gap.get("pattern") not in {"A", "B"}: reason = "pattern_not_approved"
        elif not dates or len(dates) > limit: reason = "empty_or_over_limit"
        elif len(set(dates)) != len(dates) or any((b-a).days != 1 for a,b in zip(dates,dates[1:])): reason = "dates_not_unique_consecutive"
        if reason:
            rejected.append({"series_id": gap.get("series_id"), "dates": dates, "reason": reason})
            continue
        if "series_id" not in gap:
            rejected.append({"series_id": None, "dates": dates, "reason": "series_id_missing"}); continue
        mask = out.series_id.eq(gap["series_id"])
        rows_by_date = [out.index[mask & out.date.eq(day)].tolist() for day in dates]
        if any(len(ixs) != 1 for ixs in rows_by_date):
            rejected.append({"series_id": gap["series_id"], "dates": dates, "reason": "candidate_date_row_count_mismatch"}); continue
        target_indices = [ixs[0] for ixs in rows_by_date]
        if any(out.at[idx, "obs_status"] != "missing" for idx in target_indices):
            rejected.append({"series_id": gap["series_id"], "dates": dates, "reason": "candidate_contains_nonmissing_status"}); continue
        left = out.loc[mask & out.date.lt(dates[0])].sort_values("date").tail(1)
        right = out.loc[mask & out.date.gt(dates[-1])].sort_values("date").head(1)
        if left.empty or right.empty or left.iloc[0].obs_status != "observed" or right.iloc[0].obs_status != "observed" or (dates[0]-left.iloc[0].date).days != 1 or (right.iloc[0].date-dates[-1]).days != 1 or pd.isna(left.iloc[0].price_idr) or pd.to_numeric(pd.Series([left.iloc[0].price_idr]), errors="coerce").isna().iloc[0] or left.iloc[0].price_idr <= 0:
            rejected.append({"series_id": gap["series_id"], "dates": dates, "reason": "valid_adjacent_observations_required"})
            continue
        source = left.iloc[0]
        for idx in target_indices:
            out.at[idx, "price_idr"] = source.price_idr
            out.at[idx, "obs_status"] = "imputed_ffill"
            if "is_imputed" in out: out.at[idx, "is_imputed"] = True
            for col in ("source_name", "source_file", "retrieved_at"):
                if col in out: out.at[idx, col] = source[col]
    out.attrs["imputation_rejections"] = rejected
    return out


def add_gap_length_and_segments(df: pd.DataFrame, config: Mapping[str, Any] | None = None, *,
                               max_gap_days_before_segment: int | None = None,
                               min_segment_days: int | None = None) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Return unchanged Layer 1 rows plus deterministic segment metadata split by original long missing runs."""
    config = config or {}
    max_gap_days_before_segment = (max_gap_days_before_segment if max_gap_days_before_segment is not None else
                                   config.get("max_gap_days_before_segment", 7))
    min_segment_days = min_segment_days if min_segment_days is not None else config.get("min_segment_days", 60)
    if not {"date", "series_id", "obs_status"}.issubset(df.columns):
        raise _fail("Kolom tanggal, series_id, dan obs_status wajib untuk segmentasi.", "E-PRE-GAP")
    out = df.copy(deep=True)
    out["date"] = pd.to_datetime(out["date"], errors="raise").dt.normalize()
    # Identify runs using original calendar-missing rows only; imputed rows retain their original gap_length.
    if "gap_length" in out:
        long_gap = out["obs_status"].isin(["missing", "imputed_ffill"]) & out["gap_length"].gt(max_gap_days_before_segment)
        long_dates = {sid: set(g.loc[long_gap.loc[g.index], "date"]) for sid, g in out.groupby("series_id", sort=False)}
    else:
        long_dates = {}
        for sid, g in out.groupby("series_id", sort=False):
            ordered=g.sort_values("date"); run=[]; dates=set(); prev=None
            for _, row in ordered.iterrows():
                if row.obs_status=="missing" and (prev is None or (row.date-prev).days==1): run.append(row.date)
                else:
                    if len(run)>max_gap_days_before_segment: dates.update(run)
                    run=[row.date] if row.obs_status=="missing" else []
                prev=row.date
            if len(run)>max_gap_days_before_segment: dates.update(run)
            long_dates[sid]=dates
    metadata=[]
    for sid,g in out.groupby("series_id",sort=False):
        excluded=long_dates.get(sid,set()); chunks=[]; current=[]
        for d in g.sort_values("date")["date"]:
            if d in excluded:
                if current: chunks.append(current); current=[]
            else: current.append(d)
        if current: chunks.append(current)
        for i, dates in enumerate(chunks,1):
            length=(dates[-1]-dates[0]).days+1
            metadata.append({"segment_id":f"{sid}__segment_{i:03d}","series_id":sid,"start_date":dates[0],
                             "end_date":dates[-1],"calendar_days":length,"is_eligible":length>=min_segment_days})
    return out,metadata


def preprocess_c(df: pd.DataFrame, config: Mapping[str, Any]) -> PreprocessingResult:
    """Run T3.4 deduplication, nonpositive invalidation, outlier flags, and final uniqueness validation."""
    try:
        threshold = config["outlier"]["daily_change_flag_pct"]
    except (KeyError, TypeError):
        raise _fail("Konfigurasi outlier.daily_change_flag_pct wajib diberikan.", "E-PRE-OUTLIER") from None
    deduped, dedup_log = deduplicate_observations(df)
    valid, invalid_log = invalidate_nonpositive_prices(deduped)
    flagged, outlier_log = flag_daily_outliers(valid, threshold)
    unique_log = validate_unique_date_series(flagged)
    return PreprocessingResult(flagged, (dedup_log, invalid_log, outlier_log, unique_log))


def _price_token(value: object) -> str | None:
    """Kembalikan token numerik setelah prosedur format Indonesia, atau None untuk token missing."""
    if _is_missing(value):
        return None
    text = str(value).strip()
    if text.casefold() in PRICE_MISSING_TOKENS:
        return None
    if text[:2].casefold() == "rp":
        text = text[2:].strip()
    # Spasi sumber tidak bermakna di dalam angka (termasuk NBSP dan narrow NBSP).
    text = "".join(text.split())
    # Koma adalah desimal. Titik hanya diterima untuk kelompok ribuan tiga digit.
    if "." in text:
        integer_part, comma, decimal_part = text.partition(",")
        if comma and ("," in decimal_part or not decimal_part.isdigit()):
            return "!" + text
        if not comma:
            decimal_part = ""
        groups = integer_part.lstrip("+-").split(".")
        if not groups or not groups[0].isdigit() or any(len(group) != 3 or not group.isdigit()
                                                       for group in groups[1:]):
            return "!" + text
        integer = "".join(groups)
        sign = "-" if text.startswith("-") else "+" if text.startswith("+") else ""
        return sign + integer + ("." + decimal_part if comma else "")
    return text.replace(",", ".")


def _price_anomaly_warnings(raw: pd.Series, source: pd.Series | None) -> tuple[PriceWarning, ...]:
    """Deteksi token bertitik yang bukan pengelompokan ribuan sah; tidak mengubah nilainya."""
    groups: dict[object, list[tuple[int, object, object]]] = {}
    for position, (index, value) in enumerate(raw.items()):
        if _is_missing(value):
            continue
        token = str(value).strip()
        if token[:2].casefold() == "rp":
            token = token[2:].strip()
        token = "".join(token.split())
        if "," in token or "." not in token:
            continue
        integer_part = token.lstrip("+-")
        parts = integer_part.split(".")
        valid_thousands = (len(parts) > 1 and parts[0].isdigit() and
                           all(group.isdigit() and len(group) == 3 for group in parts[1:]))
        if valid_thousands:
            continue
        key = source.iloc[position] if source is not None else "(seluruh kolom)"
        groups.setdefault(key, []).append((position, index, value, "invalid_grouping"))

    warnings: list[PriceWarning] = []
    for group, entries in groups.items():
        examples = tuple(
            f"sumber={group!r}, baris {position + 1} (indeks {index!r}): {value!r}"
            for position, index, value, _ in entries
        )
        warnings.append(PriceWarning(
            "W-PRE-PRICE-FORMAT",
            "Titik pada harga tidak membentuk kelompok ribuan tiga digit yang valid; nilai tidak diinterpretasikan.",
            examples,
        ))
    return tuple(warnings)


def parse_price_column(df: pd.DataFrame, column: str = "harga_raw", *,
                       output_column: str = "price_idr") -> PriceParseResult:
    """Parse harga Indonesia ke ``float64``; kolom mentah dipertahankan dan pola mencurigakan dilaporkan.

    Titik hanya dihapus bila membentuk kelompok ribuan tiga digit yang valid; koma menjadi desimal sesuai data-spec §5.2.
    Token yang bukan angka setelah transformasi menimbulkan ``DataValidationError``; hanya token missing resmi
    yang menjadi NaN. Fungsi tidak menolak nol atau harga negatif karena kebijakan itu milik T3.4.
    """
    if not df.columns.is_unique:
        raise _fail("Nama kolom duplikat pada DataFrame; parsing harga dibatalkan.", "E-PRE-COLUMNS")
    if column not in df.columns:
        raise _fail(f"Kolom harga '{column}' tidak ditemukan.", "E-PRE-COLUMNS")
    if output_column in df.columns:
        raise _fail(f"Kolom keluaran harga '{output_column}' sudah ada; tidak ditimpa.", "E-PRE-COLUMNS")

    raw = df[column]
    source = df["source_name"] if "source_name" in df.columns else None
    warnings = _price_anomaly_warnings(raw, source)
    parsed: list[float] = []
    invalid: list[str] = []
    for position, (index, value) in enumerate(raw.items()):
        token = _price_token(value)
        if token is None:
            parsed.append(float("nan"))
        elif not _PRICE_NUMBER.fullmatch(token):
            invalid.append(f"baris {position + 1} (indeks {index!r}): {value!r}")
            parsed.append(float("nan"))
        else:
            try:
                parsed.append(float(token))
            except (ValueError, OverflowError):
                invalid.append(f"baris {position + 1} (indeks {index!r}): {value!r}")
                parsed.append(float("nan"))
    if invalid:
        raise _fail(f"{len(invalid)} nilai harga di kolom '{column}' tidak sesuai format angka Indonesia. "
                    f"Contoh: {'; '.join(invalid)}.", "E-PRE-PRICE")
    out = df.copy()
    out[output_column] = pd.Series(parsed, index=df.index, dtype="float64")
    return PriceParseResult(out, warnings)


def _mapping_records(mapping: pd.DataFrame | Sequence[Mapping[str, Any]], name: str,
                     required: Sequence[str]) -> list[dict[str, Any]]:
    if isinstance(mapping, pd.DataFrame):
        records = mapping.to_dict(orient="records")
    else:
        if isinstance(mapping, (str, bytes)):
            raise _fail(f"{name} harus berupa DataFrame atau koleksi record mapping.", "E-PRE-MAPPING")
        try:
            records = [dict(row) for row in mapping]
        except (TypeError, ValueError):
            raise _fail(f"{name} harus berupa DataFrame atau koleksi record mapping.", "E-PRE-MAPPING") from None
    if not records:
        raise _fail(f"{name} kosong; pemetaan tidak dapat dijalankan.", "E-PRE-MAPPING")
    for position, row in enumerate(records, start=1):
        missing = sorted(set(required) - set(row))
        if missing:
            raise _fail(f"{name}, record {position}, tidak memuat kolom wajib: {missing}.", "E-PRE-MAPPING")
    return records


def _key(value: object) -> str:
    return str(value).strip().casefold()


def _target_flag(value: object, field: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = _key(value)
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise _fail(f"Nilai '{field}' pada mapping harus true/false; diterima {value!r}.", "E-PRE-MAPPING")


def map_source_names(df: pd.DataFrame, source_name: str,
                     commodity_mapping: pd.DataFrame | Sequence[Mapping[str, Any]],
                     region_mapping: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Petakan label sumber ke ID/nama kanonis tanpa mengubah label aslinya.

    Mapping dan ``source_name`` diberikan pemanggil (biasanya dari manifest); fungsi transformasi tidak membaca file.
    Nama dicocokkan dengan ``casefold()``. Level harga dan satuan mentah ikut diverifikasi agar definisi berbeda
    tidak tersamarkan sebagai komoditas yang sama.
    """
    if not isinstance(source_name, str) or not source_name.strip():
        raise _fail("source_name wajib diberikan untuk memilih baris mapping yang benar.", "E-PRE-MAPPING")
    if not df.columns.is_unique:
        raise _fail("Nama kolom duplikat pada DataFrame; pemetaan dibatalkan.", "E-PRE-COLUMNS")
    required_input = ("commodity_name_source", "region_name_source", "tingkat_harga", "satuan")
    missing_input = [column for column in required_input if column not in df.columns]
    if missing_input:
        raise _fail(f"Kolom sumber untuk mapping tidak ditemukan: {missing_input}.", "E-PRE-COLUMNS")
    outputs = ("commodity_id", "commodity_name_canonical", "region_id", "region_name_canonical",
               "price_level", "unit", "series_id", "is_commodity_modeling_target", "is_region_modeling_target")
    collisions = [column for column in outputs if column in df.columns]
    if collisions:
        raise _fail(f"Kolom hasil mapping sudah ada; tidak ditimpa: {collisions}.", "E-PRE-COLUMNS")

    commodities = _mapping_records(
        commodity_mapping, "commodity_mapping",
        ("source_name", "commodity_name_source", "commodity_id", "canonical_name", "price_level_source",
         "price_level_canonical", "unit", "raw_unit", "is_modeling_target"),
    )
    regions = _mapping_records(
        region_mapping, "region_mapping",
        ("source_name", "region_name_source", "region_id", "canonical_region_name", "is_modeling_target"),
    )

    def index_mapping(records: list[dict[str, Any]], label_field: str, mapping_name: str) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        duplicates: list[str] = []
        for row in records:
            if _key(row["source_name"]) != _key(source_name):
                continue
            key = _key(row[label_field])
            if key in result:
                duplicates.append(str(row[label_field]))
            else:
                result[key] = row
        if duplicates:
            raise _fail(f"{mapping_name} ambigu atau duplikat untuk source_name={source_name!r}: "
                        f"{sorted(set(duplicates))}.", "E-PRE-MAPPING")
        return result

    commodity_by_name = index_mapping(commodities, "commodity_name_source", "commodity_mapping")
    region_by_name = index_mapping(regions, "region_name_source", "region_mapping")
    if not commodity_by_name:
        raise _fail(f"source_name {source_name!r} tidak ada di commodity_mapping.", "E-PRE-MAPPING")
    if not region_by_name:
        raise _fail(f"source_name {source_name!r} tidak ada di region_mapping.", "E-PRE-MAPPING")

    commodity_rows: list[dict[str, Any] | None] = []
    region_rows: list[dict[str, Any] | None] = []
    unknown_commodities: set[str] = set()
    unknown_regions: set[str] = set()
    category_mismatches: set[str] = set()
    for _, row in df.iterrows():
        commodity = commodity_by_name.get(_key(row["commodity_name_source"]))
        region = region_by_name.get(_key(row["region_name_source"]))
        if commodity is None:
            unknown_commodities.add(str(row["commodity_name_source"]))
        elif (_key(row["tingkat_harga"]) != _key(commodity["price_level_source"]) or
              _key(row["satuan"]) != _key(commodity["raw_unit"])):
            category_mismatches.add(
                f"komoditas={row['commodity_name_source']!r}, tingkat_harga={row['tingkat_harga']!r}, "
                f"satuan={row['satuan']!r} (mapping: {commodity['price_level_source']!r}, {commodity['raw_unit']!r})"
            )
        if region is None:
            unknown_regions.add(str(row["region_name_source"]))
        commodity_rows.append(commodity)
        region_rows.append(region)
    if unknown_commodities or unknown_regions:
        problems = []
        if unknown_commodities:
            problems.append(f"komoditas tidak dikenal: {sorted(unknown_commodities)}")
        if unknown_regions:
            problems.append(f"wilayah tidak dikenal: {sorted(unknown_regions)}")
        if category_mismatches:
            problems.append(f"tingkat harga/satuan tidak cocok dengan mapping: {sorted(category_mismatches)}")
        raise _fail("Nama sumber tidak terpetakan; pipeline dihentikan. " + "; ".join(problems) + ".",
                    "E-PRE-MAPPING")
    if category_mismatches:
        raise _fail("Tingkat harga atau satuan berbeda dari definisi mapping; pipeline dihentikan. "
                    f"{sorted(category_mismatches)}.", "E-PRE-MAPPING")

    out = df.copy()
    out["commodity_id"] = [row["commodity_id"] for row in commodity_rows if row is not None]
    out["commodity_name_canonical"] = [row["canonical_name"] for row in commodity_rows if row is not None]
    out["region_id"] = [row["region_id"] for row in region_rows if row is not None]
    out["region_name_canonical"] = [row["canonical_region_name"] for row in region_rows if row is not None]
    out["price_level"] = [row["price_level_canonical"] for row in commodity_rows if row is not None]
    out["unit"] = [row["unit"] for row in commodity_rows if row is not None]
    out["is_commodity_modeling_target"] = [
        _target_flag(row["is_modeling_target"], "commodity.is_modeling_target") for row in commodity_rows if row is not None
    ]
    out["is_region_modeling_target"] = [
        _target_flag(row["is_modeling_target"], "region.is_modeling_target") for row in region_rows if row is not None
    ]
    out["series_id"] = [f"{commodity}__{region}__{level}"
                         for commodity, region, level in zip(out["commodity_id"], out["region_id"], out["price_level"])]
    return out


def filter_scope(df: pd.DataFrame, data_spec_config: Mapping[str, Any]) -> ScopeFilterResult:
    """Pertahankan hanya identitas kanonis target yang ditetapkan dalam ``data_spec_config['scope']``.

    Data harus lebih dulu dipetakan lewat :func:`map_source_names`. Baris di luar cakupan dibuang dengan laporan
    jumlah sebelum/sesudah dan satu alasan utama per baris; tidak ada pencocokan nama bebas di tahap filter.
    """
    if not isinstance(data_spec_config, Mapping) or not isinstance(data_spec_config.get("scope"), Mapping):
        raise _fail("data_spec_config harus memuat objek scope yang valid.", "E-PRE-SCOPE")
    scope = data_spec_config["scope"]
    required_scope = ("commodities", "region_id", "price_level", "unit")
    missing = [key for key in required_scope if key not in scope]
    if missing:
        raise _fail(f"Konfigurasi scope tidak memuat kunci wajib: {missing}.", "E-PRE-SCOPE")
    required_columns = ("commodity_id", "region_id", "price_level", "unit",
                        "is_commodity_modeling_target", "is_region_modeling_target", "series_id")
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise _fail(f"Data belum dipetakan atau kolom identitas tidak lengkap: {missing_columns}.", "E-PRE-SCOPE")

    if isinstance(scope["commodities"], (str, bytes)):
        raise _fail("scope.commodities harus berupa koleksi ID, bukan string tunggal.", "E-PRE-SCOPE")
    try:
        configured_commodities = list(scope["commodities"])
    except TypeError:
        raise _fail("scope.commodities harus berupa koleksi ID.", "E-PRE-SCOPE") from None
    if not configured_commodities:
        raise _fail("scope.commodities tidak boleh kosong.", "E-PRE-SCOPE")
    commodity_ids = {_key(value) for value in configured_commodities}
    region_id, price_level, unit = (_key(scope[key]) for key in ("region_id", "price_level", "unit"))
    expected_series = df.apply(
        lambda row: f"{row['commodity_id']}__{row['region_id']}__{row['price_level']}", axis=1
    )
    mismatched = expected_series.map(_key).ne(df["series_id"].map(_key))
    if mismatched.any():
        details = [
            f"baris {position + 1} (indeks {df.index[position]!r}): series_id={df.iloc[position]['series_id']!r}, "
            f"identitas=({df.iloc[position]['commodity_id']!r}, {df.iloc[position]['region_id']!r}, "
            f"{df.iloc[position]['price_level']!r}), diharapkan={expected_series.iloc[position]!r}"
            for position in range(len(df)) if bool(mismatched.iloc[position])
        ]
        raise _fail("series_id tidak konsisten dengan identitas kanonis: " + "; ".join(details) + ".",
                    "E-PRE-SCOPE")
    commodity_target = df["is_commodity_modeling_target"].map(
        lambda value: _target_flag(value, "is_commodity_modeling_target")
    )
    region_target = df["is_region_modeling_target"].map(
        lambda value: _target_flag(value, "is_region_modeling_target")
    )
    keep = (
        commodity_target & region_target &
        df["commodity_id"].map(_key).isin(commodity_ids) & df["region_id"].map(_key).eq(region_id) &
        df["price_level"].map(_key).eq(price_level) & df["unit"].map(_key).eq(unit)
    )

    reasons: dict[str, int] = {}
    for position in range(len(df)):
        if bool(keep.iloc[position]):
            continue
        row = df.iloc[position]
        if not bool(commodity_target.iloc[position]):
            reason = "commodity_not_modeling_target"
        elif not bool(region_target.iloc[position]):
            reason = "region_not_modeling_target"
        elif _key(row["commodity_id"]) not in commodity_ids:
            reason = "commodity_outside_scope"
        elif _key(row["region_id"]) != region_id:
            reason = "region_outside_scope"
        elif _key(row["price_level"]) != price_level:
            reason = "price_level_outside_scope"
        else:
            reason = "unit_outside_scope"
        reasons[reason] = reasons.get(reason, 0) + 1

    filtered = df.loc[keep].copy()
    report = ScopeFilterReport(
        rows_before=len(df), rows_after=len(filtered), rows_excluded=len(df) - len(filtered),
        excluded_by_reason=dict(sorted(reasons.items())),
    )
    return ScopeFilterResult(filtered, report)
