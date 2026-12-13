"""T3.2 — tes unit src/preprocessing.py (normalisasi kolom, normalisasi teks, parse tanggal).

Semua DataFrame sintetis; tidak ada I/O. Tiap tes mengisolasi satu mekanisme: tes kegagalan parse memakai
``retrieved_at`` jauh di masa depan (agar cek 'masa depan' tidak ikut menolak), dan tes 'melewati retrieved_at'
hanya memakai tanggal yang sah secara format.
"""

from __future__ import annotations

import ast
import inspect
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import preprocessing as pp
from src.errors import DataValidationError

pytestmark = pytest.mark.unit

NBSP = "\u00a0"
FAR = "2099-12-31"                                  # retrieved_at yang tidak pernah memicu cek 'masa depan'


def frame(values, column="tanggal_raw", index=None) -> pd.DataFrame:
    return pd.DataFrame({column: values}, index=index, dtype="str")


def parse(values, fmt="%d/%m/%Y", retrieved_at=FAR, **kw) -> pd.DataFrame:
    return pp.parse_date_column(frame(values), "tanggal_raw", fmt, retrieved_at, **kw)


def dates(out: pd.DataFrame) -> list[str]:
    return out["date"].dt.strftime("%Y-%m-%d").tolist()


# ============================================================================= normalize_column_names
def test_columns_lowercased_and_stripped():
    out = pp.normalize_column_names(pd.DataFrame(columns=["  Tanggal ", "HARGA_RP_KG", "Komoditas"]))
    assert list(out.columns) == ["tanggal", "harga_rp_kg", "komoditas"]


def test_columns_spaces_become_underscores_and_runs_collapse():
    out = pp.normalize_column_names(pd.DataFrame(columns=["Tingkat   Harga", "tanggal raw"]))
    assert list(out.columns) == ["tingkat_harga", "tanggal_raw"]


@pytest.mark.parametrize("name", [f"harga{NBSP}rp", f"{NBSP}harga rp{NBSP}", "harga\u2009rp", "harga\trp"])
def test_columns_nonbreaking_and_special_spaces_treated_as_space(name):
    assert list(pp.normalize_column_names(pd.DataFrame(columns=[name])).columns) == ["harga_rp"]


def test_columns_zero_width_characters_removed():
    assert list(pp.normalize_column_names(pd.DataFrame(columns=["har\u200bga\ufeff"])).columns) == ["harga"]


def test_columns_diacritics_removed():
    assert list(pp.normalize_column_names(pd.DataFrame(columns=["Komodítas", "Wilâyah"])).columns) == ["komoditas", "wilayah"]


def test_columns_non_string_names_are_stringified():
    assert list(pp.normalize_column_names(pd.DataFrame(columns=[1, "A"])).columns) == ["1", "a"]


def test_columns_order_values_and_input_unchanged():
    df = pd.DataFrame({" B ": ["x"], "A": ["y"]})
    before = df.copy()
    out = pp.normalize_column_names(df)
    assert list(out.columns) == ["b", "a"] and out.iloc[0].tolist() == ["x", "y"]
    pd.testing.assert_frame_equal(df, before)                      # masukan tidak diubah


def test_columns_values_are_not_normalized_here():
    out = pp.normalize_column_names(pd.DataFrame({"Kolom": [f" a{NBSP}b "]}))
    assert out["kolom"].iloc[0] == f" a{NBSP}b "


@pytest.mark.parametrize("names", [["Tanggal", "tanggal "], ["a b", "a_b"], [f"Harga{NBSP}Rp", "harga rp"],
                                   ["Komodítas", "komoditas"]])
def test_columns_duplicate_after_normalization_rejected(names):
    with pytest.raises(DataValidationError) as exc:
        pp.normalize_column_names(pd.DataFrame(columns=names))
    assert exc.value.code == "E-PRE-COLUMNS" and "duplikat" in str(exc.value)
    assert repr(names[0]) in str(exc.value) and repr(names[1]) in str(exc.value)    # menyebut kolom asal


@pytest.mark.parametrize("names", [[" "], [NBSP], [""], ["\u200b"]])
def test_columns_empty_after_normalization_rejected(names):
    with pytest.raises(DataValidationError) as exc:
        pp.normalize_column_names(pd.DataFrame(columns=names))
    assert exc.value.code == "E-PRE-COLUMNS" and "kosong" in str(exc.value)


def test_columns_empty_frame_ok():
    assert list(pp.normalize_column_names(pd.DataFrame()).columns) == []


# ============================================================================= normalize_text
def test_text_strip_and_collapse():
    out = pp.normalize_text(frame(["  Beras   Medium  ", "Telur\tAyam\nRas"], "komoditas"))
    assert out["komoditas"].tolist() == ["Beras Medium", "Telur Ayam Ras"]


def test_text_nonbreaking_spaces_become_regular_spaces():
    out = pp.normalize_text(frame([f"{NBSP}Cabai{NBSP}{NBSP}Merah{NBSP}", "Rp\u202fkg"], "x"))
    assert out["x"].tolist() == ["Cabai Merah", "Rp kg"]


def test_text_zero_width_characters_removed():
    assert pp.normalize_text(frame(["Be\u200bras\ufeff"], "x"))["x"].iloc[0] == "Beras"


def test_text_case_is_not_changed_by_default():
    out = pp.normalize_text(frame(["BERAS medium", "Sumatera Utara"], "x"))
    assert out["x"].tolist() == ["BERAS medium", "Sumatera Utara"]


def test_text_casefold_only_for_requested_columns():
    df = pd.DataFrame({"komoditas": ["Beras MEDIUM"], "wilayah": ["Sumatera Utara"]})
    out = pp.normalize_text(df, casefold=["komoditas"])
    assert out["komoditas"].iloc[0] == "beras medium" and out["wilayah"].iloc[0] == "Sumatera Utara"


def test_text_casefold_applies_even_if_column_not_in_columns_subset():
    df = pd.DataFrame({"a": [" X "], "b": [" Y "]})
    out = pp.normalize_text(df, columns=["a"], casefold=["b"])
    assert out["a"].iloc[0] == "X" and out["b"].iloc[0] == "y"


def test_text_meaning_preserved_punctuation_digits_and_units():
    values = ["Rp/kg", "13.604", "12,050", "Konsumen (Pasar Tradisional)", "-", ""]
    assert pp.normalize_text(frame(values, "x"))["x"].tolist() == values


def test_text_no_mapping_or_renaming_of_values():
    out = pp.normalize_text(frame(["Beras Kualitas Medium I"], "komoditas"))
    assert out["komoditas"].iloc[0] == "Beras Kualitas Medium I"           # tidak menjadi 'beras_medium'


def test_text_empty_string_and_missing_values_stay():
    df = pd.DataFrame({"x": ["", None, "a "]}, dtype="object")
    out = pp.normalize_text(df)
    assert out["x"].iloc[0] == "" and pd.isna(out["x"].iloc[1]) and out["x"].iloc[2] == "a"


def test_text_columns_subset_leaves_others_untouched():
    df = pd.DataFrame({"a": ["  x "], "b": ["  y "]})
    out = pp.normalize_text(df, columns=["a"])
    assert out["a"].iloc[0] == "x" and out["b"].iloc[0] == "  y "


def test_text_input_not_mutated_and_shape_kept():
    df = pd.DataFrame({"a": [" x "], "b": [f"{NBSP}y"]})
    before = df.copy()
    out = pp.normalize_text(df)
    pd.testing.assert_frame_equal(df, before)
    assert out.shape == df.shape and list(out.columns) == ["a", "b"]


def test_text_unknown_columns_rejected():
    df = pd.DataFrame({"a": ["x"]})
    for kwargs in ({"columns": ["zzz"]}, {"casefold": ["zzz"]}):
        with pytest.raises(DataValidationError) as exc:
            pp.normalize_text(df, **kwargs)
        assert exc.value.code == "E-PRE-COLUMNS" and "zzz" in str(exc.value)


def test_text_empty_frame_ok():
    assert pp.normalize_text(pd.DataFrame({"a": []}, dtype="str")).shape == (0, 1)


# ============================================================================= parse_date_column: format eksplisit
@pytest.mark.parametrize("fmt,value", [
    ("%d-%m-%Y", "05-03-2024"), ("%d/%m/%Y", "05/03/2024"), ("%Y-%m-%d", "2024-03-05"),
    ("%d %b %Y", "05 Mar 2024"), ("%d %B %Y", "05 Maret 2024"), ("%d-%b-%Y", "05-Mar-2024"),
])
def test_supported_explicit_formats(fmt, value):
    assert dates(parse([value], fmt)) == ["2024-03-05"]


def test_real_source_shapes():
    kementan = parse(["01-01-2024", "31-12-2025"], "%d-%m-%Y")            # panel Kementan
    pihps = parse(["02/01/2023", "29/02/2024"], "%d/%m/%Y")               # PIHPS BI
    assert dates(kementan) == ["2024-01-01", "2025-12-31"] and dates(pihps) == ["2023-01-02", "2024-02-29"]


def test_explicit_format_decides_day_vs_month_not_a_guess():
    assert dates(parse(["03/04/2024"], "%d/%m/%Y")) == ["2024-04-03"]      # 3 April
    assert dates(parse(["03/04/2024"], "%m/%d/%Y")) == ["2024-03-04"]      # 4 Maret: format yang menentukan
    with pytest.raises(DataValidationError):                              # 13 bukan bulan: tidak 'diperbaiki' diam-diam
        parse(["13/01/2024"], "%m/%d/%Y")


def test_no_dayfirst_parameter_exists():
    assert "dayfirst" not in inspect.signature(pp.parse_date_column).parameters
    assert "dayfirst" not in inspect.getsource(pp)


@pytest.mark.parametrize("fmt", ["", "   ", None, 123])
def test_missing_format_rejected(fmt):
    with pytest.raises(DataValidationError) as exc:
        parse(["01/01/2024"], fmt)
    assert exc.value.code == "E-PRE-DATE" and "Format tanggal eksplisit wajib" in str(exc.value)


@pytest.mark.parametrize("fmt,value", [               # nilai SENGAJA cocok dengan format pendek: hanya cek format yang bisa menolak
    ("%Y", "2024"), ("%d/%m", "05/03"), ("%m/%Y", "03/2024"), ("%d/%Y", "05/2024"), ("%d %b", "05 Mar"),
    ("%y-%m-%d", "24-03-05"), ("%Y-%m", "2024-03"),
])
def test_incomplete_format_rejected_even_when_values_would_parse(fmt, value):
    with pytest.raises(DataValidationError) as exc:
        parse([value], fmt)
    assert exc.value.code == "E-PRE-DATE" and "harus memuat" in str(exc.value) and "gagal diparse" not in str(exc.value)


# ============================================================================= parse_date_column: nama bulan Indonesia
MONTH_CASES = [("Jan", 1), ("Januari", 1), ("Feb", 2), ("Februari", 2), ("Mar", 3), ("Maret", 3), ("Apr", 4),
               ("April", 4), ("Mei", 5), ("Jun", 6), ("Juni", 6), ("Jul", 7), ("Juli", 7), ("Agu", 8), ("Agt", 8),
               ("Agustus", 8), ("Sep", 9), ("Sept", 9), ("September", 9), ("Okt", 10), ("Oktober", 10), ("Nov", 11),
               ("November", 11), ("Des", 12), ("Desember", 12)]


@pytest.mark.parametrize("name,number", MONTH_CASES)
@pytest.mark.parametrize("variant", [str.title, str.upper, str.lower])
def test_all_indonesian_month_names_and_case_variants(name, number, variant):
    out = parse([f"07 {variant(name)} 2024"], "%d %b %Y")
    assert dates(out) == [f"2024-{number:02d}-07"]


def test_table_covers_every_month_exactly():
    assert sorted(set(pp.INDONESIAN_MONTHS.values())) == list(range(1, 13))
    assert {pp.INDONESIAN_MONTHS[k] for k in ("agu", "agt")} == {8} and pp.INDONESIAN_MONTHS["okt"] == 10


def test_month_names_need_a_month_name_format():
    with pytest.raises(DataValidationError):                              # %m menuntut angka; nama tidak dikonversi
        parse(["07/Agu/2024"], "%d/%m/%Y")


def test_unknown_or_english_month_word_rejected():
    for bad in ("07 Aug 2024", "07 Agx 2024", "07 Ags 2024", "07 Octo 2024", "07 Dec 2024"):
        with pytest.raises(DataValidationError):
            parse([bad], "%d %b %Y")


def test_numeric_month_is_still_read_as_month_when_name_format_is_given():
    """Perilaku yang didokumentasikan: bulan angka tidak ambigu (tetap hari-bulan-tahun), jadi diterima."""
    assert dates(parse(["07 08 2024"], "%d %b %Y")) == ["2024-08-07"]


# ============================================================================= parse_date_column: hasil
def test_output_dtype_midnight_and_new_column_only():
    out = parse(["05/03/2024"])
    assert out["date"].dtype == "datetime64[ns]"
    assert out["date"].iloc[0] == pd.Timestamp("2024-03-05 00:00:00") and out["date"].dt.tz is None


def test_raw_column_preserved_and_input_not_mutated():
    df = frame(["05/03/2024", "06/03/2024"])
    before = df.copy()
    out = pp.parse_date_column(df, "tanggal_raw", "%d/%m/%Y", FAR)
    assert out["tanggal_raw"].tolist() == ["05/03/2024", "06/03/2024"]    # informasi mentah tetap ada
    pd.testing.assert_frame_equal(df, before)
    assert "date" not in df.columns and list(out.columns) == ["tanggal_raw", "date"]


def test_other_columns_row_order_and_index_preserved():
    df = pd.DataFrame({"tanggal_raw": ["02/01/2024", "01/01/2024"], "harga_raw": ["13.604", "-"]}, index=[7, 3])
    out = pp.parse_date_column(df, "tanggal_raw", "%d/%m/%Y", FAR, output_column="tgl")
    assert list(out.index) == [7, 3] and out["harga_raw"].tolist() == ["13.604", "-"]
    assert out["tgl"].dt.day.tolist() == [2, 1]                            # urutan tidak diubah, tidak diurutkan


def test_empty_frame_returns_empty_datetime_without_error():
    out = parse([])
    assert len(out) == 0 and out["date"].dtype == "datetime64[ns]"


def test_missing_source_column_or_existing_output_column_rejected():
    with pytest.raises(DataValidationError) as exc:
        pp.parse_date_column(frame(["01/01/2024"], "lain"), "tanggal_raw", "%d/%m/%Y", FAR)
    assert exc.value.code == "E-PRE-COLUMNS" and "tanggal_raw" in str(exc.value)
    with pytest.raises(DataValidationError) as exc:
        pp.parse_date_column(frame(["01/01/2024"]), "tanggal_raw", "%d/%m/%Y", FAR, output_column="tanggal_raw")
    assert exc.value.code == "E-PRE-COLUMNS" and "tidak ditimpa" in str(exc.value)


# ============================================================================= parse_date_column: nilai tidak valid
@pytest.mark.parametrize("bad", ["31/02/2024", "29/02/2023", "00/01/2024", "32/01/2024", "01/13/2024", "abc", "01-01-2024",
                                 "01/01/24", "01/01/2024 extra", " 01/01/2024", "01/01/2024 ", "2024/01/01", "1.1.2024"])
def test_unparseable_values_raise_with_example(bad):
    with pytest.raises(DataValidationError) as exc:
        parse(["05/03/2024", bad])
    msg = str(exc.value)
    assert exc.value.code == "E-PRE-DATE" and "gagal diparse" in msg
    assert "baris 2" in msg and repr(bad) in msg and "%d/%m/%Y" in msg and "tanggal_raw" in msg
    assert "melewati" not in msg                                           # ditolak karena parse, bukan masa depan


@pytest.mark.parametrize("empty", ["", "   ", None, float("nan")])
def test_empty_or_missing_date_values_are_errors_not_dropped(empty):
    df = pd.DataFrame({"tanggal_raw": ["05/03/2024", empty]}, dtype="object")
    with pytest.raises(DataValidationError) as exc:
        pp.parse_date_column(df, "tanggal_raw", "%d/%m/%Y", FAR)
    assert "baris 2" in str(exc.value) and "1 dari 2" in str(exc.value)


def test_error_reports_count_and_limits_examples():
    values = [f"99/01/2024"] * 8 + ["05/03/2024"]
    with pytest.raises(DataValidationError) as exc:
        parse(values, max_examples=3)
    msg = str(exc.value)
    assert "8 dari 9" in msg and "baris 1 " in msg and "baris 3 " in msg and "baris 4 " not in msg


def test_error_mentions_index_label_not_only_position():
    df = frame(["05/03/2024", "99/99/2024"], index=[100, 205])
    with pytest.raises(DataValidationError) as exc:
        pp.parse_date_column(df, "tanggal_raw", "%d/%m/%Y", FAR)
    assert "baris 2 (indeks 205)" in str(exc.value)


def test_failure_returns_nothing_partial():
    df = frame(["05/03/2024", "bukan tanggal"])
    with pytest.raises(DataValidationError):
        pp.parse_date_column(df, "tanggal_raw", "%d/%m/%Y", FAR)
    assert list(df.columns) == ["tanggal_raw"]                              # tidak ada kolom keluaran setengah jadi


# ============================================================================= parse_date_column: retrieved_at
def test_dates_after_retrieved_at_rejected_with_example():
    with pytest.raises(DataValidationError) as exc:
        parse(["10/01/2024", "12/01/2024", "13/01/2024"], retrieved_at="2024-01-11")
    msg = str(exc.value)
    assert exc.value.code == "E-PRE-DATE" and "melewati retrieved_at (2024-01-11)" in msg
    assert "2 tanggal" in msg and "baris 2" in msg and "'12/01/2024'" in msg and "gagal diparse" not in msg


def test_boundary_same_day_as_retrieved_at_is_allowed_but_next_day_is_not():
    assert dates(parse(["11/01/2024"], retrieved_at="2024-01-11")) == ["2024-01-11"]
    with pytest.raises(DataValidationError):
        parse(["12/01/2024"], retrieved_at="2024-01-11")


def test_retrieved_at_time_of_day_does_not_matter():
    assert dates(parse(["11/01/2024"], retrieved_at="2024-01-11T00:00:01+07:00")) == ["2024-01-11"]
    assert dates(parse(["11/01/2024"], retrieved_at="2024-01-11T23:59:59+07:00")) == ["2024-01-11"]


def test_retrieved_at_is_interpreted_in_wib_not_utc():
    # 2024-01-10 20:00 UTC = 2024-01-11 03:00 WIB -> 11 Jan sah, 12 Jan tidak
    assert dates(parse(["11/01/2024"], retrieved_at="2024-01-10T20:00:00+00:00")) == ["2024-01-11"]
    with pytest.raises(DataValidationError):
        parse(["12/01/2024"], retrieved_at="2024-01-10T20:00:00+00:00")
    # 2024-01-11 23:30 WIB (+07:00) tetap 11 Jan walau di UTC masih 16:30 hari yang sama
    assert dates(parse(["11/01/2024"], retrieved_at="2024-01-11T23:30:00+07:00")) == ["2024-01-11"]


@pytest.mark.parametrize("retrieved_at", [
    "2024-01-11", "  2024-01-11  ", "2024-01-11T21:39:29+07:00", " 2024-01-11T21:39:29+07:00 ", "2024-01-10T20:00:00Z",
    datetime(2024, 1, 11, 2, 0, tzinfo=timezone(timedelta(hours=7))), date(2024, 1, 11),
    pd.Timestamp("2024-01-11 08:00", tz="Asia/Jakarta"), pd.Timestamp("2024-01-10 20:00", tz="UTC"),
])
def test_retrieved_at_accepted_forms_all_mean_11_jan_wib(retrieved_at):
    assert dates(parse(["11/01/2024"], retrieved_at=retrieved_at)) == ["2024-01-11"]
    with pytest.raises(DataValidationError):
        parse(["12/01/2024"], retrieved_at=retrieved_at)


def test_system_date_is_never_used():
    assert dates(parse(["01/01/2099"], retrieved_at="2099-06-01")) == ["2099-01-01"]       # jauh setelah hari ini
    with pytest.raises(DataValidationError):
        parse(["01/01/2024"], retrieved_at="2020-01-01")                                    # sudah lampau secara nyata


@pytest.mark.parametrize("bad", ["kemarin", "", "2024-13-45", None, 20240111, 1.5])
def test_invalid_retrieved_at_rejected(bad):
    with pytest.raises(DataValidationError) as exc:
        parse(["01/01/2024"], retrieved_at=bad)
    assert exc.value.code == "E-PRE-DATE" and "retrieved_at" in str(exc.value)


# ============================================================================= langkah 1-4 berurutan + batas arsitektur
def test_steps_compose_on_messy_raw_like_input():
    raw = pd.DataFrame({f" Tanggal{NBSP}Raw ": [f"{NBSP}02/01/2023 "], "Komoditas": [f"Beras{NBSP}Kualitas   Medium I"],
                        "Harga Raw": ["12,050"]})
    out = pp.normalize_column_names(raw)
    out = pp.normalize_text(out)
    out = pp.parse_date_column(out, "tanggal_raw", "%d/%m/%Y", "2026-12-11T21:39:48+07:00")
    assert list(out.columns) == ["tanggal_raw", "komoditas", "harga_raw", "date"]
    assert out["komoditas"].iloc[0] == "Beras Kualitas Medium I" and out["harga_raw"].iloc[0] == "12,050"
    assert out["tanggal_raw"].iloc[0] == "02/01/2023" and dates(out) == ["2023-01-02"]


def test_parse_without_prior_text_normalization_does_not_guess():
    with pytest.raises(DataValidationError):
        parse([f"{NBSP}02/01/2023"])                                        # urutan langkah 3 -> 4 itu wajib


def test_module_has_no_file_io_and_no_forbidden_imports():
    source = (Path(pp.__file__)).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"os", "pathlib", "io", "csv", "shutil", "tempfile", "glob", "src.data_loader", "gradio"}
    assert "data_loader" not in source.replace("data_loader.load_raw_dataset", "")      # hanya disebut di docstring
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "open" not in called
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"read_csv", "to_csv", "read_text", "write_text", "now", "today", "utcnow"}   # tanpa I/O & jam sistem


# ============================================================================= koreksi T3.2: karakter tak terlihat (R-04)
INVISIBLE = [("U+200B", "\u200b"), ("U+200C", "\u200c"), ("U+200D", "\u200d"), ("U+2060", "\u2060"),
             ("U+FEFF", "\ufeff")]


@pytest.mark.parametrize("label,char", INVISIBLE, ids=[label for label, _ in INVISIBLE])
def test_each_invisible_char_removed_from_column_names(label, char):
    out = pp.normalize_column_names(pd.DataFrame(columns=[f"har{char}ga"]))
    assert list(out.columns) == ["harga"]


@pytest.mark.parametrize("label,char", INVISIBLE, ids=[label for label, _ in INVISIBLE])
def test_each_invisible_char_removed_from_text_values(label, char):
    assert pp.normalize_text(frame([f"Be{char}ras"], "x"))["x"].iloc[0] == "Beras"


def test_invisible_and_special_spaces_are_escapes_not_literals_in_source_and_tests():
    for path in (Path(pp.__file__), Path(__file__)):
        bad = sorted({hex(ord(c)) for c in path.read_text(encoding="utf-8")
                      if unicodedata.category(c) in ("Cf", "Zs", "Zl", "Zp") and c != " "})
        assert not bad, f"{path.name} memuat karakter tak terlihat literal: {bad}"


# ============================================================================= koreksi T3.2: normalisasi Unicode
def test_text_nfc_composes_decomposed_accents():
    composed, decomposed = "Café", "Café"
    out = pp.normalize_text(frame([decomposed, composed], "x"))
    assert out["x"].tolist() == [composed, composed]
    assert len(out["x"].iloc[0]) == 4                                       # benar-benar tergabung, bukan 5 titik kode


def test_text_does_not_apply_compatibility_folding_to_values():
    assert pp.normalize_text(frame(["ﬁx", "Ａ"], "x"))["x"].tolist() == ["ﬁx", "Ａ"]


def test_column_names_apply_compatibility_folding_nfkd():
    out = pp.normalize_column_names(pd.DataFrame(columns=["ﬁx", "Ａ１"]))
    assert list(out.columns) == ["fix", "a1"]                               # ligatur dan fullwidth -> ASCII


def test_casefold_parameter_uses_str_casefold_not_lower():
    out = pp.normalize_text(frame(["Straße"], "x"), casefold=["x"])
    assert out["x"].iloc[0] == "strasse"                                    # lower() akan menghasilkan 'straße'


# ============================================================================= koreksi T3.2: retrieved_at (C-3, R-02)
@pytest.mark.parametrize("missing", [None, np.nan, float("nan"), pd.NaT, pd.NA], ids=["None", "np.nan", "nan", "NaT", "NA"])
def test_missing_retrieved_at_rejected_and_never_disables_future_check(missing):
    with pytest.raises(DataValidationError) as exc:
        parse(["12/12/2026"], retrieved_at=missing)
    assert exc.value.code == "E-PRE-DATE" and "missing" in str(exc.value) and "retrieved_at" in str(exc.value)


@pytest.mark.parametrize("naive", [
    "2024-01-11T08:00:00", "2024-01-11 08:00", "20240111T0800", "20240111", datetime(2024, 1, 11, 8, 0),
    datetime(2024, 1, 11), pd.Timestamp("2024-01-11 08:00"), pd.Timestamp("2024-01-11"),
])
def test_datetime_with_time_but_without_timezone_rejected(naive):
    with pytest.raises(DataValidationError) as exc:
        parse(["01/01/2024"], retrieved_at=naive)                           # tanggal data sah; hanya retrieved_at yang salah
    assert exc.value.code == "E-PRE-DATE" and "zona waktu" in str(exc.value)


@pytest.mark.parametrize("bad", ["2024-13-45", "2024-02-30", "kemarin", "", "   ", 20240111, 1.5, True,
                                 np.datetime64("2024-01-11"), ["2024-01-11"]])
def test_other_invalid_retrieved_at_rejected_with_e_pre_date(bad):
    with pytest.raises(DataValidationError) as exc:
        parse(["01/01/2024"], retrieved_at=bad)
    assert exc.value.code == "E-PRE-DATE"


def test_retrieved_at_date_only_is_a_calendar_date_not_shifted_by_timezone():
    assert dates(parse(["11/01/2024"], retrieved_at="2024-01-11")) == ["2024-01-11"]
    with pytest.raises(DataValidationError):
        parse(["12/01/2024"], retrieved_at="2024-01-11")


def test_aware_offset_converted_to_jakarta_calendar_day():
    # 2024-01-11 18:00 UTC = 2024-01-12 01:00 WIB -> 12 Jan sah, 13 Jan tidak
    assert dates(parse(["12/01/2024"], retrieved_at="2024-01-11T18:00:00+00:00")) == ["2024-01-12"]
    with pytest.raises(DataValidationError):
        parse(["13/01/2024"], retrieved_at="2024-01-11T18:00:00+00:00")
    # 2024-01-11 23:30 -05:00 = 2024-01-12 11:30 WIB
    assert dates(parse(["12/01/2024"], retrieved_at="2024-01-11T23:30:00-05:00")) == ["2024-01-12"]


# ============================================================================= koreksi T3.2: tahun di luar rentang (R-01)
@pytest.mark.parametrize("year", [1500, 2300, 3024])
def test_year_outside_datetime64_ns_range_is_typed_error_with_row_and_raw_value(year):
    with pytest.raises(DataValidationError) as exc:
        parse(["05/03/2024", f"01/01/{year}"], retrieved_at="9999-12-31")   # cutoff jauh: bukan 'masa depan'
    msg = str(exc.value)
    assert exc.value.code == "E-PRE-DATE" and "luar rentang" in msg
    assert "baris 2 (indeks 1)" in msg and f"'01/01/{year}'" in msg
    assert "melewati" not in msg and "gagal diparse" not in msg             # hanya mekanisme rentang yang menolak


def test_datetime64_ns_range_boundaries_are_exact_at_midnight():
    assert dates(parse(["22/09/1677", "11/04/2262"], retrieved_at="9999-12-31")) == ["1677-09-22", "2262-04-11"]
    for value in ("21/09/1677", "12/04/2262"):
        with pytest.raises(DataValidationError) as exc:
            parse([value], retrieved_at="9999-12-31")
        assert "luar rentang" in str(exc.value)


def test_mixed_problems_are_all_reported_by_category_and_valid_rows_are_not():
    values = ["05/01/2024", "01/01/3024", "99/99/2024", "10/01/2024", "15/01/2024", "01/01/1500", ""]
    with pytest.raises(DataValidationError) as exc:
        parse(values, retrieved_at="2024-01-11")
    msg = str(exc.value)
    assert "2 dari 7 nilai" in msg and "baris 3 (indeks 2): '99/99/2024'; baris 7 (indeks 6): ''" in msg      # gagal parse
    assert "baris 2 (indeks 1): '01/01/3024'; baris 6 (indeks 5): '01/01/1500'" in msg                      # luar rentang
    assert "1 tanggal" in msg and "baris 5 (indeks 4): '15/01/2024'" in msg                                 # masa depan
    assert "baris 1 (" not in msg and "baris 4 (" not in msg                                                # baris valid tidak disebut


def test_max_examples_applies_per_category():
    values = ["01/01/3024", "01/01/3025", "99/99/2024", "98/98/2024"]
    with pytest.raises(DataValidationError) as exc:
        parse(values, retrieved_at="9999-12-31", max_examples=1)
    msg = str(exc.value)
    assert "baris 1 (" in msg and "baris 3 (" in msg and "baris 2 (" not in msg and "baris 4 (" not in msg


# ============================================================================= koreksi T3.2: komponen waktu (C-2, R-03)
TIME_FORMATS = [("%d/%m/%Y %H:%M", "11/01/2024 {h:02d}:{m:02d}"), ("%Y-%m-%d %H:%M:%S", "2024-01-11 {h:02d}:{m:02d}:00"),
                ("%d %b %Y %H:%M", "11 Jan 2024 {h:02d}:{m:02d}")]


@pytest.mark.parametrize("fmt,template", TIME_FORMATS)
def test_time_component_is_dropped_from_output_but_kept_in_raw_column(fmt, template):
    raw_values = [template.format(h=0, m=0), template.format(h=13, m=45), template.format(h=23, m=59)]
    out = parse(raw_values, fmt, retrieved_at="2099-01-01")                 # cutoff jauh: hanya normalisasi yang diuji
    assert out["date"].tolist() == [pd.Timestamp("2024-01-11")] * 3
    assert (out["date"] == out["date"].dt.normalize()).all() and out["date"].dtype == "datetime64[ns]"
    assert out["tanggal_raw"].tolist() == raw_values


@pytest.mark.parametrize("hour,minute", [(0, 0), (12, 30), (23, 59)])
def test_any_time_on_the_retrieved_at_day_is_accepted(hour, minute):
    out = parse([f"11/01/2024 {hour:02d}:{minute:02d}"], "%d/%m/%Y %H:%M", retrieved_at="2024-01-11")
    assert dates(out) == ["2024-01-11"]


@pytest.mark.parametrize("value", ["12/01/2024 00:00", "12/01/2024 00:01", "12/01/2024 23:59"])
def test_any_time_on_the_next_day_is_rejected(value):
    with pytest.raises(DataValidationError) as exc:
        parse([value], "%d/%m/%Y %H:%M", retrieved_at="2024-01-11")
    assert "melewati retrieved_at (2024-01-11)" in str(exc.value) and "gagal diparse" not in str(exc.value)


# ============================================================================= koreksi T3.2: validasi argumen (R-05, R-06, R-07)
@pytest.mark.parametrize("bad", [0, -1, True, False, 2.5, "3", None])
def test_max_examples_must_be_integer_at_least_one_even_for_valid_data(bad):
    with pytest.raises(DataValidationError) as exc:
        parse(["05/03/2024"], max_examples=bad)                              # data valid: hanya validasi argumen yang bisa menolak
    assert exc.value.code == "E-PRE-DATE" and "max_examples" in str(exc.value)


@pytest.mark.parametrize("good", [1, 2, np.int64(3)])
def test_max_examples_accepts_positive_integers(good):
    assert dates(parse(["05/03/2024"], max_examples=good)) == ["2024-03-05"]


def test_max_examples_one_lists_only_first_example():
    with pytest.raises(DataValidationError) as exc:
        parse(["99/01/2024", "98/01/2024"], max_examples=1)
    assert "baris 1 (" in str(exc.value) and "baris 2 (" not in str(exc.value)


SINGLE_LETTER_FRAME = pd.DataFrame({"k": [" x "], "komoditas": [" y "]})


@pytest.mark.parametrize("kwargs", [{"columns": "k"}, {"casefold": "k"}, {"columns": "komoditas"},
                                    {"casefold": "komoditas"}, {"columns": b"k"}])
def test_single_string_for_columns_or_casefold_is_rejected_even_if_it_names_a_column(kwargs):
    with pytest.raises(DataValidationError) as exc:
        pp.normalize_text(SINGLE_LETTER_FRAME, **kwargs)                    # 'k' ada: iterasi per-karakter akan lolos diam-diam
    assert exc.value.code == "E-PRE-COLUMNS" and "string tunggal" in str(exc.value)


@pytest.mark.parametrize("kwargs", [{"columns": 5}, {"casefold": 3.5}])
def test_non_iterable_columns_or_casefold_rejected(kwargs):
    with pytest.raises(DataValidationError) as exc:
        pp.normalize_text(SINGLE_LETTER_FRAME, **kwargs)
    assert exc.value.code == "E-PRE-COLUMNS" and "koleksi" in str(exc.value)


@pytest.mark.parametrize("collection", [["k"], ("k",), {"k"}, pd.Index(["k"])])
def test_collections_accepted_for_columns_and_casefold(collection):
    out = pp.normalize_text(SINGLE_LETTER_FRAME, columns=collection, casefold=collection)
    assert out["k"].iloc[0] == "x" and out["komoditas"].iloc[0] == " y "


@pytest.mark.parametrize("columns", [["t", "t"], ["t", "x", "x"], ["x", "t", "x"]])
def test_parse_rejects_duplicate_column_names_anywhere(columns):
    df = pd.DataFrame([["01/01/2024"] * len(columns)], columns=columns)     # semua nilai valid
    with pytest.raises(DataValidationError) as exc:
        pp.parse_date_column(df, "t", "%d/%m/%Y", FAR)
    assert exc.value.code == "E-PRE-COLUMNS" and "duplikat" in str(exc.value)


# ============================================================================= koreksi T3.2: skema Lapisan 1 (C-4)
RAW_COLUMNS = ["tanggal", "tanggal_raw", "komoditas", "wilayah", "tingkat_harga", "satuan", "harga_raw",
               "harga_rp_kg", "sumber", "url_sumber", "tanggal_unduh"]


def raw_frame() -> pd.DataFrame:
    return pd.DataFrame([["2024-01-01", "01-01-2024", "Beras Medium", "Sumatera Utara", "Konsumen", "Rp/kg",
                          "13.604", "13604", "Panel", "http://x", "2026-12-11"]], columns=RAW_COLUMNS, dtype="str")


def test_layer1_mapping_is_exactly_the_two_unambiguous_renames():
    assert pp.RAW_TO_LAYER1 == {"komoditas": "commodity_name_source", "wilayah": "region_name_source"}


def test_layer1_mapping_renames_only_those_columns_keeping_order_and_values():
    df = raw_frame()
    before = df.copy()
    out = pp.map_columns_to_layer1(df)
    expected = ["commodity_name_source" if c == "komoditas" else "region_name_source" if c == "wilayah" else c
                for c in RAW_COLUMNS]
    assert list(out.columns) == expected
    assert out.iloc[0].tolist() == df.iloc[0].tolist()                      # nilai tidak berubah
    pd.testing.assert_frame_equal(df, before)                               # masukan tidak diubah


def test_layer1_mapping_invents_no_aliases_for_other_columns():
    out = pp.map_columns_to_layer1(raw_frame())
    for untouched in ("tanggal", "tanggal_raw", "tingkat_harga", "satuan", "harga_raw", "harga_rp_kg", "sumber",
                      "url_sumber", "tanggal_unduh"):
        assert untouched in out.columns
    assert not {"price_level", "unit", "price_idr", "source_name", "retrieved_at", "date"} & set(out.columns)


@pytest.mark.parametrize("present", [["komoditas"], ["wilayah"], ["tanggal_raw"], []])
def test_layer1_mapping_handles_partial_or_unrelated_frames(present):
    df = pd.DataFrame(columns=present)
    out = pp.map_columns_to_layer1(df)
    assert list(out.columns) == [pp.RAW_TO_LAYER1.get(c, c) for c in present]


def test_layer1_mapping_collision_rejected_and_nothing_renamed():
    df = pd.DataFrame({"komoditas": ["a"], "commodity_name_source": ["b"], "wilayah": ["c"]})
    with pytest.raises(DataValidationError) as exc:
        pp.map_columns_to_layer1(df)
    assert exc.value.code == "E-PRE-COLUMNS" and "commodity_name_source" in str(exc.value)
    assert list(df.columns) == ["komoditas", "commodity_name_source", "wilayah"]


def test_layer1_mapping_values_still_need_t33_no_value_mapping_here():
    raw = pd.DataFrame({"Komoditas": [f"{NBSP}Beras Kualitas Medium I "], "Wilayah": ["Sumatera Utara"]})
    out = pp.map_columns_to_layer1(pp.normalize_column_names(raw))
    assert out["commodity_name_source"].iloc[0] == f"{NBSP}Beras Kualitas Medium I "       # nilai tak disentuh (T3.3)


def test_full_step_order_on_raw_like_input_with_layer1_names():
    raw = raw_frame().rename(columns={"komoditas": f" Komoditas{NBSP}", "tanggal_raw": "Tanggal Raw"})
    raw["Tanggal Raw"] = [f"{NBSP}01-01-2024 "]
    out = pp.normalize_column_names(raw)
    out = pp.map_columns_to_layer1(out)
    out = pp.normalize_text(out)
    out = pp.parse_date_column(out, "tanggal_raw", "%d-%m-%Y", "2026-12-11T21:39:29+07:00")
    assert "commodity_name_source" in out.columns and "komoditas" not in out.columns
    assert out["tanggal_raw"].iloc[0] == "01-01-2024" and dates(out) == ["2024-01-01"]
