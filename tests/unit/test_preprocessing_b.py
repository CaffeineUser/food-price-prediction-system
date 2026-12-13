"""T3.3 — parsing harga, pemetaan identitas, dan filter scope (tanpa I/O data)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.errors import DataValidationError
from src.preprocessing import filter_scope, map_source_names, parse_price_column

pytestmark = pytest.mark.unit


COMMODITIES = [
    {"source_name": "kementan_panel", "commodity_name_source": "Beras Medium", "commodity_id": "beras_medium",
     "canonical_name": "Beras Medium", "price_level_source": "Konsumen", "price_level_canonical": "konsumen_eceran",
     "unit": "kg", "raw_unit": "Rp/kg", "is_modeling_target": "true"},
    {"source_name": "kementan_panel", "commodity_name_source": "Cabai Merah Keriting",
     "commodity_id": "cabai_merah_keriting", "canonical_name": "Cabai Merah Keriting",
     "price_level_source": "Konsumen", "price_level_canonical": "konsumen_eceran", "unit": "kg",
     "raw_unit": "Rp/kg", "is_modeling_target": "true"},
    {"source_name": "kementan_panel", "commodity_name_source": "Telur Ayam Ras", "commodity_id": "telur_ayam_ras",
     "canonical_name": "Telur Ayam Ras", "price_level_source": "Konsumen", "price_level_canonical": "konsumen_eceran",
     "unit": "kg", "raw_unit": "Rp/kg", "is_modeling_target": "true"},
    {"source_name": "pihps_bi", "commodity_name_source": "Cabai Merah Keriting",
     "commodity_id": "cabai_merah_keriting_pihps", "canonical_name": "Cabai Merah Keriting (PIHPS BI)",
     "price_level_source": "Konsumen (Pasar Tradisional)", "price_level_canonical": "konsumen_pasar_tradisional",
     "unit": "kg", "raw_unit": "Rp/kg", "is_modeling_target": "false"},
]
REGIONS = [
    {"source_name": "kementan_panel", "region_name_source": "Sumatera Utara", "region_id": "sumut",
     "canonical_region_name": "Sumatera Utara", "is_modeling_target": "true"},
    {"source_name": "pihps_bi", "region_name_source": "Sumatera Utara", "region_id": "sumut",
     "canonical_region_name": "Sumatera Utara", "is_modeling_target": "false"},
]
SCOPE = {"scope": {"region_id": "sumut", "price_level": "konsumen_eceran", "unit": "kg",
                    "commodities": ["beras_medium", "cabai_merah_keriting", "telur_ayam_ras"]}}


def source_rows(commodities=None, regions=None, *, source="kementan_panel"):
    return pd.DataFrame({
        "commodity_name_source": commodities or ["Beras Medium"],
        "region_name_source": regions or ["Sumatera Utara"] * len(commodities or ["Beras Medium"]),
        "tingkat_harga": ["Konsumen"] * len(commodities or ["Beras Medium"]),
        "satuan": ["Rp/kg"] * len(commodities or ["Beras Medium"]),
    })


def test_price_parser_handles_rupiah_indonesian_separators_missing_and_zero():
    raw = pd.Series(["Rp 14.250", "1.234,56", "14,25", "", "-", "–", "N/A", "na", "NULL", "0"], dtype="str")
    result = parse_price_column(pd.DataFrame({"harga_raw": raw}))
    assert result.frame["price_idr"].dtype == "float64"
    assert result.frame["price_idr"].iloc[:3].tolist() == [14250.0, 1234.56, 14.25]
    assert result.frame["price_idr"].iloc[3:9].isna().all()
    assert result.frame["price_idr"].iloc[9] == 0.0
    pd.testing.assert_series_equal(result.frame["harga_raw"], raw.rename("harga_raw"))


def test_price_parser_accepts_single_valid_thousands_group():
    result = parse_price_column(pd.DataFrame({"harga_raw": ["14.250"]}))
    assert result.frame["price_idr"].tolist() == [14250.0]
    assert result.warnings == ()


def test_price_parser_rejects_ambiguous_token_even_when_valid_group_is_in_same_column():
    with pytest.raises(DataValidationError) as exc:
        parse_price_column(pd.DataFrame({"harga_raw": ["14.250", "14.25"]}))
    assert exc.value.code == "E-PRE-PRICE" and "baris 2" in str(exc.value) and "'14.25'" in str(exc.value)


def test_price_parser_accepts_valid_grouping_decimal_comma_and_plain_integer():
    result = parse_price_column(pd.DataFrame({"harga_raw": ["14.250", "1.234,56", "14,25", "14250"]}))
    assert result.frame["price_idr"].tolist() == [14250.0, 1234.56, 14.25, 14250.0]
    assert result.frame["price_idr"].dtype == "float64"
    assert result.warnings == ()


@pytest.mark.parametrize("value", ["14.25", "1.23.456", "12.34.567", "1.234.56"])
def test_price_parser_rejects_invalid_thousands_grouping_with_raw_row(value):
    with pytest.raises(DataValidationError) as exc:
        parse_price_column(pd.DataFrame({"harga_raw": [value]}))
    assert exc.value.code == "E-PRE-PRICE" and "baris 1" in str(exc.value) and repr(value) in str(exc.value)


@pytest.mark.parametrize("bad", ["harga", "Rp", "12,3,4", "1.234,5x", "1/2"])
def test_price_parser_blocks_nonmissing_unparseable_values(bad):
    with pytest.raises(DataValidationError) as exc:
        parse_price_column(pd.DataFrame({"harga_raw": ["100", bad]}))
    assert exc.value.code == "E-PRE-PRICE" and "baris 2" in str(exc.value) and repr(bad) in str(exc.value)


def test_price_parser_does_not_treat_negative_as_missing_or_validate_policy_owned_by_t34():
    result = parse_price_column(pd.DataFrame({"harga_raw": ["-12", "0"]}))
    assert result.frame["price_idr"].tolist() == [-12.0, 0.0]


def test_mapping_casefolds_names_keeps_source_labels_and_uses_canonical_ids_and_names():
    raw = source_rows(["bErAs mEdIuM"], ["SUMATERA UTARA"])
    mapped = map_source_names(raw, "KEMENTAN_PANEL", COMMODITIES, REGIONS)
    assert mapped.loc[0, "commodity_name_source"] == "bErAs mEdIuM"
    assert mapped.loc[0, "region_name_source"] == "SUMATERA UTARA"
    assert mapped.loc[0, "commodity_name_canonical"] == "Beras Medium"
    assert mapped.loc[0, "region_name_canonical"] == "Sumatera Utara"
    assert mapped.loc[0, "commodity_id"] == "beras_medium" and mapped.loc[0, "region_id"] == "sumut"
    assert mapped.loc[0, "series_id"] == "beras_medium__sumut__konsumen_eceran"


def test_mapping_preserves_distinct_pihps_identity_and_definition():
    raw = pd.DataFrame({"commodity_name_source": ["cabai merah keriting"], "region_name_source": ["Sumatera Utara"],
                        "tingkat_harga": ["Konsumen (Pasar Tradisional)"], "satuan": ["Rp/kg"]})
    mapped = map_source_names(raw, "pihps_bi", COMMODITIES, REGIONS)
    assert mapped.loc[0, "commodity_id"] == "cabai_merah_keriting_pihps"
    assert mapped.loc[0, "price_level"] == "konsumen_pasar_tradisional"
    assert mapped.loc[0, "series_id"] == "cabai_merah_keriting_pihps__sumut__konsumen_pasar_tradisional"
    assert not mapped.loc[0, "is_commodity_modeling_target"]


@pytest.mark.parametrize("column,value", [("commodity_name_source", "Beras Premium"),
                                            ("region_name_source", "Aceh")])
def test_mapping_unknown_names_block_and_list_values(column, value):
    raw = source_rows()
    raw.loc[0, column] = value
    with pytest.raises(DataValidationError) as exc:
        map_source_names(raw, "kementan_panel", COMMODITIES, REGIONS)
    assert exc.value.code == "E-PRE-MAPPING" and value in str(exc.value)


def test_mapping_duplicate_casefolded_name_is_rejected_as_ambiguous():
    duplicate = [*COMMODITIES, {**COMMODITIES[0], "commodity_id": "beras_lain"}]
    with pytest.raises(DataValidationError) as exc:
        map_source_names(source_rows(), "kementan_panel", duplicate, REGIONS)
    assert exc.value.code == "E-PRE-MAPPING" and "ambigu" in str(exc.value)


def test_mapping_rejects_level_or_unit_mismatch_instead_of_reclassifying():
    raw = source_rows()
    raw.loc[0, "tingkat_harga"] = "Produsen"
    with pytest.raises(DataValidationError) as exc:
        map_source_names(raw, "kementan_panel", COMMODITIES, REGIONS)
    assert exc.value.code == "E-PRE-MAPPING" and "Tingkat harga atau satuan" in str(exc.value)


def test_scope_filter_keeps_only_three_canonical_target_series_and_reports_exclusions():
    mapped = map_source_names(
        source_rows(["Beras Medium", "Cabai Merah Keriting", "Telur Ayam Ras"]),
        "kementan_panel", COMMODITIES, REGIONS,
    )
    result = filter_scope(mapped, SCOPE)
    assert result.frame["commodity_id"].tolist() == ["beras_medium", "cabai_merah_keriting", "telur_ayam_ras"]
    assert result.report.rows_before == 3 and result.report.rows_after == 3 and result.report.rows_excluded == 0
    assert result.report.excluded_by_reason == {}


def test_scope_filter_excludes_known_non_target_rows_and_reports_counts():
    pihps_raw = pd.DataFrame({"commodity_name_source": ["Cabai Merah Keriting"],
                              "region_name_source": ["Sumatera Utara"],
                              "tingkat_harga": ["Konsumen (Pasar Tradisional)"], "satuan": ["Rp/kg"]})
    pihps = map_source_names(pihps_raw, "pihps_bi", COMMODITIES, REGIONS)
    target = map_source_names(source_rows(), "kementan_panel", COMMODITIES, REGIONS)
    result = filter_scope(pd.concat([target, pihps], ignore_index=True), SCOPE)
    assert len(result.frame) == 1
    assert result.report.rows_before == 2 and result.report.rows_after == 1 and result.report.rows_excluded == 1
    assert result.report.excluded_by_reason == {"commodity_not_modeling_target": 1}


def test_scope_filter_uses_canonical_ids_and_contract_fields_not_source_label_text():
    mapped = map_source_names(source_rows(["BERAS MEDIUM"]), "kementan_panel", COMMODITIES, REGIONS)
    result = filter_scope(mapped, SCOPE)
    assert len(result.frame) == 1 and result.frame.iloc[0]["commodity_name_source"] == "BERAS MEDIUM"
    changed = mapped.assign(commodity_id="unknown_id")
    with pytest.raises(DataValidationError, match="series_id tidak konsisten"):
        filter_scope(changed, SCOPE)


@pytest.mark.parametrize("field,value", [
    ("commodity_id", "telur_ayam_ras"),
    ("region_id", "aceh"),
    ("price_level", "produsen"),
])
def test_scope_filter_rejects_series_id_inconsistent_with_each_identity_component(field, value):
    mapped = map_source_names(source_rows(), "kementan_panel", COMMODITIES, REGIONS)
    inconsistent = mapped.assign(**{field: value})
    with pytest.raises(DataValidationError) as exc:
        filter_scope(inconsistent, SCOPE)
    assert exc.value.code == "E-PRE-SCOPE"
    assert "baris 1" in str(exc.value) and "series_id tidak konsisten" in str(exc.value)
    assert value in str(exc.value)
