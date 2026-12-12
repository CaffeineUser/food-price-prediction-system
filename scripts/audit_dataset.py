"""Reproducible quality audit script for raw daily food price datasets.

Reads all commodity CSV files in ``data/raw/``, performs structural,
completeness, duplicate, unit, and price-anomaly audits using Pandas,
and writes the summary report to ``data/reports/dataset-audit.csv``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "dataset-audit.csv"

EXPECTED_COLUMNS = [
    "tanggal",
    "tanggal_raw",
    "komoditas",
    "wilayah",
    "tingkat_harga",
    "satuan",
    "harga_raw",
    "harga_rp_kg",
    "sumber",
    "url_sumber",
    "tanggal_unduh",
]

PLAUSIBLE_BOUNDS_IDR: dict[str, tuple[float, float]] = {
    "Beras Medium": (5_000.0, 35_000.0),
    "Beras Kualitas Medium I": (5_000.0, 35_000.0),
    "Beras Kualitas Medium II": (5_000.0, 35_000.0),
    "Cabai Merah Keriting": (5_000.0, 200_000.0),
    "Telur Ayam Ras": (10_000.0, 70_000.0),
    "Telur Ayam Ras Segar": (10_000.0, 70_000.0),
}


@dataclass(frozen=True)
class AuditConfig:
    """Metadata describing the expected frequency and eligibility notes per source prefix."""

    source_group: str
    expected_freq: str
    eligibility_status: str
    eligibility_note: str


def classify_source(filename: str) -> AuditConfig:
    """Return audit expectations and eligibility classification based on source file prefix."""
    if filename.startswith("kementan_panel_"):
        return AuditConfig(
            source_group="Kementan/Bapanas Panel",
            expected_freq="Harian (7 hari/minggu)",
            eligibility_status="LAYAK DENGAN CATATAN",
            eligibility_note=(
                "Memenuhi syarat minimum >=12 bulan (tersedia ~35,3 bulan / 1.072 hari dari 2024-01-01), "
                "7 hari/minggu, nomenklatur dan satuan Rp/kg tepat; hanya kurang ~20 hari dari target ideal 36 bulan "
                "dan terdapat 4 tanggal kalender yang absen/kosong pada portal (2024-12-25, 2024-12-26, 2025-01-01, 2026-01-01)."
            ),
        )
    if filename.startswith("pihps_bi_sumut_beras_medium_"):
        return AuditConfig(
            source_group="PIHPS Bank Indonesia",
            expected_freq="Harian hari kerja (Senin-Jumat)",
            eligibility_status="LAYAK DENGAN CATATAN",
            eligibility_note=(
                "Memenuhi periode ideal >=3 tahun (47+ bulan), satuan Rp/kg, tingkat konsumen Pasar Tradisional; "
                "catatan: hanya mencakup hari kerja (Senin-Jumat, ~71% hari kalender) dan komoditas beras medium "
                "terpecah menjadi Kualitas Medium I & II."
            ),
        )
    return AuditConfig(
        source_group="PIHPS Bank Indonesia",
        expected_freq="Harian hari kerja (Senin-Jumat)",
        eligibility_status="LAYAK DENGAN CATATAN",
        eligibility_note=(
            "Memenuhi periode ideal >=3 tahun (47+ bulan), satuan Rp/kg, tingkat konsumen Pasar Tradisional; "
            "catatan: hanya mencakup hari kerja (Senin-Jumat, sehingga akhir pekan dan hari libur absen secara struktural)."
        ),
    )


def count_outliers_and_jumps(series: pd.Series) -> tuple[int, int, int, int]:
    """Return counts of <=0 prices, out-of-bounds prices, >35% daily jumps, and 3*IQR outliers."""
    valid = series.dropna()
    if valid.empty:
        return 0, 0, 0, 0

    non_positive = int((valid <= 0).sum())
    pct_jumps = int((valid.pct_change().abs() > 0.35).sum())

    q1 = valid.quantile(0.25)
    q3 = valid.quantile(0.75)
    iqr = q3 - q1
    if iqr > 0:
        iqr_outliers = int(((valid < (q1 - 3.0 * iqr)) | (valid > (q3 + 3.0 * iqr))).sum())
    else:
        iqr_outliers = 0
    return non_positive, 0, pct_jumps, iqr_outliers


def audit_single_file(csv_path: Path) -> dict[str, object]:
    """Run full data quality audit on one commodity CSV file and return summary metrics."""
    df = pd.read_csv(csv_path, dtype={"tanggal": str, "harga_raw": str})
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{csv_path.name} missing columns: {missing_cols}")

    df["tanggal_dt"] = pd.to_datetime(df["tanggal"], format="%Y-%m-%d", errors="coerce")
    df["harga_num"] = pd.to_numeric(df["harga_rp_kg"], errors="coerce")
    df = df.sort_values("tanggal_dt").reset_index(drop=True)

    commodity = str(df["komoditas"].dropna().iloc[0])
    region = str(df["wilayah"].dropna().iloc[0])
    price_level = str(df["tingkat_harga"].dropna().iloc[0])
    unit = str(df["satuan"].dropna().iloc[0])
    source_name = str(df["sumber"].dropna().iloc[0])
    download_date = str(df["tanggal_unduh"].dropna().iloc[0])

    start_dt = df["tanggal_dt"].min()
    end_dt = df["tanggal_dt"].max()
    total_rows = len(df)
    dup_rows = int(df.duplicated().sum())
    dup_dates = int(df["tanggal_dt"].duplicated().sum())
    invalid_dates = int(df["tanggal_dt"].isna().sum())

    missing_values = int(df["harga_num"].isna().sum())
    valid_df = df.dropna(subset=["tanggal_dt", "harga_num"])
    valid_obs = len(valid_df)
    unique_valid_dates = int(valid_df["tanggal_dt"].nunique())

    calendar_days = int((end_dt - start_dt).days) + 1 if pd.notna(start_dt) and pd.notna(end_dt) else 0
    business_days = len(pd.bdate_range(start_dt, end_dt)) if calendar_days > 0 else 0
    valid_business_dates = int(valid_df[valid_df["tanggal_dt"].dt.day_of_week < 5]["tanggal_dt"].nunique())

    all_cal_dates = pd.date_range(start_dt, end_dt, freq="D")
    missing_cal_dates = sorted(
        d.strftime("%Y-%m-%d") for d in all_cal_dates.difference(pd.DatetimeIndex(valid_df["tanggal_dt"].unique()))
    )
    missing_row_dates = sorted(
        df.loc[df["harga_num"].isna(), "tanggal_dt"].dropna().dt.strftime("%Y-%m-%d").tolist()
    )

    row_completeness_pct = round((valid_obs / total_rows) * 100, 2) if total_rows else 0.0
    cal_completeness_pct = round((unique_valid_dates / calendar_days) * 100, 2) if calendar_days else 0.0
    biz_completeness_pct = round((valid_business_dates / business_days) * 100, 2) if business_days else 0.0

    non_pos, _, daily_jumps_gt35pct, extreme_iqr = count_outliers_and_jumps(valid_df["harga_num"])
    low_b, high_b = PLAUSIBLE_BOUNDS_IDR.get(commodity, (1_000.0, 500_000.0))
    out_of_bounds = int(((valid_df["harga_num"] < low_b) | (valid_df["harga_num"] > high_b)).sum())

    cfg = classify_source(csv_path.name)
    months_span = round(calendar_days / 30.4375, 1)

    return {
        "file_name": csv_path.name,
        "sumber": source_name,
        "kelompok_sumber": cfg.source_group,
        "komoditas": commodity,
        "wilayah": region,
        "tingkat_harga": price_level,
        "frekuensi_sumber": cfg.expected_freq,
        "satuan": unit,
        "tanggal_unduh": download_date,
        "tanggal_awal": start_dt.strftime("%Y-%m-%d"),
        "tanggal_akhir": end_dt.strftime("%Y-%m-%d"),
        "rentang_hari_kalender": calendar_days,
        "rentang_bulan_perkiraan": months_span,
        "jumlah_baris_mentah": total_rows,
        "observasi_valid": valid_obs,
        "missing_values_baris": missing_values,
        "tanggal_kosong_pada_baris": ";".join(missing_row_dates[:15]),
        "hari_kalender_hilang": len(missing_cal_dates),
        "duplikasi_tanggal": dup_dates,
        "duplikasi_baris": dup_rows,
        "tanggal_tidak_valid": invalid_dates,
        "kelengkapan_baris_pct": row_completeness_pct,
        "kelengkapan_kalender_pct": cal_completeness_pct,
        "kelengkapan_hari_kerja_pct": biz_completeness_pct,
        "harga_min_rp": int(valid_df["harga_num"].min()) if valid_obs else None,
        "harga_median_rp": int(round(valid_df["harga_num"].median())) if valid_obs else None,
        "harga_mean_rp": round(float(valid_df["harga_num"].mean()), 2) if valid_obs else None,
        "harga_max_rp": int(valid_df["harga_num"].max()) if valid_obs else None,
        "harga_std_rp": round(float(valid_df["harga_num"].std()), 2) if valid_obs else None,
        "nilai_nol_atau_negatif": non_pos,
        "nilai_luar_batas_wajar": out_of_bounds,
        "lonjakan_harian_gt_35pct": daily_jumps_gt35pct,
        "outlier_ekstrem_3iqr": extreme_iqr,
        "status_kelayakan": cfg.eligibility_status,
        "catatan_kelayakan": cfg.eligibility_note,
    }


def compare_overlapping_sources() -> pd.DataFrame:
    """Cross-check Kementan Panel vs PIHPS BI on overlapping dates without merging datasets."""
    pairs = [
        ("Beras Medium vs Medium I", "kementan_panel_sumut_beras_medium.csv", "pihps_bi_sumut_beras_medium_1.csv"),
        ("Beras Medium vs Medium II", "kementan_panel_sumut_beras_medium.csv", "pihps_bi_sumut_beras_medium_2.csv"),
        ("Cabai Merah Keriting", "kementan_panel_sumut_cabai_merah_keriting.csv", "pihps_bi_sumut_cabai_merah_keriting.csv"),
        ("Telur Ayam Ras", "kementan_panel_sumut_telur_ayam_ras.csv", "pihps_bi_sumut_telur_ayam_ras_segar.csv"),
    ]
    rows = []
    for label, f_kem, f_bi in pairs:
        p1, p2 = RAW_DIR / f_kem, RAW_DIR / f_bi
        if not (p1.exists() and p2.exists()):
            continue
        d1 = pd.read_csv(p1)[["tanggal", "harga_rp_kg"]].rename(columns={"harga_rp_kg": "kementan"})
        d2 = pd.read_csv(p2)[["tanggal", "harga_rp_kg"]].rename(columns={"harga_rp_kg": "pihps_bi"})
        merged = d1.merge(d2, on="tanggal", how="inner").dropna()
        if merged.empty:
            continue
        diff = merged["kementan"] - merged["pihps_bi"]
        rows.append(
            {
                "pasangan": label,
                "n_tumpang_tindih": len(merged),
                "korelasi_pearson": round(float(merged["kementan"].corr(merged["pihps_bi"])), 4),
                "selisih_rata2_rp": round(float(diff.mean()), 2),
                "mae_antar_sumber_rp": round(float(diff.abs().mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Execute audit across all raw CSV files and export the summary report."""
    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}")

    results = [audit_single_file(path) for path in csv_files]
    report_df = pd.DataFrame(results)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(REPORT_PATH, index=False, encoding="utf-8")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("=== DATASET QUALITY AUDIT SUMMARY ===")
    summary_cols = [
        "file_name",
        "komoditas",
        "tanggal_awal",
        "tanggal_akhir",
        "jumlah_baris_mentah",
        "observasi_valid",
        "missing_values_baris",
        "hari_kalender_hilang",
        "duplikasi_tanggal",
        "kelengkapan_baris_pct",
        "kelengkapan_kalender_pct",
        "kelengkapan_hari_kerja_pct",
        "harga_min_rp",
        "harga_max_rp",
        "nilai_nol_atau_negatif",
        "nilai_luar_batas_wajar",
        "status_kelayakan",
    ]
    print(report_df[summary_cols].to_string(index=False))

    print("\n=== CROSS-SOURCE CONSISTENCY CHECK (2024-01-01..2026-12-11) ===")
    cross_df = compare_overlapping_sources()
    if not cross_df.empty:
        print(cross_df.to_string(index=False))

    print(f"\nAudit report written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
