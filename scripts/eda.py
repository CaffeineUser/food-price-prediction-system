"""Reproducible Exploratory Data Analysis (EDA) for Food Price Prediction System.

Follows ``docs/eda-plan.md`` (v0.2) and Gate 0 limited-use authorization
(``APPROVED BY PROJECT OWNER``, 2026-12-11, local academic experiments only):

- Reads ``data/raw/*.csv`` strictly in read-only mode.
- Keeps Source A (Kementan Panel) as primary dataset and Source B (PIHPS BI)
  strictly separate as descriptive comparison only (not ground truth).
- Performs no permanent preprocessing writes to ``data/processed/`` and no
  model training or hyperparameter tuning.
- Explicitly tags December 2026 (``2026-12-01`` .. ``2026-12-10``, 10 days)
  as a partial period in monthly/annual summaries and charts.
- Outputs figures to ``data/reports/eda/figures/`` (VIZ-01..VIZ-07) and
  metrics/tables to ``data/reports/eda/metrics/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import stats
from scipy.linalg import solve_toeplitz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FIGURES_DIR = PROJECT_ROOT / "data" / "reports" / "eda" / "figures"
METRICS_DIR = PROJECT_ROOT / "data" / "reports" / "eda" / "metrics"
WIB = timezone(timedelta(hours=7))

SOURCE_A_FILES: dict[str, str] = {
    "beras_medium": "kementan_panel_sumut_beras_medium.csv",
    "cabai_merah_keriting": "kementan_panel_sumut_cabai_merah_keriting.csv",
    "telur_ayam_ras": "kementan_panel_sumut_telur_ayam_ras.csv",
}

SOURCE_B_FILES: dict[str, str] = {
    "beras_medium_1": "pihps_bi_sumut_beras_medium_1.csv",
    "beras_medium_2": "pihps_bi_sumut_beras_medium_2.csv",
    "cabai_merah_keriting_pihps": "pihps_bi_sumut_cabai_merah_keriting.csv",
    "telur_ayam_ras_segar": "pihps_bi_sumut_telur_ayam_ras_segar.csv",
}

DISPLAY_NAMES_A: dict[str, str] = {
    "beras_medium": "Beras Medium",
    "cabai_merah_keriting": "Cabai Merah Keriting",
    "telur_ayam_ras": "Telur Ayam Ras",
}

DISPLAY_NAMES_B: dict[str, str] = {
    "beras_medium_1": "Beras Kualitas Medium I (PIHPS BI)",
    "beras_medium_2": "Beras Kualitas Medium II (PIHPS BI)",
    "cabai_merah_keriting_pihps": "Cabai Merah Keriting (PIHPS BI)",
    "telur_ayam_ras_segar": "Telur Ayam Ras Segar (PIHPS BI)",
}

COLORS_A: dict[str, str] = {
    "beras_medium": "#1f77b4",
    "cabai_merah_keriting": "#d62728",
    "telur_ayam_ras": "#2ca02c",
}

DAY_NAMES_ID = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
MONTH_NAMES_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

FEATURE_NAMES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7",
    "day_of_week",
    "month",
]


@dataclass(frozen=True)
class LoadedSeries:
    """In-memory representation of one raw dataset and its calendar-reindexed series."""

    series_key: str
    display_name: str
    source_group: str
    raw_df: pd.DataFrame
    cal_df: pd.DataFrame


def parse_kementan_raw_price(raw_val: str) -> float:
    """Deterministically re-parse Indonesian price string (e.g., '13.604', '-') to float."""
    val = str(raw_val).strip()
    if val in ("", "-", "–", "N/A", "NA", "null", "nan"):
        return float("nan")
    cleaned = val.replace("Rp", "").replace(" ", "").replace(".", "").replace(",", ".")
    return float(cleaned)


def parse_pihps_raw_price(raw_val: str) -> float:
    """Deterministically re-parse PIHPS comma-separated price string (e.g., '15,550', '-') to float."""
    val = str(raw_val).strip()
    if val in ("", "-", "–", "N/A", "NA", "null", "nan", "None"):
        return float("nan")
    cleaned = val.replace(",", "")
    return float(cleaned)


def load_source_series(
    file_map: dict[str, str],
    display_map: dict[str, str],
    source_group: str,
    raw_dir: Path = RAW_DIR,
) -> dict[str, LoadedSeries]:
    """Load raw CSV files read-only, verify deterministic parsing, and reindex full daily calendar."""
    loaded: dict[str, LoadedSeries] = {}
    for key, filename in file_map.items():
        path = raw_dir / filename
        raw_df = pd.read_csv(path, dtype=str, keep_default_na=False)
        raw_df["tanggal_dt"] = pd.to_datetime(raw_df["tanggal"], format="%Y-%m-%d", errors="raise")

        if source_group == "kementan_panel":
            expected_raw_dt = pd.to_datetime(raw_df["tanggal_raw"], format="%d-%m-%Y", errors="raise")
            reparsed_price = raw_df["harga_raw"].map(parse_kementan_raw_price)
        else:
            expected_raw_dt = pd.to_datetime(raw_df["tanggal_raw"], format="%d/%m/%Y", errors="raise")
            reparsed_price = raw_df["harga_raw"].map(parse_pihps_raw_price)

        if not (raw_df["tanggal_dt"] == expected_raw_dt).all():
            raise ValueError(f"Date parsing mismatch between tanggal and tanggal_raw in {filename}")

        stored_price = pd.to_numeric(raw_df["harga_rp_kg"], errors="coerce")
        both_na = reparsed_price.isna() & stored_price.isna()
        close_match = np.isclose(reparsed_price.fillna(0.0), stored_price.fillna(0.0), rtol=0.0, atol=1e-6)
        if not (both_na | close_match).all():
            raise ValueError(f"Price parsing mismatch between harga_raw and harga_rp_kg in {filename}")

        raw_df["harga_num"] = reparsed_price
        raw_df = raw_df.sort_values("tanggal_dt").reset_index(drop=True)

        start_dt = raw_df["tanggal_dt"].min()
        end_dt = raw_df["tanggal_dt"].max()
        if source_group == "pihps_bi":
            # End at last valid observation (2026-12-10) for calendar analysis while retaining raw_df
            last_valid = raw_df.loc[raw_df["harga_num"].notna(), "tanggal_dt"].max()
            cal_end = last_valid
        else:
            cal_end = end_dt

        full_idx = pd.date_range(start_dt, cal_end, freq="D", name="tanggal_dt")
        indexed = raw_df.set_index("tanggal_dt")[["harga_num", "harga_raw"]].reindex(full_idx)
        indexed["is_missing"] = indexed["harga_num"].isna()
        indexed["price_ffill_3"] = indexed["harga_num"].ffill(limit=3)

        # Compute gap_length for each missing streak
        gap_lengths = np.zeros(len(indexed), dtype=int)
        is_miss_arr = indexed["is_missing"].to_numpy()
        i = 0
        while i < len(is_miss_arr):
            if is_miss_arr[i]:
                j = i
                while j < len(is_miss_arr) and is_miss_arr[j]:
                    j += 1
                gap_lengths[i:j] = j - i
                i = j
            else:
                i += 1
        indexed["gap_length"] = gap_lengths
        indexed["day_of_week"] = indexed.index.day_of_week
        indexed["month"] = indexed.index.month
        indexed["year"] = indexed.index.year

        loaded[key] = LoadedSeries(
            series_key=key,
            display_name=display_map[key],
            source_group=source_group,
            raw_df=raw_df,
            cal_df=indexed,
        )
    return loaded


def build_feature_frame_in_memory(price: pd.Series) -> pd.DataFrame:
    """Causal feature frame matching ml-specification.md §4.2 (strictly in-memory for EDA)."""
    assert price.index.is_monotonic_increasing and price.index.is_unique
    assert (price.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    s = price.astype("float64")
    past = s.shift(1)
    f = pd.DataFrame(index=s.index)
    f["lag_1"] = s.shift(1)
    f["lag_7"] = s.shift(7)
    f["lag_14"] = s.shift(14)
    f["lag_30"] = s.shift(30)
    f["rolling_mean_7"] = past.rolling(7, min_periods=7).mean()
    f["rolling_mean_14"] = past.rolling(14, min_periods=14).mean()
    f["rolling_std_7"] = past.rolling(7, min_periods=7).std(ddof=1)
    f["day_of_week"] = s.index.day_of_week
    f["month"] = s.index.month
    return f[FEATURE_NAMES]


def compute_acf_pacf(series: pd.Series, max_lag: int = 35) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute sample ACF and Yule-Walker PACF up to max_lag on contiguous non-NaN series."""
    clean = series.dropna().to_numpy(dtype=float)
    n = len(clean)
    centered = clean - clean.mean()
    denom = float(np.dot(centered, centered))
    acf_vals = np.zeros(max_lag + 1, dtype=float)
    acf_vals[0] = 1.0
    if denom > 0:
        for k in range(1, max_lag + 1):
            acf_vals[k] = float(np.dot(centered[k:], centered[:-k])) / denom

    pacf_vals = np.zeros(max_lag + 1, dtype=float)
    pacf_vals[0] = 1.0
    for k in range(1, max_lag + 1):
        r = acf_vals[1 : k + 1]
        c = acf_vals[:k]
        phi = solve_toeplitz((c, c), r)
        pacf_vals[k] = float(phi[-1])
    return acf_vals, pacf_vals, n


def analyze_missing_and_eligibility(source_a: dict[str, LoadedSeries]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Diagnose missing-value patterns and simulate Gate 1 / Gate 2 row eligibility."""
    missing_rows = []
    elig_rows = []
    missing_dates_by_comm: dict[str, list[str]] = {}

    for key, item in source_a.items():
        cal = item.cal_df
        miss_idx = cal.index[cal["is_missing"]]
        miss_dates = [d.strftime("%Y-%m-%d") for d in miss_idx]
        missing_dates_by_comm[key] = miss_dates

        # Gap streaks
        streaks: list[tuple[str, str, int]] = []
        arr = cal["is_missing"].to_numpy()
        dates = cal.index
        i = 0
        while i < len(arr):
            if arr[i]:
                j = i
                while j < len(arr) and arr[j]:
                    j += 1
                streaks.append((dates[i].strftime("%Y-%m-%d"), dates[j - 1].strftime("%Y-%m-%d"), j - i))
                i = j
            else:
                i += 1

        streak_lens = [s[2] for s in streaks]
        weekend_miss = int((miss_idx.day_of_week >= 5).sum())
        missing_rows.append(
            {
                "series_key": key,
                "komoditas": item.display_name,
                "calendar_days": len(cal),
                "observed_raw": int((~cal["is_missing"]).sum()),
                "missing_days": len(miss_idx),
                "pct_missing_raw": round(len(miss_idx) / len(cal) * 100, 4),
                "gap_count": len(streaks),
                "gap_median_len": float(np.median(streak_lens)) if streak_lens else 0.0,
                "gap_p90_len": float(np.percentile(streak_lens, 90)) if streak_lens else 0.0,
                "gap_max_len": max(streak_lens) if streak_lens else 0,
                "weekend_missing_count": weekend_miss,
                "missing_dates": ";".join(miss_dates),
                "gap_details": "; ".join(f"{s}..{e} ({l}d)" for s, e, l in streaks),
            }
        )

        # Eligibility without imputation vs with ffill(limit=3)
        for scen_name, price_col in [("no_imputation", "harga_num"), ("ffill_limit_3", "price_ffill_3")]:
            price_s = cal[price_col]
            feats = build_feature_frame_in_memory(price_s)
            valid_mask = feats.notna().all(axis=1) & price_s.notna()
            n_total = len(cal)
            n_valid = int(valid_mask.sum())
            n_dropped = n_total - n_valid
            n_warmup = 30
            n_dropped_post_warmup = n_dropped - n_warmup

            # Chronological split projection per ml-specification.md §7.2
            # n_cal counts from first eligible target date to end date
            first_elig_dt = cal.index[valid_mask].min()
            n_cal_elig = int((cal.index[-1] - first_elig_dt).days) + 1
            test_days = max(int(np.ceil(0.15 * n_cal_elig)), 66)
            val_days = max(int(np.ceil(0.15 * n_cal_elig)), 36)
            train_days = n_cal_elig - val_days - test_days
            test_origins = test_days - 6
            val_origins = val_days - 6

            elig_rows.append(
                {
                    "series_key": key,
                    "komoditas": item.display_name,
                    "scenario": scen_name,
                    "calendar_days": n_total,
                    "imputed_days": int(cal["is_missing"].sum()) if scen_name == "ffill_limit_3" else 0,
                    "pct_imputed": round(int(cal["is_missing"].sum()) / n_total * 100, 4) if scen_name == "ffill_limit_3" else 0.0,
                    "eligible_rows": n_valid,
                    "dropped_total": n_dropped,
                    "dropped_warmup": n_warmup,
                    "dropped_post_warmup_due_to_gaps": n_dropped_post_warmup,
                    "first_eligible_date": first_elig_dt.strftime("%Y-%m-%d"),
                    "projected_n_cal_from_first_elig": n_cal_elig,
                    "projected_train_days": train_days,
                    "projected_val_days": val_days,
                    "projected_test_days": test_days,
                    "projected_val_origins": val_origins,
                    "projected_test_origins": test_origins,
                    "meets_gate1_train_ge_200": train_days >= 200 and n_valid >= 200,
                    "meets_gate1_test_ge_60": test_origins >= 60,
                }
            )

    simultaneous = len({tuple(v) for v in missing_dates_by_comm.values()}) == 1
    meta = {"simultaneous_missing_across_all_commodities": simultaneous, "dates": next(iter(missing_dates_by_comm.values()))}
    return pd.DataFrame(missing_rows), pd.DataFrame(elig_rows), meta


def analyze_v12_v13_v14(
    source_a: dict[str, LoadedSeries],
    source_b: dict[str, LoadedSeries],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run V12 (extreme jumps), V13 (constant streaks), V14 (90d median breakpoints), and top-10 jumps."""
    v_rows = []
    top_jumps_rows = []
    v14_rows = []

    all_items = list(source_a.values()) + list(source_b.values())
    for item in all_items:
        # Use ffill(limit=3) for Source A full-calendar V12/V13/V14, and also check raw non-NaN diff
        if item.source_group == "kementan_panel":
            s_full = item.cal_df["price_ffill_3"]
            s_raw = item.cal_df["harga_num"]
        else:
            # Source B has weekends missing; evaluate on observed working days & also check cal
            s_full = item.raw_df.set_index("tanggal_dt")["harga_num"].dropna()
            s_raw = s_full

        pct_1d = s_full.pct_change()
        delta_1d = s_full.diff()
        jumps_35 = int((pct_1d.abs() > 0.35).sum())
        jumps_50 = int((pct_1d.abs() > 0.50).sum())

        # Constant price streak on observed series (raw non-NaN consecutive identical values)
        obs_vals = s_raw.dropna().to_numpy()
        max_streak = 0
        max_streak_val = np.nan
        max_streak_end = ""
        obs_dates = s_raw.dropna().index
        cur = 0
        prev = None
        for idx_i, val in enumerate(obs_vals):
            if prev is not None and val == prev:
                cur += 1
            else:
                cur = 1
                prev = val
            if cur > max_streak:
                max_streak = cur
                max_streak_val = val
                max_streak_end = obs_dates[idx_i].strftime("%Y-%m-%d")

        # Full-calendar streak for Source A post-ffill
        if item.source_group == "kementan_panel":
            vals_ff = s_full.to_numpy()
            dates_ff = s_full.index
            max_streak_ff = 0
            cur_ff = 0
            prev_ff = None
            max_streak_ff_end = ""
            for idx_i, val in enumerate(vals_ff):
                if prev_ff is not None and val == prev_ff:
                    cur_ff += 1
                else:
                    cur_ff = 1
                    prev_ff = val
                if cur_ff > max_streak_ff:
                    max_streak_ff = cur_ff
                    max_streak_ff_end = dates_ff[idx_i].strftime("%Y-%m-%d")
        else:
            max_streak_ff = max_streak
            max_streak_ff_end = max_streak_end

        v_rows.append(
            {
                "source_group": item.source_group,
                "series_key": item.series_key,
                "komoditas": item.display_name,
                "v12_jumps_gt_35pct": jumps_35,
                "v12_jumps_gt_50pct": jumps_50,
                "v13_max_const_streak_observed_days": max_streak,
                "v13_max_const_streak_full_cal_days": max_streak_ff,
                "v13_streak_end_date": max_streak_ff_end,
                "v13_streak_price_rp": float(max_streak_val) if pd.notna(max_streak_val) else None,
                "v13_warn_ge_30": max_streak_ff >= 30,
            }
        )

        # Top 10 largest absolute daily percentage jumps for Source A & Source B
        abs_pct = pct_1d.abs().dropna().sort_values(ascending=False).head(10)
        for rank, (dt, _) in enumerate(abs_pct.items(), start=1):
            top_jumps_rows.append(
                {
                    "source_group": item.source_group,
                    "series_key": item.series_key,
                    "komoditas": item.display_name,
                    "rank": rank,
                    "date": dt.strftime("%Y-%m-%d"),
                    "price_before_rp": float(s_full.shift(1).loc[dt]),
                    "price_at_date_rp": float(s_full.loc[dt]),
                    "delta_rp": float(delta_1d.loc[dt]),
                    "pct_change_pct": round(float(pct_1d.loc[dt] * 100), 2),
                }
            )

        # V14 structural breakpoint check (90 days before vs 90 days after) on Source A
        if item.source_group == "kementan_panel":
            arr = s_full.to_numpy(dtype=float)
            dts = s_full.index
            shifts = []
            for t in range(90, len(arr) - 90 + 1):
                med_before = float(np.median(arr[t - 90 : t]))
                med_after = float(np.median(arr[t : t + 90]))
                shift_rp = med_after - med_before
                shift_pct = (med_after / med_before - 1.0) * 100.0
                shifts.append(
                    {
                        "series_key": item.series_key,
                        "komoditas": item.display_name,
                        "date": dts[t].strftime("%Y-%m-%d"),
                        "median_before_90d": round(med_before, 2),
                        "median_after_90d": round(med_after, 2),
                        "shift_rp": round(shift_rp, 2),
                        "shift_pct": round(shift_pct, 2),
                        "abs_shift_pct": round(abs(shift_pct), 2),
                    }
                )
            sdf = pd.DataFrame(shifts)
            # Summarize peak positive, peak negative, and count of days with |shift_pct| >= 20%
            max_pos = sdf.loc[sdf["shift_pct"].idxmax()]
            max_neg = sdf.loc[sdf["shift_pct"].idxmin()]
            v14_rows.append(
                {
                    "series_key": item.series_key,
                    "komoditas": item.display_name,
                    "max_pos_shift_date": max_pos["date"],
                    "max_pos_median_before": max_pos["median_before_90d"],
                    "max_pos_median_after": max_pos["median_after_90d"],
                    "max_pos_shift_rp": max_pos["shift_rp"],
                    "max_pos_shift_pct": max_pos["shift_pct"],
                    "max_neg_shift_date": max_neg["date"],
                    "max_neg_median_before": max_neg["median_before_90d"],
                    "max_neg_median_after": max_neg["median_after_90d"],
                    "max_neg_shift_rp": max_neg["shift_rp"],
                    "max_neg_shift_pct": max_neg["shift_pct"],
                    "days_abs_shift_ge_15pct": int((sdf["abs_shift_pct"] >= 15.0).sum()),
                    "days_abs_shift_ge_25pct": int((sdf["abs_shift_pct"] >= 25.0).sum()),
                }
            )

    return pd.DataFrame(v_rows), pd.DataFrame(top_jumps_rows), pd.DataFrame(v14_rows), sdf


class _SimpleTableParser(HTMLParser):
    """Minimal HTML table parser for Kementan spot-check verification."""

    def __init__(self) -> None:
        super().__init__()
        self.in_tr = False
        self.in_cell = False
        self.rows: list[list[str]] = []
        self.cur_row: list[str] = []
        self.cur_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.in_tr = True
            self.cur_row = []
        elif tag in ("td", "th") and self.in_tr:
            self.in_cell = True
            self.cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self.in_cell:
            self.in_cell = False
            text = re.sub(r"\s+", " ", "".join(self.cur_cell)).strip()
            self.cur_row.append(text)
        elif tag == "tr" and self.in_tr:
            self.in_tr = False
            if self.cur_row:
                self.rows.append(self.cur_row)

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.cur_cell.append(data)


def run_stratified_spot_check(source_a: dict[str, LoadedSeries], live: bool = False) -> pd.DataFrame:
    """Verify >= 20 stratified random dates (7 per year: 2024, 2025, 2026) across 3 commodities.

    If ``live=True``, queries the public Kementan HTML table (Allow: / in robots.txt)
    for those exact dates and compares values against ``data/raw/*.csv``.
    If ``live=False`` and ``spot_check_21_points.csv`` already exists, loads it; otherwise
    performs deterministic local raw-vs-parsed verification and marks live status as NOT_RUN.
    """
    out_csv = METRICS_DIR / "spot_check_21_points.csv"
    if not live and out_csv.exists():
        return pd.read_csv(out_csv)

    rng = np.random.default_rng(42)
    ref_cal = source_a["beras_medium"].cal_df
    sample_dates: list[pd.Timestamp] = []
    for yr in [2024, 2025, 2026]:
        candidates = ref_cal.index[(ref_cal.index.year == yr) & (~ref_cal["is_missing"])]
        chosen = sorted(rng.choice(candidates, size=7, replace=False))
        sample_dates.extend(pd.Timestamp(d) for d in chosen)

    portal_lookup: dict[tuple[str, str], str] = {}
    live_error: str | None = None
    if live:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            )
        }
        base_url = "https://datanonkom.pertanian.go.id/master/harga/panel"
        for dt in sample_dates:
            dt_iso = dt.strftime("%Y-%m-%d")
            params = {
                "periode": "harian",
                "level": "3",
                "wilayah": "12",
                "dari": dt_iso,
                "sampai": dt_iso,
            }
            try:
                resp = requests.get(base_url, params=params, headers=headers, timeout=20)
                resp.raise_for_status()
                parser = _SimpleTableParser()
                parser.feed(resp.text)
                if not parser.rows:
                    continue
                header = parser.rows[0]
                dt_dmy = dt.strftime("%d-%m-%Y")
                col_idx = next((idx for idx, col in enumerate(header) if col.strip() == dt_dmy), None)
                if col_idx is None:
                    continue
                for row in parser.rows[1:]:
                    if row and row[0].strip() in DISPLAY_NAMES_A.values():
                        val = row[col_idx].strip() if col_idx < len(row) else ""
                        portal_lookup[(row[0].strip(), dt_iso)] = val
            except Exception as exc:  # pragma: no cover - network dependent
                live_error = str(exc)
                break

    rows = []
    for dt in sample_dates:
        dt_iso = dt.strftime("%Y-%m-%d")
        for key, item in source_a.items():
            raw_row = item.raw_df.loc[item.raw_df["tanggal_dt"] == dt].iloc[0]
            local_raw_str = str(raw_row["harga_raw"])
            local_num = float(raw_row["harga_num"])
            portal_raw_str = portal_lookup.get((item.display_name, dt_iso), "")
            if live and live_error is None and portal_raw_str != "":
                portal_num = parse_kementan_raw_price(portal_raw_str)
                match_status = "MATCH" if np.isclose(local_num, portal_num, atol=1e-6) else "MISMATCH"
            elif live and live_error is not None:
                portal_num = float("nan")
                match_status = f"LIVE_ERROR: {live_error}"
            elif live:
                portal_num = float("nan")
                match_status = "PORTAL_CELL_MISSING"
            else:
                portal_num = float("nan")
                match_status = "LOCAL_ONLY_NOT_QUERIED"

            rows.append(
                {
                    "year": dt.year,
                    "date": dt_iso,
                    "series_key": key,
                    "komoditas": item.display_name,
                    "local_harga_raw": local_raw_str,
                    "local_harga_rp_kg": local_num,
                    "portal_harga_raw": portal_raw_str,
                    "portal_harga_rp_kg": portal_num if pd.notna(portal_num) else None,
                    "verification_status": match_status,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    return df


def compute_descriptive_stats(source_a: dict[str, LoadedSeries]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute overall/yearly summary stats, range overlap risk, and delta_1d stats (§4.2)."""
    summary_rows = []
    range_rows = []
    diff_rows = []

    def _stats_dict(s: pd.Series) -> dict[str, Any]:
        c = s.dropna()
        mean_v = float(c.mean())
        std_v = float(c.std(ddof=1))
        return {
            "count": int(len(c)),
            "mean": round(mean_v, 2),
            "std": round(std_v, 2),
            "cv_pct": round(std_v / mean_v * 100.0, 2) if mean_v else 0.0,
            "min": round(float(c.min()), 2),
            "p1": round(float(c.quantile(0.01)), 2),
            "q1": round(float(c.quantile(0.25)), 2),
            "median": round(float(c.median()), 2),
            "q3": round(float(c.quantile(0.75)), 2),
            "p99": round(float(c.quantile(0.99)), 2),
            "max": round(float(c.max()), 2),
            "skewness": round(float(c.skew()), 4),
            "kurtosis": round(float(c.kurt()), 4),
        }

    for key, item in source_a.items():
        cal = item.cal_df
        s_obs = cal["harga_num"]
        s_ff = cal["price_ffill_3"]

        # Overall + per year (observed) + explicit partial Dec 2026 note
        periods = [
            ("Keseluruhan (2024-01-01..2026-12-10)", s_obs, False),
            ("2024 (Penuh)", s_obs[cal.index.year == 2024], False),
            ("2025 (Penuh)", s_obs[cal.index.year == 2025], False),
            ("2026 (s.d. 10 Des — Des parsial)", s_obs[cal.index.year == 2026], True),
            ("2026-01..2026-11 (11 bulan penuh)", s_obs[(cal.index.year == 2026) & (cal.index.month <= 11)], False),
            ("2026-12-01..10 [Parsial 10 hari]", s_obs[(cal.index.year == 2026) & (cal.index.month == 12)], True),
        ]
        for label, sub, is_partial in periods:
            st = _stats_dict(sub)
            summary_rows.append(
                {
                    "series_key": key,
                    "komoditas": item.display_name,
                    "periode": label,
                    "is_partial_period": is_partial,
                    **st,
                }
            )

        # Extrapolation risk: compare 2024-2025 range vs 2026 range (post-ffill full calendar)
        s_24_25 = s_ff[cal.index.year <= 2025]
        s_26 = s_ff[cal.index.year == 2026]
        min_2425, max_2425 = float(s_24_25.min()), float(s_24_25.max())
        min_26, max_26 = float(s_26.min()), float(s_26.max())
        pct_26_above = float((s_26 > max_2425).mean() * 100.0)
        pct_26_below = float((s_26 < min_2425).mean() * 100.0)
        range_rows.append(
            {
                "series_key": key,
                "komoditas": item.display_name,
                "min_2024_2025": min_2425,
                "max_2024_2025": max_2425,
                "min_2026": min_26,
                "max_2026": max_26,
                "pct_2026_above_2024_2025_max": round(pct_26_above, 2),
                "pct_2026_below_2024_2025_min": round(pct_26_below, 2),
                "pct_2026_out_of_2024_2025_range": round(pct_26_above + pct_26_below, 2),
            }
        )

        # delta_1d and pct_change_1d on ffill(limit=3) calendar series
        d1 = s_ff.diff()
        p1 = s_ff.pct_change() * 100.0
        st_d1 = _stats_dict(d1)
        st_p1 = _stats_dict(p1)
        diff_rows.append({"series_key": key, "komoditas": item.display_name, "metric": "delta_1d_rp", **st_d1})
        diff_rows.append({"series_key": key, "komoditas": item.display_name, "metric": "pct_change_1d_pct", **st_p1})

    return pd.DataFrame(summary_rows), pd.DataFrame(range_rows), pd.DataFrame(diff_rows)


def analyze_temporal_patterns(
    source_a: dict[str, LoadedSeries],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Analyze weekly seasonality, monthly seasonality, ACF/PACF, and horizon growth (§4.3)."""
    dow_rows = []
    dow_test_rows = []
    monthly_rows = []
    acf_rows = []
    horizon_rows = []

    for key, item in source_a.items():
        cal = item.cal_df.copy()
        cal["price"] = cal["price_ffill_3"]
        cal["delta_1d"] = cal["price"].diff()

        # Weekly pattern (Senin=0..Minggu=6)
        for dow in range(7):
            sub_p = cal.loc[cal["day_of_week"] == dow, "price"].dropna()
            sub_d = cal.loc[cal["day_of_week"] == dow, "delta_1d"].dropna()
            dow_rows.append(
                {
                    "series_key": key,
                    "komoditas": item.display_name,
                    "day_of_week": dow,
                    "hari": DAY_NAMES_ID[dow],
                    "n_days": len(sub_p),
                    "price_mean": round(float(sub_p.mean()), 2),
                    "price_median": round(float(sub_p.median()), 2),
                    "delta_1d_mean": round(float(sub_d.mean()), 2),
                    "delta_1d_median": round(float(sub_d.median()), 2),
                    "delta_1d_std": round(float(sub_d.std(ddof=1)), 2),
                    "pct_zero_delta": round(float((sub_d == 0).mean() * 100.0), 2),
                }
            )

        groups_p = [cal.loc[cal["day_of_week"] == d, "price"].dropna().to_numpy() for d in range(7)]
        groups_d = [cal.loc[cal["day_of_week"] == d, "delta_1d"].dropna().to_numpy() for d in range(7)]
        h_p, p_p = stats.kruskal(*groups_p)
        h_d, p_d = stats.kruskal(*groups_d)
        dow_test_rows.append(
            {
                "series_key": key,
                "komoditas": item.display_name,
                "kruskal_H_price": round(float(h_p), 4),
                "kruskal_p_price": round(float(p_p), 6),
                "kruskal_H_delta_1d": round(float(h_d), 4),
                "kruskal_p_delta_1d": round(float(p_d), 6),
            }
        )

        # Monthly seasonality across 2024, 2025, 2026 (marking 2026-12 as partial)
        grouped_m = cal.groupby(["year", "month"])["price"]
        for (yr, mo), grp in grouped_m:
            is_partial = (yr == 2026 and mo == 12)
            monthly_rows.append(
                {
                    "series_key": key,
                    "komoditas": item.display_name,
                    "year": int(yr),
                    "month": int(mo),
                    "bulan": MONTH_NAMES_ID[int(mo) - 1],
                    "n_days": int(grp.count()),
                    "is_partial_dec_2026": is_partial,
                    "note": "[Parsial: 1-10 Des 2026]" if is_partial else "Bulan penuh",
                    "mean_rp": round(float(grp.mean()), 2),
                    "median_rp": round(float(grp.median()), 2),
                    "std_rp": round(float(grp.std(ddof=1)), 2),
                    "min_rp": round(float(grp.min()), 2),
                    "max_rp": round(float(grp.max()), 2),
                }
            )

        # ACF & PACF (lags 1..35) for level and delta_1d
        acf_lvl, pacf_lvl, n_lvl = compute_acf_pacf(cal["price"], max_lag=35)
        acf_d1, pacf_d1, n_d1 = compute_acf_pacf(cal["delta_1d"], max_lag=35)
        ci_lvl = 1.96 / np.sqrt(n_lvl)
        ci_d1 = 1.96 / np.sqrt(n_d1)
        for lag in range(1, 36):
            acf_rows.append(
                {
                    "series_key": key,
                    "komoditas": item.display_name,
                    "lag": lag,
                    "acf_level": round(float(acf_lvl[lag]), 4),
                    "pacf_level": round(float(pacf_lvl[lag]), 4),
                    "ci_95_level": round(float(ci_lvl), 4),
                    "acf_delta_1d": round(float(acf_d1[lag]), 4),
                    "pacf_delta_1d": round(float(pacf_d1[lag]), 4),
                    "ci_95_delta_1d": round(float(ci_d1), 4),
                }
            )

        # Horizon growth h=1..7: y(t+h) - y(t)
        s = cal["price"]
        for h in range(1, 8):
            diff_h = (s.shift(-h) - s).dropna()
            abs_h = diff_h.abs()
            mae_h = float(abs_h.mean())
            rmse_h = float(np.sqrt((diff_h ** 2).mean()))
            mape_h = float((abs_h / s.loc[diff_h.index].shift(-h)).abs().mean() * 100.0)
            # Note: compute MAPE relative to target y(t+h) directly
            y_target = s.shift(-h).dropna()
            y_base = s.loc[y_target.index]
            mape_h = float(((y_target - y_base).abs() / y_target).mean() * 100.0)
            horizon_rows.append(
                {
                    "series_key": key,
                    "komoditas": item.display_name,
                    "horizon_h": h,
                    "n_pairs": len(diff_h),
                    "mae_naive_rp": round(mae_h, 2),
                    "rmse_naive_rp": round(rmse_h, 2),
                    "mape_naive_pct": round(mape_h, 3),
                    "p50_abs_err_rp": round(float(abs_h.quantile(0.50)), 2),
                    "p75_abs_err_rp": round(float(abs_h.quantile(0.75)), 2),
                    "p90_abs_err_rp": round(float(abs_h.quantile(0.90)), 2),
                    "p95_abs_err_rp": round(float(abs_h.quantile(0.95)), 2),
                    "max_abs_err_rp": round(float(abs_h.max()), 2),
                }
            )

    return (
        pd.DataFrame(dow_rows),
        pd.DataFrame(dow_test_rows),
        pd.DataFrame(monthly_rows),
        pd.DataFrame(acf_rows),
        pd.DataFrame(horizon_rows),
    )


def analyze_cross_source_descriptive(
    source_a: dict[str, LoadedSeries],
    source_b: dict[str, LoadedSeries],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptive comparison between Source A and Source B without merging (§4.4)."""
    pairs = [
        ("beras_medium", "beras_medium_1", "Beras Medium (Kementan) vs Beras Kualitas Medium I (PIHPS BI)"),
        ("beras_medium", "beras_medium_2", "Beras Medium (Kementan) vs Beras Kualitas Medium II (PIHPS BI)"),
        ("cabai_merah_keriting", "cabai_merah_keriting_pihps", "Cabai Merah Keriting: Kementan vs PIHPS BI"),
        ("telur_ayam_ras", "telur_ayam_ras_segar", "Telur Ayam Ras (Kementan) vs Telur Ayam Ras Segar (PIHPS BI)"),
    ]
    comp_rows = []
    for key_a, key_b, label in pairs:
        df_a = source_a[key_a].raw_df[["tanggal_dt", "harga_num"]].dropna().rename(columns={"harga_num": "price_a"})
        df_b = source_b[key_b].raw_df[["tanggal_dt", "harga_num"]].dropna().rename(columns={"harga_num": "price_b"})
        overlap = df_a.merge(df_b, on="tanggal_dt", how="inner").sort_values("tanggal_dt").reset_index(drop=True)
        diff = overlap["price_a"] - overlap["price_b"]
        roll_corr_60 = overlap["price_a"].rolling(60).corr(overlap["price_b"]).dropna()

        # Directional agreement on consecutive overlapping working days
        da = overlap["price_a"].diff()
        db = overlap["price_b"].diff()
        valid_dir = da.notna() & db.notna()
        same_sign_all = float((np.sign(da[valid_dir]) == np.sign(db[valid_dir])).mean() * 100.0)
        nonzero = valid_dir & (da != 0) & (db != 0)
        same_sign_nonzero = float((np.sign(da[nonzero]) == np.sign(db[nonzero])).mean() * 100.0) if nonzero.any() else 0.0

        comp_rows.append(
            {
                "pasangan": label,
                "n_overlapping_days": len(overlap),
                "overlap_start": overlap["tanggal_dt"].min().strftime("%Y-%m-%d"),
                "overlap_end": overlap["tanggal_dt"].max().strftime("%Y-%m-%d"),
                "pearson_r": round(float(overlap["price_a"].corr(overlap["price_b"])), 4),
                "spearman_rho": round(float(overlap["price_a"].corr(overlap["price_b"], method="spearman")), 4),
                "mean_diff_A_minus_B_rp": round(float(diff.mean()), 2),
                "std_diff_rp": round(float(diff.std(ddof=1)), 2),
                "median_diff_rp": round(float(diff.median()), 2),
                "min_diff_rp": round(float(diff.min()), 2),
                "max_diff_rp": round(float(diff.max()), 2),
                "mae_between_sources_rp": round(float(diff.abs().mean()), 2),
                "rolling_corr_60d_median": round(float(roll_corr_60.median()), 4),
                "rolling_corr_60d_min": round(float(roll_corr_60.min()), 4),
                "rolling_corr_60d_max": round(float(roll_corr_60.max()), 4),
                "directional_agreement_all_pct": round(same_sign_all, 2),
                "directional_agreement_nonzero_pct": round(same_sign_nonzero, 2),
            }
        )

    # Historical 2023 context from Source B
    hist_2023_rows = []
    for key_b, item_b in source_b.items():
        sub = item_b.raw_df.loc[item_b.raw_df["tanggal_dt"].dt.year == 2023, "harga_num"].dropna()
        hist_2023_rows.append(
            {
                "series_key": key_b,
                "komoditas": item_b.display_name,
                "n_obs_2023": int(len(sub)),
                "min_2023": round(float(sub.min()), 2),
                "median_2023": round(float(sub.median()), 2),
                "mean_2023": round(float(sub.mean()), 2),
                "max_2023": round(float(sub.max()), 2),
            }
        )
    return pd.DataFrame(comp_rows), pd.DataFrame(hist_2023_rows)


def generate_visualizations(
    source_a: dict[str, LoadedSeries],
    source_b: dict[str, LoadedSeries],
    acf_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate VIZ-01 through VIZ-07 PNG figures cleanly and deterministically."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.28, "font.size": 9})
    saved: list[Path] = []
    keys_a = list(source_a.keys())

    # VIZ-01: Full time series (2024-2026) with missing date markers, annual medians, partial Dec 2026 shading
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for ax, key in zip(axes, keys_a):
        item = source_a[key]
        cal = item.cal_df
        ax.plot(cal.index, cal["harga_num"], color=COLORS_A[key], lw=1.2, label="Harga harian observasi")
        miss_dates = cal.index[cal["is_missing"]]
        for idx_m, md in enumerate(miss_dates):
            ax.axvline(md, color="#ff7f0e", ls="--", lw=0.9, alpha=0.8, label="4 tanggal hilang (libur)" if idx_m == 0 else None)
        # Annual median horizontal segments
        for yr, col_yr in [(2024, "#555555"), (2025, "#222222"), (2026, "#8c564b")]:
            sub_y = cal.loc[cal.index.year == yr, "harga_num"].dropna()
            med_y = float(sub_y.median())
            ax.hlines(med_y, sub_y.index.min(), sub_y.index.max(), colors=col_yr, linestyles=":", lw=1.4,
                      label=f"Median {yr}: Rp {med_y:,.0f}".replace(",", "."))
        ax.axvspan(pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-10"), color="#ffd700", alpha=0.25,
                   label="Des 2026 [Parsial: 1–10 Des]")
        ax.set_title(f"{item.display_name} — Sumatera Utara (Konsumen, Rp/kg)", fontweight="bold")
        ax.set_ylabel("Harga (Rp/kg)")
        ax.legend(loc="upper left", fontsize=7.5, ncol=3)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle("VIZ-01: Deret Waktu Harga Harian Sumber A Kementan (2024–2026) & Penanda Celah", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p1 = figures_dir / "viz_01_full_timeseries.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # VIZ-02: Annual overlay (2024 vs 2025 vs 2026) by month (Jan-Des) with partial Dec 2026 tag
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    yr_styles = {2024: ("#1f77b4", "-o"), 2025: ("#2ca02c", "-s"), 2026: ("#d62728", "-^")}
    for ax, key in zip(axes, keys_a):
        item = source_a[key]
        cal = item.cal_df
        for yr, (col, fmt) in yr_styles.items():
            sub = cal.loc[cal.index.year == yr].groupby("month")["price_ffill_3"].mean()
            label = f"{yr} (Des parsial 1–10 Des)" if yr == 2026 else str(yr)
            ax.plot(sub.index, sub.values, fmt, color=col, lw=1.5, ms=4.5, label=label)
            if yr == 2026 and 12 in sub.index:
                ax.scatter([12], [sub.loc[12]], s=90, facecolors="none", edgecolors="#000000", lw=1.5, zorder=5)
                ax.annotate("Parsial\n1-10 Des", xy=(12, sub.loc[12]), xytext=(10.2, sub.loc[12]),
                            fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.8))
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(MONTH_NAMES_ID, rotation=45)
        ax.set_title(item.display_name, fontweight="bold")
        ax.set_ylabel("Rata-rata Bulanan (Rp/kg)")
        ax.legend(fontsize=7.5)
    fig.suptitle("VIZ-02: Overlay Musiman Bulanan (2024 vs 2025 vs 2026) — Sumber A Kementan", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = figures_dir / "viz_02_yearly_monthly_overlay.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # VIZ-03: Histogram & boxplot of price (Rp/kg) and daily change (delta_1d & pct_change_1d)
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5))
    for row_i, key in enumerate(keys_a):
        item = source_a[key]
        cal = item.cal_df
        p_obs = cal["harga_num"].dropna()
        d1 = cal["price_ffill_3"].diff().dropna()
        pct1 = (cal["price_ffill_3"].pct_change() * 100.0).dropna()

        axes[row_i, 0].hist(p_obs, bins=30, color=COLORS_A[key], alpha=0.75, edgecolor="white")
        axes[row_i, 0].axvline(p_obs.median(), color="black", ls="--", lw=1.2, label=f"Median: {p_obs.median():,.0f}")
        axes[row_i, 0].set_title(f"{item.display_name} — Distribusi Harga (Rp/kg)")
        axes[row_i, 0].set_ylabel("Frekuensi")
        axes[row_i, 0].legend(fontsize=7.5)

        axes[row_i, 1].hist(d1, bins=40, color=COLORS_A[key], alpha=0.75, edgecolor="white")
        axes[row_i, 1].axvline(0, color="black", ls="--", lw=1.0)
        axes[row_i, 1].set_title(f"{item.display_name} — Perubahan Harian delta_1d (Rp/kg)")

        axes[row_i, 2].boxplot([pct1.values], orientation="horizontal", tick_labels=["pct_change_1d (%)"])
        axes[row_i, 2].axvline(0, color="black", ls="--", lw=0.9)
        axes[row_i, 2].set_title(f"{item.display_name} — Boxplot % Perubahan Harian")
    fig.suptitle("VIZ-03: Distribusi Level Harga & Perubahan Harian Sumber A (2024–2026)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p3 = figures_dir / "viz_03_distributions_boxplots.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # VIZ-04: Boxplot per day_of_week (Senin-Minggu) for delta_1d and price level
    fig, axes = plt.subplots(3, 2, figsize=(14, 10.5))
    for row_i, key in enumerate(keys_a):
        item = source_a[key]
        cal = item.cal_df.copy()
        cal["delta_1d"] = cal["price_ffill_3"].diff()
        price_groups = [cal.loc[cal["day_of_week"] == d, "price_ffill_3"].dropna().values for d in range(7)]
        delta_groups = [cal.loc[cal["day_of_week"] == d, "delta_1d"].dropna().values for d in range(7)]

        axes[row_i, 0].boxplot(price_groups, tick_labels=DAY_NAMES_ID, showfliers=False)
        axes[row_i, 0].set_title(f"{item.display_name} — Level Harga per Hari (Rp/kg)")
        axes[row_i, 0].set_ylabel("Rp/kg")

        axes[row_i, 1].boxplot(delta_groups, tick_labels=DAY_NAMES_ID, showfliers=True)
        axes[row_i, 1].axhline(0, color="black", ls="--", lw=0.9)
        axes[row_i, 1].set_title(f"{item.display_name} — Perubahan Harian delta_1d per Hari")
        axes[row_i, 1].set_ylabel("delta_1d (Rp/kg)")
    fig.suptitle("VIZ-04: Pola Mingguan (Senin–Minggu) Level Harga & delta_1d Sumber A", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p4 = figures_dir / "viz_04_day_of_week_patterns.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # VIZ-05: ACF & PACF (lag 1..35) for y_t and delta_1d, plus scatter y_t vs lag_1 and lag_7
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5))
    for row_i, key in enumerate(keys_a):
        item = source_a[key]
        cal = item.cal_df
        sub_acf = acf_df[acf_df["series_key"] == key]
        lags = sub_acf["lag"].values
        ci_lvl = float(sub_acf["ci_95_level"].iloc[0])
        ci_d1 = float(sub_acf["ci_95_delta_1d"].iloc[0])

        axes[row_i, 0].bar(lags, sub_acf["acf_level"], color=COLORS_A[key], alpha=0.8)
        axes[row_i, 0].axhline(ci_lvl, color="gray", ls="--", lw=0.8)
        axes[row_i, 0].axhline(-ci_lvl, color="gray", ls="--", lw=0.8)
        axes[row_i, 0].set_title(f"{item.display_name} — ACF Level y_t")
        axes[row_i, 0].set_ylim(-0.3, 1.05)

        axes[row_i, 1].bar(lags, sub_acf["pacf_level"], color=COLORS_A[key], alpha=0.8)
        axes[row_i, 1].axhline(ci_lvl, color="gray", ls="--", lw=0.8)
        axes[row_i, 1].axhline(-ci_lvl, color="gray", ls="--", lw=0.8)
        axes[row_i, 1].set_title(f"{item.display_name} — PACF Level y_t")

        axes[row_i, 2].bar(lags, sub_acf["acf_delta_1d"], color="#555555", alpha=0.8)
        axes[row_i, 2].axhline(ci_d1, color="red", ls="--", lw=0.8)
        axes[row_i, 2].axhline(-ci_d1, color="red", ls="--", lw=0.8)
        axes[row_i, 2].set_title(f"{item.display_name} — ACF delta_1d")

        s_ff = cal["price_ffill_3"]
        l1 = s_ff.shift(1)
        l7 = s_ff.shift(7)
        valid_1 = l1.notna() & s_ff.notna()
        valid_7 = l7.notna() & s_ff.notna()
        axes[row_i, 3].scatter(l1[valid_1], s_ff[valid_1], s=8, alpha=0.45, color=COLORS_A[key], label="vs lag_1")
        axes[row_i, 3].scatter(l7[valid_7], s_ff[valid_7], s=8, alpha=0.35, color="#ff7f0e", label="vs lag_7")
        lims = [float(s_ff.min()), float(s_ff.max())]
        axes[row_i, 3].plot(lims, lims, "k--", lw=0.9)
        axes[row_i, 3].set_title(f"{item.display_name} — Scatter y_t vs lag_1/lag_7")
        axes[row_i, 3].legend(fontsize=7.5)
    fig.suptitle("VIZ-05: Autokorelasi (ACF/PACF Lag 1–35) & Scatter Lag Sumber A", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p5 = figures_dir / "viz_05_acf_pacf_scatter.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    # VIZ-06: Rolling volatility (rolling_std_7) and natural naive error curve h=1..7
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    for row_i, key in enumerate(keys_a):
        item = source_a[key]
        cal = item.cal_df
        rstd7 = cal["price_ffill_3"].shift(1).rolling(7, min_periods=7).std(ddof=1)
        axes[row_i, 0].plot(rstd7.index, rstd7.values, color=COLORS_A[key], lw=1.0)
        axes[row_i, 0].set_title(f"{item.display_name} — Volatilitas Bergulir (rolling_std_7)")
        axes[row_i, 0].set_ylabel("Std 7 hari (Rp/kg)")
        axes[row_i, 0].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        axes[row_i, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

        sub_h = horizon_df[horizon_df["series_key"] == key]
        axes[row_i, 1].plot(sub_h["horizon_h"], sub_h["mae_naive_rp"], "-o", color=COLORS_A[key], lw=1.6, label="MAE naive |y(t+h)-y(t)|")
        axes[row_i, 1].plot(sub_h["horizon_h"], sub_h["p90_abs_err_rp"], "--^", color="#555555", lw=1.2, label="Persentil-90 |y(t+h)-y(t)|")
        axes[row_i, 1].set_xticks(range(1, 8))
        axes[row_i, 1].set_title(f"{item.display_name} — Pertumbuhan Simpangan Horizon h=1..7")
        axes[row_i, 1].set_xlabel("Horizon h (hari kalender)")
        axes[row_i, 1].set_ylabel("Simpangan (Rp/kg)")
        axes[row_i, 1].legend(fontsize=7.5)
    fig.suptitle("VIZ-06: Volatilitas Bergulir & Kurva Error Alamiah Horizon 1–7 Hari", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p6 = figures_dir / "viz_06_volatility_horizon_growth.png"
    fig.savefig(p6)
    plt.close(fig)
    saved.append(p6)

    # VIZ-07: Descriptive parallel comparison Source A vs Source B (2023-2026) & overlap scatter
    fig, axes = plt.subplots(3, 2, figsize=(15, 11))
    comp_specs = [
        ("beras_medium", [("beras_medium_1", "#ff7f0e", "PIHPS Medium I"), ("beras_medium_2", "#9467bd", "PIHPS Medium II")]),
        ("cabai_merah_keriting", [("cabai_merah_keriting_pihps", "#ff7f0e", "PIHPS Cabai Merah Keriting")]),
        ("telur_ayam_ras", [("telur_ayam_ras_segar", "#ff7f0e", "PIHPS Telur Ayam Ras Segar")]),
    ]
    for row_i, (key_a, b_list) in enumerate(comp_specs):
        item_a = source_a[key_a]
        df_a = item_a.raw_df[["tanggal_dt", "harga_num"]].dropna()
        axes[row_i, 0].plot(df_a["tanggal_dt"], df_a["harga_num"], color=COLORS_A[key_a], lw=1.2, label=f"Sumber A: {item_a.display_name}")

        for key_b, col_b, lbl_b in b_list:
            item_b = source_b[key_b]
            df_b = item_b.raw_df[["tanggal_dt", "harga_num"]].dropna()
            axes[row_i, 0].plot(df_b["tanggal_dt"], df_b["harga_num"], color=col_b, lw=1.0, alpha=0.8, label=f"Sumber B: {lbl_b}")
            merged = df_a.merge(df_b, on="tanggal_dt", suffixes=("_a", "_b"))
            axes[row_i, 1].scatter(merged["harga_num_b"], merged["harga_num_a"], s=9, alpha=0.45, color=col_b, label=lbl_b)

        axes[row_i, 0].axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31"), color="#eeeeee", alpha=0.6, label="Konteks 2023 (hanya PIHPS BI)")
        axes[row_i, 0].set_title(f"Perbandingan Paralel (Tanpa Gabung): {item_a.display_name}")
        axes[row_i, 0].set_ylabel("Rp/kg")
        axes[row_i, 0].legend(fontsize=7, loc="upper left")
        axes[row_i, 0].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        axes[row_i, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

        all_vals = pd.concat([df_a["harga_num"]] + [source_b[kb].raw_df["harga_num"].dropna() for kb, _, _ in b_list])
        lims = [float(all_vals.min()), float(all_vals.max())]
        axes[row_i, 1].plot(lims, lims, "k--", lw=0.9, label="Garis y = x")
        axes[row_i, 1].set_title(f"Scatter 765 Tanggal Irisan: Sumber A vs PIHPS BI")
        axes[row_i, 1].set_xlabel("Harga Sumber B PIHPS BI (Rp/kg)")
        axes[row_i, 1].set_ylabel("Harga Sumber A Kementan (Rp/kg)")
        axes[row_i, 1].legend(fontsize=7.5)

    fig.suptitle(
        "VIZ-07: Pembandingan Deskriptif Sumber A (Kementan) vs Sumber B (PIHPS BI — Bukan Ground Truth)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p7 = figures_dir / "viz_07_cross_source_descriptive.png"
    fig.savefig(p7)
    plt.close(fig)
    saved.append(p7)
    return saved


def run_all_eda(live_spot_check: bool = False) -> dict[str, Any]:
    """Execute full read-only EDA pipeline and persist tables/figures under data/reports/eda/."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    source_a = load_source_series(SOURCE_A_FILES, DISPLAY_NAMES_A, "kementan_panel")
    source_b = load_source_series(SOURCE_B_FILES, DISPLAY_NAMES_B, "pihps_bi")

    missing_df, eligibility_df, missing_meta = analyze_missing_and_eligibility(source_a)
    v_checks_df, top_jumps_df, v14_df, _ = analyze_v12_v13_v14(source_a, source_b)
    spot_df = run_stratified_spot_check(source_a, live=live_spot_check)
    desc_df, range_df, diff_stats_df = compute_descriptive_stats(source_a)
    dow_df, dow_test_df, monthly_df, acf_df, horizon_df = analyze_temporal_patterns(source_a)
    cross_df, hist_2023_df = analyze_cross_source_descriptive(source_a, source_b)
    saved_figs = generate_visualizations(source_a, source_b, acf_df, horizon_df, FIGURES_DIR)

    # Export metric tables
    missing_df.to_csv(METRICS_DIR / "missing_diagnosis.csv", index=False, encoding="utf-8")
    eligibility_df.to_csv(METRICS_DIR / "feature_row_eligibility_projection.csv", index=False, encoding="utf-8")
    v_checks_df.to_csv(METRICS_DIR / "v12_v13_checks.csv", index=False, encoding="utf-8")
    top_jumps_df.to_csv(METRICS_DIR / "top10_daily_jumps.csv", index=False, encoding="utf-8")
    v14_df.to_csv(METRICS_DIR / "v14_breakpoints_90d.csv", index=False, encoding="utf-8")
    desc_df.to_csv(METRICS_DIR / "descriptive_stats_by_year.csv", index=False, encoding="utf-8")
    range_df.to_csv(METRICS_DIR / "range_extrapolation_risk.csv", index=False, encoding="utf-8")
    diff_stats_df.to_csv(METRICS_DIR / "delta_1d_stats.csv", index=False, encoding="utf-8")
    dow_df.to_csv(METRICS_DIR / "weekly_day_of_week_stats.csv", index=False, encoding="utf-8")
    dow_test_df.to_csv(METRICS_DIR / "weekly_kruskal_tests.csv", index=False, encoding="utf-8")
    monthly_df.to_csv(METRICS_DIR / "monthly_stats_2024_2026.csv", index=False, encoding="utf-8")
    acf_df.to_csv(METRICS_DIR / "acf_pacf_lags_1_35.csv", index=False, encoding="utf-8")
    horizon_df.to_csv(METRICS_DIR / "horizon_naive_error_growth.csv", index=False, encoding="utf-8")
    cross_df.to_csv(METRICS_DIR / "cross_source_descriptive_comparison.csv", index=False, encoding="utf-8")
    hist_2023_df.to_csv(METRICS_DIR / "source_b_2023_context.csv", index=False, encoding="utf-8")

    summary_meta = {
        "executed_at": datetime.now(WIB).isoformat(timespec="seconds"),
        "missing_meta": missing_meta,
        "figures": [p.name for p in saved_figs],
        "spot_check_counts": spot_df["verification_status"].value_counts().to_dict(),
    }
    (METRICS_DIR / "eda_run_summary.json").write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")

    return {
        "source_a": source_a,
        "source_b": source_b,
        "missing_df": missing_df,
        "eligibility_df": eligibility_df,
        "missing_meta": missing_meta,
        "v_checks_df": v_checks_df,
        "top_jumps_df": top_jumps_df,
        "v14_df": v14_df,
        "spot_df": spot_df,
        "desc_df": desc_df,
        "range_df": range_df,
        "diff_stats_df": diff_stats_df,
        "dow_df": dow_df,
        "dow_test_df": dow_test_df,
        "monthly_df": monthly_df,
        "acf_df": acf_df,
        "horizon_df": horizon_df,
        "cross_df": cross_df,
        "hist_2023_df": hist_2023_df,
        "figures": saved_figs,
    }


def main() -> int:
    """CLI entrypoint for reproducible EDA."""
    parser = argparse.ArgumentParser(description="Execute read-only EDA per docs/eda-plan.md.")
    parser.add_argument(
        "--live-spot-check",
        action="store_true",
        help="Query Kementan public HTML table for 21 stratified random dates (63 points).",
    )
    args = parser.parse_args()

    res = run_all_eda(live_spot_check=args.live_spot_check)
    print("=== EDA EXECUTION COMPLETED ===")
    print(f"Figures generated ({len(res['figures'])}): {[p.name for p in res['figures']]}")
    print("Spot check status:", res["spot_df"]["verification_status"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
