"""Offline training commands (T3.8: deterministic ``prepare`` stage)."""
from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import product
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from joblib import parallel_backend

from src import data_loader
from src import artifacts as artifact_store
from src import reporting
from src.config import Config, PROJECT_ROOT, load_config
from src.errors import (
    ArtifactMetadataError,
    DataValidationError,
    GateFailedError,
    LeakageTestFailedError,
    LockViolationError,
    OfflineError,
    SelectionNotLockedError,
)
from src.evaluate import (check_suspicious_validation_results, classify_vs_naive, compute_metrics,
                          rolling_origin_eval)
from src.estimators import NaiveEstimator, SeasonalNaive7Estimator, make_estimator
from src.feature_engineering import FEATURE_NAMES, MAX_LOOKBACK, make_supervised
from src.preprocessing import (
    add_gap_length_and_segments,
    classify_gap_patterns,
    deduplicate_observations,
    diagnose_gaps,
    filter_scope,
    flag_daily_outliers,
    impute_approved_gaps,
    invalidate_nonpositive_prices,
    map_columns_to_layer1,
    map_source_names,
    normalize_column_names,
    normalize_text,
    parse_date_column,
    parse_price_column,
    reindex_daily_by_series,
    validate_unique_date_series,
)
from src.quality import QualityContext, QualityReport, run_checks, write_quality_reports
from src.raw_manifest import RawManifestVerification, result_messages, verify_raw_manifest
from src.schemas import ForecastSpec, ModelBundle
from src.splits import SplitPlan, expanding_folds, make_split, origins


# Explicit source schema formats from data-spec §4.1; unknown sources fail rather than guess.
SOURCE_DATE_FORMATS = {"kementan_panel": "%d-%m-%Y", "pihps_bi": "%d/%m/%Y"}
LAYER1_COLUMNS = (
    "date", "commodity_id", "commodity_name_source", "region_id", "region_name_source",
    "price_level", "price_idr", "unit", "obs_status", "is_imputed", "gap_length",
    "source_name", "source_file", "retrieved_at", "series_id",
)


@dataclass(frozen=True)
class RunContext:
    config: Config
    seed: int
    run_id: str
    logger: logging.Logger
    project_root: Path
    raw_dir: Path
    commodity_mapping_path: Path
    region_mapping_path: Path
    processed_dir: Path
    prices_clean_path: Path
    run_logs_dir: Path


def create_run_context(config: Config | None = None, project_root: Path | str = PROJECT_ROOT) -> RunContext:
    """Create per-run configuration, deterministic output paths, run id, and file logger."""
    cfg = config or load_config()
    root = Path(project_root).resolve()
    configured_history = Path(str(cfg.app["paths"]["history_csv"]))
    history_path = configured_history if configured_history.is_absolute() else root / configured_history
    run_logs = root / "reports" / "runs"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_logs.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"food_price.train.{run_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(run_logs / f"{run_id}.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return RunContext(
        config=cfg,
        seed=int(cfg.ml["seed"]),
        run_id=run_id,
        logger=logger,
        project_root=root,
        raw_dir=root / "data" / "raw",
        commodity_mapping_path=root / "data" / "commodity_mapping.csv",
        region_mapping_path=root / "data" / "region_mapping.csv",
        processed_dir=history_path.parent,
        prices_clean_path=history_path,
        run_logs_dir=run_logs,
    )


def _mapping_frames(context: RunContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        commodity = pd.read_csv(context.commodity_mapping_path, dtype=str, keep_default_na=False, encoding="utf-8")
        region = pd.read_csv(context.region_mapping_path, dtype=str, keep_default_na=False, encoding="utf-8")
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise DataValidationError("Berkas mapping komoditas/wilayah tidak dapat dibaca.",
                                  code="E-PRE-MAPPING", log_detail=str(exc)) from exc
    return commodity, region


def _target_entries(entries: list[dict[str, str]], cfg: Config, commodity: pd.DataFrame,
                    region: pd.DataFrame) -> list[dict[str, str]]:
    scope = cfg.data_spec["scope"]
    source = str(scope["primary_source_candidate"])
    targets = commodity.loc[
        commodity["source_name"].str.casefold().eq(source.casefold())
        & commodity["commodity_id"].isin(scope["commodities"])
        & commodity["price_level_canonical"].str.casefold().eq(str(scope["price_level"]).casefold())
        & commodity["unit"].str.casefold().eq(str(scope["unit"]).casefold())
        & commodity["is_modeling_target"].str.casefold().eq("true")
    ]
    regions = region.loc[
        region["source_name"].str.casefold().eq(source.casefold())
        & region["region_id"].str.casefold().eq(str(scope["region_id"]).casefold())
        & region["is_modeling_target"].str.casefold().eq("true")
    ]
    if targets.empty or regions.empty:
        raise DataValidationError("Mapping tidak menyediakan seri target sesuai konfigurasi scope.",
                                  code="E-PRE-MAPPING")
    selected = []
    for entry in entries:
        if entry["source_name"].casefold() != source.casefold():
            continue
        matches = targets.loc[
            targets["commodity_name_source"].str.casefold().eq(entry["commodity"].casefold())
            & targets["price_level_source"].str.casefold().eq(entry["price_level"].casefold())
            & targets["raw_unit"].str.casefold().eq(entry["unit"].casefold())
        ]
        matching_region = regions.loc[regions["region_name_source"].str.casefold().eq(entry["region"].casefold())]
        if not matches.empty and not matching_region.empty:
            selected.append(entry)
    included = {entry["commodity"].casefold() for entry in selected}
    missing = sorted(set(targets["commodity_name_source"].str.casefold()) - included)
    if missing:
        raise DataValidationError("Raw manifest tidak memuat semua komoditas target yang dipetakan.",
                                  code="E-RAW-MANIFEST", log_detail=f"missing source names={missing}")
    return sorted(selected, key=lambda item: item["file_name"])


def _verify_derived_values(frame: pd.DataFrame, parsed_date: pd.Series, parsed_price: pd.Series,
                           file_name: str) -> None:
    _verify_derived_date(frame, parsed_date, file_name)
    stored_prices = pd.to_numeric(frame["harga_rp_kg"].replace("", pd.NA), errors="coerce")
    invalid_stored = frame["harga_rp_kg"].replace("", pd.NA).notna() & stored_prices.isna()
    mismatch = stored_prices.isna().ne(parsed_price.isna()) | (stored_prices.notna() & parsed_price.notna()
                                                               & stored_prices.ne(parsed_price))
    if invalid_stored.any() or mismatch.any():
        positions = (invalid_stored | mismatch).to_numpy().nonzero()[0][:10].tolist()
        raise DataValidationError("Harga hasil akuisisi tidak konsisten dengan harga mentah.",
                                  code="E-PRE-PRICE", log_detail=f"{file_name}: row positions={positions}")


def _verify_derived_date(frame: pd.DataFrame, parsed_date: pd.Series, file_name: str) -> None:
    stored_dates = pd.to_datetime(frame["tanggal"], format="%Y-%m-%d", errors="coerce").dt.normalize()
    stored_dates = stored_dates.astype("datetime64[ns]")
    if stored_dates.isna().any() or not stored_dates.reset_index(drop=True).equals(
            parsed_date.reset_index(drop=True).astype("datetime64[ns]")):
        raise DataValidationError("Tanggal hasil akuisisi tidak konsisten dengan tanggal mentah.",
                                  code="E-PRE-DATE", log_detail=file_name)


def _read_source_file(entry: dict[str, str], raw_dir: Path) -> pd.DataFrame:
    source = entry["source_name"]
    date_format = SOURCE_DATE_FORMATS.get(source)
    if date_format is None:
        raise DataValidationError("Format tanggal sumber belum memiliki definisi eksplisit.",
                                  code="E-PRE-DATE", log_detail=f"source_name={source}")
    raw = data_loader.load_raw_dataset(entry["file_name"], raw_dir)
    raw["source_name"] = source
    raw["source_file"] = entry["file_name"]
    raw["retrieved_at"] = entry["retrieved_at"]
    frame = normalize_text(map_columns_to_layer1(normalize_column_names(raw)))
    dated = parse_date_column(frame, "tanggal_raw", date_format, entry["retrieved_at"],
                              output_column="_parsed_date")
    priced = parse_price_column(dated)
    _verify_derived_values(priced.frame, priced.frame["_parsed_date"], priced.frame["price_idr"], entry["file_name"])
    result = priced.frame.copy()
    result["date"] = result.pop("_parsed_date")
    return result


def _comparison_frame(entry: dict[str, str], raw_dir: Path) -> pd.DataFrame:
    """Build a comparator frame only when raw and acquired parsed values agree."""
    dated = _read_source_file(entry, raw_dir)
    return pd.DataFrame({
        "date": dated["date"],
        "commodity_name_source": dated["commodity_name_source"],
        "region_name_source": dated["region_name_source"],
        "price_level": dated["tingkat_harga"],
        "unit": dated["satuan"],
        "price_idr": dated["price_idr"],
    })


def _make_layer1(entry: dict[str, str], frame: pd.DataFrame, cfg: Config,
                 commodity: pd.DataFrame, region: pd.DataFrame) -> pd.DataFrame:
    mapped = map_source_names(frame, entry["source_name"], commodity, region)
    filtered = filter_scope(mapped, cfg.data_spec).frame
    if filtered.empty:
        return filtered
    layer1 = filtered.assign(obs_status="observed", is_imputed=False, gap_length=0)
    # Keep the original price token until T3.4 validates the parsed/missing-status relationship.
    return layer1.loc[:, [*LAYER1_COLUMNS, "harga_raw"]]


def _restore_series_identity(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill synthetic calendar rows only with identity fields constant within each series."""
    result = frame.copy(deep=True)
    identity_columns = ("commodity_id", "commodity_name_source", "region_id", "region_name_source",
                        "price_level", "unit", "source_name")
    for _, indexes in result.groupby("series_id", sort=False).groups.items():
        for column in identity_columns:
            values = result.loc[indexes, column].dropna().unique()
            if len(values) != 1:
                raise DataValidationError("Identitas seri tidak konsisten setelah reindex kalender.",
                                          code="E-PRE-GAP", log_detail=f"column={column}, values={values!r}")
            result.loc[indexes, column] = values[0]
    return result


def _preprocess_layer1(source_frames: list[tuple[dict[str, str], pd.DataFrame]], cfg: Config,
                       commodity: pd.DataFrame, region: pd.DataFrame,
                       logger: logging.Logger) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    mapped = [_make_layer1(entry, frame, cfg, commodity, region) for entry, frame in source_frames]
    raw = pd.concat([part for part in mapped if not part.empty], ignore_index=True)
    if raw.empty:
        raise DataValidationError("Tidak ada baris target setelah pemetaan dan filter scope.", code="E-PRE-SCOPE")

    deduplicated, step_dedup = deduplicate_observations(raw)
    valid_prices, step_invalid = invalidate_nonpositive_prices(deduplicated)
    flagged, step_outlier = flag_daily_outliers(valid_prices, cfg.data_spec["outlier"]["daily_change_flag_pct"])
    step_unique = validate_unique_date_series(flagged)
    daily = reindex_daily_by_series(flagged, str(cfg.data_spec["frequency"]))
    daily = _restore_series_identity(daily)
    daily["outlier_flag"] = daily["outlier_flag"].fillna(False).astype(bool)
    diagnosed, gap_summary = diagnose_gaps(daily)
    patterns = classify_gap_patterns(diagnosed)
    imputed = impute_approved_gaps(diagnosed, patterns, limit=int(cfg.data_spec["ffill_limit_days"]))
    # T3.5-C note: attrs are transient, so preserve rejections before downstream transformations.
    imputation_rejections = list(imputed.attrs.get("imputation_rejections", ()))
    segmented, segment_metadata = add_gap_length_and_segments(imputed, cfg.data_spec)
    steps = [step_dedup, step_invalid, step_outlier, step_unique]
    logger.info("preprocessing steps=%s", steps)
    logger.info("gap diagnosis=%s", gap_summary)
    logger.info("imputation patterns=%s rejections=%s", patterns, imputation_rejections)
    logger.info("segment metadata=%s", segment_metadata)
    return segmented.loc[:, [*LAYER1_COLUMNS, "outlier_flag"]], gap_summary


def _reference_date(entries: list[dict[str, str]], timezone_name: str) -> date:
    zone = ZoneInfo(timezone_name)
    timestamps = [datetime.fromisoformat(entry["retrieved_at"]) for entry in entries]
    if not timestamps:
        raise DataValidationError("Manifest tidak menyediakan tanggal pengambilan sebagai tanggal acuan.",
                                  code="E-RAW-MANIFEST")
    if any(value.tzinfo is None or value.utcoffset() is None for value in timestamps):
        raise DataValidationError("retrieved_at manifest harus memuat zona waktu.", code="E-RAW-MANIFEST")
    return max(value.astimezone(zone).date() for value in timestamps)


def _write_csv_atomic(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    ordered = frame.sort_values(["series_id", "date"], kind="mergesort").loc[:, list(LAYER1_COLUMNS)]
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                         dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp") as stream:
            temp_path = Path(stream.name)
            ordered.to_csv(stream, index=False, encoding="utf-8", lineterminator="\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _write_features_csv_atomic(frame: pd.DataFrame, destination: Path) -> None:
    """Write one deterministic Layer 2 CSV without exposing a partial file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                         dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp") as stream:
            temp_path = Path(stream.name)
            frame.to_csv(stream, index=False, encoding="utf-8", lineterminator="\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _write_json_atomic(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", delete=False,
                                         dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp") as stream:
            temp_path = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def stage_split(context: RunContext) -> dict[str, dict[str, Any]]:
    """Lock configured calendar splits and verify per-series eligible Layer 2 counts."""
    logger, cfg = context.logger, context.config
    logger.info("run_id=%s seed=%s stage=split config_hash=%s", context.run_id, context.seed, cfg.hash())
    try:
        layer1 = pd.read_csv(context.prices_clean_path, dtype={"date": "string", "series_id": "string"},
                             encoding="utf-8")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DataValidationError("Lapisan 1 tidak dapat dibaca untuk menetapkan split.", code="E-SPLIT-INPUT",
                                  log_detail=str(exc)) from exc
    if not {"date", "series_id"}.issubset(layer1.columns):
        raise DataValidationError("Skema Lapisan 1 tidak lengkap untuk menetapkan split.", code="E-SPLIT-INPUT")
    layer1["date"] = pd.to_datetime(layer1["date"], format="%Y-%m-%d", errors="coerce")
    if layer1["date"].isna().any() or layer1["series_id"].isna().any():
        raise DataValidationError("Lapisan 1 memuat tanggal atau series_id tidak valid.", code="E-SPLIT-INPUT")

    split_cfg = cfg.ml["split"]
    horizon = int(cfg.ml["horizon"])
    min_train = int(cfg.data_spec["gate"]["min_train_rows"])
    min_val_days = int(split_cfg["min_val_days"])
    min_test_days = int(split_cfg["min_test_days"])
    min_val_origins = max(0, min_val_days - horizon + 1)
    min_test_origins = max(0, min_test_days - horizon + 1)
    results: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for series_id, group in layer1.groupby("series_id", sort=True):
        date_index = pd.DatetimeIndex(group["date"].sort_values())
        if (date_index.empty or not date_index.is_unique
                or not date_index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()):
            failures.append(f"{series_id}: kalender Lapisan 1 tidak kontinu harian")
            logger.error("split series=%s rejected=non_contiguous_layer1_calendar", series_id)
            continue
        feature_path = context.processed_dir / f"features_{series_id}.csv"
        try:
            features = pd.read_csv(feature_path, dtype={"date": "string"}, encoding="utf-8")
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            failures.append(f"{series_id}: fitur Lapisan 2 tidak tersedia atau tidak dapat dibaca")
            logger.error("split series=%s rejected=layer2_unavailable detail=%s", series_id, exc)
            continue
        required_feature_columns = {"date", "target", *FEATURE_NAMES}
        missing_feature_columns = sorted(required_feature_columns - set(features.columns))
        if missing_feature_columns:
            failures.append(f"{series_id}: kolom Lapisan 2 tidak lengkap: {missing_feature_columns}")
            continue
        numeric_features = features.loc[:, ["target", *FEATURE_NAMES]].apply(pd.to_numeric, errors="coerce")
        if numeric_features.isna().any().any():
            failures.append(f"{series_id}: baris Lapisan 2 tidak lengkap dan tidak layak")
            continue
        eligible_dates = pd.to_datetime(features["date"], format="%Y-%m-%d", errors="coerce")
        if eligible_dates.isna().any() or eligible_dates.duplicated().any():
            failures.append(f"{series_id}: tanggal label layak Lapisan 2 tidak valid/unik")
            continue
        eligible_index = pd.DatetimeIndex(eligible_dates)
        if eligible_index.empty or eligible_index.min() < date_index.min() or eligible_index.max() > date_index.max():
            failures.append(f"{series_id}: tanggal target Lapisan 2 di luar rentang Lapisan 1")
            continue
        # The configured feature lookback is warm-up history, not part of target-calendar n_cal.
        first_target_day = date_index.min() + pd.Timedelta(days=int(cfg.ml["max_lookback_days"]))
        calendar = pd.date_range(first_target_day, date_index.max(), freq="D", name="date")
        try:
            plan = make_split(calendar, cfg)
        except GateFailedError as exc:
            failures.append(f"{series_id}: {exc.log_detail or exc.user_message}")
            logger.error("split series=%s rejected=%s", series_id, exc.log_detail or exc.user_message)
            continue
        train_rows = int((eligible_index <= plan.train_end).sum())
        val_rows = int(((eligible_index > plan.train_end) & (eligible_index <= plan.val_end)).sum())
        test_rows = int(((eligible_index > plan.val_end) & (eligible_index <= plan.test_end)).sum())
        val_origins, test_origins = origins(plan, "validation"), origins(plan, "test")
        issues = []
        if train_rows < min_train:
            issues.append(f"train eligible rows={train_rows} < {min_train}")
        if len(plan.validation) < min_val_days or len(val_origins) < min_val_origins:
            issues.append(f"validation days/origins={len(plan.validation)}/{len(val_origins)} < {min_val_days}/{min_val_origins}")
        if len(plan.test) < min_test_days or len(test_origins) < min_test_origins:
            issues.append(f"test days/origins={len(plan.test)}/{len(test_origins)} < {min_test_days}/{min_test_origins}")
        if issues:
            failures.append(f"{series_id}: " + "; ".join(issues))
            logger.error("split series=%s rejected=%s", series_id, "; ".join(issues))
            continue
        results[str(series_id)] = {
            "series_id": str(series_id), "config_hash": cfg.hash(),
            "n_cal": int((min(calendar[-1], plan.test_end) - calendar[0]).days + 1),
            "train": {"start": plan.train.min().date().isoformat(), "end": plan.train_end.date().isoformat(),
                      "calendar_days": len(plan.train), "eligible_rows": train_rows},
            "validation": {"start": plan.validation.min().date().isoformat(), "end": plan.val_end.date().isoformat(),
                           "calendar_days": len(plan.validation), "eligible_rows": val_rows,
                           "origins": len(val_origins)},
            "test": {"start": plan.test.min().date().isoformat(), "end": plan.test_end.date().isoformat(),
                     "calendar_days": len(plan.test), "eligible_rows": test_rows, "origins": len(test_origins)},
            "horizon": plan.horizon, "origin_step_days": plan.origin_step_days,
        }
    if failures:
        raise GateFailedError("Gerbang 2 gagal; seri di bawah minimum ditolak.", code="E-GATE",
                              log_detail="; ".join(failures))
    if not results:
        raise GateFailedError("Gerbang 2 gagal; tidak ada seri untuk split.", code="E-GATE")

    # Publish plans only after every series has passed, so reruns cannot leave a partial lock.
    for series_id, payload in results.items():
        _write_json_atomic(payload, context.processed_dir / f"split_plan_{series_id}.json")
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    decision_path = context.project_root / "data" / "DECISIONS.md"
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    entry = (f"\n\n### T4.2 - Verifikasi split Gerbang 2 ({timestamp})\n\n"
             "```text\n"
             f"[2026-12-14] Verifikasi T4.2: config_hash={cfg.hash()}; n_cal={next(iter(results.values()))['n_cal']}; "
             "batas OD-07 dipertahankan.\n"
             f"Hasil per seri (calendar days / label Lapisan 2 layak / origin): {json.dumps({sid: {'train': [v['train']['calendar_days'], v['train']['eligible_rows']], 'validation': [v['validation']['calendar_days'], v['validation']['eligible_rows'], v['validation']['origins']], 'test': [v['test']['calendar_days'], v['test']['eligible_rows'], v['test']['origins']]} for sid, v in results.items()}, ensure_ascii=False, sort_keys=True)}.\n"
             "Keputusan pemilik proyek: T20 diperbarui dari estimasi 727 menjadi 712 baris label latih per seri, "
             "sesuai Lapisan 2 aktual; OD-07 (tanggal 2026-01-30 / 2026-07-06 / 2026-12-10) tidak berubah. "
             "Minimum latih, hari evaluasi, dan origin terpenuhi untuk semua seri.\n"
             "Menggantikan angka proyeksi 727 pada ml-specification.md bagian 14 T20 dan aritmetika historis OD-06 "
             "untuk jumlah label aktual; kebijakan imputasi OD-06 tidak berubah. Entri dicatat sebelum pelatihan pertama.\n"
             "Tidak ada model dilatih atau hasil evaluasi model dihitung.\n"
             "```\n")
    current = decision_path.read_text(encoding="utf-8") if decision_path.exists() else ""
    marker = "### T4.2 - Verifikasi split Gerbang 2"
    if marker in current:
        start = current.index(marker)
        block_start = current.rfind("\n\n", 0, start)
        if block_start < 0:
            block_start = start
        following = current.find("\n### ", start + len(marker))
        end = following if following >= 0 else len(current)
        updated = current[:block_start].rstrip() + entry.rstrip() + ("\n\n" + current[following:].lstrip() if following >= 0 else "\n")
    else:
        updated = current.rstrip() + entry
    decision_path.write_text(updated, encoding="utf-8", newline="\n")
    logger.info("split complete series=%d plans=%s decision=%s", len(results),
                [f"split_plan_{sid}.json" for sid in results], decision_path)
    return results


def verify_t09_real(context: RunContext) -> dict[str, dict[str, int | str]]:
    """Check chronological, disjoint target dates in the persisted real-data Layer 2 splits."""
    failures: list[str] = []
    summary: dict[str, dict[str, int | str]] = {}
    plan_paths = sorted(context.processed_dir.glob("split_plan_*.json"))
    if not plan_paths:
        raise GateFailedError("T09 data nyata gagal: SplitPlan tersimpan tidak ditemukan.", code="E-GATE")
    for plan_path in plan_paths:
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            series_id = str(plan["series_id"])
            feature_path = context.processed_dir / f"features_{series_id}.csv"
            features = pd.read_csv(feature_path, dtype={"date": "string"}, encoding="utf-8")
            dates = pd.to_datetime(features["date"], format="%Y-%m-%d", errors="coerce")
            if dates.isna().any() or dates.duplicated().any():
                raise ValueError("tanggal fitur harus valid dan unik")
            if plan.get("config_hash") != context.config.hash():
                raise ValueError("config_hash SplitPlan tidak cocok dengan konfigurasi efektif")
            train_end = pd.Timestamp(plan["train"]["end"])
            val_end = pd.Timestamp(plan["validation"]["end"])
            test_end = pd.Timestamp(plan["test"]["end"])
            train_start = pd.Timestamp(plan["train"]["start"])
            if dates.lt(train_start).any() or dates.gt(test_end).any():
                raise ValueError("tanggal target berada di luar cakupan SplitPlan")
            train_targets = set(dates[dates <= train_end])
            validation_targets = set(dates[(dates > train_end) & (dates <= val_end)])
            test_targets = set(dates[(dates > val_end) & (dates <= test_end)])
            assigned_count = len(train_targets) + len(validation_targets) + len(test_targets)
            if assigned_count != len(dates):
                raise ValueError("ada target di luar rentang train/validation/test")
            if not train_targets or not validation_targets or not test_targets:
                raise ValueError("salah satu blok tidak memiliki target aktual")
            if (max(train_targets) >= min(validation_targets)
                    or max(validation_targets) >= min(test_targets)):
                raise ValueError("tanggal target tidak berurutan train < validation < test")
            if (train_targets & validation_targets or train_targets & test_targets
                    or validation_targets & test_targets):
                raise ValueError("target antarblok bertumpang tindih")
            row_counts = (len(train_targets), len(validation_targets), len(test_targets))
            expected_counts = (int(plan["train"]["eligible_rows"]),
                               int(plan["validation"]["eligible_rows"]), int(plan["test"]["eligible_rows"]))
            if row_counts != expected_counts:
                raise ValueError(f"jumlah target aktual {row_counts} berbeda dari SplitPlan {expected_counts}")
            summary[series_id] = {
                "train_targets": row_counts[0], "validation_targets": row_counts[1],
                "test_targets": row_counts[2], "validation_origins": int(plan["validation"]["origins"]),
                "test_origins": int(plan["test"]["origins"]),
            }
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError,
                pd.errors.ParserError) as exc:
            failures.append(f"{plan_path.name}: {exc}")
    if failures:
        raise GateFailedError("T09 data nyata gagal: split kronologis tidak konsisten.", code="E-GATE",
                              log_detail="; ".join(failures))
    return summary


def _source_fingerprint(project_root: Path) -> str:
    """Fingerprint the Python source/tests and pytest configuration used by Gate 3."""
    digest = hashlib.sha256()
    paths = [*project_root.joinpath("src").rglob("*.py"), *project_root.joinpath("tests").rglob("*.py")]
    pytest_config = project_root / "pytest.ini"
    if pytest_config.is_file():
        paths.append(pytest_config)
    for path in sorted(paths, key=lambda item: item.relative_to(project_root).as_posix()):
        digest.update(path.relative_to(project_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _split_decision_is_current(context: RunContext) -> bool:
    decision_path = context.project_root / "data" / "DECISIONS.md"
    try:
        content = decision_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    marker = "### T4.2 - Verifikasi split Gerbang 2"
    if marker not in content:
        return False
    entry = content[content.index(marker) + len(marker):]
    following = entry.find("\n### ")
    if following >= 0:
        entry = entry[:following]
    return f"config_hash={context.config.hash()}" in entry


def require_select_prerequisites(context: RunContext) -> dict[str, Any]:
    """Reject model selection unless current Gate 3 and Gate 2 evidence exists."""
    if not _split_decision_is_current(context):
        raise GateFailedError("Seleksi ditolak: entri split T4.2 untuk konfigurasi saat ini tidak ditemukan.",
                              code="E-GATE", log_detail="DECISIONS.md split entry missing or config_hash stale")
    status_path = context.run_logs_dir / "gate3_check.json"
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise LeakageTestFailedError("Seleksi ditolak: Gerbang 3 belum lulus; jalankan train check.",
                                     code="E-LEAKAGE", log_detail=str(exc)) from exc
    if (status.get("status") != "passed" or status.get("config_hash") != context.config.hash()
            or status.get("source_fingerprint") != _source_fingerprint(context.project_root)):
        raise LeakageTestFailedError("Seleksi ditolak: hasil Gerbang 3 tidak lulus atau sudah kedaluwarsa; jalankan train check.",
                                     code="E-LEAKAGE", log_detail="Gate 3 status/config/source fingerprint mismatch")
    return status


def stage_check(context: RunContext) -> dict[str, Any]:
    """Run the leakage suite, verify real-data T09, and persist current Gate 3 status."""
    logger, cfg = context.logger, context.config
    status_path = context.run_logs_dir / "gate3_check.json"
    checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fingerprint = _source_fingerprint(context.project_root)
    pytest_temp = context.run_logs_dir / f"pytest-{context.run_id}"
    command = [sys.executable, "-m", "pytest", "-m", "leakage", "-p", "no:cacheprovider",
               f"--basetemp={pytest_temp}"]
    logger.info("run_id=%s stage=check config_hash=%s source_fingerprint=%s", context.run_id,
                cfg.hash(), fingerprint)
    pytest_result: subprocess.CompletedProcess | None = None
    pytest_error = ""
    t09_summary: dict[str, dict[str, int | str]] = {}
    t09_error = ""
    try:
        pytest_result = subprocess.run(command, cwd=context.project_root, check=False)
    except OSError as exc:
        pytest_error = str(exc)
    try:
        t09_summary = verify_t09_real(context)
    except GateFailedError as exc:
        t09_error = exc.log_detail or exc.user_message
    passed = pytest_result is not None and pytest_result.returncode == 0 and not t09_error
    status: dict[str, Any] = {
        "status": "passed" if passed else "failed", "checked_at": checked_at,
        "run_id": context.run_id, "config_hash": cfg.hash(), "source_fingerprint": fingerprint,
        "command": command,
        "pytest_returncode": pytest_result.returncode if pytest_result is not None else None,
        "pytest_error": pytest_error, "real_t09": t09_summary, "real_t09_error": t09_error,
    }
    _write_json_atomic(status, status_path)
    if pytest_result is not None and pytest_result.returncode != 0:
        logger.error("Gate 3 leakage tests failed returncode=%s", pytest_result.returncode)
        raise LeakageTestFailedError("Gerbang 3 gagal: tes leakage tidak lulus.", code="E-LEAKAGE",
                                     log_detail=f"pytest returncode={pytest_result.returncode}")
    if pytest_error:
        logger.error("Gate 3 pytest invocation failed: %s", pytest_error)
        raise LeakageTestFailedError("Gerbang 3 gagal: tes leakage tidak dapat dijalankan.", code="E-LEAKAGE",
                                     log_detail=pytest_error)
    if t09_error:
        logger.error("T09 real-data verification failed: %s", t09_error)
        raise GateFailedError("T09 data nyata gagal; Gerbang 3 tidak ditandai lulus.", code="E-GATE",
                              log_detail=t09_error)
    logger.info("Gate 3 passed; real T09 summary=%s status_file=%s", t09_summary, status_path)
    return status


def _read_validation_history(context: RunContext, series_ids: set[str], val_end: pd.Timestamp
                             ) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Stream Layer 1 history through val_end without parsing any post-validation prices."""
    required = {"date", "series_id", "price_idr", "obs_status"}
    rows: dict[str, list[tuple[pd.Timestamp, float, str]]] = {series_id: [] for series_id in series_ids}
    last_date: dict[str, pd.Timestamp] = {}
    try:
        with context.prices_clean_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise DataValidationError("Skema Lapisan 1 tidak lengkap untuk baseline validasi.",
                                          code="E-SELECT-INPUT",
                                          log_detail=f"missing columns={sorted(required - set(reader.fieldnames or ()))}")
            for row_number, row in enumerate(reader, start=2):
                series_id = str(row.get("series_id", "")).strip()
                if series_id not in series_ids:
                    raise DataValidationError("Lapisan 1 memuat seri di luar SplitPlan.", code="E-SELECT-INPUT",
                                              log_detail=f"row={row_number}, series_id={series_id!r}")
                try:
                    target_date = pd.Timestamp(date.fromisoformat(str(row["date"])))
                except (KeyError, TypeError, ValueError) as exc:
                    raise DataValidationError("Lapisan 1 memuat tanggal tidak valid pada input baseline.",
                                              code="E-SELECT-INPUT", log_detail=f"row={row_number}") from exc
                if series_id in last_date and target_date <= last_date[series_id]:
                    raise DataValidationError("Tanggal Lapisan 1 baseline harus unik dan berurutan per seri.",
                                              code="E-SELECT-INPUT", log_detail=f"row={row_number}, series_id={series_id}")
                last_date[series_id] = target_date
                if target_date > val_end:
                    # Post-validation values are not interpreted, converted, or retained.
                    continue
                raw_price = str(row.get("price_idr", "")).strip()
                parsed_price = pd.to_numeric(raw_price, errors="coerce")
                status = str(row.get("obs_status", "")).strip()
                if not status:
                    raise DataValidationError("Status observasi kosong pada input baseline.", code="E-SELECT-INPUT",
                                              log_detail=f"row={row_number}, series_id={series_id}")
                if raw_price and pd.isna(parsed_price):
                    raise DataValidationError("Harga non-numerik ditemukan sebelum val_end.", code="E-SELECT-INPUT",
                                              log_detail=f"row={row_number}, series_id={series_id}")
                if pd.notna(parsed_price) and not math.isfinite(float(parsed_price)):
                    raise DataValidationError("Harga tidak terhingga ditemukan sebelum val_end.", code="E-SELECT-INPUT",
                                              log_detail=f"row={row_number}, series_id={series_id}")
                rows[series_id].append((target_date, float(parsed_price) if pd.notna(parsed_price) else float("nan"),
                                        status))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataValidationError("Lapisan 1 tidak dapat dibaca untuk baseline validasi.", code="E-SELECT-INPUT",
                                  log_detail=str(exc)) from exc

    result: dict[str, tuple[pd.Series, pd.Series]] = {}
    for series_id, items in rows.items():
        if not items:
            raise DataValidationError("Riwayat validasi tidak tersedia untuk seri.", code="E-SELECT-INPUT",
                                      log_detail=f"series_id={series_id}")
        index = pd.DatetimeIndex([item[0] for item in items], name="date")
        if (not index.is_unique or not index.is_monotonic_increasing
                or not index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()
                or index.max() != val_end):
            raise DataValidationError("Riwayat baseline harus kontinu harian dan berakhir di val_end.",
                                      code="E-SELECT-INPUT", log_detail=f"series_id={series_id}")
        price = pd.Series([item[1] for item in items], index=index, dtype="float64", name="price_idr")
        status = pd.Series([item[2] for item in items], index=index, dtype="string", name="obs_status")
        result[series_id] = (price, status)
    return result


def _validation_split_plan(context: RunContext, series_id: str) -> SplitPlan:
    path = context.processed_dir / f"split_plan_{series_id}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["series_id"] != series_id or payload["config_hash"] != context.config.hash():
            raise ValueError("series_id/config_hash SplitPlan tidak cocok")
        train_start = pd.Timestamp(payload["train"]["start"])
        train_end = pd.Timestamp(payload["train"]["end"])
        val_start = pd.Timestamp(payload["validation"]["start"])
        val_end = pd.Timestamp(payload["validation"]["end"])
        test_start = pd.Timestamp(payload["test"]["start"])
        test_end = pd.Timestamp(payload["test"]["end"])
        split_cfg = context.config.ml["split"]
        if (train_end.strftime("%Y-%m-%d") != str(split_cfg["train_end"])
                or val_end.strftime("%Y-%m-%d") != str(split_cfg["val_end"])
                or test_end.strftime("%Y-%m-%d") != str(split_cfg["test_end"])
                or val_start != train_end + pd.Timedelta(days=1)
                or test_start != val_end + pd.Timedelta(days=1)):
            raise ValueError("batas tanggal SplitPlan tidak sesuai OD-07/config")
        plan = SplitPlan(
            train=pd.date_range(train_start, train_end, freq="D", name="date"),
            validation=pd.date_range(val_start, val_end, freq="D", name="date"),
            test=pd.date_range(test_start, test_end, freq="D", name="date"),
            train_end=train_end, val_end=val_end, test_end=test_end,
            horizon=int(payload["horizon"]), origin_step_days=int(payload["origin_step_days"]),
        )
        if plan.horizon != int(context.config.ml["horizon"]):
            raise ValueError("horizon SplitPlan tidak cocok dengan konfigurasi")
        if len(origins(plan, "validation")) != int(payload["validation"]["origins"]):
            raise ValueError("jumlah origin validasi tidak cocok dengan SplitPlan")
        return plan
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise GateFailedError("SplitPlan validasi tidak tersedia atau tidak konsisten.", code="E-GATE",
                              log_detail=f"series_id={series_id}: {exc}") from exc


def _expected_naive_evaluation(price: pd.Series, status: pd.Series, validation_origins: pd.DatetimeIndex,
                               horizon: int, exclude_imputed_targets: bool) -> pd.DataFrame:
    expected: list[dict[str, Any]] = []
    for origin in validation_origins:
        if origin not in price.index or pd.isna(price.loc[origin]):
            raise GateFailedError("Baseline naive gagal: harga y(T) tidak tersedia pada origin validasi.",
                                  code="E-GATE", log_detail=f"origin={origin.date()}")
        last_observed = float(price.loc[origin])
        for step in range(1, horizon + 1):
            target_date = origin + pd.Timedelta(days=step)
            actual = price.get(target_date, float("nan"))
            target_status = status.get(target_date, "missing")
            if pd.isna(actual) or (exclude_imputed_targets and target_status == "imputed_ffill"):
                continue
            expected.append({"origin": origin, "h": step, "y": float(actual), "y_hat": last_observed,
                             "target_status": str(target_status)})
    return pd.DataFrame(expected, columns=["origin", "h", "y", "y_hat", "target_status"])


def _read_training_features(context: RunContext, series_id: str, train_end: pd.Timestamp) -> pd.DataFrame:
    """Read eligible Layer 2 rows through train_end without parsing later targets/features."""
    path = context.processed_dir / f"features_{series_id}.csv"
    required = {"date", "target", *FEATURE_NAMES}
    records: list[dict[str, float]] = []
    dates: list[pd.Timestamp] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise DataValidationError("Skema Lapisan 2 tidak lengkap untuk pelatihan awal.",
                                          code="E-SELECT-INPUT",
                                          log_detail=f"series_id={series_id}, missing={sorted(required - set(reader.fieldnames or ())) }")
            previous_date = None
            for row_number, row in enumerate(reader, start=2):
                try:
                    target_date = pd.Timestamp(date.fromisoformat(str(row["date"])))
                except (KeyError, TypeError, ValueError) as exc:
                    raise DataValidationError("Tanggal target Lapisan 2 tidak valid.", code="E-SELECT-INPUT",
                                              log_detail=f"series_id={series_id}, row={row_number}") from exc
                if target_date > train_end:
                    break
                if previous_date is not None and target_date <= previous_date:
                    raise DataValidationError("Tanggal target latih harus unik dan berurutan.",
                                              code="E-SELECT-INPUT",
                                              log_detail=f"series_id={series_id}, row={row_number}")
                previous_date = target_date
                parsed: dict[str, float] = {}
                for column in (*FEATURE_NAMES, "target"):
                    raw_value = str(row.get(column, "")).strip()
                    value = pd.to_numeric(raw_value, errors="coerce")
                    if not raw_value or pd.isna(value) or not math.isfinite(float(value)):
                        raise DataValidationError("Fitur/target latih harus numerik dan terhingga.",
                                                  code="E-SELECT-INPUT",
                                                  log_detail=f"series_id={series_id}, row={row_number}, column={column}")
                    parsed[column] = float(value)
                if parsed["target"] <= 0:
                    raise DataValidationError("Target harga latih harus positif.", code="E-SELECT-INPUT",
                                              log_detail=f"series_id={series_id}, row={row_number}")
                dates.append(target_date)
                records.append(parsed)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataValidationError("Fitur Lapisan 2 tidak dapat dibaca untuk pelatihan awal.",
                                  code="E-SELECT-INPUT", log_detail=f"series_id={series_id}: {exc}") from exc
    if not records:
        raise DataValidationError("Tidak ada baris fitur latih sampai train_end.", code="E-SELECT-INPUT",
                                  log_detail=f"series_id={series_id}, train_end={train_end.date()}")
    index = pd.DatetimeIndex(dates, name="date")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise DataValidationError("Tanggal fitur latih harus unik dan berurutan.", code="E-SELECT-INPUT",
                                  log_detail=f"series_id={series_id}")
    return pd.DataFrame(records, index=index, columns=[*FEATURE_NAMES, "target"])


def _expected_training_rows(context: RunContext, series_id: str) -> int:
    path = context.processed_dir / f"split_plan_{series_id}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        count = payload["train"]["eligible_rows"]
        if (payload["series_id"] != series_id or payload["config_hash"] != context.config.hash()
                or not isinstance(count, int) or isinstance(count, bool) or count < 1):
            raise ValueError("identitas/config_hash/jumlah label latih tidak valid")
        return count
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise GateFailedError("Jumlah label latih pada SplitPlan tidak tersedia atau tidak konsisten.",
                              code="E-GATE", log_detail=f"series_id={series_id}: {exc}") from exc


def _write_baseline_csv_atomic(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                         dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp") as stream:
            temp_path = Path(stream.name)
            frame.to_csv(stream, index=False, encoding="utf-8", lineterminator="\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def stage_select(context: RunContext) -> dict[str, Any]:
    """Run naive baselines on validation origins only and verify the evaluation toolchain."""
    context.logger.info("run_id=%s seed=%s stage=select config_hash=%s",
                        context.run_id, context.seed, context.config.hash())
    gate_status = require_select_prerequisites(context)
    plan_paths = sorted(context.processed_dir.glob("split_plan_*.json"))
    series_ids = {path.name[len("split_plan_"):-len(".json")] for path in plan_paths}
    if not series_ids:
        raise GateFailedError("Baseline validasi gagal: SplitPlan tidak ditemukan.", code="E-GATE")
    plans = {series_id: _validation_split_plan(context, series_id) for series_id in sorted(series_ids)}
    val_end = pd.Timestamp(context.config.ml["split"]["val_end"])
    histories = _read_validation_history(context, series_ids, val_end)
    if set(histories) != set(plans):
        raise DataValidationError("Seri Lapisan 1 tidak cocok dengan seri SplitPlan.", code="E-SELECT-INPUT")

    horizon = int(context.config.ml["horizon"])
    exclude_imputed = bool(context.config.ml["eval"]["exclude_imputed_targets"])
    output_rows: list[pd.DataFrame] = []
    initial_model_rows: list[pd.DataFrame] = []
    sanity: dict[str, dict[str, Any]] = {}
    minimum_train_rows = int(context.config.data_spec["gate"]["min_train_rows"])
    for series_id in sorted(series_ids):
        plan = plans[series_id]
        price, status = histories[series_id]
        validation_origins = origins(plan, "validation")
        models = (
            ("naive", NaiveEstimator(), ("lag_1",)),
            ("seasonal_naive_7", SeasonalNaive7Estimator(), ("lag_7",)),
        )
        expected_naive = _expected_naive_evaluation(price, status, validation_origins, horizon, exclude_imputed)
        expected_n = expected_naive.groupby("h").size().reindex(range(1, horizon + 1), fill_value=0).astype(int)
        per_model_sanity: dict[str, Any] = {}
        for model_name, estimator, feature_names in models:
            spec = ForecastSpec(
                series_id=series_id, estimator=estimator, feature_names=feature_names, target_mode="level",
                unit=f"Rp/{context.config.data_spec['scope']['unit']}", algorithm=model_name,
                model_version="baseline-v1",
                train_price_min=None, train_price_max=None,
            )
            evaluated = rolling_origin_eval(price, spec, validation_origins, context.config,
                                            target_status=status, exclude_imputed_targets=exclude_imputed)
            metrics = compute_metrics(evaluated, context.config)
            observed_n = metrics.set_index("h")["n"].reindex(range(1, horizon + 1), fill_value=0).astype(int)
            if not observed_n.equals(expected_n):
                raise GateFailedError("Baseline validasi gagal: n_h tidak sesuai target layak yang diharapkan.",
                                      code="E-GATE", log_detail=f"series_id={series_id}, model={model_name}, "
                                      f"expected={expected_n.to_dict()}, observed={observed_n.to_dict()}")
            origins_used = int(evaluated.attrs.get("origins_used", 0))
            origins_excluded = int(evaluated.attrs.get("origins_excluded", 0))
            if origins_used != len(validation_origins) or origins_excluded:
                raise GateFailedError("Baseline validasi gagal: tidak seluruh origin valid dapat dievaluasi.",
                                      code="E-GATE", log_detail=f"series_id={series_id}, model={model_name}, "
                                      f"requested={len(validation_origins)}, used={origins_used}, "
                                      f"excluded={origins_excluded}")

            naive_constant = None
            manual_mae_match = None
            if model_name == "naive":
                actual_frame = evaluated.sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True)
                expected_frame = expected_naive.sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True)
                naive_constant = (
                    len(actual_frame) == len(expected_frame)
                    and actual_frame["origin"].equals(expected_frame["origin"])
                    and actual_frame["h"].equals(expected_frame["h"])
                    and actual_frame["target_status"].astype(str).equals(expected_frame["target_status"].astype(str))
                    and actual_frame["y"].astype(float).equals(expected_frame["y"].astype(float))
                    and actual_frame["y_hat"].astype(float).equals(expected_frame["y_hat"].astype(float))
                )
                if not naive_constant:
                    raise GateFailedError("Baseline naive gagal: tujuh prediksi per origin tidak sama dengan y(T).",
                                          code="E-GATE", log_detail=f"series_id={series_id}")
                naive_metrics = metrics.set_index("h")
                manual_mae_match = True
                for step in range(1, horizon + 1):
                    expected_values = expected_frame.loc[expected_frame["h"] == step]
                    manual_mae = float((expected_values["y_hat"] - expected_values["y"]).abs().mean())
                    measured_mae = float(naive_metrics.loc[step, "MAE"])
                    if not math.isclose(manual_mae, measured_mae, rel_tol=1e-12, abs_tol=1e-9):
                        manual_mae_match = False
                        break
                if not manual_mae_match:
                    raise GateFailedError("Baseline naive gagal: MAE_h berbeda dari hitungan manual.",
                                          code="E-GATE", log_detail=f"series_id={series_id}")

            records = metrics.copy()
            records.insert(0, "series_id", series_id)
            records.insert(1, "model", model_name)
            records.insert(2, "config", "default")
            records.insert(3, "split", "validation")
            records["n_expected"] = [int(expected_n.loc[int(h)]) if isinstance(h, int) else int(expected_n.sum())
                                     for h in records["h"]]
            records["origins_requested"] = len(validation_origins)
            records["origins_used"] = origins_used
            records["pairs_excluded"] = int(evaluated.attrs.get("pairs_excluded", 0))
            records["origin_start"] = validation_origins.min().date().isoformat()
            records["origin_end"] = validation_origins.max().date().isoformat()
            records["naive_constant_y_T"] = naive_constant
            records["manual_MAE_match"] = manual_mae_match
            output_rows.append(records)

            by_h = metrics.loc[metrics["h"].isin(range(1, horizon + 1))].set_index("h")["MAE"]
            h1, h7 = float(by_h.loc[1]), float(by_h.loc[horizon])
            mae_deltas = {
                str(h): float(by_h.loc[h] - by_h.loc[h - 1])
                for h in range(2, horizon + 1)
            }
            per_model_sanity[model_name] = {
                "n_h": {str(h): int(observed_n.loc[h]) for h in range(1, horizon + 1)},
                "mae_by_horizon": {str(h): float(by_h.loc[h]) for h in range(1, horizon + 1)},
                "mae_delta_from_previous_horizon": mae_deltas,
                "mae_h7_to_h1_ratio": float(h7 / h1) if h1 else None,
                "mae_non_decreasing": bool(all(float(by_h.loc[h]) >= float(by_h.loc[h - 1])
                                                for h in range(2, horizon + 1))),
                "naive_constant_y_T": naive_constant,
                "manual_MAE_match": manual_mae_match,
            }

        train_frame = _read_training_features(context, series_id, plan.train_end)
        expected_train_rows = _expected_training_rows(context, series_id)
        if len(train_frame) != expected_train_rows or len(train_frame) < minimum_train_rows:
            raise GateFailedError("Jumlah baris latih aktual tidak sesuai Gerbang 2 atau minimum.",
                                  code="E-GATE", log_detail=f"series_id={series_id}, observed={len(train_frame)}, "
                                  f"split_plan={expected_train_rows}, minimum={minimum_train_rows}")
        train_x = train_frame.loc[:, list(FEATURE_NAMES)]
        train_y = train_frame["target"]
        initial_models = (
            ("LinearRegression", {}),
            ("RandomForest", dict(context.config.ml["models"]["random_forest"]["initial"])),
            ("GradientBoosting", dict(context.config.ml["models"]["gradient_boosting"]["initial"])),
        )
        expected_pairs = (expected_naive.loc[:, ["origin", "h"]]
                          .sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True))
        for model_name, initial_params in initial_models:
            estimator = make_estimator(model_name, initial_params, context.seed)
            fit_started = perf_counter()
            try:
                estimator.fit(train_x, train_y)
            except (TypeError, ValueError) as exc:
                raise GateFailedError("Pelatihan kandidat awal gagal.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, model={model_name}: {exc}") from exc
            fit_seconds = perf_counter() - fit_started
            eval_n_jobs = None
            if model_name == "RandomForest":
                eval_n_jobs = int(context.config.app["runtime"]["rf_predict_n_jobs"])
                estimator.set_params(n_jobs=eval_n_jobs)
            context.logger.info(
                "model_fit run_id=%s seed=%s series_id=%s model=%s config=B0 train_rows=%d "
                "train_start=%s train_end=%s fit_seconds=%.6f eval_n_jobs=%s",
                context.run_id, context.seed, series_id, model_name, len(train_frame),
                train_frame.index.min().date(), plan.train_end.date(), fit_seconds, eval_n_jobs,
            )
            spec = ForecastSpec(
                series_id=series_id, estimator=estimator, feature_names=tuple(FEATURE_NAMES), target_mode="level",
                unit=f"Rp/{context.config.data_spec['scope']['unit']}", algorithm=model_name,
                model_version="B0-initial", train_price_min=float(train_y.min()), train_price_max=float(train_y.max()),
            )
            evaluated = rolling_origin_eval(price, spec, validation_origins, context.config,
                                            target_status=status, exclude_imputed_targets=exclude_imputed)
            metrics = compute_metrics(evaluated, context.config)
            observed_n = metrics.set_index("h")["n"].reindex(range(1, horizon + 1), fill_value=0).astype(int)
            if not observed_n.equals(expected_n):
                raise GateFailedError("Kandidat model tidak memakai pasangan evaluasi yang sama dengan baseline.",
                                      code="E-GATE", log_detail=f"series_id={series_id}, model={model_name}, "
                                      f"expected_n={expected_n.to_dict()}, observed_n={observed_n.to_dict()}")
            origins_used = int(evaluated.attrs.get("origins_used", 0))
            origins_excluded = int(evaluated.attrs.get("origins_excluded", 0))
            model_pairs = (evaluated.loc[:, ["origin", "h"]]
                           .sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True))
            if (origins_used != len(validation_origins) or origins_excluded
                    or not model_pairs.equals(expected_pairs)):
                raise GateFailedError("Kandidat model tidak memakai origin/pasangan validasi identik.",
                                      code="E-GATE", log_detail=f"series_id={series_id}, model={model_name}, "
                                      f"requested={len(validation_origins)}, used={origins_used}, "
                                      f"excluded_origins={origins_excluded}, pairs={len(model_pairs)}/"
                                      f"{len(expected_pairs)}")
            records = metrics.copy()
            records.insert(0, "series_id", series_id)
            records.insert(1, "model", model_name)
            records.insert(2, "config", "B0")
            records.insert(3, "split", "validation")
            records["config_hash"] = context.config.hash()
            records["seed"] = context.seed
            records["n_train"] = len(train_frame)
            records["train_target_start"] = train_frame.index.min().date().isoformat()
            records["train_end"] = plan.train_end.date().isoformat()
            records["origins_requested"] = len(validation_origins)
            records["origins_used"] = origins_used
            records["pairs_excluded"] = int(evaluated.attrs.get("pairs_excluded", 0))
            initial_model_rows.append(records)
            context.logger.info(
                "model_validation run_id=%s series_id=%s model=%s config=B0 origins=%d pairs=%d eval_n_jobs=%s",
                context.run_id, series_id, model_name, origins_used, len(model_pairs), eval_n_jobs,
            )
        sanity[series_id] = per_model_sanity

    output = pd.concat(output_rows, ignore_index=True)
    summary = {
        "config_hash": context.config.hash(), "seed": context.seed, "split": "validation",
        "train_end": context.config.ml["split"]["train_end"],
        "val_end": context.config.ml["split"]["val_end"],
        "origins_requested_per_series": len(origins(plans[sorted(plans)[0]], "validation")),
        "gate3_source_fingerprint": gate_status["source_fingerprint"], "series": sanity,
    }
    reports_dir = context.project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "baseline_validation.csv"
    json_path = reports_dir / "baseline_validation_sanity.json"
    _write_baseline_csv_atomic(output, csv_path)
    model_output = pd.concat(initial_model_rows, ignore_index=True)
    model_path = reports_dir / "model_validation.csv"
    _write_baseline_csv_atomic(model_output, model_path)
    alarm_report = check_suspicious_validation_results(model_output, output, context.config)
    alarm_report.update({
        "config_hash": context.config.hash(), "train_end": context.config.ml["split"]["train_end"],
        "val_end": context.config.ml["split"]["val_end"],
    })
    alarm_path = reports_dir / "leakage_alarm_validation.json"
    _write_json_atomic(alarm_report, alarm_path)
    context.logger.log(logging.WARNING if alarm_report["status"] != "clear" else logging.INFO,
                       "validation_leakage_alarm status=%s report=%s", alarm_report["status"], alarm_path)
    context.logger.info("validation results written series=%d baseline_rows=%d model_rows=%d "
                        "baseline_csv=%s sanity=%s model_csv=%s alarm_report=%s alarm_status=%s",
                        len(series_ids), len(output), len(model_output), csv_path, json_path, model_path,
                        alarm_path, alarm_report["status"])
    summary["leakage_alarm_status"] = alarm_report["status"]
    _write_json_atomic(summary, json_path)
    if alarm_report["status"] != "clear":
        raise GateFailedError("Alarm hasil validasi aktif; hentikan sebelum tuning dan tinjau laporan serta tes T01–T03.",
                              code="E-GATE", log_detail=str(alarm_path))
    return summary


def _require_clear_validation_alarm(context: RunContext, gate_status: dict[str, Any],
                                    series_ids: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require fresh T5.3/T5.4 reports tied to current code, config, and inputs."""
    reports_dir = context.project_root / "reports"
    paths = {
        "baseline_csv": reports_dir / "baseline_validation.csv",
        "baseline_summary": reports_dir / "baseline_validation_sanity.json",
        "model_csv": reports_dir / "model_validation.csv",
        "alarm": reports_dir / "leakage_alarm_validation.json",
    }
    try:
        baseline_summary = json.loads(paths["baseline_summary"].read_text(encoding="utf-8"))
        alarm_report = json.loads(paths["alarm"].read_text(encoding="utf-8"))
        baseline_metrics = pd.read_csv(paths["baseline_csv"])
        model_metrics = pd.read_csv(paths["model_csv"])
    except (OSError, UnicodeError, json.JSONDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise GateFailedError("Tuning RF ditolak: laporan T5.3/T5.4 belum tersedia atau tidak terbaca.",
                              code="E-GATE", log_detail=str(exc)) from exc

    expected_meta = {
        "config_hash": context.config.hash(),
        "train_end": str(context.config.ml["split"]["train_end"]),
        "val_end": str(context.config.ml["split"]["val_end"]),
    }
    if (any(baseline_summary.get(key) != value for key, value in expected_meta.items())
            or any(alarm_report.get(key) != value for key, value in expected_meta.items())
            or baseline_summary.get("split") != "validation"
            or baseline_summary.get("gate3_source_fingerprint") != gate_status.get("source_fingerprint")
            or baseline_summary.get("leakage_alarm_status") != "clear"
            or alarm_report.get("split") != "validation"):
        raise GateFailedError("Tuning RF ditolak: bukti seleksi/alarm tidak cocok dengan split atau Gerbang 3 terkini.",
                              code="E-GATE", log_detail="stale or mismatched validation report metadata")

    # A report must postdate Gate 3 and all source files used for model selection.
    try:
        gate_checked_at = datetime.fromisoformat(str(gate_status["checked_at"]))
        gate_timestamp = gate_checked_at.timestamp()
        report_timestamp = min(path.stat().st_mtime for path in paths.values())
        input_paths = [context.prices_clean_path,
                       *(context.processed_dir / f"features_{series_id}.csv" for series_id in series_ids),
                       *(context.processed_dir / f"split_plan_{series_id}.json" for series_id in series_ids)]
        input_timestamp = max(path.stat().st_mtime for path in input_paths)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise GateFailedError("Tuning RF ditolak: bukti waktu seleksi/Gerbang 3 tidak lengkap.",
                              code="E-GATE", log_detail=str(exc)) from exc
    if report_timestamp < gate_timestamp or report_timestamp < input_timestamp:
        raise GateFailedError("Tuning RF ditolak: laporan T5.3/T5.4 lebih lama daripada input atau Gerbang 3.",
                              code="E-GATE", log_detail="validation reports must be regenerated with train select")

    try:
        expected_alarm = check_suspicious_validation_results(model_metrics, baseline_metrics, context.config)
    except (TypeError, ValueError) as exc:
        raise GateFailedError("Tuning RF ditolak: metrik validasi tidak dapat memverifikasi status alarm.",
                              code="E-GATE", log_detail=str(exc)) from exc
    if (alarm_report.get("status") != expected_alarm["status"]
            or alarm_report.get("results") != expected_alarm["results"]):
        raise GateFailedError("Tuning RF ditolak: laporan alarm tidak cocok dengan metrik validasi.",
                              code="E-GATE", log_detail="leakage alarm report/metrics mismatch")
    if expected_alarm["status"] != "clear":
        raise GateFailedError("Tuning RF dihentikan karena alarm leakage validasi aktif; investigasi wajib dilakukan.",
                              code="E-GATE", log_detail=str(paths["alarm"]))

    expected_series = set(series_ids)
    if set(baseline_summary.get("series", {})) != expected_series:
        raise GateFailedError("Tuning RF ditolak: seri pada laporan validasi tidak lengkap.", code="E-GATE")
    model_pairs = set(zip(model_metrics["series_id"].astype(str), model_metrics["model"].astype(str)))
    expected_pairs = {(series_id, model) for series_id in expected_series
                      for model in ("LinearRegression", "RandomForest", "GradientBoosting")}
    if model_pairs != expected_pairs:
        raise GateFailedError("Tuning RF ditolak: laporan validasi awal tidak memuat semua model/seri.",
                              code="E-GATE", log_detail=f"expected={sorted(expected_pairs)}, actual={sorted(model_pairs)}")
    return baseline_metrics, model_metrics


def _adopt_e1(mae_e1: float, mae_b0: float, threshold: float) -> bool:
    """Apply the locked E1 relative-MAE adoption rule."""
    return mae_e1 <= threshold * mae_b0


def _choose_feature_ablation(mae_b1: float, mae_e2: float, mae_e3: float,
                             mae_e23: float | None, threshold: float) -> dict[str, Any]:
    """Choose calendar-feature removals using the ordered, configured E2/E3 protocol."""
    e2_pass = mae_e2 <= threshold * mae_b1
    e3_pass = mae_e3 <= threshold * mae_b1
    e23_pass = None
    if e2_pass and e3_pass:
        if mae_e23 is None:
            raise GateFailedError("Varian gabungan E2+E3 wajib dievaluasi setelah keduanya lolos.", code="E-GATE")
        e23_pass = mae_e23 <= threshold * mae_b1
        if e23_pass:
            selected = "E23_no_month_day_of_week"
            reason = "E2 dan E3 lolos; varian gabungan juga memenuhi ambang terhadap B1."
        elif mae_e2 < mae_e3:
            selected = "E2_no_month"
            reason = "Varian gabungan gagal; E2 memiliki MAE_macro lebih rendah daripada E3."
        elif mae_e3 < mae_e2:
            selected = "E3_no_day_of_week"
            reason = "Varian gabungan gagal; E3 memiliki MAE_macro lebih rendah daripada E2."
        else:
            selected = "B1"
            reason = "Varian gabungan gagal dan MAE_macro E2/E3 sama; pertahankan B1."
    elif e2_pass:
        selected = "E2_no_month"
        reason = "Hanya E2 yang memenuhi ambang terhadap B1."
    elif e3_pass:
        selected = "E3_no_day_of_week"
        reason = "Hanya E3 yang memenuhi ambang terhadap B1."
    else:
        selected = "B1"
        reason = "E2 dan E3 melampaui batas MAE_macro terhadap B1; pertahankan B1."
    return {"E2_pass": e2_pass, "E3_pass": e3_pass, "E23_pass": e23_pass,
            "selected": selected, "reason": reason}


def _evaluate_ablation_candidate(context: RunContext, *, series_id: str, algorithm: str, variant: str,
                                 target_mode: str, feature_names: tuple[str, ...], params: dict[str, Any],
                                 train_frame: pd.DataFrame, price: pd.Series, status: pd.Series,
                                 validation_origins: pd.DatetimeIndex, expected_n: pd.Series,
                                 expected_pairs: pd.DataFrame,
                                 expected_pairs_excluded: int) -> tuple[pd.DataFrame, int]:
    """Fit one initial-parameter ablation and evaluate exact validation pairs in price units."""
    train_x = train_frame.loc[:, list(feature_names)]
    price_target = train_frame["target"]
    train_y = price_target if target_mode == "level" else price_target - train_frame["lag_1"]
    estimator = make_estimator(algorithm, params, context.seed)
    try:
        estimator.fit(train_x, train_y)
    except (TypeError, ValueError) as exc:
        raise GateFailedError("Pelatihan varian ablasi gagal.", code="E-GATE",
                              log_detail=f"series={series_id}, model={algorithm}, variant={variant}: {exc}") from exc
    if algorithm == "RandomForest":
        estimator.set_params(n_jobs=int(context.config.app["runtime"]["rf_predict_n_jobs"]))
    spec = ForecastSpec(
        series_id=series_id, estimator=estimator, feature_names=feature_names, target_mode=target_mode,
        unit=f"Rp/{context.config.data_spec['scope']['unit']}", algorithm=algorithm,
        model_version=f"T5.8-{variant}", train_price_min=float(price_target.min()),
        train_price_max=float(price_target.max()),
    )
    evaluation = rolling_origin_eval(
        price, spec, validation_origins, context.config,
        target_status=status, exclude_imputed_targets=bool(context.config.ml["eval"]["exclude_imputed_targets"]),
    )
    metrics = compute_metrics(evaluation, context.config)
    observed_n = metrics.set_index("h")["n"].reindex(expected_n.index, fill_value=0).astype(int)
    candidate_pairs = (evaluation.loc[:, ["origin", "h"]]
                       .sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True))
    origins_used = int(evaluation.attrs.get("origins_used", 0))
    pairs_excluded = int(evaluation.attrs.get("pairs_excluded", 0))
    if (not observed_n.equals(expected_n) or origins_used != len(validation_origins)
            or int(evaluation.attrs.get("origins_excluded", 0))
            or pairs_excluded != expected_pairs_excluded or not candidate_pairs.equals(expected_pairs)):
        raise GateFailedError("Varian ablasi tidak memakai pasangan/origin validasi identik.", code="E-GATE",
                              log_detail=f"series={series_id}, model={algorithm}, variant={variant}, "
                              f"origins={origins_used}/{len(validation_origins)}, "
                              f"pairs={len(candidate_pairs)}/{len(expected_pairs)}, "
                              f"counts_match={observed_n.equals(expected_n)}, "
                              f"excluded_pairs={pairs_excluded}/{expected_pairs_excluded}, "
                              f"pairs_match={candidate_pairs.equals(expected_pairs)}")
    return metrics, pairs_excluded


def _ablation_metric_rows(metrics: pd.DataFrame, *, series_id: str, algorithm: str, variant: str,
                          target_mode: str, feature_names: tuple[str, ...], params: dict[str, Any],
                          reference_variant: str, reference_mae: float | None, threshold: float | None,
                          passes_threshold: bool | None, selected_variant: str, decision_reason: str,
                          config_hash: str, seed: int, n_train: int, train_end: str,
                          origins_requested: int, origins_used: int, pairs_excluded: int,
                          origin_start: str, origin_end: str) -> list[dict[str, Any]]:
    mae_macro = float(metrics.loc[metrics["h"].astype(str).eq("macro"), "MAE"].iloc[0])
    rows = []
    for metric in metrics.to_dict(orient="records"):
        rows.append({
            "series_id": series_id, "model": algorithm, "variant": variant, "split": "validation",
            **metric, "MAE_macro": mae_macro, "target_mode": target_mode,
            "feature_names": json.dumps(feature_names, separators=(",", ":")),
            "parameters": json.dumps(params, sort_keys=True, separators=(",", ":")),
            "reference_variant": reference_variant, "reference_MAE_macro": reference_mae,
            "adoption_threshold_ratio": threshold, "passes_threshold": passes_threshold,
            "selected_variant": selected_variant, "selected": variant == selected_variant,
            "decision_reason": decision_reason, "config_hash": config_hash, "seed": seed,
            "n_train": n_train, "train_end": train_end,
            "origins_requested": origins_requested, "origins_used": origins_used,
            "pairs_excluded": pairs_excluded, "origin_start": origin_start, "origin_end": origin_end,
        })
    return rows


def _require_ablation_decisions(context: RunContext, gate_status: dict[str, Any],
                                series_ids: set[str]) -> dict[str, dict[str, dict[str, Any]]]:
    """Load current B* choices and verify they are backed by fresh validation reports."""
    reports_dir = context.project_root / "reports"
    summary_path = reports_dir / "ablation_summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GateFailedError("Tuning ditolak: hasil ablasi T5.8 belum tersedia atau tidak terbaca.",
                              code="E-GATE", log_detail=str(exc)) from exc
    expected_meta = {
        "config_hash": context.config.hash(), "split": "validation",
        "train_end": str(context.config.ml["split"]["train_end"]),
        "val_end": str(context.config.ml["split"]["val_end"]),
        "gate3_source_fingerprint": gate_status.get("source_fingerprint"),
    }
    if (summary.get("status") != "completed"
            or any(summary.get(key) != value for key, value in expected_meta.items())
            or set(summary.get("series", {})) != set(series_ids)):
        raise GateFailedError("Tuning ditolak: keputusan ablasi tidak cocok dengan data, split, atau Gerbang 3.",
                              code="E-GATE", log_detail="stale/mismatched T5.8 summary metadata")

    try:
        gate_timestamp = datetime.fromisoformat(str(gate_status["checked_at"])).timestamp()
        input_paths = [context.prices_clean_path,
                       *(context.processed_dir / f"features_{series_id}.csv" for series_id in series_ids),
                       *(context.processed_dir / f"split_plan_{series_id}.json" for series_id in series_ids)]
        newest_input = max(path.stat().st_mtime for path in input_paths)
        if summary_path.stat().st_mtime < max(gate_timestamp, newest_input):
            raise GateFailedError("Tuning ditolak: hasil ablasi lebih lama daripada input atau Gerbang 3.",
                                  code="E-GATE", log_detail="rerun train ablate after train check/select")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, GateFailedError):
            raise
        raise GateFailedError("Tuning ditolak: waktu Gerbang 3/input ablasi tidak lengkap.",
                              code="E-GATE", log_detail=str(exc)) from exc

    decisions: dict[str, dict[str, dict[str, Any]]] = {}
    for series_id in sorted(series_ids):
        report_path = reports_dir / f"tuning_{series_id}.csv"
        try:
            report = pd.read_csv(report_path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise GateFailedError("Tuning ditolak: laporan varian T5.8 tidak tersedia.", code="E-GATE",
                                  log_detail=f"{report_path.name}: {exc}") from exc
        if (report.empty or set(report["series_id"].astype(str)) != {series_id}
                or set(report["split"].astype(str)) != {"validation"}
                or set(report["config_hash"].astype(str)) != {context.config.hash()}):
            raise GateFailedError("Tuning ditolak: laporan varian T5.8 bukan hasil validasi konfigurasi aktif.",
                                  code="E-GATE", log_detail=report_path.name)
        if report_path.stat().st_mtime < max(gate_timestamp, newest_input):
            raise GateFailedError("Tuning ditolak: laporan varian T5.8 lebih lama daripada input atau Gerbang 3.",
                                  code="E-GATE", log_detail=report_path.name)
        decisions[series_id] = {}
        for algorithm in ("LinearRegression", "RandomForest", "GradientBoosting"):
            entry = summary["series"][series_id].get(algorithm)
            candidates = report.loc[report["model"].astype(str).eq(algorithm)].copy()
            if not isinstance(entry, dict) or candidates.empty:
                raise GateFailedError("Tuning ditolak: keputusan B* per model tidak lengkap.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, model={algorithm}")
            selected = candidates.loc[candidates["selected"].astype(str).str.casefold().eq("true")]
            if (selected.empty or selected["variant"].astype(str).nunique() != 1
                    or selected["target_mode"].astype(str).nunique() != 1
                    or selected["feature_names"].astype(str).nunique() != 1):
                raise GateFailedError("Tuning ditolak: baris B* terpilih tidak tunggal.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, model={algorithm}")
            try:
                feature_names = tuple(json.loads(selected["feature_names"].iloc[0]))
            except (TypeError, json.JSONDecodeError) as exc:
                raise GateFailedError("Tuning ditolak: katalog fitur B* tidak valid.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, model={algorithm}") from exc
            target_mode = str(selected["target_mode"].iloc[0])
            expected_features = tuple(name for name in FEATURE_NAMES if name in feature_names)
            if (target_mode not in {"level", "diff_lag1"} or not feature_names
                    or feature_names != expected_features
                    or (target_mode == "diff_lag1" and "lag_1" not in feature_names)
                    or str(entry.get("selected_variant")) != str(selected["variant"].iloc[0])
                    or str(entry.get("selected_target_mode")) != target_mode
                    or tuple(entry.get("selected_feature_names", ())) != feature_names):
                raise GateFailedError("Tuning ditolak: metadata B* tidak konsisten dengan laporan ablasi.",
                                      code="E-GATE", log_detail=f"series_id={series_id}, model={algorithm}")
            decisions[series_id][algorithm] = {
                "variant": str(selected["variant"].iloc[0]), "target_mode": target_mode,
                "feature_names": feature_names,
            }
    return decisions


def stage_ablate(context: RunContext) -> dict[str, Any]:
    """Evaluate the locked E1-E3 ablation sequence on validation only."""
    context.logger.info("run_id=%s seed=%s stage=ablate config_hash=%s",
                        context.run_id, context.seed, context.config.hash())
    gate_status = require_select_prerequisites(context)
    plan_paths = sorted(context.processed_dir.glob("split_plan_*.json"))
    series_ids = {path.name[len("split_plan_"):-len(".json")] for path in plan_paths}
    if not series_ids:
        raise GateFailedError("Ablasi ditolak: SplitPlan tidak ditemukan.", code="E-GATE")
    _, model_metrics = _require_clear_validation_alarm(context, gate_status, series_ids)
    plans = {series_id: _validation_split_plan(context, series_id) for series_id in sorted(series_ids)}
    val_end = pd.Timestamp(context.config.ml["split"]["val_end"])
    histories = _read_validation_history(context, series_ids, val_end)
    horizon = int(context.config.ml["horizon"])
    min_train_rows = int(context.config.data_spec["gate"]["min_train_rows"])
    e1_threshold = float(context.config.ml["ablation"]["E1_adopt_if_mae_leq"])
    feature_threshold = float(context.config.ml["ablation"]["E2_E3_drop_if_mae_leq"])
    report_rows: dict[str, list[dict[str, Any]]] = {series_id: [] for series_id in series_ids}
    summary: dict[str, Any] = {
        "status": "completed", "config_hash": context.config.hash(), "seed": context.seed,
        "gate3_source_fingerprint": gate_status["source_fingerprint"],
        "split": "validation", "train_end": context.config.ml["split"]["train_end"],
        "val_end": context.config.ml["split"]["val_end"],
        "thresholds": {"E1_adopt_if_mae_leq": e1_threshold,
                       "E2_E3_drop_if_mae_leq": feature_threshold}, "series": {},
    }
    initial_parameters = {
        "LinearRegression": {},
        "RandomForest": dict(context.config.ml["models"]["random_forest"]["initial"]),
        "GradientBoosting": dict(context.config.ml["models"]["gradient_boosting"]["initial"]),
    }
    full_features = tuple(FEATURE_NAMES)

    for series_id in sorted(series_ids):
        plan = plans[series_id]
        price, status = histories[series_id]
        validation_origins = origins(plan, "validation")
        expected_eval = _expected_naive_evaluation(
            price, status, validation_origins, horizon,
            bool(context.config.ml["eval"]["exclude_imputed_targets"]),
        )
        expected_pairs = (expected_eval.loc[:, ["origin", "h"]]
                          .sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True))
        expected_pairs_excluded = len(validation_origins) * horizon - len(expected_pairs)
        expected_n = expected_eval.groupby("h").size().reindex(range(1, horizon + 1), fill_value=0).astype(int)
        train_frame = _read_training_features(context, series_id, plan.train_end)
        expected_train = _expected_training_rows(context, series_id)
        if len(train_frame) != expected_train or len(train_frame) < min_train_rows:
            raise GateFailedError("Jumlah baris latih ablasi tidak sesuai Gerbang 2 atau minimum.", code="E-GATE",
                                  log_detail=f"series_id={series_id}, observed={len(train_frame)}, "
                                  f"split_plan={expected_train}, minimum={min_train_rows}")
        series_summary = {}
        for algorithm, params in initial_parameters.items():
            b0 = model_metrics.loc[
                model_metrics["series_id"].astype(str).eq(series_id)
                & model_metrics["model"].astype(str).eq(algorithm)
            ].copy()
            expected_h = {*(str(h) for h in range(1, horizon + 1)), "macro", "pooled"}
            if (set(b0["split"].astype(str)) != {"validation"}
                    or set(b0["config"].astype(str)) != {"B0"}
                    or set(b0["config_hash"].astype(str)) != {context.config.hash()}
                    or b0["h"].astype(str).duplicated().any()
                    or set(b0["h"].astype(str)) != expected_h
                    or b0["origins_used"].astype(int).ne(len(validation_origins)).any()
                    or b0["n_train"].astype(int).ne(len(train_frame)).any()):
                raise GateFailedError("B0 validasi tidak lengkap atau tidak sesuai konfigurasi ablasi.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, model={algorithm}")
            b0_mae = float(b0.loc[b0["h"].astype(str).eq("macro"), "MAE"].iloc[0])
            if not math.isfinite(b0_mae) or b0_mae <= 0:
                raise GateFailedError("MAE_macro B0 tidak layak untuk dibandingkan pada ablasi.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, model={algorithm}, MAE_macro={b0_mae}")
            b0 = b0.sort_values("h", key=lambda column: column.astype(str))
            report_rows[series_id].extend(_ablation_metric_rows(
                b0[["h", "n", "n_mape", "mape_dropped", "MAE", "RMSE", "MAPE", "ME"]],
                series_id=series_id, algorithm=algorithm, variant="B0", target_mode="level",
                feature_names=full_features, params=params, reference_variant="none", reference_mae=None,
                threshold=None, passes_threshold=None, selected_variant="", decision_reason="Konfigurasi dasar tervalidasi T5.3.",
                config_hash=context.config.hash(), seed=context.seed, n_train=len(train_frame),
                train_end=plan.train_end.date().isoformat(), origins_requested=len(validation_origins),
                origins_used=len(validation_origins), pairs_excluded=int(b0["pairs_excluded"].iloc[0]),
                origin_start=validation_origins.min().date().isoformat(),
                origin_end=validation_origins.max().date().isoformat(),
            ))

            candidate_metrics: dict[str, pd.DataFrame] = {}
            candidate_exclusions: dict[str, int] = {}
            base1_variant, base1_mode, base1_features = "B0", "level", full_features
            e1_mae = None
            if algorithm in {"RandomForest", "GradientBoosting"}:
                e1_metrics, e1_excluded = _evaluate_ablation_candidate(
                    context, series_id=series_id, algorithm=algorithm, variant="E1_diff_lag1",
                    target_mode="diff_lag1", feature_names=full_features, params=params,
                    train_frame=train_frame, price=price, status=status,
                    validation_origins=validation_origins, expected_n=expected_n, expected_pairs=expected_pairs,
                    expected_pairs_excluded=expected_pairs_excluded,
                )
                candidate_metrics["E1_diff_lag1"] = e1_metrics
                candidate_exclusions["E1_diff_lag1"] = e1_excluded
                e1_mae = float(e1_metrics.loc[e1_metrics["h"].astype(str).eq("macro"), "MAE"].iloc[0])
                e1_pass = _adopt_e1(e1_mae, b0_mae, e1_threshold)
                if e1_pass:
                    base1_variant, base1_mode = "E1_diff_lag1", "diff_lag1"
                e1_reason = ("E1 diadopsi sebagai B1 karena MAE_macro memenuhi ambang terhadap B0."
                             if e1_pass else "E1 ditolak karena MAE_macro tidak memenuhi ambang terhadap B0.")

            e2_features = tuple(name for name in base1_features if name != "month")
            e3_features = tuple(name for name in base1_features if name != "day_of_week")
            e2_metrics, e2_excluded = _evaluate_ablation_candidate(
                context, series_id=series_id, algorithm=algorithm, variant="E2_no_month",
                target_mode=base1_mode, feature_names=e2_features, params=params,
                train_frame=train_frame, price=price, status=status,
                validation_origins=validation_origins, expected_n=expected_n, expected_pairs=expected_pairs,
                expected_pairs_excluded=expected_pairs_excluded,
            )
            e3_metrics, e3_excluded = _evaluate_ablation_candidate(
                context, series_id=series_id, algorithm=algorithm, variant="E3_no_day_of_week",
                target_mode=base1_mode, feature_names=e3_features, params=params,
                train_frame=train_frame, price=price, status=status,
                validation_origins=validation_origins, expected_n=expected_n, expected_pairs=expected_pairs,
                expected_pairs_excluded=expected_pairs_excluded,
            )
            candidate_metrics.update({"E2_no_month": e2_metrics, "E3_no_day_of_week": e3_metrics})
            candidate_exclusions.update({"E2_no_month": e2_excluded, "E3_no_day_of_week": e3_excluded})
            b1_mae = e1_mae if base1_variant == "E1_diff_lag1" else b0_mae
            e2_mae = float(e2_metrics.loc[e2_metrics["h"].astype(str).eq("macro"), "MAE"].iloc[0])
            e3_mae = float(e3_metrics.loc[e3_metrics["h"].astype(str).eq("macro"), "MAE"].iloc[0])
            both_pass = e2_mae <= feature_threshold * b1_mae and e3_mae <= feature_threshold * b1_mae
            e23_metrics = None
            e23_mae = None
            if both_pass:
                e23_features = tuple(name for name in base1_features if name not in {"month", "day_of_week"})
                e23_metrics, e23_excluded = _evaluate_ablation_candidate(
                    context, series_id=series_id, algorithm=algorithm, variant="E23_no_month_day_of_week",
                    target_mode=base1_mode, feature_names=e23_features, params=params,
                    train_frame=train_frame, price=price, status=status,
                    validation_origins=validation_origins, expected_n=expected_n, expected_pairs=expected_pairs,
                    expected_pairs_excluded=expected_pairs_excluded,
                )
                candidate_metrics["E23_no_month_day_of_week"] = e23_metrics
                candidate_exclusions["E23_no_month_day_of_week"] = e23_excluded
                e23_mae = float(e23_metrics.loc[e23_metrics["h"].astype(str).eq("macro"), "MAE"].iloc[0])
            decision = _choose_feature_ablation(b1_mae, e2_mae, e3_mae, e23_mae, feature_threshold)
            selected_variant = base1_variant if decision["selected"] == "B1" else decision["selected"]
            feature_drops = {
                "B0": set(), "E1_diff_lag1": set(), "E2_no_month": {"month"},
                "E3_no_day_of_week": {"day_of_week"},
                "E23_no_month_day_of_week": {"month", "day_of_week"},
            }
            selected_mode = base1_mode if selected_variant != "B0" else "level"
            selected_features = tuple(name for name in full_features if name not in feature_drops[selected_variant])
            for variant, metrics in candidate_metrics.items():
                reference_variant = "B0" if variant == "E1_diff_lag1" else base1_variant
                reference_mae = b0_mae if variant == "E1_diff_lag1" else b1_mae
                threshold = e1_threshold if variant == "E1_diff_lag1" else feature_threshold
                if variant == "E1_diff_lag1":
                    passes = _adopt_e1(e1_mae, b0_mae, e1_threshold)
                    reason = ("E1 diadopsi sebagai B1 karena MAE_macro memenuhi ambang terhadap B0."
                              if passes else "E1 ditolak karena MAE_macro tidak memenuhi ambang terhadap B0.")
                elif variant == "E2_no_month":
                    passes = decision["E2_pass"]
                    reason = ("Memenuhi ambang E2 dan terpilih sebagai B*." if passes and selected_variant == variant else
                              "Memenuhi ambang E2, tetapi protokol memilih varian lain." if passes else
                              "Ditolak: MAE_macro E2 melebihi batas terhadap B1.")
                elif variant == "E3_no_day_of_week":
                    passes = decision["E3_pass"]
                    reason = ("Memenuhi ambang E3 dan terpilih sebagai B*." if passes and selected_variant == variant else
                              "Memenuhi ambang E3, tetapi protokol memilih varian lain." if passes else
                              "Ditolak: MAE_macro E3 melebihi batas terhadap B1.")
                else:
                    passes = decision["E23_pass"]
                    reason = ("Varian gabungan memenuhi ambang dan terpilih sebagai B*." if passes else
                              "Varian gabungan tidak memenuhi ambang; protokol memilih E2 atau E3 yang lebih baik.")
                variant_features = tuple(name for name in full_features if name not in feature_drops[variant])
                variant_mode = "diff_lag1" if variant == "E1_diff_lag1" else base1_mode
                report_rows[series_id].extend(_ablation_metric_rows(
                    metrics, series_id=series_id, algorithm=algorithm, variant=variant,
                    target_mode=variant_mode, feature_names=variant_features, params=params,
                    reference_variant=reference_variant, reference_mae=reference_mae, threshold=threshold,
                    passes_threshold=passes, selected_variant=selected_variant, decision_reason=reason,
                    config_hash=context.config.hash(), seed=context.seed, n_train=len(train_frame),
                    train_end=plan.train_end.date().isoformat(), origins_requested=len(validation_origins),
                    origins_used=len(validation_origins), pairs_excluded=candidate_exclusions[variant],
                    origin_start=validation_origins.min().date().isoformat(),
                    origin_end=validation_origins.max().date().isoformat(),
                ))
            for row in report_rows[series_id]:
                if row["model"] == algorithm and row["variant"] == "B0":
                    row["selected_variant"] = selected_variant
                    row["selected"] = selected_variant == "B0"
                    row["decision_reason"] = decision["reason"]
            series_summary[algorithm] = {
                "B0_MAE_macro": b0_mae, "E1_MAE_macro": e1_mae,
                "B1_variant": base1_variant, "B1_target_mode": base1_mode, "B1_MAE_macro": b1_mae,
                "E2_MAE_macro": e2_mae, "E3_MAE_macro": e3_mae, "E23_MAE_macro": e23_mae,
                **decision, "selected_variant": selected_variant, "selected_target_mode": selected_mode,
                "selected_feature_names": list(selected_features),
            }
            context.logger.info("ablation_decision run_id=%s series_id=%s model=%s B0=%.8f B1=%s "
                                "selected=%s E2_pass=%s E3_pass=%s E23_pass=%s",
                                context.run_id, series_id, algorithm, b0_mae, base1_variant,
                                selected_variant, decision["E2_pass"], decision["E3_pass"], decision["E23_pass"])
        summary["series"][series_id] = series_summary

    for series_id in sorted(series_ids):
        destination = context.project_root / "reports" / f"tuning_{series_id}.csv"
        _write_baseline_csv_atomic(pd.DataFrame(report_rows[series_id]), destination)
        context.logger.info("ablation_report series_id=%s rows=%d report=%s",
                            series_id, len(report_rows[series_id]), destination)
    _write_json_atomic(summary, context.project_root / "reports" / "ablation_summary.json")
    return summary


def stage_tune_random_forest(context: RunContext) -> dict[str, Any]:
    """Tune every configured RF grid point by recursive rolling-origin validation."""
    context.logger.info("run_id=%s seed=%s stage=tune_rf config_hash=%s",
                        context.run_id, context.seed, context.config.hash())
    gate_status = require_select_prerequisites(context)
    plan_paths = sorted(context.processed_dir.glob("split_plan_*.json"))
    series_ids = {path.name[len("split_plan_"):-len(".json")] for path in plan_paths}
    if not series_ids:
        raise GateFailedError("Tuning RF ditolak: SplitPlan tidak ditemukan.", code="E-GATE")
    _require_clear_validation_alarm(context, gate_status, series_ids)
    ablation = _require_ablation_decisions(context, gate_status, series_ids)

    plans = {series_id: _validation_split_plan(context, series_id) for series_id in sorted(series_ids)}
    val_end = pd.Timestamp(context.config.ml["split"]["val_end"])
    histories = _read_validation_history(context, series_ids, val_end)
    if set(histories) != set(plans):
        raise DataValidationError("Seri Lapisan 1 tidak cocok dengan seri SplitPlan untuk tuning RF.",
                                  code="E-TUNE-INPUT")

    rf_config = context.config.ml["models"]["random_forest"]
    grid = rf_config["grid"]
    grid_names = ("max_depth", "min_samples_leaf", "max_features")
    if set(grid) != set(grid_names):
        raise GateFailedError("Grid RF harus tepat memakai max_depth, min_samples_leaf, dan max_features.",
                              code="E-GATE", log_detail=f"grid keys={sorted(grid)}")
    combinations = [dict(zip(grid_names, values)) for values in product(*(grid[name] for name in grid_names))]
    if len(combinations) != 18 or len({tuple(params[name] for name in grid_names) for params in combinations}) != 18:
        raise GateFailedError("Grid RF harus memuat tepat 18 kombinasi unik sesuai spesifikasi.", code="E-GATE",
                              log_detail=f"observed combinations={len(combinations)}")

    horizon = int(context.config.ml["horizon"])
    exclude_imputed = bool(context.config.ml["eval"]["exclude_imputed_targets"])
    min_train_rows = int(context.config.data_spec["gate"]["min_train_rows"])
    tuning_reports: dict[str, Path] = {}
    output_summary = {"status": "clear", "config_hash": context.config.hash(), "seed": context.seed,
                      "split": "validation", "train_end": context.config.ml["split"]["train_end"],
                      "val_end": context.config.ml["split"]["val_end"], "grid_size": len(combinations),
                      "series": {}}

    for series_id in sorted(series_ids):
        plan = plans[series_id]
        price, status = histories[series_id]
        val_origins = origins(plan, "validation")
        expected_eval = _expected_naive_evaluation(price, status, val_origins, horizon, exclude_imputed)
        expected_pairs = (expected_eval.loc[:, ["origin", "h"]]
                          .sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True))
        expected_n = expected_eval.groupby("h").size().reindex(range(1, horizon + 1), fill_value=0).astype(int)
        train_frame = _read_training_features(context, series_id, plan.train_end)
        expected_train_rows = _expected_training_rows(context, series_id)
        if len(train_frame) != expected_train_rows or len(train_frame) < min_train_rows:
            raise GateFailedError("Jumlah baris latih RF tidak sesuai Gerbang 2 atau minimum.", code="E-GATE",
                                  log_detail=f"series_id={series_id}, observed={len(train_frame)}, "
                                  f"split_plan={expected_train_rows}, minimum={min_train_rows}")
        selected = ablation[series_id]["RandomForest"]
        target_mode = selected["target_mode"]
        feature_names = selected["feature_names"]
        price_target = train_frame["target"]
        train_x = train_frame.loc[:, list(feature_names)]
        train_y = price_target if target_mode == "level" else price_target - train_frame["lag_1"]
        records: list[pd.DataFrame] = []
        candidate_summaries = []

        for index, params in enumerate(combinations, start=1):
            candidate_id = f"rf_{index:02d}"
            estimator = make_estimator("RandomForest", params, context.seed)
            fit_started = perf_counter()
            try:
                estimator.fit(train_x, train_y)
            except (TypeError, ValueError) as exc:
                raise GateFailedError("Pelatihan kandidat grid Random Forest gagal.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, candidate={candidate_id}: {exc}") from exc
            fit_seconds = perf_counter() - fit_started
            eval_n_jobs = int(context.config.app["runtime"]["rf_predict_n_jobs"])
            estimator.set_params(n_jobs=eval_n_jobs)
            spec = ForecastSpec(
                series_id=series_id, estimator=estimator, feature_names=feature_names, target_mode=target_mode,
                unit=f"Rp/{context.config.data_spec['scope']['unit']}", algorithm="RandomForest",
                model_version=f"T5.5-{candidate_id}-{selected['variant']}",
                train_price_min=float(price_target.min()), train_price_max=float(price_target.max()),
            )
            eval_started = perf_counter()
            evaluation = rolling_origin_eval(price, spec, val_origins, context.config,
                                             target_status=status, exclude_imputed_targets=exclude_imputed)
            eval_seconds = perf_counter() - eval_started
            metrics = compute_metrics(evaluation, context.config)
            observed_n = metrics.set_index("h")["n"].reindex(range(1, horizon + 1), fill_value=0).astype(int)
            candidate_pairs = (evaluation.loc[:, ["origin", "h"]]
                               .sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True))
            origins_used = int(evaluation.attrs.get("origins_used", 0))
            if (not observed_n.equals(expected_n) or origins_used != len(val_origins)
                    or int(evaluation.attrs.get("origins_excluded", 0))
                    or int(evaluation.attrs.get("pairs_excluded", 0)) != int(expected_eval.attrs.get("pairs_excluded", 0))
                    or not candidate_pairs.equals(expected_pairs)):
                raise GateFailedError("Kandidat RF tidak memakai pasangan/origin validasi identik.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, candidate={candidate_id}, "
                                      f"origins={origins_used}/{len(val_origins)}, pairs={len(candidate_pairs)}/"
                                      f"{len(expected_pairs)}")

            metric_rows = metrics.copy()
            mae_macro = float(metric_rows.loc[metric_rows["h"].eq("macro"), "MAE"].iloc[0])
            metric_rows.insert(0, "series_id", series_id)
            metric_rows.insert(1, "model", "RandomForest")
            metric_rows.insert(2, "config", candidate_id)
            metric_rows.insert(3, "split", "validation")
            metric_rows["target_mode"] = target_mode
            metric_rows["feature_names"] = json.dumps(feature_names, separators=(",", ":"))
            metric_rows["ablation_variant"] = selected["variant"]
            for name in grid_names:
                # Store null depth explicitly; a blank CSV cell would be ambiguous.
                metric_rows[name] = "None" if name == "max_depth" and params[name] is None else params[name]
            metric_rows["mae_macro"] = mae_macro
            metric_rows["config_hash"] = context.config.hash()
            metric_rows["seed"] = context.seed
            metric_rows["n_train"] = len(train_frame)
            metric_rows["train_start"] = train_frame.index.min().date().isoformat()
            metric_rows["train_end"] = plan.train_end.date().isoformat()
            metric_rows["origins_requested"] = len(val_origins)
            metric_rows["origins_used"] = origins_used
            metric_rows["pairs_excluded"] = int(evaluation.attrs.get("pairs_excluded", 0))
            metric_rows["origin_start"] = val_origins.min().date().isoformat()
            metric_rows["origin_end"] = val_origins.max().date().isoformat()
            records.append(metric_rows)
            candidate_summaries.append({"config": candidate_id, **params, "MAE_macro": mae_macro})
            context.logger.info(
                "rf_tuning_candidate run_id=%s series_id=%s config=%s params=%s MAE_macro=%.10f "
                "train_rows=%d origins=%d pairs=%d fit_seconds=%.6f eval_seconds=%.6f",
                context.run_id, series_id, candidate_id, params, mae_macro, len(train_frame), origins_used,
                len(candidate_pairs), fit_seconds, eval_seconds,
            )

        tuning_frame = pd.concat(records, ignore_index=True)
        destination = context.project_root / "reports" / f"tuning_rf_{series_id}.csv"
        _write_baseline_csv_atomic(tuning_frame, destination)
        tuning_reports[series_id] = destination
        output_summary["series"][series_id] = {
            "n_train": len(train_frame), "origins": len(val_origins), "pairs_per_candidate": len(expected_pairs),
            "target_mode": target_mode, "feature_names": list(feature_names),
            "ablation_variant": selected["variant"],
            "candidates": candidate_summaries,
        }
        context.logger.info("rf_tuning_report series_id=%s candidates=%d rows=%d report=%s",
                            series_id, len(combinations), len(tuning_frame), destination)

    context.logger.info("rf_tuning_complete run_id=%s series=%d grid_size=%d reports=%s",
                        context.run_id, len(series_ids), len(combinations),
                        {series_id: path.name for series_id, path in tuning_reports.items()})
    return output_summary


def stage_tune_gradient_boosting(context: RunContext) -> dict[str, Any]:
    """Tune every configured GB grid point by recursive rolling-origin validation."""
    context.logger.info("run_id=%s seed=%s stage=tune_gb config_hash=%s",
                        context.run_id, context.seed, context.config.hash())
    gate_status = require_select_prerequisites(context)
    plan_paths = sorted(context.processed_dir.glob("split_plan_*.json"))
    series_ids = {path.name[len("split_plan_"):-len(".json")] for path in plan_paths}
    if not series_ids:
        raise GateFailedError("Tuning GB ditolak: SplitPlan tidak ditemukan.", code="E-GATE")
    _require_clear_validation_alarm(context, gate_status, series_ids)
    ablation = _require_ablation_decisions(context, gate_status, series_ids)

    plans = {series_id: _validation_split_plan(context, series_id) for series_id in sorted(series_ids)}
    val_end = pd.Timestamp(context.config.ml["split"]["val_end"])
    histories = _read_validation_history(context, series_ids, val_end)
    if set(histories) != set(plans):
        raise DataValidationError("Seri Lapisan 1 tidak cocok dengan SplitPlan untuk tuning GB.",
                                  code="E-TUNE-INPUT")

    gb_config = context.config.ml["models"]["gradient_boosting"]
    grid = gb_config["grid"]
    grid_names = ("n_estimators", "learning_rate", "max_depth")
    if set(grid) != set(grid_names):
        raise GateFailedError("Grid GB harus tepat memakai n_estimators, learning_rate, dan max_depth.",
                              code="E-GATE", log_detail=f"grid keys={sorted(grid)}")
    combinations = [dict(zip(grid_names, values)) for values in product(*(grid[name] for name in grid_names))]
    if len(combinations) != 12 or len({tuple(params[name] for name in grid_names) for params in combinations}) != 12:
        raise GateFailedError("Grid GB harus memuat tepat 12 kombinasi unik sesuai spesifikasi.", code="E-GATE",
                              log_detail=f"observed combinations={len(combinations)}")

    horizon = int(context.config.ml["horizon"])
    exclude_imputed = bool(context.config.ml["eval"]["exclude_imputed_targets"])
    min_train_rows = int(context.config.data_spec["gate"]["min_train_rows"])
    output_summary = {"status": "clear", "config_hash": context.config.hash(), "seed": context.seed,
                      "split": "validation", "train_end": context.config.ml["split"]["train_end"],
                      "val_end": context.config.ml["split"]["val_end"], "grid_size": len(combinations),
                      "series": {}}

    for series_id in sorted(series_ids):
        plan = plans[series_id]
        price, status = histories[series_id]
        val_origins = origins(plan, "validation")
        expected_eval = _expected_naive_evaluation(price, status, val_origins, horizon, exclude_imputed)
        expected_pairs = (expected_eval.loc[:, ["origin", "h"]]
                          .sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True))
        expected_n = expected_eval.groupby("h").size().reindex(range(1, horizon + 1), fill_value=0).astype(int)
        train_frame = _read_training_features(context, series_id, plan.train_end)
        expected_train_rows = _expected_training_rows(context, series_id)
        if len(train_frame) != expected_train_rows or len(train_frame) < min_train_rows:
            raise GateFailedError("Jumlah baris latih GB tidak sesuai Gerbang 2 atau minimum.", code="E-GATE",
                                  log_detail=f"series_id={series_id}, observed={len(train_frame)}, "
                                  f"split_plan={expected_train_rows}, minimum={min_train_rows}")
        selected = ablation[series_id]["GradientBoosting"]
        target_mode = selected["target_mode"]
        feature_names = selected["feature_names"]
        price_target = train_frame["target"]
        train_x = train_frame.loc[:, list(feature_names)]
        train_y = price_target if target_mode == "level" else price_target - train_frame["lag_1"]
        records: list[pd.DataFrame] = []
        candidate_summaries = []

        for index, params in enumerate(combinations, start=1):
            candidate_id = f"gb_{index:02d}"
            estimator = make_estimator("GradientBoosting", params, context.seed)
            fit_started = perf_counter()
            try:
                estimator.fit(train_x, train_y)
            except (TypeError, ValueError) as exc:
                raise GateFailedError("Pelatihan kandidat grid Gradient Boosting gagal.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, candidate={candidate_id}: {exc}") from exc
            fit_seconds = perf_counter() - fit_started
            spec = ForecastSpec(
                series_id=series_id, estimator=estimator, feature_names=feature_names, target_mode=target_mode,
                unit=f"Rp/{context.config.data_spec['scope']['unit']}", algorithm="GradientBoosting",
                model_version=f"T5.6-{candidate_id}-{selected['variant']}",
                train_price_min=float(price_target.min()), train_price_max=float(price_target.max()),
            )
            eval_started = perf_counter()
            evaluation = rolling_origin_eval(price, spec, val_origins, context.config,
                                             target_status=status, exclude_imputed_targets=exclude_imputed)
            eval_seconds = perf_counter() - eval_started
            metrics = compute_metrics(evaluation, context.config)
            observed_n = metrics.set_index("h")["n"].reindex(range(1, horizon + 1), fill_value=0).astype(int)
            candidate_pairs = (evaluation.loc[:, ["origin", "h"]]
                               .sort_values(["origin", "h"], kind="mergesort").reset_index(drop=True))
            origins_used = int(evaluation.attrs.get("origins_used", 0))
            if (not observed_n.equals(expected_n) or origins_used != len(val_origins)
                    or int(evaluation.attrs.get("origins_excluded", 0))
                    or int(evaluation.attrs.get("pairs_excluded", 0)) != int(expected_eval.attrs.get("pairs_excluded", 0))
                    or not candidate_pairs.equals(expected_pairs)):
                raise GateFailedError("Kandidat GB tidak memakai pasangan/origin validasi identik.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, candidate={candidate_id}, "
                                      f"origins={origins_used}/{len(val_origins)}, pairs={len(candidate_pairs)}/"
                                      f"{len(expected_pairs)}")

            metric_rows = metrics.copy()
            mae_macro = float(metric_rows.loc[metric_rows["h"].eq("macro"), "MAE"].iloc[0])
            metric_rows.insert(0, "series_id", series_id)
            metric_rows.insert(1, "model", "GradientBoosting")
            metric_rows.insert(2, "config", candidate_id)
            metric_rows.insert(3, "split", "validation")
            metric_rows["target_mode"] = target_mode
            metric_rows["feature_names"] = json.dumps(feature_names, separators=(",", ":"))
            metric_rows["ablation_variant"] = selected["variant"]
            for name in grid_names:
                metric_rows[name] = params[name]
            metric_rows["mae_macro"] = mae_macro
            metric_rows["config_hash"] = context.config.hash()
            metric_rows["seed"] = context.seed
            metric_rows["n_train"] = len(train_frame)
            metric_rows["train_start"] = train_frame.index.min().date().isoformat()
            metric_rows["train_end"] = plan.train_end.date().isoformat()
            metric_rows["origins_requested"] = len(val_origins)
            metric_rows["origins_used"] = origins_used
            metric_rows["pairs_excluded"] = int(evaluation.attrs.get("pairs_excluded", 0))
            metric_rows["origin_start"] = val_origins.min().date().isoformat()
            metric_rows["origin_end"] = val_origins.max().date().isoformat()
            records.append(metric_rows)
            candidate_summaries.append({"config": candidate_id, **params, "MAE_macro": mae_macro})
            context.logger.info(
                "gb_tuning_candidate run_id=%s series_id=%s config=%s params=%s MAE_macro=%.10f "
                "train_rows=%d origins=%d pairs=%d fit_seconds=%.6f eval_seconds=%.6f",
                context.run_id, series_id, candidate_id, params, mae_macro, len(train_frame), origins_used,
                len(candidate_pairs), fit_seconds, eval_seconds,
            )

        tuning_frame = pd.concat(records, ignore_index=True)
        destination = context.project_root / "reports" / f"tuning_gb_{series_id}.csv"
        _write_baseline_csv_atomic(tuning_frame, destination)
        output_summary["series"][series_id] = {
            "n_train": len(train_frame), "origins": len(val_origins), "pairs_per_candidate": len(expected_pairs),
            "target_mode": target_mode, "feature_names": list(feature_names),
            "ablation_variant": selected["variant"],
            "candidates": candidate_summaries,
        }
        context.logger.info("gb_tuning_report series_id=%s candidates=%d rows=%d report=%s",
                            series_id, len(combinations), len(tuning_frame), destination)

    context.logger.info("gb_tuning_complete run_id=%s series=%d grid_size=%d",
                        context.run_id, len(series_ids), len(combinations))
    return output_summary


def _summarize_cv_stability(results: pd.DataFrame, series_ids: set[str], horizon: int,
                           win_threshold: float, horizon_tolerance: float) -> pd.DataFrame:
    """Compare each candidate with the naive baseline from the same series and fold."""
    summary_rows = []
    for series_id in sorted(series_ids):
        current = results.loc[results.series_id.eq(series_id)]
        naive = current.loc[current.model.eq("naive")].set_index("fold")
        if naive.empty or naive.index.has_duplicates:
            raise GateFailedError("CV stabilitas membutuhkan satu baseline naive per fold.", code="E-GATE",
                                  log_detail=f"series_id={series_id}")
        for model_name, group in current.loc[~current.model.eq("naive")].groupby("model", sort=True):
            group = group.sort_values("fold").copy()
            if group.fold.duplicated().any() or set(group.fold) != set(naive.index):
                raise GateFailedError("Lipatan kandidat CV tidak lengkap atau tidak cocok dengan baseline naive.",
                                      code="E-GATE", log_detail=f"series_id={series_id}, model={model_name}")
            naive_by_fold = naive.loc[group.fold]
            group["naive_MAE_macro"] = naive_by_fold.MAE_macro.to_numpy()
            group["K4a_win"] = group.MAE_macro < group.naive_MAE_macro
            group["K4a_win_rate"] = float(group.K4a_win.mean())
            group["K4a_pass"] = group.K4a_win_rate.iloc[0] >= win_threshold
            h4b = []
            for h in range(1, horizon + 1):
                naive_col = f"naive_MAE_h{h}"
                group[naive_col] = naive_by_fold[f"MAE_h{h}"].to_numpy()
                pass_col = f"K4b_h{h}_pass"
                group[pass_col] = group[f"MAE_h{h}"] <= horizon_tolerance * group[naive_col]
                h4b.append(pass_col)
            group["K4b_pass"] = group[h4b].all(axis=1)
            summary_rows.append(group)
    if not summary_rows:
        raise GateFailedError("Tidak ada kandidat untuk diringkas pada CV stabilitas.", code="E-GATE")
    return pd.concat(summary_rows, ignore_index=True)


def _selection_candidate_metrics(frame: pd.DataFrame, *, series_id: str, model: str,
                                 config: str, variant: str) -> dict[str, Any]:
    """Validate and extract one complete validation candidate from a report."""
    rows = frame.loc[
        frame["series_id"].astype(str).eq(series_id)
        & frame["model"].astype(str).eq(model)
        & frame["config"].astype(str).eq(config)
        & frame["split"].astype(str).eq("validation")
    ].copy()
    expected_h = set(range(1, 8)) | {"macro", "pooled"}
    if len(rows) != len(expected_h) or set(rows["h"].astype(str)) != {str(h) for h in expected_h}:
        raise GateFailedError("Seleksi ditolak: metrik kandidat validasi tidak lengkap.", code="E-GATE",
                              log_detail=f"series_id={series_id}, model={model}, config={config}")
    if "ablation_variant" in rows and rows["ablation_variant"].astype(str).ne(variant).any():
        raise GateFailedError("Seleksi ditolak: varian kandidat tidak cocok dengan B*.", code="E-GATE",
                              log_detail=f"series_id={series_id}, model={model}, config={config}")
    metric_rows = rows.set_index(rows["h"].astype(str))
    metric_rows = metric_rows.loc[[str(h) for h in range(1, 8)] + ["macro", "pooled"]]
    metrics: dict[str, Any] = {}
    for column in ("MAE", "RMSE", "MAPE", "ME"):
        if column not in metric_rows:
            raise GateFailedError("Seleksi ditolak: kolom metrik kandidat hilang.", code="E-GATE",
                                  log_detail=f"series_id={series_id}, model={model}, column={column}")
        values = pd.to_numeric(metric_rows[column], errors="coerce")
        if values.isna().any() or not values.map(math.isfinite).all():
            raise GateFailedError("Seleksi ditolak: prediksi kandidat tidak lengkap atau metrik tidak finite.",
                                  code="E-GATE", log_detail=f"series_id={series_id}, model={model}, column={column}")
        metrics[column] = {key: float(value) for key, value in values.items()}
    if "n" not in metric_rows or (pd.to_numeric(metric_rows["n"], errors="coerce") <= 0).any():
        raise GateFailedError("Seleksi ditolak: kandidat tidak memiliki pasangan evaluasi valid.", code="E-GATE",
                              log_detail=f"series_id={series_id}, model={model}, config={config}")
    metrics["n"] = {str(key): int(value) for key, value in metric_rows["n"].items()}
    if "origins_requested" in rows and rows["origins_requested"].astype(int).nunique() != 1:
        raise GateFailedError("Seleksi ditolak: jumlah origin kandidat berubah antarhorizon.", code="E-GATE")
    return metrics


def _select_candidates(candidates: list[dict[str, Any]], naive: dict[str, Any],
                       cv_rows: pd.DataFrame, context: RunContext) -> dict[str, Any]:
    """Apply validation selection rules per series, retaining failed criteria as evidence."""
    cfg = context.config.ml["selection"]
    better_skill = float(cfg["beats_naive_min_skill"])
    worse_skill = float(cfg["worse_than_naive_max_skill"])
    win_threshold = float(cfg["cv_min_win_rate"])
    horizon_tolerance = float(cfg["horizon_tolerance_vs_naive"])
    tie_band = float(cfg["tie_band_rel"])
    tie_order = list(cfg["tie_order"])
    naive_mae = naive["MAE"]["macro"]
    if naive_mae <= 0:
        raise GateFailedError("Seleksi ditolak: MAE naive harus positif.", code="E-GATE")

    evidence: list[dict[str, Any]] = []
    for candidate in candidates:
        metrics = candidate["metrics"]
        if any(metrics["n"].get(str(h)) != naive["n"].get(str(h)) for h in (*range(1, 8), "macro", "pooled")):
            raise GateFailedError("Seleksi ditolak: pasangan evaluasi kandidat tidak identik dengan naive.",
                                  code="E-GATE", log_detail=f"model={candidate['model']}")
        skill = 1.0 - metrics["MAE"]["macro"] / naive_mae
        category = ("better_than_naive" if skill >= better_skill else
                    "worse_than_naive" if skill <= worse_skill else "equivalent")
        model = candidate["model"]
        cv = cv_rows.loc[cv_rows["model"].astype(str).eq(model)]
        folds = sorted(pd.to_numeric(cv.get("fold", pd.Series(dtype=float)), errors="coerce").dropna().astype(int).unique())
        if len(cv) != int(context.config.ml["cv"]["folds"]) or len(folds) != int(context.config.ml["cv"]["folds"]):
            raise GateFailedError("Seleksi ditolak: bukti K4 CV tidak lengkap untuk kandidat B*.", code="E-GATE",
                                  log_detail=f"model={model}, folds={folds}")
        if (cv["target_mode"].astype(str).nunique() != 1
                or cv["target_mode"].astype(str).iloc[0] != str(candidate["target_mode"])
                or cv["ablation_variant"].astype(str).nunique() != 1
                or cv["ablation_variant"].astype(str).iloc[0] != str(candidate["ablation_variant"])
                or cv["feature_names"].astype(str).nunique() != 1
                or json.loads(cv["feature_names"].astype(str).iloc[0]) != list(candidate["feature_names"])):
            raise GateFailedError("Seleksi ditolak: bukti CV tidak memakai kontrak B* kandidat.", code="E-GATE",
                                  log_detail=f"model={model}")
        k4a_rate = float(pd.to_numeric(cv["K4a_win_rate"], errors="coerce").iloc[0])
        k4a_pass = bool(k4a_rate >= win_threshold)
        k4b_pass = bool(cv["K4b_pass"].astype(bool).all())
        evidence.append({
            "model": model, "algorithm": candidate["algorithm"], "config": candidate["config"],
            "ablation_variant": candidate["ablation_variant"], "target_mode": candidate["target_mode"],
            "feature_names": candidate["feature_names"], "parameters": candidate["parameters"],
            "metrics_macro": {name: metrics[name]["macro"] for name in ("MAE", "RMSE", "MAPE", "ME")},
            "MAE_by_horizon": {str(h): metrics["MAE"][str(h)] for h in range(1, 8)},
            "skill_vs_naive": skill, "beats_naive": category == "better_than_naive",
            "naive_category": category,
            "K1": {"pass": True, "reason": "Gate 3 lulus; seluruh horizon dan agregat memiliki metrik validasi finite."},
            "K2": {"pass": category == "better_than_naive", "category": category,
                   "minimum_skill": better_skill, "skill": skill,
                   "bootstrap_ci": "unavailable; no validation bootstrap report is configured for T5.9"},
            "K3": {"MAE_macro": metrics["MAE"]["macro"]},
            "K4a": {"pass": k4a_pass, "win_rate": k4a_rate, "minimum_win_rate": win_threshold,
                    "folds": [int(fold) for fold in folds]},
            "K4b": {"pass": k4b_pass, "horizon_tolerance": horizon_tolerance,
                    "fold_results": [{"fold": int(row.fold), "pass": bool(row.K4b_pass)}
                                     for row in cv[["fold", "K4b_pass"]].itertuples(index=False)]},
            "K5": {"RMSE_macro": metrics["RMSE"]["macro"], "MAPE_macro": metrics["MAPE"]["macro"]},
        })

    if not evidence:
        raise GateFailedError("Seleksi ditolak: tidak ada kandidat ML yang layak secara teknis.", code="E-GATE")
    better = [item for item in evidence if item["K2"]["pass"]]
    stable = [item for item in evidence if item["K4a"]["pass"] and item["K4b"]["pass"]]
    stable_better = [item for item in better if item in stable]
    if stable_better:
        pool = stable_better
        selection_basis = "K2_and_K4_pass"
    elif better:
        # Owner-approved edge case: preserve the K2 result when all K2 candidates fail K4.
        pool = better
        selection_basis = "K2_pass_but_no_candidate_passes_K4"
    elif stable:
        pool = stable
        selection_basis = "no_K2_pass_best_MAE_among_K4_pass"
    else:
        pool = evidence
        selection_basis = "no_K2_or_K4_pass_best_technically_eligible"
    best_mae = min(item["K3"]["MAE_macro"] for item in pool)
    ranked_mae = sorted(evidence, key=lambda item: (item["K3"]["MAE_macro"], item["model"]))
    for rank, item in enumerate(ranked_mae, start=1):
        item["K3"]["rank"] = rank
        item["K3"]["eligible_pool"] = selection_basis
        item["K3"]["reason"] = "MAE_macro validasi diurutkan menaik dalam pool kandidat yang memenuhi kriteria sebelumnya."
    tied = [item for item in pool if item["K3"]["MAE_macro"] <= best_mae * (1.0 + tie_band)]
    order = {name: index for index, name in enumerate(tie_order)}
    chosen = min(tied, key=lambda item: (order.get(item["algorithm"], len(order)),
                                         item["K3"]["MAE_macro"], item["model"]))

    for metric in ("MAE", "RMSE", "MAPE"):
        ranked = sorted(evidence, key=lambda item: (item["metrics_macro"][metric], item["model"]))
        for rank, item in enumerate(ranked, start=1):
            item.setdefault("K5_ranks", {})[metric] = rank
    rmse_leader = min(evidence, key=lambda item: item["metrics_macro"]["RMSE"])["model"]
    mape_leader = min(evidence, key=lambda item: item["metrics_macro"]["MAPE"])["model"]
    k5_note = ("RMSE/MAPE teratas berbeda dari pilihan MAE; MAE tetap metrik utama sesuai spesifikasi."
               if rmse_leader != chosen["model"] or mape_leader != chosen["model"]
               else "Peringkat RMSE dan MAPE tidak bertentangan dengan pilihan MAE.")
    for item in evidence:
        item["K5"]["reason"] = k5_note
        item["K6"] = {"in_tie_band": item in tied, "selected": item is chosen,
                      "tie_band_rel": tie_band, "tied_candidates": [entry["model"] for entry in tied],
                      "tie_order": tie_order,
                      "reason": ("Masuk band 2%; urutan kompleksitas konfigurasi dipakai untuk memutuskan seri."
                                 if item in tied else "Di luar band 2% terhadap MAE terbaik; tidak dipilih K6.")}
    no_better = not better
    if selection_basis == "K2_pass_but_no_candidate_passes_K4":
        selection_reason = "K2 lulus untuk kandidat, tetapi tidak ada yang lulus K4; fallback pemilik proyek memilih menurut K3/K6 dan melaporkan K4 gagal."
    elif no_better:
        selection_reason = "Tidak ada kandidat ML mengalahkan naive; kandidat teknis terbaik tetap diteruskan dengan beats_naive=false."
    else:
        selection_reason = "Dipilih dari kandidat yang lulus K2 dan K4 menurut K3/K6."
    return {
        "selected_model": chosen["model"], "algorithm": chosen["algorithm"],
        "config": chosen["config"], "ablation_variant": chosen["ablation_variant"],
        "target_mode": chosen["target_mode"], "feature_names": chosen["feature_names"],
        "parameters": chosen["parameters"], "beats_naive": chosen["K2"]["pass"],
        "selection_basis": selection_basis, "selection_reason": selection_reason,
        "K4_pass": bool(chosen["K4a"]["pass"] and chosen["K4b"]["pass"]),
        "K5_summary": {"RMSE_leader": rmse_leader, "MAPE_leader": mape_leader,
                       "selected_model": chosen["model"], "note": k5_note},
        "no_ML_beats_naive": no_better,
        "warning": "Tidak ada model ML yang terbukti lebih baik dari naive; beats_naive=false." if no_better else None,
        "candidates": evidence,
    }


def _cv_tuned_candidates(tuning: pd.DataFrame, *, series_id: str, algorithm: str,
                         model_config: dict[str, Any], bstar: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate a complete tuning grid and carry its B* contract into CV folds."""
    param_names = tuple(model_config["grid"])
    expected_grid = int(math.prod(len(model_config["grid"][name]) for name in param_names))
    required = {"series_id", "model", "split", "config", "h", "target_mode",
                "feature_names", "ablation_variant", *param_names}
    if required - set(tuning.columns):
        raise GateFailedError("Laporan tuning CV tidak memiliki metadata kandidat B*.", code="E-GATE",
                              log_detail=f"{series_id}/{algorithm}: missing={sorted(required - set(tuning.columns))}")
    macro = tuning.loc[tuning["h"].astype(str).eq("macro")].copy()
    if (len(macro) != expected_grid or macro["config"].nunique() != expected_grid
            or set(tuning["series_id"].astype(str)) != {series_id}
            or set(tuning["model"].astype(str)) != {algorithm}
            or set(tuning["split"].astype(str)) != {"validation"}):
        raise GateFailedError("Grid tuning CV tidak lengkap atau bukan laporan seri/model validasi yang diharapkan.",
                              code="E-GATE", log_detail=f"{series_id}/{algorithm}: macro={len(macro)}, expected={expected_grid}")
    if (tuning["target_mode"].astype(str).nunique() != 1
            or tuning["ablation_variant"].astype(str).nunique() != 1
            or tuning["feature_names"].astype(str).nunique() != 1):
        raise GateFailedError("Kontrak B* pada laporan tuning berubah antar-kandidat.", code="E-GATE",
                              log_detail=f"{series_id}/{algorithm}")
    try:
        target_mode = str(tuning["target_mode"].iloc[0])
        feature_names = tuple(json.loads(str(tuning["feature_names"].iloc[0])))
    except (TypeError, json.JSONDecodeError) as exc:
        raise GateFailedError("Metadata B* pada laporan tuning CV tidak dapat dibaca.", code="E-GATE",
                              log_detail=f"{series_id}/{algorithm}: {exc}") from exc
    variant = str(tuning["ablation_variant"].iloc[0])
    if (target_mode != bstar["target_mode"] or feature_names != bstar["feature_names"]
            or variant != bstar["variant"] or target_mode not in {"level", "diff_lag1"}
            or not feature_names or tuple(name for name in FEATURE_NAMES if name in feature_names) != feature_names
            or (target_mode == "diff_lag1" and "lag_1" not in feature_names)):
        raise GateFailedError("Kandidat CV tuning tidak memakai keputusan B* T5.8.", code="E-GATE",
                              log_detail=f"{series_id}/{algorithm}: variant={variant}, target_mode={target_mode}, "
                                         f"feature_names={feature_names}")

    candidates = []
    for _, row in macro.sort_values("config", kind="mergesort").iterrows():
        params: dict[str, Any] = {}
        for name in param_names:
            value = row[name]
            if name == "max_depth" and str(value) in {"None", "nan"}:
                value = None
            elif name in {"max_depth", "min_samples_leaf", "n_estimators"}:
                value = int(value)
            else:
                value = float(value)
            params[name] = value
        candidates.append({"name": f"{algorithm}_{row['config']}", "algorithm": algorithm,
                           "params": params, "feature_names": feature_names,
                           "target_mode": target_mode, "ablation_variant": variant})
    return candidates


def stage_cv_stability(context: RunContext) -> dict[str, Any]:
    """Evaluate configured candidates on expanding folds and calculate K4a/K4b."""
    gate_status = require_select_prerequisites(context)
    plan_paths = sorted(context.processed_dir.glob("split_plan_*.json"))
    series_ids = {path.name[len("split_plan_"):-len(".json")] for path in plan_paths}
    if not series_ids:
        raise GateFailedError("CV stabilitas ditolak: SplitPlan tidak ditemukan.", code="E-GATE")
    _require_clear_validation_alarm(context, gate_status, series_ids)
    bstar_decisions = _require_ablation_decisions(context, gate_status, series_ids)

    val_end = pd.Timestamp(context.config.ml["split"]["val_end"])
    histories = _read_validation_history(context, series_ids, val_end)
    horizon = int(context.config.ml["horizon"])
    min_train_rows = int(context.config.data_spec["gate"]["min_train_rows"])
    exclude_imputed = bool(context.config.ml["eval"]["exclude_imputed_targets"])
    cv_cfg = context.config.ml["cv"]
    selection_cfg = context.config.ml["selection"]
    fold_records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "config_hash": context.config.hash(), "gate3_source_fingerprint": gate_status["source_fingerprint"],
        "split": "train_plus_validation_only", "folds": int(cv_cfg["folds"]),
        "block_days": int(cv_cfg["block_days"]), "series": {},
    }

    for series_id in sorted(series_ids):
        price, status = histories[series_id]
        folds = expanding_folds(price.index, context.config)
        if len(folds) != int(cv_cfg["folds"]):
            raise GateFailedError("Jumlah fold expanding-window tidak sesuai konfigurasi.", code="E-GATE",
                                  log_detail=f"series_id={series_id}, folds={len(folds)}")
        for fold_no, fold in enumerate(folds, start=1):
            if fold.evaluation_end > val_end or fold.evaluation_start <= fold.train_end:
                raise GateFailedError("Batas fold CV melanggar isolasi kronologis.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, fold={fold_no}")
            train_frame = _read_training_features(context, series_id, fold.train_end)
            expected_train = int((train_frame.index <= fold.train_end).sum())
            if expected_train != len(train_frame) or len(train_frame) < min_train_rows:
                raise GateFailedError("Baris latih fold CV tidak memenuhi batas/minimum.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, fold={fold_no}")
            price_target = train_frame["target"]
            fold_origins = pd.date_range(fold.train_end, fold.evaluation_end - pd.Timedelta(days=horizon), freq="D")
            expected_origin_count = int(cv_cfg["block_days"]) - horizon + 1
            if len(fold_origins) != expected_origin_count:
                raise GateFailedError("Jumlah origin fold CV tidak sesuai blok dan horizon.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, fold={fold_no}, origins={len(fold_origins)}")

            candidates: list[dict[str, Any]] = [
                {"name": "naive", "algorithm": "naive", "params": {}, "feature_names": ("lag_1",),
                 "target_mode": "level", "ablation_variant": "naive"},
                {"name": "LinearRegression_B0", "algorithm": "LinearRegression", "params": {},
                 "feature_names": tuple(FEATURE_NAMES), "target_mode": "level", "ablation_variant": "B0"},
                {"name": "RandomForest_B0", "algorithm": "RandomForest",
                 "params": dict(context.config.ml["models"]["random_forest"]["initial"]),
                 "feature_names": tuple(FEATURE_NAMES), "target_mode": "level", "ablation_variant": "B0"},
                {"name": "GradientBoosting_B0", "algorithm": "GradientBoosting",
                 "params": dict(context.config.ml["models"]["gradient_boosting"]["initial"]),
                 "feature_names": tuple(FEATURE_NAMES), "target_mode": "level", "ablation_variant": "B0"},
            ]
            lr_bstar = bstar_decisions[series_id]["LinearRegression"]
            candidates.append({
                "name": "LinearRegression_Bstar", "algorithm": "LinearRegression", "params": {},
                "feature_names": tuple(lr_bstar["feature_names"]),
                "target_mode": str(lr_bstar["target_mode"]),
                "ablation_variant": str(lr_bstar["variant"]),
            })
            for algorithm, model_key, prefix in (("RandomForest", "random_forest", "tuning_rf_"),
                                                  ("GradientBoosting", "gradient_boosting", "tuning_gb_")):
                tuning_path = context.project_root / "reports" / f"{prefix}{series_id}.csv"
                try:
                    tuning = pd.read_csv(tuning_path)
                except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
                    raise GateFailedError("CV stabilitas membutuhkan laporan tuning T5.5 dan T5.6.",
                                          code="E-GATE", log_detail=f"{tuning_path.name}: {exc}") from exc
                if (tuning["config_hash"].astype(str).nunique() != 1
                        or tuning["config_hash"].astype(str).iloc[0] != context.config.hash()):
                    raise GateFailedError("Laporan tuning CV tidak cocok dengan seri/konfigurasi aktif.",
                                          code="E-GATE", log_detail=tuning_path.name)
                candidates.extend(_cv_tuned_candidates(
                    tuning, series_id=series_id, algorithm=algorithm,
                    model_config=context.config.ml["models"][model_key],
                    bstar=bstar_decisions[series_id][algorithm],
                ))

            for candidate in candidates:
                candidate_name = candidate["name"]
                algorithm = candidate["algorithm"]
                params = candidate["params"]
                features = tuple(candidate["feature_names"])
                target_mode = candidate["target_mode"]
                if algorithm == "naive":
                    estimator = NaiveEstimator()
                else:
                    train_x = train_frame.loc[:, list(features)]
                    train_y = price_target if target_mode == "level" else price_target - train_frame["lag_1"]
                    estimator = make_estimator(algorithm, params, context.seed)
                    try:
                        estimator.fit(train_x, train_y)
                    except (TypeError, ValueError) as exc:
                        raise GateFailedError("Pelatihan kandidat fold CV gagal.", code="E-GATE",
                                              log_detail=f"series={series_id}, fold={fold_no}, candidate={candidate_name}: {exc}") from exc
                    if algorithm == "RandomForest":
                        estimator.set_params(n_jobs=int(context.config.app["runtime"]["rf_predict_n_jobs"]))
                spec = ForecastSpec(
                    series_id=series_id, estimator=estimator, feature_names=features, target_mode=target_mode,
                    unit=f"Rp/{context.config.data_spec['scope']['unit']}", algorithm=algorithm,
                    model_version=f"T5.7-{candidate_name}-fold-{fold_no}",
                    train_price_min=float(price_target.min()), train_price_max=float(price_target.max()),
                )
                evaluation = rolling_origin_eval(price, spec, fold_origins, context.config,
                                                 target_status=status, exclude_imputed_targets=exclude_imputed)
                if (int(evaluation.attrs.get("origins_used", 0)) != len(fold_origins)
                        or int(evaluation.attrs.get("origins_excluded", 0)) != 0):
                    raise GateFailedError("CV fold kehilangan origin forecast.", code="E-GATE",
                                          log_detail=f"series={series_id}, fold={fold_no}, model={candidate_name}")
                metrics = compute_metrics(evaluation, context.config).set_index("h")
                row: dict[str, Any] = {
                    "series_id": series_id, "model": candidate_name, "algorithm": algorithm,
                    "fold": fold_no, "train_end": fold.train_end.date().isoformat(),
                    "evaluation_start": fold.evaluation_start.date().isoformat(),
                    "evaluation_end": fold.evaluation_end.date().isoformat(),
                    "n_train": len(train_frame), "origins": len(fold_origins),
                    "pairs": len(evaluation), "target_mode": target_mode,
                    "feature_names": json.dumps(features, separators=(",", ":")),
                    "ablation_variant": candidate["ablation_variant"],
                    "MAE_macro": float(metrics.loc["macro", "MAE"]),
                }
                for h in range(1, horizon + 1):
                    row[f"MAE_h{h}"] = float(metrics.loc[h, "MAE"])
                fold_records.append(row)
                context.logger.info("cv_stability_fold series_id=%s fold=%d model=%s train_rows=%d origins=%d pairs=%d",
                                    series_id, fold_no, candidate_name, len(train_frame), len(fold_origins), len(evaluation))

    results = pd.DataFrame(fold_records)
    win_threshold = float(selection_cfg["cv_min_win_rate"])
    horizon_tolerance = float(selection_cfg["horizon_tolerance_vs_naive"])
    final = _summarize_cv_stability(results, series_ids, horizon, win_threshold, horizon_tolerance)
    report_path = context.project_root / "reports" / "cv_stability.csv"
    _write_baseline_csv_atomic(final, report_path)
    summary = {
        "config_hash": context.config.hash(), "gate3_source_fingerprint": gate_status["source_fingerprint"],
        "split": "train_plus_validation_only", "folds": int(cv_cfg["folds"]),
        "block_days": int(cv_cfg["block_days"]), "K4a_win_rate_threshold": win_threshold,
        "K4b_horizon_tolerance": horizon_tolerance,
        "series": {series_id: {"candidate_count": int(final.loc[final.series_id.eq(series_id), "model"].nunique()),
                                "folds": int(final.loc[final.series_id.eq(series_id), "fold"].nunique())}
                   for series_id in sorted(series_ids)},
    }
    _write_json_atomic(summary, context.project_root / "reports" / "cv_stability_summary.json")
    return summary

def stage_model_selection(context: RunContext) -> dict[str, Any]:
    """Apply K1-K6 to current B* candidates using validation and expanding-CV evidence."""
    gate_status = require_select_prerequisites(context)
    plan_paths = sorted(context.processed_dir.glob("split_plan_*.json"))
    series_ids = {path.name[len("split_plan_"):-len(".json")] for path in plan_paths}
    if not series_ids:
        raise GateFailedError("Seleksi model ditolak: SplitPlan tidak ditemukan.", code="E-GATE")
    _require_clear_validation_alarm(context, gate_status, series_ids)
    bstar = _require_ablation_decisions(context, gate_status, series_ids)
    reports_dir = context.project_root / "reports"
    try:
        cv_summary = json.loads((reports_dir / "cv_stability_summary.json").read_text(encoding="utf-8"))
        cv_frame = pd.read_csv(reports_dir / "cv_stability.csv")
        baseline = pd.read_csv(reports_dir / "baseline_validation.csv")
    except (OSError, UnicodeError, json.JSONDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise GateFailedError("Seleksi model ditolak: laporan baseline/CV belum tersedia.", code="E-GATE",
                              log_detail=str(exc)) from exc
    expected_cv = {"config_hash": context.config.hash(), "split": "train_plus_validation_only",
                   "folds": int(context.config.ml["cv"]["folds"]),
                   "gate3_source_fingerprint": gate_status.get("source_fingerprint")}
    if any(cv_summary.get(key) != value for key, value in expected_cv.items()) \
            or set(cv_summary.get("series", {})) != series_ids:
        raise GateFailedError("Seleksi model ditolak: ringkasan CV basi atau tidak cocok dengan konfigurasi aktif.",
                              code="E-GATE", log_detail="cv_stability_summary metadata mismatch")
    if set(baseline["split"].astype(str)) != {"validation"} \
            or set(baseline["series_id"].astype(str)) != series_ids:
        raise GateFailedError("Seleksi model ditolak: baseline tidak lengkap atau bukan validasi.", code="E-GATE")

    all_summaries: dict[str, Any] = {}
    for series_id in sorted(series_ids):
        naive_metrics = _selection_candidate_metrics(
            baseline, series_id=series_id, model="naive", config="default", variant="naive")
        candidates: list[dict[str, Any]] = []
        ablation_path = reports_dir / f"tuning_{series_id}.csv"
        try:
            ablation = pd.read_csv(ablation_path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise GateFailedError("Seleksi model ditolak: laporan T5.8 tidak tersedia.", code="E-GATE",
                                  log_detail=f"{ablation_path.name}: {exc}") from exc
        lr_choice = bstar[series_id]["LinearRegression"]
        lr_variant = str(lr_choice["variant"])
        lr_rows = ablation.loc[
            ablation["model"].astype(str).eq("LinearRegression")
            & ablation["variant"].astype(str).eq(lr_variant)
            & ablation["selected"].astype(str).str.casefold().eq("true")
        ].copy()
        if set(lr_rows["config_hash"].astype(str)) != {context.config.hash()}:
            raise GateFailedError("Seleksi model ditolak: laporan Linear Regression B* basi.", code="E-GATE")
        lr_rows["config"] = lr_variant
        lr_rows["ablation_variant"] = lr_variant
        lr_metrics = _selection_candidate_metrics(lr_rows, series_id=series_id,
                                                 model="LinearRegression", config=lr_variant,
                                                 variant=lr_variant)
        candidates.append({
            "model": "LinearRegression_Bstar", "algorithm": "LinearRegression", "config": lr_variant,
            "ablation_variant": lr_variant, "target_mode": lr_choice["target_mode"],
            "feature_names": list(lr_choice["feature_names"]), "parameters": {}, "metrics": lr_metrics,
        })

        for algorithm, prefix, model_key in (
            ("RandomForest", "tuning_rf_", "random_forest"),
            ("GradientBoosting", "tuning_gb_", "gradient_boosting"),
        ):
            tuning_path = reports_dir / f"{prefix}{series_id}.csv"
            try:
                tuning = pd.read_csv(tuning_path)
            except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
                raise GateFailedError("Seleksi model ditolak: laporan tuning T5.5/T5.6 tidak tersedia.",
                                      code="E-GATE", log_detail=f"{tuning_path.name}: {exc}") from exc
            if (set(tuning["config_hash"].astype(str)) != {context.config.hash()}
                    or set(tuning["split"].astype(str)) != {"validation"}
                    or set(tuning["series_id"].astype(str)) != {series_id}):
                raise GateFailedError("Seleksi model ditolak: laporan tuning basi atau bukan validasi.", code="E-GATE",
                                      log_detail=tuning_path.name)
            chosen_bstar = bstar[series_id][algorithm]
            tuning = tuning.loc[tuning["ablation_variant"].astype(str).eq(chosen_bstar["variant"])]
            configs = sorted(tuning["config"].astype(str).unique())
            if not configs:
                raise GateFailedError("Seleksi model ditolak: tidak ada kandidat tuning pada varian B*.",
                                      code="E-GATE", log_detail=tuning_path.name)
            for config_name in configs:
                config_rows = tuning.loc[tuning["config"].astype(str).eq(config_name)]
                mode_values = config_rows["target_mode"].astype(str).unique()
                feature_values = config_rows["feature_names"].astype(str).unique()
                if (len(mode_values) != 1 or mode_values[0] != str(chosen_bstar["target_mode"])
                        or len(feature_values) != 1
                        or json.loads(feature_values[0]) != list(chosen_bstar["feature_names"])):
                    raise GateFailedError("Seleksi model ditolak: kandidat tuning tidak memakai B* terpilih.",
                                          code="E-GATE", log_detail=f"{tuning_path.name}, {config_name}")
                metrics = _selection_candidate_metrics(tuning, series_id=series_id, model=algorithm,
                                                      config=config_name,
                                                      variant=str(chosen_bstar["variant"]))
                params = {}
                for key in context.config.ml["models"][model_key]["grid"]:
                    value = config_rows[key].iloc[0]
                    params[key] = None if pd.isna(value) else value.item() if hasattr(value, "item") else value
                candidates.append({
                    "model": f"{algorithm}_{config_name}", "algorithm": algorithm, "config": config_name,
                    "ablation_variant": str(chosen_bstar["variant"]),
                    "target_mode": str(chosen_bstar["target_mode"]),
                    "feature_names": list(chosen_bstar["feature_names"]), "parameters": params,
                    "metrics": metrics,
                })

        series_cv = cv_frame.loc[cv_frame["series_id"].astype(str).eq(series_id)].copy()
        expected_models = {candidate["model"] for candidate in candidates}
        if not expected_models.issubset(set(series_cv["model"].astype(str))):
            missing = sorted(expected_models - set(series_cv["model"].astype(str)))
            raise GateFailedError("Seleksi model ditolak: laporan CV belum mencakup seluruh kandidat B*.",
                                  code="E-GATE", log_detail=f"series_id={series_id}, missing={missing}")
        selected = _select_candidates(candidates, naive_metrics, series_cv, context)
        report = {
            "schema_version": 1, "series_id": series_id, "locked": False,
            "config_hash": context.config.hash(), "seed": context.seed,
            "gate3_source_fingerprint": gate_status["source_fingerprint"],
            "split": {"type": "validation", "train_end": str(context.config.ml["split"]["train_end"]),
                      "val_end": str(context.config.ml["split"]["val_end"]),
                      "cv_scope": "train_plus_validation_only"},
            "thresholds": {key: float(context.config.ml["selection"][key]) for key in (
                "beats_naive_min_skill", "worse_than_naive_max_skill", "cv_min_win_rate",
                "horizon_tolerance_vs_naive", "tie_band_rel")},
            "selection": selected,
        }
        _write_json_atomic(report, reports_dir / f"model_selection_{series_id}.json")
        all_summaries[series_id] = {
            "selected_model": selected["selected_model"], "beats_naive": selected["beats_naive"],
            "K4_pass": selected["K4_pass"], "candidate_count": len(candidates),
            "report": f"model_selection_{series_id}.json",
        }
    context.logger.info("model_selection_complete series=%d reports=%s", len(all_summaries), all_summaries)
    return all_summaries


def validate_selection_lock(report: dict[str, Any], current_config_hash: str) -> None:
    """Reject an absent or stale selection lock before any post-selection stage."""
    if report.get("locked") is not True:
        raise SelectionNotLockedError("Seleksi model belum dikunci.",
                                      log_detail="model selection report is not locked")
    if report.get("config_hash") != current_config_hash:
        raise LockViolationError("Kunci seleksi kedaluwarsa karena konfigurasi berubah.",
                                 log_detail="locked selection config_hash mismatch")


def require_final_gate(context: RunContext) -> dict[str, dict[str, Any]]:
    """Validate all per-series locks before the final-evaluation stage may run."""
    series_ids = sorted(path.name[len("split_plan_"):-len(".json")]
                        for path in context.processed_dir.glob("split_plan_*.json"))
    if not series_ids:
        raise SelectionNotLockedError("Evaluasi final ditolak: SplitPlan tidak ditemukan.",
                                      log_detail="no split plans available for final evaluation")
    reports: dict[str, dict[str, Any]] = {}
    for series_id in series_ids:
        report_path = context.project_root / "reports" / f"model_selection_{series_id}.json"
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise SelectionNotLockedError("Evaluasi final ditolak: laporan seleksi terkunci tidak tersedia.",
                                          log_detail=f"{report_path.name}: {exc}") from exc
        if report.get("series_id") != series_id:
            raise LockViolationError("Identitas seri pada kunci seleksi berubah.",
                                     log_detail=report_path.name)
        validate_selection_lock(report, context.config.hash())
        reports[series_id] = report
    return reports


def _read_final_history(context: RunContext, series_ids: set[str], test_end: pd.Timestamp
                        ) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Read actual values/status only after Gate 4, through the locked test end."""
    required = {"date", "series_id", "price_idr", "obs_status"}
    rows: dict[str, list[tuple[pd.Timestamp, float, str]]] = {sid: [] for sid in series_ids}
    last_date: dict[str, pd.Timestamp] = {}
    try:
        with context.prices_clean_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise DataValidationError("Skema Lapisan 1 tidak lengkap untuk evaluasi final.",
                                          code="E-FINAL-INPUT")
            for row_no, row in enumerate(reader, start=2):
                sid = str(row.get("series_id", "")).strip()
                if sid not in series_ids:
                    raise DataValidationError("Lapisan 1 memuat seri di luar SplitPlan.",
                                              code="E-FINAL-INPUT", log_detail=f"row={row_no}, series={sid}")
                try:
                    target_date = pd.Timestamp(date.fromisoformat(str(row["date"])))
                except (KeyError, TypeError, ValueError) as exc:
                    raise DataValidationError("Tanggal Lapisan 1 tidak valid untuk evaluasi final.",
                                              code="E-FINAL-INPUT", log_detail=f"row={row_no}") from exc
                if sid in last_date and target_date <= last_date[sid]:
                    raise DataValidationError("Tanggal Lapisan 1 harus unik dan berurutan per seri.",
                                              code="E-FINAL-INPUT", log_detail=f"row={row_no}, series={sid}")
                last_date[sid] = target_date
                if target_date > test_end:
                    continue
                raw = str(row.get("price_idr", "")).strip()
                parsed = pd.to_numeric(raw, errors="coerce")
                status = str(row.get("obs_status", "")).strip()
                if not status or (raw and pd.isna(parsed)) or (pd.notna(parsed) and not math.isfinite(float(parsed))):
                    raise DataValidationError("Harga/status Lapisan 1 tidak valid sampai test_end.",
                                              code="E-FINAL-INPUT", log_detail=f"row={row_no}, series={sid}")
                rows[sid].append((target_date, float(parsed) if pd.notna(parsed) else float("nan"), status))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataValidationError("Lapisan 1 tidak dapat dibaca untuk evaluasi final.",
                                  code="E-FINAL-INPUT", log_detail=str(exc)) from exc
    result = {}
    for sid, items in rows.items():
        idx = pd.DatetimeIndex([item[0] for item in items], name="date")
        if (not len(idx) or not idx.is_unique or not idx.is_monotonic_increasing
                or not idx.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()
                or idx.max() != test_end):
            raise DataValidationError("Riwayat final harus kontinu harian hingga test_end.",
                                      code="E-FINAL-INPUT", log_detail=f"series_id={sid}")
        result[sid] = (pd.Series([item[1] for item in items], index=idx, dtype="float64", name="price_idr"),
                       pd.Series([item[2] for item in items], index=idx, dtype="string", name="obs_status"))
    return result


def _fit_final_candidate(context: RunContext, series_id: str, candidate: dict[str, Any], plan: SplitPlan):
    frame = _read_training_features(context, series_id, plan.val_end)
    if len(frame) != int(_expected_training_rows(context, series_id) + _split_validation_rows(context, series_id)):
        raise GateFailedError("Jumlah label refit train+validation tidak cocok dengan SplitPlan.", code="E-GATE",
                              log_detail=f"series_id={series_id}, model={candidate.get('model')}")
    features = list(candidate["feature_names"])
    mode = candidate["target_mode"]
    y = frame["target"] if mode == "level" else frame["target"] - frame["lag_1"]
    model_key = {"RandomForest": "random_forest", "GradientBoosting": "gradient_boosting"}.get(
        candidate["algorithm"])
    params = dict(candidate.get("parameters", {}))
    if model_key:
        grid = context.config.ml["models"][model_key]["grid"]
        for name, value in list(params.items()):
            examples = [item for item in grid.get(name, []) if item is not None]
            if examples and isinstance(examples[0], int) and not isinstance(examples[0], bool) and value is not None:
                params[name] = int(value)
            elif examples and isinstance(examples[0], float) and value is not None:
                params[name] = float(value)
    estimator = make_estimator(candidate["algorithm"], params, context.seed)
    with parallel_backend("threading"):
        estimator.fit(frame.loc[:, features], y)
    if candidate["algorithm"] == "RandomForest":
        # n_jobs affects execution only; serial prediction avoids dispatching hundreds of trees
        # to workers for each single-row recursive step. Refit still uses the locked n_jobs value.
        estimator.set_params(n_jobs=1)
    return ForecastSpec(series_id=series_id, estimator=estimator, feature_names=tuple(features),
                        target_mode=mode, unit=f"Rp/{context.config.data_spec['scope']['unit']}",
                        algorithm=candidate["algorithm"],
                        model_version=f"{candidate['model']}@{context.config.hash()[:12]}",
                        train_price_min=float(frame["target"].min()), train_price_max=float(frame["target"].max()))


def _split_validation_rows(context: RunContext, series_id: str) -> int:
    payload = json.loads((context.processed_dir / f"split_plan_{series_id}.json").read_text(encoding="utf-8"))
    return int(payload["validation"]["eligible_rows"])


def stage_final(context: RunContext, *, acknowledge_suspicious: bool = False) -> dict[str, Any]:
    """Run the single locked, recursive final evaluation for every candidate."""
    locked = require_final_gate(context)  # Must precede any access to test-period values.
    series_ids = set(locked)
    alarm_path = context.project_root / "reports" / "leakage_alarm_validation.json"
    try:
        alarm = json.loads(alarm_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GateFailedError("Laporan alarm validasi tidak tersedia untuk evaluasi final.", code="E-GATE",
                              log_detail=str(exc)) from exc
    if alarm.get("config_hash") != context.config.hash():
        raise LockViolationError("Laporan alarm validasi tidak cocok dengan lock aktif.", log_detail="alarm config_hash mismatch")
    if alarm.get("status") != "clear" and not acknowledge_suspicious:
        raise GateFailedError("Alarm validasi aktif; evaluasi final memerlukan --acknowledge-suspicious.",
                              code="E-GATE", log_detail=f"alarm status={alarm.get('status')!r}")
    reports_dir = context.project_root / "reports"
    marker = reports_dir / "final_evaluation_started.json"
    metrics_path = reports_dir / "final_evaluation_metrics.csv"
    summary_path = reports_dir / "final_evaluation_summary.json"
    retry_count = 0
    if marker.exists() or metrics_path.exists() or summary_path.exists():
        try:
            prior = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise LockViolationError("Status evaluasi final tidak dapat diverifikasi; evaluasi ditolak.",
                                     log_detail=str(exc)) from exc
        if (metrics_path.exists() or summary_path.exists() or prior.get("status") != "retry_authorized"
                or not str(prior.get("retry_reason", "")).strip() or int(prior.get("retry_count", 0)) >= 7):
            raise LockViolationError("Evaluasi final untuk versi ini sudah dimulai atau selesai; tidak boleh diulang.",
                                     log_detail="final evaluation retry lacks documented authorization")
        retry_count = int(prior.get("retry_count", 0)) + 1
    plans = {sid: _validation_split_plan(context, sid) for sid in sorted(series_ids)}
    # Mark the single-use boundary before reading any test actuals; a failed run requires an explicit owner decision.
    _write_json_atomic({"run_id": context.run_id, "config_hash": context.config.hash(),
                        "series": sorted(series_ids), "status": "started", "retry_count": retry_count}, marker)
    histories = _read_final_history(context, series_ids, max(plan.test_end for plan in plans.values()))
    metric_rows: list[dict[str, Any]] = []
    classifications: dict[str, Any] = {}
    for sid in sorted(series_ids):
        plan, report = plans[sid], locked[sid]
        test_origins = origins(plan, "test")
        price, status = histories[sid]
        candidates = report.get("selection", {}).get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LockViolationError("Laporan terkunci tidak memuat daftar kandidat lengkap.", log_detail=sid)
        unit = f"Rp/{context.config.data_spec['scope']['unit']}"
        naive_spec = ForecastSpec(sid, NaiveEstimator(), ("lag_1",), "level", unit, "Naive",
                                  "naive_last_value", None, None)
        with parallel_backend("threading"):
            naive_eval_all = rolling_origin_eval(price, naive_spec, test_origins, context.config,
                                                 target_status=status, exclude_imputed_targets=False)
        naive_eval_observed = naive_eval_all.loc[naive_eval_all["target_status"].ne("imputed_ffill")]
        naive_metrics = compute_metrics(naive_eval_observed, context.config)
        classifications[sid] = {}
        for candidate in [{"model": "naive", "algorithm": "Naive", "feature_names": ["lag_1"],
                           "target_mode": "level", "parameters": {}}, *candidates]:
            if candidate["model"] == "naive":
                spec, all_eval = naive_spec, naive_eval_all
            else:
                spec = _fit_final_candidate(context, sid, candidate, plan)
                with parallel_backend("threading"):
                    all_eval = rolling_origin_eval(price, spec, test_origins, context.config,
                                                   target_status=status, exclude_imputed_targets=False)
            observed_eval = all_eval.loc[all_eval["target_status"].ne("imputed_ffill")]
            metrics = compute_metrics(observed_eval, context.config)
            sensitivity_metrics = compute_metrics(all_eval, context.config)
            if candidate["model"] == "naive":
                comparison = {"skill_by_horizon": None, "skill_macro": None,
                              "delta_mae_macro": None, "category": "baseline"}
            else:
                comparison = classify_vs_naive(metrics, naive_metrics, context.config)
            classifications[sid][candidate["model"]] = comparison
            for sensitivity, table in (("exclude_imputed", metrics), ("include_imputed", sensitivity_metrics)):
                for row in table.to_dict(orient="records"):
                    metric_rows.append({"series_id": sid, "model": candidate["model"],
                                        "algorithm": candidate["algorithm"], "unit": unit,
                                        "sensitivity": sensitivity, **row,
                                        "skill_macro": comparison["skill_macro"], "category_vs_naive": comparison["category"]})
    _write_baseline_csv_atomic(pd.DataFrame(metric_rows), metrics_path)
    summary = {"schema_version": 1, "run_id": context.run_id, "config_hash": context.config.hash(),
               "unit": f"Rp/{context.config.data_spec['scope']['unit']}",
               "locked_series": sorted(series_ids),
               "selection_reports": {sid: locked[sid].get("git_commit_hash") for sid in sorted(series_ids)},
               "test_window": {"start": min(p.test.min() for p in plans.values()).date().isoformat(),
                               "end": max(p.test_end for p in plans.values()).date().isoformat()},
               "candidate_count_by_series": {sid: len(locked[sid]["selection"]["candidates"]) for sid in sorted(series_ids)},
               "acknowledged_suspicious_alarm": bool(acknowledge_suspicious),
               "classification": classifications, "metrics_file": metrics_path.name, "status": "completed"}
    _write_json_atomic(summary, summary_path)
    _write_json_atomic({"run_id": context.run_id, "config_hash": context.config.hash(),
                        "series": sorted(series_ids), "status": "completed", "retry_count": retry_count}, marker)
    context.logger.info("final_evaluation_complete series=%d metrics=%s summary=%s", len(series_ids), metrics_path, summary_path)
    return summary


def _artifact_metric_table(frame: pd.DataFrame, series_id: str, model: str
                           ) -> tuple[dict[str, dict[str, float | None]], dict[str, int], str]:
    """Extract the selected model's observed-target metrics from the locked T6.1 report."""
    required = {"series_id", "model", "sensitivity", "h", "MAE", "RMSE", "MAPE", "ME", "n",
                "category_vs_naive"}
    if not required.issubset(frame.columns):
        raise GateFailedError("Artefak ditolak: skema metrik evaluasi final tidak lengkap.", code="E-GATE",
                              log_detail=f"missing={sorted(required - set(frame.columns))}")
    rows = frame.loc[
        frame["series_id"].astype(str).eq(series_id)
        & frame["model"].astype(str).eq(model)
        & frame["sensitivity"].astype(str).eq("exclude_imputed")
    ].copy()
    expected = [*(str(h) for h in range(1, 8)), "macro", "pooled"]

    def _key(value: Any) -> str:
        text = str(value).strip()
        if text.casefold() in {"macro", "pooled"}:
            return text.casefold()
        numeric = pd.to_numeric(text, errors="coerce")
        if pd.isna(numeric) or not float(numeric).is_integer():
            return "invalid"
        return str(int(numeric))

    rows["_metric_key"] = rows["h"].map(_key)
    if len(rows) != len(expected) or set(rows["_metric_key"]) != set(expected):
        raise GateFailedError("Artefak ditolak: tabel metrik final model tidak lengkap atau duplikat.", code="E-GATE",
                              log_detail=f"series_id={series_id}, model={model}")
    rows = rows.set_index("_metric_key").loc[expected]
    metrics: dict[str, dict[str, float | None]] = {}
    for name in ("MAE", "RMSE", "MAPE", "ME"):
        values: dict[str, float | None] = {}
        for key, raw in rows[name].items():
            value = pd.to_numeric(raw, errors="coerce")
            if pd.isna(value) and name == "MAPE":
                values[key] = None
            elif pd.isna(value) or not math.isfinite(float(value)):
                raise GateFailedError("Artefak ditolak: metrik final tidak finite.", code="E-GATE",
                                      log_detail=f"series_id={series_id}, model={model}, metric={name}, h={key}")
            else:
                values[key] = float(value)
        metrics[name] = values
    counts: dict[str, int] = {}
    for key, raw in rows["n"].items():
        count = pd.to_numeric(raw, errors="coerce")
        if pd.isna(count) or not float(count).is_integer() or count < 1:
            raise GateFailedError("Artefak ditolak: jumlah pasangan metrik final tidak valid.", code="E-GATE",
                                  log_detail=f"series_id={series_id}, model={model}, h={key}")
        counts[key] = int(count)
    category_values = rows["category_vs_naive"].astype(str).unique()
    if len(category_values) != 1 or category_values[0] not in {
            "baseline", "better_than_naive", "equivalent", "worse_than_naive"}:
        raise GateFailedError("Artefak ditolak: klasifikasi final model tidak konsisten.", code="E-GATE",
                              log_detail=f"series_id={series_id}, model={model}")
    return metrics, counts, str(category_values[0])


def _build_final_artifact_metadata(context: RunContext, series_id: str, locked_report: dict[str, Any],
                                   candidate: dict[str, Any], plan: SplitPlan, price: pd.Series,
                                   status: pd.Series, spec: ForecastSpec,
                                   model_metrics: dict[str, dict[str, float | None]],
                                   naive_metrics: dict[str, dict[str, float | None]],
                                   metric_counts: dict[str, int], category: str,
                                   final_summary: dict[str, Any], quality_report: dict[str, Any]
                                   ) -> dict[str, Any]:
    """Build provenance-complete metadata for the same train+validation refit evaluated in T6.1."""
    selection = locked_report.get("selection", {})
    quality_checks = quality_report.get("checks")
    source = quality_report.get("source")
    if not isinstance(quality_checks, list) or not isinstance(source, dict):
        raise GateFailedError("Artefak ditolak: laporan kualitas/provenance tidak lengkap.", code="E-GATE",
                              log_detail=f"series_id={series_id}")
    source_names = sorted({str(item) for item in source.get("name", []) if str(item).strip()})
    retrieved_values = [str(item) for item in source.get("retrieved_at", []) if str(item).strip()]
    if len(source_names) != 1 or len(set(retrieved_values)) != 1:
        raise GateFailedError("Artefak ditolak: sumber atau tanggal pengambilan data ambigu.", code="E-GATE",
                              log_detail=f"series_id={series_id}")
    identity = series_id.split("__")
    if len(identity) != 3:
        raise GateFailedError("Artefak ditolak: identitas seri tidak sesuai kontrak.", code="E-GATE",
                              log_detail=series_id)

    observed = int(status.eq("observed").sum())
    imputed = int(status.eq("imputed_ffill").sum())
    if not observed or price.empty or len(status) != len(price):
        raise GateFailedError("Artefak ditolak: riwayat train+validation tidak lengkap.", code="E-GATE",
                              log_detail=f"series_id={series_id}")
    metric_origins = origins(plan, "test")
    expected_horizons = {str(h) for h in range(1, int(context.config.ml["horizon"]) + 1)}
    if not expected_horizons.issubset(metric_counts) or set(metric_counts) != (expected_horizons | {"macro", "pooled"}):
        raise GateFailedError("Artefak ditolak: hitungan evaluasi final tidak mencakup seluruh horizon.", code="E-GATE",
                              log_detail=f"series_id={series_id}")

    algorithm = str(candidate["algorithm"])
    if algorithm == "LinearRegression":
        estimator = spec.estimator.named_steps["regressor"]
        hyperparameters: dict[str, Any] = {
            "regressor": estimator.get_params(deep=False),
            "calendar_transform": "OneHotEncoder(handle_unknown=ignore)",
            "numeric_transform": "StandardScaler",
        }
    else:
        model_key = {"RandomForest": "random_forest", "GradientBoosting": "gradient_boosting"}[algorithm]
        hyperparameters = {
            **dict(candidate.get("parameters", {})),
            **dict(context.config.ml["models"][model_key]["fixed"]),
            "random_state": int(context.config.ml["seed"]),
        }
    features = list(candidate["feature_names"])
    quality_by_id = {str(item.get("check_id")): str(item.get("status")) for item in quality_checks
                     if isinstance(item, dict)}
    train_end = plan.train_end.date().isoformat()
    val_end = plan.val_end.date().isoformat()
    test_end = plan.test_end.date().isoformat()
    now = datetime.now(ZoneInfo(str(context.config.app["runtime"]["timezone"]))).isoformat(timespec="seconds")
    return {
        "series_id": series_id,
        "commodity_id": identity[0], "region_id": identity[1], "price_level": identity[2],
        "unit": str(context.config.data_spec["scope"]["unit"]),
        "source_name": source_names[0], "source_retrieved_at": retrieved_values[0],
        "data_start": price.index.min().date().isoformat(), "data_end": val_end,
        "n_observed": observed, "pct_missing": float(status.ne("observed").mean()), "n_imputed": imputed,
        "imputation_rule": f"ffill_max_{int(context.config.data_spec['ffill_limit_days'])}_days",
        "feature_names": features, "algorithm": algorithm, "hyperparameters": hyperparameters,
        "model_version": "v0.1.0", "trained_at": now,
        "split": {"train_end": train_end, "val_end": val_end, "test_end": test_end},
        "target_mode": str(candidate["target_mode"]), "strategy": str(context.config.ml["strategy"]),
        "horizon": int(context.config.ml["horizon"]),
        "max_lookback_days": int(context.config.ml["max_lookback_days"]),
        "ablation": {"E1": str(candidate["target_mode"]) == "diff_lag1",
                     "E2": "day_of_week" not in features, "E3": "month" not in features},
        "missing_policy": {
            "ffill_limit_days": int(context.config.ml["missing"]["ffill_limit_days"]),
            "nan_tolerance_in_window": int(context.config.ml["missing"]["nan_tolerance_in_window"]),
            "exclude_imputed_targets": bool(context.config.ml["missing"]["exclude_imputed_targets"]),
            "n_imputed_days": imputed, "n_imputed_labels_excluded": imputed,
        },
        "train_price_min": float(spec.train_price_min), "train_price_max": float(spec.train_price_max),
        "random_state": int(context.config.ml["seed"]),
        "library_versions": artifact_store._library_versions(),
        "selection": {
            "criteria_version": "0.2", "chosen_reason": str(selection.get("selection_reason", "")),
            "selected_model": str(candidate["model"]),
            "selection_basis": str(selection.get("selection_basis", "")),
            "ablation_variant": str(candidate.get("ablation_variant", "")),
            "validation_metrics_macro": candidate.get("metrics_macro", {}),
            "metrics_test_model": str(candidate["model"]),
            "metrics_test_run_id": str(final_summary["run_id"]),
            "locked_selection_commit": locked_report.get("git_commit_hash"),
        },
        "beats_naive": category == "better_than_naive",
        "refit_scope": "train+val", "metrics_source": "train+val",
        "eval": {"n_origins": len(metric_origins),
                 "origin_start": metric_origins[0].date().isoformat(),
                 "origin_end": metric_origins[-1].date().isoformat(),
                 "exclude_imputed_targets": bool(context.config.ml["eval"]["exclude_imputed_targets"]),
                 "n_per_horizon": {str(h): metric_counts[str(h)] for h in range(1, 8)}},
        "metrics_test": model_metrics, "baseline_naive_metrics": naive_metrics,
        "data_spec_version": str(context.config.data_spec["data_spec_version"]),
        "ml_spec_version": str(context.config.ml["ml_spec_version"]),
        "min_history_days": int(context.config.data_spec["inference"]["min_history_days"]),
        "max_staleness_days": int(context.config.data_spec["inference"]["max_staleness_days_warn"]),
        "config_hash": context.config.hash(),
        "quality": {"gate_status": str(quality_report.get("gate_status", "")),
                    "checks": quality_by_id,
                    "train_observed_days": observed, "train_imputed_days": imputed,
                    "eligible_train_rows": _expected_training_rows(context, series_id),
                    "eligible_validation_rows": _split_validation_rows(context, series_id)},
    }


def _artifact_verification_history(history: pd.Series, config: Config) -> pd.Series:
    """Keep the latest finite daily suffix needed to verify a saved forecast after reload."""
    required_days = max(int(config.data_spec["inference"]["min_history_days"]),
                        int(config.ml["max_lookback_days"]))
    invalid_dates = [day for day, value in history.items() if not math.isfinite(float(value))]
    if invalid_dates:
        history = history.loc[history.index > max(invalid_dates)]
    if (len(history) < required_days
            or not history.index.is_unique or not history.index.is_monotonic_increasing
            or not history.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()
            or any(not math.isfinite(float(value)) for value in history.to_numpy())):
        raise GateFailedError("Artefak ditolak: riwayat akhir tidak cukup untuk verifikasi forecast.", code="E-GATE",
                              log_detail=f"required_days={required_days}, available={len(history)}")
    return history.tail(required_days).copy()


def stage_artifacts(context: RunContext) -> dict[str, Any]:
    """Refit locked winners on train+validation and persist metadata tied to T6.1 metrics."""
    locked = require_final_gate(context)
    reports_dir = context.project_root / "reports"
    metrics_path = reports_dir / "final_evaluation_metrics.csv"
    summary_path = reports_dir / "final_evaluation_summary.json"
    try:
        final_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = pd.read_csv(metrics_path)
    except (OSError, UnicodeError, json.JSONDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise GateFailedError("Artefak ditolak: laporan uji final T6.1 tidak tersedia atau rusak.", code="E-GATE",
                              log_detail=str(exc)) from exc
    if (final_summary.get("status") != "completed"
            or final_summary.get("config_hash") != context.config.hash()
            or final_summary.get("metrics_file") != metrics_path.name
            or final_summary.get("locked_series") != sorted(locked)):
        raise LockViolationError("Artefak ditolak: ringkasan T6.1 tidak cocok dengan lock aktif.",
                                 log_detail="final summary lock/config mismatch")

    plans = {sid: _validation_split_plan(context, sid) for sid in sorted(locked)}
    histories = _read_validation_history(context, set(locked), max(plan.val_end for plan in plans.values()))
    models_configured = context.config.app["paths"]["models_dir"]
    models_dir = Path(str(models_configured))
    if not models_dir.is_absolute():
        models_dir = context.project_root / models_dir
    pending: list[tuple[str, ModelBundle, pd.Series]] = []
    for series_id in sorted(locked):
        report = locked[series_id]
        selection = report.get("selection", {})
        chosen = selection.get("selected_model")
        candidates = selection.get("candidates")
        candidate_matches = [item for item in candidates or [] if item.get("model") == chosen]
        if (not chosen or len(candidate_matches) != 1
                or final_summary.get("selection_reports", {}).get(series_id) != report.get("git_commit_hash")
                or final_summary.get("candidate_count_by_series", {}).get(series_id) != len(candidates or [])):
            raise LockViolationError("Artefak ditolak: kandidat/lock tidak cocok dengan evaluasi final.",
                                     log_detail=f"series_id={series_id}")
        candidate = candidate_matches[0]
        final_classification = final_summary.get("classification", {}).get(series_id, {}).get(chosen, {})
        model_metrics, model_counts, category = _artifact_metric_table(metrics, series_id, chosen)
        naive_metrics, naive_counts, naive_category = _artifact_metric_table(metrics, series_id, "naive")
        if (final_classification.get("category") != category or naive_category != "baseline"
                or any(model_counts.get(str(h)) != naive_counts.get(str(h)) for h in range(1, 8))):
            raise LockViolationError("Artefak ditolak: klasifikasi/metrik T6.1 tidak sinkron.",
                                     log_detail=f"series_id={series_id}, model={chosen}")
        plan = plans[series_id]
        fitted_spec = _fit_final_candidate(context, series_id, candidate, plan)
        price, status = histories[series_id]
        quality_path = context.processed_dir / f"quality_report_{series_id}.json"
        try:
            quality_report = json.loads(quality_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise GateFailedError("Artefak ditolak: laporan kualitas Gerbang 1 tidak tersedia.", code="E-GATE",
                                  log_detail=f"{quality_path.name}: {exc}") from exc
        if quality_report.get("series_id") != series_id or quality_report.get("gate_status") != "PASS":
            raise GateFailedError("Artefak ditolak: Gerbang 1 tidak PASS untuk seri.", code="E-GATE",
                                  log_detail=f"series_id={series_id}, gate={quality_report.get('gate_status')}")
        metadata = _build_final_artifact_metadata(
            context, series_id, report, candidate, plan, price, status, fitted_spec,
            model_metrics, naive_metrics, model_counts, category, final_summary, quality_report)
        try:
            artifact_store.validate_metadata(metadata, context.config)
        except ArtifactMetadataError as exc:
            raise GateFailedError("Artefak ditolak: metadata final tidak memenuhi kontrak.", code="E-GATE",
                                  log_detail=f"series_id={series_id}: {exc.log_detail}") from exc
        bundle = ModelBundle(fitted_spec.estimator, metadata, artifact_store.BUNDLE_FORMAT_VERSION)
        pending.append((series_id, bundle, _artifact_verification_history(price, context.config)))

    saved: dict[str, str] = {}
    for series_id, bundle, history in pending:
        path = artifact_store.save_bundle(bundle, models_dir, history, cfg=context.config)
        saved[series_id] = path.name
        context.logger.info("final_artifact_saved series_id=%s model=%s version=%s artifact=%s beats_naive=%s",
                            series_id, bundle.metadata["selection"]["selected_model"],
                            bundle.metadata["model_version"], path.name, bundle.metadata["beats_naive"])
    return {"status": "completed", "refit_scope": "train+val", "config_hash": context.config.hash(),
            "run_id": final_summary["run_id"], "artifacts": saved}


def stage_report(context: RunContext) -> dict[str, Any]:
    """Build the report from persisted outputs after validating the locked T6.1 gate."""
    locked = require_final_gate(context)
    result = reporting.write_evaluation_report(context.project_root, context.processed_dir,
                                               context.config, locked)
    context.logger.info("evaluation_report_complete run_id=%s report=%s figures=%s",
                        result["run_id"], result["report"], result["figures"])
    return result


def _git_lock_metadata(project_root: Path) -> tuple[str | None, bool | None]:
    """Return HEAD and whether the worktree is dirty; absence of Git is supported."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project_root, check=True, capture_output=True,
            text=True, encoding="utf-8",
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=project_root, check=True, capture_output=True,
            text=True, encoding="utf-8",
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit or None, bool(status.strip())


def stage_lock(context: RunContext) -> dict[str, Any]:
    """Lock every per-series selection report for the active configuration."""
    reports_dir = context.project_root / "reports"
    plan_paths = sorted(context.processed_dir.glob("split_plan_*.json"))
    series_ids = sorted(path.name[len("split_plan_"):-len(".json")] for path in plan_paths)
    if not series_ids:
        raise GateFailedError("Lock ditolak: SplitPlan tidak ditemukan.", code="E-GATE")

    commit, worktree_dirty = _git_lock_metadata(context.project_root)
    pending: list[tuple[Path, dict[str, Any]]] = []
    for series_id in series_ids:
        report_path = reports_dir / f"model_selection_{series_id}.json"
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise GateFailedError("Lock ditolak: laporan seleksi tidak tersedia atau tidak valid.",
                                  code="E-GATE", log_detail=f"{report_path.name}: {exc}") from exc
        if report.get("series_id") != series_id or not isinstance(report.get("selection"), dict):
            raise GateFailedError("Lock ditolak: identitas atau hasil seleksi tidak valid.",
                                  code="E-GATE", log_detail=report_path.name)
        if report.get("config_hash") != context.config.hash():
            raise GateFailedError("Lock ditolak: config_hash laporan tidak cocok dengan konfigurasi aktif.",
                                  code="E-GATE", log_detail=report_path.name)
        if report.get("locked") is True:
            validate_selection_lock(report, context.config.hash())
        report.update({
            "locked": True,
            "data_spec_version": str(context.config.data_spec["data_spec_version"]),
            "git_commit_hash": commit,
            "git_worktree_dirty": worktree_dirty,
        })
        pending.append((report_path, report))

    if worktree_dirty:
        context.logger.warning("selection lock records a dirty Git worktree; clean commit is advisory (OA-08)")
    for report_path, report in pending:
        _write_json_atomic(report, report_path)
    summary = {report["series_id"]: {
        "selected_model": report["selection"].get("selected_model"),
        "config_hash": report["config_hash"], "locked": report["locked"],
        "report": report_path.name,
    } for report_path, report in pending}
    context.logger.info("selection_lock_complete series=%d reports=%s", len(summary), summary)
    return summary


def stage_all(context: RunContext, *, confirm_lock: bool) -> dict[str, Any]:
    """Run selection stages in order and stop at the explicit Gate 4 lock boundary."""
    if confirm_lock:
        # The first invocation has already produced reports for review. Keep the
        # approval invocation limited to locking those exact reports.
        return stage_lock(context)
    stage_prepare(context)
    stage_features(context)
    stage_split(context)
    stage_check(context)
    stage_select(context)
    stage_ablate(context)
    stage_tune_random_forest(context)
    stage_tune_gradient_boosting(context)
    stage_cv_stability(context)
    stage_model_selection(context)
    context.logger.info("train all stopped before Gate 4; rerun with --confirm-lock to lock selections")
    print("Seleksi siap ditinjau; lock belum dibuat. Jalankan kembali dengan --confirm-lock untuk mengunci.")
    return {"locked": False}


def stage_prepare(context: RunContext) -> QualityReport:
    """Run ingest → preprocessing → quality; save reports and write Layer 1 only after gate PASS."""
    logger = context.logger
    cfg = context.config
    logger.info("run_id=%s seed=%s stage=prepare", context.run_id, context.seed)
    manifest_result: RawManifestVerification = verify_raw_manifest(context.raw_dir)
    manifest_ok, manifest_messages = result_messages(manifest_result, context.raw_dir)
    if not manifest_ok:
        raise DataValidationError("Verifikasi raw manifest gagal; prepare dihentikan.",
                                  code="E-RAW-INTEGRITY", log_detail="; ".join(manifest_messages))
    entries = data_loader.load_raw_manifest(context.raw_dir)
    commodity, region = _mapping_frames(context)
    target_entries = _target_entries(entries, cfg, commodity, region)
    source_frames = [(entry, _read_source_file(entry, context.raw_dir)) for entry in target_entries]
    clean, _ = _preprocess_layer1(source_frames, cfg, commodity, region, logger)

    comparison_source = str(cfg.data_spec["scope"]["comparison_source_descriptive"])
    pihps_frames = []
    for entry in sorted((item for item in entries if item["source_name"] == comparison_source),
                        key=lambda item: item["file_name"]):
        try:
            pihps_frames.append(_comparison_frame(entry, context.raw_dir))
        except DataValidationError as exc:
            # Comparator data is optional; V18 then reports not_evaluated with an explicit reason.
            logger.warning("PIHPS comparator unavailable for %s: %s", entry["file_name"], exc)
    pihps = pd.concat(pihps_frames, ignore_index=True) if pihps_frames else None
    quality_context = QualityContext(
        reference_date=_reference_date(entries, str(cfg.app["runtime"]["timezone"])),
        raw_manifest=manifest_result,
        commodity_mapping=commodity,
        region_mapping=region,
        pihps_df=pihps,
    )
    report = run_checks(clean, cfg, quality_context)
    context.processed_dir.mkdir(parents=True, exist_ok=True)
    report_paths = write_quality_reports(report, context.processed_dir)
    failed = []
    for series_report in report.series_reports:
        logger.info("quality series=%s gate_status=%s decisions=%s", series_report.series_id,
                    series_report.gate_status, series_report.decisions)
        blocking_checks = [check.check_id for check in series_report.checks
                           if check.severity == "BLOCK" and check.status != "pass"]
        if series_report.gate_status != "PASS" or blocking_checks:
            failed.append((series_report.series_id, series_report.decisions, blocking_checks))
    if failed:
        details = "; ".join(f"{sid}: reasons={reasons}; blocking_checks={checks}"
                             for sid, reasons, checks in failed)
        raise GateFailedError("Gerbang 1 gagal; prices_long_clean.csv tidak ditulis.",
                              code="E-GATE", log_detail=details)

    _write_csv_atomic(clean, context.prices_clean_path)
    logger.info("prepare complete series=%d rows=%d output=%s reports=%s", len(report.series_reports),
                len(clean), context.prices_clean_path.name, [path.name for path in report_paths])
    return report


def stage_features(context: RunContext) -> dict[str, dict[str, Any]]:
    """Build observed-target Layer 2 tables using the shared causal feature builder."""
    logger = context.logger
    logger.info("run_id=%s seed=%s stage=features", context.run_id, context.seed)
    try:
        layer1 = pd.read_csv(context.prices_clean_path, dtype={"date": "string", "series_id": "string",
                                                               "obs_status": "string"}, encoding="utf-8")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DataValidationError("Lapisan 1 tidak dapat dibaca untuk membangun fitur.", code="E-FEATURES-INPUT",
                                  log_detail=str(exc)) from exc

    required = {"date", "price_idr", "obs_status", "is_imputed", "series_id"}
    missing_columns = sorted(required - set(layer1.columns))
    if missing_columns:
        raise DataValidationError("Skema Lapisan 1 tidak lengkap untuk membangun fitur.",
                                  code="E-FEATURES-INPUT", log_detail=f"missing columns={missing_columns}")
    allowed_statuses = {"observed", "imputed_ffill", "missing", "source_missing", "invalid_removed"}
    status_values = layer1["obs_status"].astype("string").str.strip()
    if status_values.isna().any() or not status_values.isin(allowed_statuses).all():
        raise DataValidationError("Status observasi Lapisan 1 tidak valid.", code="E-FEATURES-INPUT")
    series_values = layer1["series_id"].astype("string").str.strip()
    if series_values.isna().any() or series_values.eq("").any():
        raise DataValidationError("Lapisan 1 memuat series_id kosong.", code="E-FEATURES-INPUT")

    dates = pd.to_datetime(layer1["date"], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any():
        raise DataValidationError("Lapisan 1 memuat tanggal yang tidak valid.", code="E-FEATURES-INPUT")
    raw_prices = layer1["price_idr"]
    prices = pd.to_numeric(raw_prices, errors="coerce")
    if (raw_prices.notna() & prices.isna()).any():
        raise DataValidationError("Lapisan 1 memuat harga non-numerik.", code="E-FEATURES-INPUT")
    layer1 = layer1.assign(date=dates, series_id=series_values, obs_status=status_values, price_idr=prices)

    imputed_text = layer1["is_imputed"].astype("string").str.casefold()
    imputed_flags = imputed_text.map({"true": True, "false": False})
    expected_imputed = layer1["obs_status"].eq("imputed_ffill")
    if imputed_flags.isna().any() or not imputed_flags.eq(expected_imputed).all():
        raise DataValidationError("Status imputasi Lapisan 1 tidak konsisten.", code="E-FEATURES-INPUT")
    has_price = layer1["obs_status"].isin({"observed", "imputed_ffill"})
    invalid_price_status = (has_price & (layer1["price_idr"].isna() | layer1["price_idr"].le(0))) | (
        ~has_price & layer1["price_idr"].notna())
    if invalid_price_status.any():
        raise DataValidationError("Harga Lapisan 1 tidak konsisten dengan status observasi.",
                                  code="E-FEATURES-INPUT")

    output_columns = ["date", "target", *FEATURE_NAMES, "any_imputed_in_window"]
    pending_outputs: list[tuple[str, pd.DataFrame, dict[str, Any]]] = []
    for series_id, group in layer1.groupby("series_id", sort=True):
        group = group.sort_values("date", kind="mergesort")
        date_index = pd.DatetimeIndex(group["date"], name="date")
        if (not date_index.is_unique or not date_index.is_monotonic_increasing
                or not date_index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()):
            raise DataValidationError("Tanggal Lapisan 1 harus unik dan kontinu harian per seri.",
                                      code="E-FEATURES-INPUT", log_detail=f"series_id={series_id}")

        price = pd.Series(group["price_idr"].to_numpy(dtype="float64"), index=date_index, name="price_idr")
        status = pd.Series(group["obs_status"].astype(str).to_numpy(), index=date_index, name="obs_status")
        # Layer 2 defines target as the price at date t; diff_lag1 remains a later candidate transform.
        supervised, dropped_incomplete = make_supervised(price, "level")
        target_status = status.reindex(supervised.index)
        observed_rows = target_status.eq("observed")
        non_observed_status = status.loc[~status.eq("observed")]
        dropped_status = non_observed_status.value_counts().sort_index().astype(int).to_dict()
        eligible = supervised.loc[observed_rows].copy()
        if eligible.empty:
            raise DataValidationError("Tidak ada target observasi layak setelah pembuatan fitur.",
                                      code="E-FEATURES-EMPTY", log_detail=f"series_id={series_id}")

        imputed_window = (status.eq("imputed_ffill").astype("int8").shift(1)
                          .rolling(MAX_LOOKBACK, min_periods=MAX_LOOKBACK).max())
        output = eligible.copy()
        output.insert(0, "date", output.index.strftime("%Y-%m-%d"))
        output["any_imputed_in_window"] = imputed_window.reindex(eligible.index).astype(bool).to_numpy()
        output = output.loc[:, output_columns].reset_index(drop=True)
        if output.isna().any().any():
            raise DataValidationError("Lapisan 2 masih memuat NaN setelah penyaringan.",
                                      code="E-FEATURES-NAN", log_detail=f"series_id={series_id}")

        dropped_non_observed = int(len(non_observed_status))
        dropped_observed_incomplete = int(status.eq("observed").sum() - len(eligible))
        dropped_rows = int(len(group) - len(eligible))
        summary: dict[str, Any] = {
            "input_rows": int(len(group)),
            "dropped_rows": dropped_rows,
            "dropped_observed_target_incomplete_features": dropped_observed_incomplete,
            "dropped_non_observed_target": dropped_non_observed,
            "dropped_target_status": dropped_status,
            "saved_rows": int(len(output)),
        }
        if len(supervised) + int(dropped_incomplete) != len(group) or dropped_rows != (
            dropped_observed_incomplete + dropped_non_observed
        ):
            raise DataValidationError("Rekonsiliasi jumlah baris fitur gagal.",
                                      code="E-FEATURES-COUNT", log_detail=f"series_id={series_id}")
        pending_outputs.append((str(series_id), output, summary))

    for series_id, output, summary in pending_outputs:
        destination = context.processed_dir / f"features_{series_id}.csv"
        _write_features_csv_atomic(output, destination)
        logger.info("features series_id=%s counts=%s output=%s", series_id, summary, destination.name)
    return {series_id: summary for series_id, _, summary in pending_outputs}


def _close_context(context: RunContext | None) -> None:
    if context is None:
        return
    for handler in list(context.logger.handlers):
        handler.flush()
        handler.close()
        context.logger.removeHandler(handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline data preparation and model-training stages.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="validate raw data and prepare Layer 1")
    commands.add_parser("features", help="build Layer 2 features from prepared Layer 1")
    commands.add_parser("split", help="verify and persist the locked chronological split")
    commands.add_parser("check", help="run the leakage suite and verify real-data T09")
    commands.add_parser("select", help="evaluate validation baselines after Gate 2 and Gate 3 checks")
    commands.add_parser("ablate", help="evaluate configured feature and target ablations on validation")
    commands.add_parser("tune-rf", help="tune all configured Random Forest combinations on validation")
    commands.add_parser("tune-gb", help="tune all configured Gradient Boosting combinations on validation")
    commands.add_parser("cv-stability", help="evaluate expanding-window stability on train and validation")
    commands.add_parser("select-models", help="apply K1-K6 to B* candidates and write unlocked selection reports")
    commands.add_parser("lock", help="lock current per-series selections before final evaluation")
    final_parser = commands.add_parser("final", help="run the locked final evaluation once")
    final_parser.add_argument("--acknowledge-suspicious", action="store_true",
                              help="continue despite an active validation alarm")
    commands.add_parser("artifacts", help="refit locked winners on train+validation and save model bundles")
    commands.add_parser("report", help="build the evaluation report from locked persisted outputs")
    all_parser = commands.add_parser("all", help="run offline stages through the Gate 4 lock boundary")
    all_parser.add_argument("--confirm-lock", action="store_true",
                            help="explicitly approve locking selections at the Gate 4 boundary")
    args = parser.parse_args(argv)
    context = None
    try:
        context = create_run_context()
        if args.command == "prepare":
            stage_prepare(context)
            return 0
        if args.command == "features":
            stage_features(context)
            return 0
        if args.command == "split":
            stage_split(context)
            return 0
        if args.command == "check":
            stage_check(context)
            return 0
        if args.command == "select":
            stage_select(context)
            return 0
        if args.command == "ablate":
            stage_ablate(context)
            return 0
        if args.command == "tune-rf":
            stage_tune_random_forest(context)
            return 0
        if args.command == "tune-gb":
            stage_tune_gradient_boosting(context)
            return 0
        if args.command == "cv-stability":
            stage_cv_stability(context)
            return 0
        if args.command == "select-models":
            stage_model_selection(context)
            return 0
        if args.command == "lock":
            stage_lock(context)
            return 0
        if args.command == "final":
            stage_final(context, acknowledge_suspicious=args.acknowledge_suspicious)
            return 0
        if args.command == "artifacts":
            stage_artifacts(context)
            return 0
        if args.command == "report":
            stage_report(context)
            return 0
        if args.command == "all":
            stage_all(context, confirm_lock=args.confirm_lock)
            return 0
        return 0
    except OfflineError as exc:
        if context is not None:
            context.logger.error("%s failed code=%s message=%s detail=%s", args.command, exc.code,
                                 exc.user_message, exc.log_detail)
        print(f"{exc.code}: {exc.user_message}", file=sys.stderr)
        return exc.exit_code
    finally:
        _close_context(context)


if __name__ == "__main__":
    raise SystemExit(main())
