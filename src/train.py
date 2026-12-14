"""Offline training commands (T3.8: deterministic ``prepare`` stage)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from src import data_loader
from src.config import Config, PROJECT_ROOT, load_config
from src.errors import DataValidationError, GateFailedError, OfflineError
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
from src.splits import make_split, origins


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
