import logging
import pandas as pd
import pytest

from src.config import load_config
from src.errors import DataValidationError, GateFailedError
from src.quality import CHECK_IDS, CheckResult, QualityReport, SeriesQualityReport
from src.raw_manifest import RawManifestVerification
from src.train import (RunContext, _comparison_frame, _preprocess_layer1, _read_source_file,
                       _restore_series_identity, _write_csv_atomic, create_run_context, main, stage_prepare)

pytestmark = pytest.mark.unit


def raw_frame():
    return pd.DataFrame({
        "tanggal": ["2024-01-01", "2024-01-02"],
        "tanggal_raw": ["01-01-2024", "02-01-2024"],
        "komoditas": ["Beras Medium", "Beras Medium"],
        "wilayah": ["Sumatera Utara", "Sumatera Utara"],
        "tingkat_harga": ["Konsumen", "Konsumen"], "satuan": ["Rp/kg", "Rp/kg"],
        "harga_raw": ["13.604", "-"], "harga_rp_kg": ["13604", ""],
        "sumber": ["Source", "Source"], "url_sumber": ["https://example.test", "https://example.test"],
        "tanggal_unduh": ["2026-12-11", "2026-12-11"],
    })


def manifest_result():
    return RawManifestVerification(True, True, True, True, 1, 1, (), ())


def successful_report(series_ids=("rice",)):
    reports = []
    for series_id in series_ids:
        checks = tuple(CheckResult(check_id, "pass", "WARN" if check_id in {"V12", "V13", "V14", "V16", "V17", "V18"} else "BLOCK",
                                   "ok", {}) for check_id in CHECK_IDS)
        reports.append(SeriesQualityReport(series_id, checks, {"start": "2024-01-01", "end": "2024-01-01",
                                                               "calendar_days": 1}, "PASS"))
    return QualityReport(tuple(reports))


def context(tmp_path):
    logs = tmp_path / "reports" / "runs"
    logs.mkdir(parents=True)
    logger = logging.getLogger(f"test.train.{tmp_path.name}")
    logger.addHandler(logging.NullHandler())
    return RunContext(
        config=load_config(), seed=42, run_id="test-run", logger=logger,
        project_root=tmp_path, raw_dir=tmp_path / "data" / "raw",
        commodity_mapping_path=tmp_path / "data" / "commodity_mapping.csv",
        region_mapping_path=tmp_path / "data" / "region_mapping.csv",
        processed_dir=tmp_path / "data" / "processed",
        prices_clean_path=tmp_path / "data" / "processed" / "prices_long_clean.csv",
        run_logs_dir=logs,
    )


def clean_frame():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-01"]),
        "commodity_id": ["rice", "rice"], "commodity_name_source": ["Rice", "Rice"],
        "region_id": ["north", "north"], "region_name_source": ["North", "North"],
        "price_level": ["retail", "retail"], "price_idr": [2.0, 1.0], "unit": ["kg", "kg"],
        "obs_status": ["observed", "observed"], "is_imputed": [False, False],
        "gap_length": [0, 0], "source_name": ["source", "source"],
        "source_file": ["raw.csv", "raw.csv"], "retrieved_at": ["2024-01-03", "2024-01-03"],
        "series_id": ["rice__north__retail", "rice__north__retail"],
    })


def prepare_stage(monkeypatch, ctx, gate_report):
    import src.train as train

    entries = [{"file_name": "primary.csv", "source_name": "primary", "commodity": "Rice",
                "region": "North", "price_level": "Retail", "unit": "kg",
                "retrieved_at": "2024-01-03T00:00:00+07:00"}]
    monkeypatch.setattr(train, "verify_raw_manifest", lambda path: manifest_result())
    monkeypatch.setattr(train.data_loader, "load_raw_manifest", lambda path: entries)
    monkeypatch.setattr(train, "_mapping_frames", lambda context: (pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(train, "_target_entries", lambda entries, cfg, commodity, region: entries)
    monkeypatch.setattr(train, "_read_source_file", lambda entry, raw_dir: pd.DataFrame({"stub": [1]}))
    monkeypatch.setattr(train, "_preprocess_layer1", lambda *args: (clean_frame(), []))
    monkeypatch.setattr(train, "run_checks", lambda *args: gate_report)


def test_read_source_reparses_and_checks_acquisition_date_and_price(monkeypatch, tmp_path):
    import src.train as train

    monkeypatch.setattr(train.data_loader, "load_raw_dataset", lambda *args: raw_frame())
    entry = {"file_name": "kementan.csv", "source_name": "kementan_panel",
             "retrieved_at": "2026-12-11T21:39:29+07:00"}
    result = _read_source_file(entry, tmp_path)
    assert result["date"].tolist() == list(pd.to_datetime(["2024-01-01", "2024-01-02"]))
    assert result["price_idr"].iloc[0] == 13604.0 and pd.isna(result["price_idr"].iloc[1])
    assert result["harga_raw"].tolist() == ["13.604", "-"]

    inconsistent = raw_frame()
    inconsistent.loc[0, "tanggal"] = "2024-01-03"
    monkeypatch.setattr(train.data_loader, "load_raw_dataset", lambda *args: inconsistent)
    with pytest.raises(DataValidationError, match="Tanggal hasil akuisisi"):
        _read_source_file(entry, tmp_path)


def test_restore_identity_only_on_synthetic_calendar_rows():
    frame = clean_frame().iloc[[0]].copy()
    frame.loc[frame.index[0], "source_file"] = None
    restored = _restore_series_identity(frame)
    assert restored.loc[0, "series_id"] == "rice__north__retail"
    assert pd.isna(restored.loc[0, "source_file"])


def test_preprocess_layer1_runs_daily_pipeline_and_keeps_original_gap_metadata(monkeypatch, tmp_path):
    import src.train as train

    raw = raw_frame().iloc[[0, 1]].copy()
    raw.loc[1, "tanggal"] = "2024-01-03"
    raw.loc[1, "tanggal_raw"] = "03-01-2024"
    raw.loc[1, "harga_raw"] = "13.604"
    raw.loc[1, "harga_rp_kg"] = "13604"
    monkeypatch.setattr(train.data_loader, "load_raw_dataset", lambda *args: raw)
    entry = {"file_name": "kementan.csv", "source_name": "kementan_panel",
             "retrieved_at": "2026-12-11T21:39:29+07:00"}
    parsed = _read_source_file(entry, tmp_path)
    commodity = pd.read_csv("data/commodity_mapping.csv", dtype=str, keep_default_na=False)
    region = pd.read_csv("data/region_mapping.csv", dtype=str, keep_default_na=False)
    logger = logging.getLogger("test.train.preprocess")

    clean, gaps = _preprocess_layer1([(entry, parsed)], load_config(), commodity, region, logger)
    clean_repeat, gaps_repeat = _preprocess_layer1([(entry, parsed)], load_config(), commodity, region, logger)

    pd.testing.assert_frame_equal(clean, clean_repeat)
    assert gaps == gaps_repeat
    artifact = tmp_path / "prices_long_clean.csv"
    _write_csv_atomic(clean, artifact)
    first_bytes = artifact.read_bytes()
    _write_csv_atomic(clean_repeat, artifact)
    assert artifact.read_bytes() == first_bytes
    assert len(clean) == 3
    middle = clean.loc[clean["date"].eq(pd.Timestamp("2024-01-02"))].iloc[0]
    assert (middle["obs_status"], middle["is_imputed"], middle["gap_length"]) == ("imputed_ffill", True, 1)
    assert middle["price_idr"] == 13604.0 and middle["source_file"] == "kementan.csv"
    assert clean["outlier_flag"].dtype == bool
    assert gaps[0]["missing_numerator"] == 1
    assert raw.loc[1, "tanggal"] == "2024-01-03"


def test_run_context_uses_config_seed_and_per_run_report_log(tmp_path):
    run = create_run_context(load_config(), tmp_path)
    log_path = run.run_logs_dir / f"{run.run_id}.log"
    run.logger.info("run context test")
    for handler in run.logger.handlers:
        handler.flush()
        handler.close()
        run.logger.removeHandler(handler)
    assert run.seed == load_config().ml["seed"]
    assert log_path.is_file()
    assert "run context test" in log_path.read_text(encoding="utf-8")


def test_pihps_comparator_is_disabled_when_raw_parser_disagrees_with_acquired_value(monkeypatch, tmp_path):
    import src.train as train

    raw = raw_frame().iloc[[0]].copy()
    raw.loc[0, "tanggal"] = "2023-01-02"
    raw.loc[0, "tanggal_raw"] = "02/01/2023"
    raw.loc[0, "komoditas"] = "Beras Kualitas Medium I"
    raw.loc[0, "tingkat_harga"] = "Konsumen (Pasar Tradisional)"
    raw.loc[0, "harga_raw"] = "12,050"
    raw.loc[0, "harga_rp_kg"] = "12050"
    monkeypatch.setattr(train.data_loader, "load_raw_dataset", lambda *args: raw)
    entry = {"file_name": "pihps.csv", "source_name": "pihps_bi",
             "retrieved_at": "2026-12-11T21:39:48+07:00"}

    with pytest.raises(DataValidationError, match="Harga hasil akuisisi tidak konsisten"):
        _comparison_frame(entry, tmp_path)


def test_prepare_writes_sorted_deterministic_layer1_after_gate_pass(monkeypatch, tmp_path):
    ctx = context(tmp_path)
    prepare_stage(monkeypatch, ctx, successful_report())
    stage_prepare(ctx)
    first = ctx.prices_clean_path.read_bytes()
    report = stage_prepare(ctx)
    assert report.series_reports[0].series_id == "rice"
    assert ctx.prices_clean_path.read_bytes() == first
    saved = pd.read_csv(ctx.prices_clean_path)
    assert saved["date"].tolist() == ["2024-01-01", "2024-01-02"]
    assert not any(column.startswith("Unnamed:") for column in saved.columns)
    assert list(saved.columns) == list(clean_frame().columns)
    assert (ctx.processed_dir / "quality_report_rice.json").is_file()


def test_prepare_gate_failure_writes_report_but_never_layer1(monkeypatch, tmp_path):
    ctx = context(tmp_path)
    failed = successful_report()
    original = failed.series_reports[0]
    failed_series = SeriesQualityReport(original.series_id, original.checks, original.date_range, "FAIL",
                                        decisions=("V14 breakpoint remains unverified",))
    prepare_stage(monkeypatch, ctx, QualityReport((failed_series,)))
    with pytest.raises(GateFailedError, match="tidak ditulis") as error:
        stage_prepare(ctx)
    assert error.value.exit_code == 2
    assert not ctx.prices_clean_path.exists()
    assert (ctx.processed_dir / "quality_report_rice.json").is_file()


def test_cli_returns_gate_exit_code(monkeypatch, tmp_path, capsys):
    import src.train as train

    ctx = context(tmp_path)
    monkeypatch.setattr(train, "create_run_context", lambda: ctx)
    monkeypatch.setattr(train, "stage_prepare", lambda context: (_ for _ in ()).throw(
        GateFailedError("gate failed", code="E-GATE")))
    assert main(["prepare"]) == 2
    assert "E-GATE" in capsys.readouterr().err
