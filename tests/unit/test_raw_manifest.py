import csv
import importlib.util
from pathlib import Path

import pytest

from src.raw_manifest import RawManifestVerification, result_messages, verify_raw_manifest


def make_fixture(directory: Path, *, name="a.csv", body="tanggal,harga_rp_kg\n2024-01-01,10\n"):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    target.write_text(body, encoding="utf-8", newline="")
    import hashlib
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    with (directory / "MANIFEST.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["file_name", "sha256", "row_count", "valid_obs_count", "file_size_bytes"])
        writer.writeheader()
        writer.writerow(dict(file_name=name, sha256=digest, row_count=1, valid_obs_count=1, file_size_bytes=target.stat().st_size))
    return target


def test_01_valid_manifest_and_files_match(tmp_path):
    make_fixture(tmp_path)
    result = verify_raw_manifest(tmp_path)
    assert result.manifest_available and result.manifest_readable and result.verification_completed
    assert result.directory_scan_completed and result.expected_file_count == result.checked_file_count == 1
    assert result.files[0].metadata_valid is True and result.errors == ()


def test_02_manifest_missing(tmp_path):
    result = verify_raw_manifest(tmp_path)
    assert not result.manifest_available and not result.manifest_readable and not result.verification_completed
    assert "Manifest not found" in result.errors[0]


def test_03_manifest_unreadable(tmp_path, monkeypatch):
    make_fixture(tmp_path)
    original = Path.open
    def fail_manifest(path, *args, **kwargs):
        if path.name == "MANIFEST.csv":
            raise PermissionError("denied")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", fail_manifest)
    result = verify_raw_manifest(tmp_path)
    assert result.manifest_available and not result.manifest_readable and not result.verification_completed
    assert "Manifest unreadable" in result.errors[0]


def test_04_registered_file_missing(tmp_path):
    make_fixture(tmp_path)
    (tmp_path / "a.csv").unlink()
    result = verify_raw_manifest(tmp_path)
    assert result.files[0].manifest_entry_present and not result.files[0].file_exists
    assert result.checked_file_count == 0 and "File missing on disk" in result.errors[0]


def test_05_required_manifest_entry_missing(tmp_path):
    (tmp_path / "MANIFEST.csv").write_text("file_name,sha256,row_count,valid_obs_count,file_size_bytes\n,abc,1,1,1\n", encoding="utf-8")
    result = verify_raw_manifest(tmp_path)
    assert result.expected_file_count == 1 and result.checked_file_count == 0
    assert result.verification_completed
    assert any("missing manifest file_name" in error for error in result.errors)


def test_06_sha256_mismatch(tmp_path):
    make_fixture(tmp_path)
    p = tmp_path / "MANIFEST.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("sha256", "sha256", 1).replace("\n", "\n", 1), encoding="utf-8")
    content = p.read_text(encoding="utf-8").splitlines()
    fields = content[1].split(","); fields[1] = "0" * 64; content[1] = ",".join(fields)
    p.write_text("\n".join(content) + "\n", encoding="utf-8")
    result = verify_raw_manifest(tmp_path)
    assert result.verification_completed and result.checked_file_count == 1
    assert result.files[0].metadata_valid is False and any("sha256" in error for error in result.errors)


def test_07_metadata_mismatch(tmp_path):
    make_fixture(tmp_path)
    p = tmp_path / "MANIFEST.csv"; lines = p.read_text(encoding="utf-8").splitlines(); cells = lines[1].split(","); cells[2] = "9"; lines[1] = ",".join(cells); p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = verify_raw_manifest(tmp_path)
    assert result.verification_completed and result.files[0].metadata_valid is False
    assert any("row_count" in error for error in result.errors)


def test_08_unregistered_csvs_detected_with_multiple_files(tmp_path):
    make_fixture(tmp_path)
    (tmp_path / "extra1.csv").write_text("x\n1\n", encoding="utf-8")
    (tmp_path / "extra2.csv").write_text("x\n2\n", encoding="utf-8")
    result = verify_raw_manifest(tmp_path)
    extras = [f.relative_path for f in result.files if not f.manifest_entry_present]
    assert extras == ["extra1.csv", "extra2.csv"]
    assert sum("not registered" in error for error in result.errors) == 2


def test_09_scan_iterator_failure_preserves_partial_files(tmp_path, monkeypatch):
    make_fixture(tmp_path)
    first = tmp_path / "partial.csv"; first.write_text("x\n1\n", encoding="utf-8")
    def interrupted(self, pattern):
        yield first
        raise OSError("iteration failed")
    monkeypatch.setattr(Path, "rglob", interrupted)
    result = verify_raw_manifest(tmp_path)
    assert any(f.relative_path == "partial.csv" for f in result.files)
    assert not result.directory_scan_completed and not result.verification_completed
    assert any("Directory scan incomplete" in error for error in result.errors)


def test_10_incomplete_verification_flag_for_hash_io_error(tmp_path, monkeypatch):
    make_fixture(tmp_path)
    original = Path.open
    def broken(path, *args, **kwargs):
        if path.name == "a.csv" and args and args[0] == "rb":
            raise OSError("hash read failed")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", broken)
    result = verify_raw_manifest(tmp_path)
    assert not result.verification_completed and result.files[0].metadata_valid is None
    assert any("metadata/hash check failed" in error for error in result.errors)


def test_11_checked_count_does_not_claim_manifest_complete(tmp_path):
    make_fixture(tmp_path)
    result = verify_raw_manifest(tmp_path)
    incomplete = RawManifestVerification(True, True, True, True, 2, result.checked_file_count, result.files, ())
    assert result_messages(incomplete)[0] is False


def test_12_result_is_immutable_and_deterministic(tmp_path):
    make_fixture(tmp_path)
    first = verify_raw_manifest(tmp_path); second = verify_raw_manifest(tmp_path)
    assert first == second and isinstance(first.files, tuple) and isinstance(first.errors, tuple)
    with pytest.raises(Exception):
        first.files[0].relative_path = "changed.csv"


def test_13_legacy_wrapper_returns_pair(tmp_path):
    make_fixture(tmp_path)
    spec = importlib.util.spec_from_file_location("verify_raw_manifest_compat", Path(__file__).parents[2] / "scripts" / "verify_raw_manifest.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    ok, messages = module.verify_manifest(tmp_path, tmp_path / "MANIFEST.csv")
    assert ok is True and isinstance(messages, list) and messages[0].startswith("PASS [a.csv]")


def test_14_cli_output_format_and_exit_code(tmp_path, monkeypatch, capsys):
    make_fixture(tmp_path)
    spec = importlib.util.spec_from_file_location("verify_raw_manifest_cli", Path(__file__).parents[2] / "scripts" / "verify_raw_manifest.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RAW_DIR", tmp_path); monkeypatch.setattr(module, "MANIFEST_PATH", tmp_path / "MANIFEST.csv")
    monkeypatch.setattr("sys.argv", ["verify_raw_manifest.py"])
    assert module.main() == 0
    output = capsys.readouterr().out
    assert "PASS [a.csv]: sha256=" in output and "rows=1 valid=1 size=" in output
    assert "MANIFEST VERIFICATION: PASS (1 file(s) verified)" in output


def test_15_empty_manifest_fails_and_csvs_remain_extras(tmp_path):
    (tmp_path / "MANIFEST.csv").write_text("file_name,sha256,row_count,valid_obs_count,file_size_bytes\n", encoding="utf-8")
    (tmp_path / "orphan.csv").write_text("x\n1\n", encoding="utf-8")
    result = verify_raw_manifest(tmp_path)
    assert result.manifest_available and result.manifest_readable and result.verification_completed
    assert any("contains no entries" in error for error in result.errors)
    assert any(f.relative_path == "orphan.csv" and not f.manifest_entry_present for f in result.files)


def test_16_duplicate_entries_fail_but_count_file_once(tmp_path):
    make_fixture(tmp_path)
    manifest = tmp_path / "MANIFEST.csv"
    manifest.write_text(manifest.read_text(encoding="utf-8") + manifest.read_text(encoding="utf-8").splitlines()[1] + "\n", encoding="utf-8")
    result = verify_raw_manifest(tmp_path)
    assert result.expected_file_count == 2 and result.checked_file_count == 1
    assert not result_messages(result)[0]
    assert any("Duplicate entry" in error and "a.csv" in error for error in result.errors)
    assert len([f for f in result.files if f.relative_path == "a.csv"]) == 2
