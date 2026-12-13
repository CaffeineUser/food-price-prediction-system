"""Structured, read-only verification of raw files against their manifest."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RawFileVerification:
    relative_path: str
    manifest_entry_present: bool
    file_exists: bool
    expected_sha256: str | None
    actual_sha256: str | None
    metadata_valid: bool | None
    errors: tuple[str, ...] = ()
    actual_row_count: int | None = None
    actual_valid_obs_count: int | None = None
    actual_file_size_bytes: int | None = None


@dataclass(frozen=True)
class RawManifestVerification:
    manifest_available: bool
    manifest_readable: bool
    verification_completed: bool
    directory_scan_completed: bool
    expected_file_count: int
    checked_file_count: int
    files: tuple[RawFileVerification, ...]
    errors: tuple[str, ...] = ()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_manifest(raw_dir: Path, manifest_path: Path | None = None) -> RawManifestVerification:
    """Compare manifest entries and discovered CSVs, retaining partial diagnostics."""
    raw_dir = Path(raw_dir)
    manifest_path = Path(manifest_path) if manifest_path else raw_dir / "MANIFEST.csv"
    if not manifest_path.is_file():
        return RawManifestVerification(False, False, False, False, 0, 0, (),
                                       (f"FAIL: Manifest not found at {manifest_path}",))
    try:
        with manifest_path.open("r", encoding="utf-8", newline="") as stream:
            entries = list(csv.DictReader(stream))
    except (OSError, UnicodeError, csv.Error) as exc:
        return RawManifestVerification(True, False, False, False, 0, 0, (),
                                       (f"FAIL: Manifest unreadable: {exc}",))

    results: list[RawFileVerification] = []
    errors: list[str] = []
    occurrences: dict[str, int] = {}
    for entry in entries:
        name = str(entry.get("file_name", "")).strip()
        occurrences[name] = occurrences.get(name, 0) + 1
    duplicates = {name for name, count in occurrences.items() if count > 1}
    if not entries:
        errors.append("FAIL: MANIFEST.csv contains no entries")
    checked_names: set[str] = set()
    encountered: dict[str, int] = {}
    for entry in entries:
        name = str(entry.get("file_name", "")).strip()
        issues: list[str] = []
        if not name:
            issues.append("missing manifest file_name")
            errors.extend(f"FAIL [{name}]: {issue}" for issue in issues)
            results.append(RawFileVerification(name, True, False, None, None, False, tuple(issues)))
            continue
        if name in duplicates:
            issues.append("Duplicate entry in MANIFEST.csv")
            encountered[name] = encountered.get(name, 0) + 1
            if encountered[name] == 2:
                errors.append(f"FAIL [{name}]: Duplicate entry in MANIFEST.csv")
        path = raw_dir / name
        exists = path.is_file()
        expected = str(entry.get("sha256", "")).strip().lower() or None
        actual = None
        metadata_ok: bool | None = None
        rows_count = valid_count = size = None
        if not exists:
            issues.append("File missing on disk")
        elif name not in checked_names:
            try:
                actual = _sha256(path)
                with path.open("r", encoding="utf-8", newline="") as data:
                    rows = list(csv.DictReader(data))
                rows_count = len(rows)
                valid_count = sum(row.get("harga_rp_kg") not in ("", None) for row in rows)
                size = path.stat().st_size
                meta_issues: list[str] = []
                if actual != expected:
                    meta_issues.append(f"sha256 {actual} != {expected}")
                if rows_count != int(entry["row_count"]):
                    meta_issues.append(f"row_count {rows_count} != {entry['row_count']}")
                if valid_count != int(entry["valid_obs_count"]):
                    meta_issues.append(f"valid_obs_count {valid_count} != {entry['valid_obs_count']}")
                if size != int(entry["file_size_bytes"]):
                    meta_issues.append(f"size {size} != {entry['file_size_bytes']}")
                metadata_ok = not meta_issues
                issues.extend(meta_issues)
                checked_names.add(name)
            except (OSError, UnicodeError, ValueError, KeyError, TypeError, csv.Error) as exc:
                issues.append(f"metadata/hash check failed: {exc}")
        else:
            # A duplicate row is diagnosed but does not cause a second hash/check.
            metadata_ok = False
            actual = results[next(i for i, f in enumerate(results) if f.relative_path == name)].actual_sha256
        if issues:
            errors.extend(f"FAIL [{name}]: {issue}" for issue in issues if issue != "Duplicate entry in MANIFEST.csv")
        results.append(RawFileVerification(name, True, exists, expected, actual, metadata_ok,
                                           tuple(issues), rows_count, valid_count, size))

    scan_ok = True
    try:
        for discovered in raw_dir.rglob("*.csv"):
            if discovered.resolve() == manifest_path.resolve():
                continue
            name = discovered.relative_to(raw_dir).as_posix()
            if name not in occurrences:
                issue = "CSV file is not registered in manifest"
                results.append(RawFileVerification(name, False, True, None, None, None, (issue,)))
                errors.append(f"FAIL [{name}]: {issue}")
    except OSError as exc:
        scan_ok = False
        errors.append(f"FAIL: Directory scan incomplete: {exc}")

    completed = scan_ok and all(f.metadata_valid is not None or not f.manifest_entry_present for f in results if f.manifest_entry_present)
    return RawManifestVerification(True, True, completed, scan_ok, len(entries), len(checked_names),
                                   tuple(results), tuple(errors))


def result_messages(result: RawManifestVerification, raw_dir: Path | None = None) -> tuple[bool, list[str]]:
    """Render the legacy script message tuple from the structured result."""
    ok = (result.manifest_available and result.manifest_readable and result.verification_completed
          and result.directory_scan_completed and result.checked_file_count == result.expected_file_count
          and not result.errors)
    if not ok:
        return False, list(result.errors)
    messages = []
    for file in result.files:
        if file.manifest_entry_present:
            messages.append(f"PASS [{file.relative_path}]: sha256={file.actual_sha256[:12]}... rows={file.actual_row_count} valid={file.actual_valid_obs_count} size={file.actual_file_size_bytes}")
    return True, messages
