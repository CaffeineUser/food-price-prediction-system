"""Verify integrity of raw datasets against ``data/raw/MANIFEST.csv`` (check V01).

Checks that:
1. ``data/raw/MANIFEST.csv`` exists and contains non-empty entries.
2. Every file listed in ``MANIFEST.csv`` exists under ``data/raw/``.
3. Every CSV file in ``data/raw/`` (excluding ``MANIFEST.csv``) is registered.
4. File size in bytes, SHA-256 checksum, raw row count, and valid observation
   count match the manifest exactly.

Exit codes:
    0: All checks passed.
    2: Integrity mismatch, missing file, or unregistered raw file detected.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "MANIFEST.csv"


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(raw_dir: Path = RAW_DIR, manifest_path: Path = MANIFEST_PATH) -> tuple[bool, list[str]]:
    """Verify all raw dataset files against MANIFEST.csv and return (ok, messages)."""
    messages: list[str] = []
    if not manifest_path.exists():
        return False, [f"FAIL: Manifest not found at {manifest_path}"]

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        entries = list(csv.DictReader(handle))

    if not entries:
        return False, ["FAIL: MANIFEST.csv contains no entries"]

    registered_names: set[str] = set()
    all_ok = True

    for entry in entries:
        rel_name = entry["file_name"].strip()
        if rel_name in registered_names:
            all_ok = False
            messages.append(f"FAIL [{rel_name}]: Duplicate entry in MANIFEST.csv")
            continue
        registered_names.add(rel_name)

        target_path = raw_dir / rel_name
        if not target_path.exists():
            all_ok = False
            messages.append(f"FAIL [{rel_name}]: File missing on disk")
            continue

        actual_size = target_path.stat().st_size
        expected_size = int(entry["file_size_bytes"])
        actual_sha = compute_sha256(target_path)
        expected_sha = entry["sha256"].strip().lower()

        with target_path.open("r", encoding="utf-8", newline="") as data_handle:
            rows = list(csv.DictReader(data_handle))
        actual_rows = len(rows)
        expected_rows = int(entry["row_count"])
        actual_valid = sum(1 for row in rows if row.get("harga_rp_kg") not in ("", None))
        expected_valid = int(entry["valid_obs_count"])

        mismatches: list[str] = []
        if actual_size != expected_size:
            mismatches.append(f"size {actual_size} != {expected_size}")
        if actual_sha != expected_sha:
            mismatches.append(f"sha256 {actual_sha} != {expected_sha}")
        if actual_rows != expected_rows:
            mismatches.append(f"row_count {actual_rows} != {expected_rows}")
        if actual_valid != expected_valid:
            mismatches.append(f"valid_obs_count {actual_valid} != {expected_valid}")

        if mismatches:
            all_ok = False
            messages.append(f"FAIL [{rel_name}]: " + "; ".join(mismatches))
        else:
            messages.append(
                f"PASS [{rel_name}]: sha256={actual_sha[:12]}... rows={actual_rows} valid={actual_valid} size={actual_size}"
            )

    disk_files = {
        p.relative_to(raw_dir).as_posix()
        for p in raw_dir.rglob("*.csv")
        if p.resolve() != manifest_path.resolve()
    }
    unregistered = sorted(disk_files - registered_names)
    if unregistered:
        all_ok = False
        for name in unregistered:
            messages.append(f"FAIL [{name}]: Unregistered CSV file found in {raw_dir}")

    return all_ok, messages


def main() -> int:
    """CLI entrypoint for raw manifest integrity verification."""
    parser = argparse.ArgumentParser(description="Verify data/raw/ integrity against MANIFEST.csv.")
    parser.add_argument("--quiet", action="store_true", help="Only print failures and final summary.")
    args = parser.parse_args()

    ok, messages = verify_manifest()
    for msg in messages:
        if not args.quiet or msg.startswith("FAIL"):
            print(msg)

    if ok:
        print(f"MANIFEST VERIFICATION: PASS ({len(messages)} file(s) verified)")
        return 0

    print("MANIFEST VERIFICATION: FAIL")
    return 2


if __name__ == "__main__":
    sys.exit(main())
