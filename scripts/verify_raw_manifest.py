"""Verify integrity of raw datasets against MANIFEST.csv (check V01)."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.raw_manifest import result_messages, verify_raw_manifest

RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "MANIFEST.csv"


def compute_sha256(path: Path) -> str:
    """Compatibility helper retained for existing callers."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(raw_dir: Path | None = None, manifest_path: Path | None = None) -> tuple[bool, list[str]]:
    """Compatibility wrapper returning the historical ``(ok, messages)`` pair."""
    raw_dir = RAW_DIR if raw_dir is None else raw_dir
    manifest_path = MANIFEST_PATH if manifest_path is None else manifest_path
    result = verify_raw_manifest(raw_dir, manifest_path)
    ok, messages = result_messages(result, raw_dir)
    if not result.expected_file_count and result.manifest_readable:
        # Preserve the exact historical empty-manifest diagnostic.
        messages.insert(0, "FAIL: MANIFEST.csv contains no entries")
        messages = list(dict.fromkeys(messages))
    for index, message in enumerate(messages):
        if ": CSV file is not registered in manifest" in message:
            name = message.split(" [", 1)[1].split("]", 1)[0]
            messages[index] = f"FAIL [{name}]: Unregistered CSV file found in {raw_dir}"
    return ok, messages


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify data/raw/ integrity against MANIFEST.csv.")
    parser.add_argument("--quiet", action="store_true", help="Only print failures and final summary.")
    args = parser.parse_args()
    ok, messages = verify_manifest()
    for message in messages:
        if not args.quiet or message.startswith("FAIL"):
            print(message)
    if ok:
        print(f"MANIFEST VERIFICATION: PASS ({len(messages)} file(s) verified)")
        return 0
    print("MANIFEST VERIFICATION: FAIL")
    return 2


if __name__ == "__main__":
    sys.exit(main())
