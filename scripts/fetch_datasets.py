"""Reproducible acquisition script for raw daily food price datasets (North Sumatra).

Sources:
1. Panel Harga Pangan Harian (Kementerian Pertanian RI / data Bapanas):
   https://datanonkom.pertanian.go.id/master/harga/panel?periode=harian
2. PIHPS Bank Indonesia (Pasar Tradisional / Konsumen):
   https://www.bi.go.id/hargapangan/WebSite/TabelHarga/GetGridDataDaerah

Immutability protection:
    By default, this script refuses to run if any target output file already
    exists in ``data/raw/``. To acquire a new snapshot without touching existing
    raw files, pass ``--versioned`` (creates ``*__ambil-<timestamp>.csv`` using
    exclusive file creation) and register the new snapshot in
    ``data/raw/MANIFEST.csv``.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import re
import sys
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}
WIB = timezone(timedelta(hours=7))

KEMENTAN_TARGETS: dict[str, Path] = {
    "Beras Medium": RAW_DIR / "kementan_panel_sumut_beras_medium.csv",
    "Cabai Merah Keriting": RAW_DIR / "kementan_panel_sumut_cabai_merah_keriting.csv",
    "Telur Ayam Ras": RAW_DIR / "kementan_panel_sumut_telur_ayam_ras.csv",
}

PIHPS_TARGETS: dict[str, Path] = {
    "Beras Kualitas Medium I": RAW_DIR / "pihps_bi_sumut_beras_medium_1.csv",
    "Beras Kualitas Medium II": RAW_DIR / "pihps_bi_sumut_beras_medium_2.csv",
    "Cabai Merah Keriting": RAW_DIR / "pihps_bi_sumut_cabai_merah_keriting.csv",
    "Telur Ayam Ras Segar": RAW_DIR / "pihps_bi_sumut_telur_ayam_ras_segar.csv",
}


class SimpleTableParser(HTMLParser):
    """Extract table rows from HTML without external parser dependencies."""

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


def parse_id_price_kementan(raw_val: str) -> str:
    """Convert Indonesian thousand-separated number string (e.g. '13.604') to integer string, keeping empty on '-'."""
    val = raw_val.strip()
    if val in ("", "-", "0", "Rp 0"):
        return "" if val in ("", "-") else "0"
    cleaned = val.replace("Rp", "").replace(" ", "").replace(".", "").replace(",", ".")
    try:
        num = float(cleaned)
        return str(int(round(num))) if num.is_integer() else str(num)
    except ValueError:
        return ""


def parse_en_price_pihps(raw_val: str) -> str:
    """Convert PIHPS comma-separated thousand string (e.g. '15,550') to integer string, keeping empty on '-'."""
    val = str(raw_val).strip()
    if val in ("", "-", "None", "null"):
        return ""
    cleaned = val.replace(",", "")
    try:
        num = float(cleaned)
        return str(int(round(num))) if num.is_integer() else str(num)
    except ValueError:
        return ""


def resolve_output_targets(
    base_targets: dict[str, Path],
    versioned: bool,
    timestamp_tag: str,
) -> dict[str, Path]:
    """Resolve output paths and refuse any overwrite of existing raw files."""
    resolved: dict[str, Path] = {}
    conflicts: list[Path] = []
    for comm_name, base_path in base_targets.items():
        if versioned:
            candidate = base_path.with_name(f"{base_path.stem}__ambil-{timestamp_tag}{base_path.suffix}")
        else:
            candidate = base_path
        if candidate.exists():
            conflicts.append(candidate)
        resolved[comm_name] = candidate

    if conflicts:
        conflict_list = ", ".join(p.name for p in conflicts)
        raise FileExistsError(
            f"Overwrite blocked: existing raw dataset(s) found ({conflict_list}). "
            "data/raw/ is immutable; re-run with --versioned to write a new timestamped snapshot "
            "instead of overwriting existing files."
        )
    return resolved


def write_csv_exclusive(out_path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    """Write rows using exclusive creation ('x') so existing files can never be overwritten."""
    with out_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fetch_kementan_panel(targets: dict[str, Path], download_date: str, end_date: date) -> None:
    """Fetch daily consumer prices for Sumatera Utara (wilayah=12, level=3) from 2024-01-01 to end_date."""
    records: dict[str, list[dict[str, str]]] = {k: [] for k in targets}

    months: list[tuple[int, int]] = []
    for y in range(2024, end_date.year + 1):
        max_m = end_date.month if y == end_date.year else 12
        for m in range(1, max_m + 1):
            months.append((y, m))

    base_url = "https://datanonkom.pertanian.go.id/master/harga/panel"
    for y, m in months:
        last_day = end_date.day if (y == end_date.year and m == end_date.month) else calendar.monthrange(y, m)[1]
        dari = f"{y:04d}-{m:02d}-01"
        sampai = f"{y:04d}-{m:02d}-{last_day:02d}"
        params = {
            "periode": "harian",
            "level": "3",
            "wilayah": "12",
            "dari": dari,
            "sampai": sampai,
        }
        resp = requests.get(base_url, params=params, headers=HEADERS, timeout=30)
        resp.raise_for_status()

        parser = SimpleTableParser()
        parser.feed(resp.text)
        if not parser.rows:
            print(f"[Kementan] Warning: no table rows for {dari}..{sampai}")
            continue

        header = parser.rows[0]
        date_indices: list[tuple[int, str, str]] = []
        for idx, col in enumerate(header):
            if re.fullmatch(r"\d{2}-\d{2}-\d{4}", col):
                iso_dt = datetime.strptime(col, "%d-%m-%Y").strftime("%Y-%m-%d")
                date_indices.append((idx, col, iso_dt))

        for row in parser.rows[1:]:
            if not row:
                continue
            comm_name = row[0].strip()
            if comm_name not in targets:
                continue
            for idx, raw_dt, iso_dt in date_indices:
                raw_val = row[idx].strip() if idx < len(row) else ""
                records[comm_name].append(
                    {
                        "tanggal": iso_dt,
                        "tanggal_raw": raw_dt,
                        "komoditas": comm_name,
                        "wilayah": "Sumatera Utara",
                        "tingkat_harga": "Konsumen",
                        "satuan": "Rp/kg",
                        "harga_raw": raw_val,
                        "harga_rp_kg": parse_id_price_kementan(raw_val),
                        "sumber": "Panel Harga Pangan Harian Kementan (sumber Bapanas)",
                        "url_sumber": resp.url,
                        "tanggal_unduh": download_date,
                    }
                )
        print(f"[Kementan] Fetched {dari}..{sampai} ({len(date_indices)} days)")

    fieldnames = [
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
    for comm_name, out_path in targets.items():
        rows = sorted(records[comm_name], key=lambda r: r["tanggal"])
        write_csv_exclusive(out_path, fieldnames, rows)
        print(f"[Kementan] Saved {len(rows)} rows -> {out_path}")


def fetch_pihps_bi(targets: dict[str, Path], download_date: str, end_date: date) -> None:
    """Fetch daily working-day retail prices for Sumatera Utara (province_id=2, price_type_id=1) 2023-01-01 to end_date."""
    records: dict[str, list[dict[str, str]]] = {k: [] for k in targets}

    endpoint = "https://www.bi.go.id/hargapangan/WebSite/TabelHarga/GetGridDataDaerah"
    ranges = [
        (f"{y:04d}-01-01", end_date.isoformat() if y == end_date.year else f"{y:04d}-12-31")
        for y in range(2023, end_date.year + 1)
    ]
    for start_dt, end_dt in ranges:
        params = {
            "price_type_id": "1",
            "comcat_id": "com_3,com_4,com_10,com_14",
            "province_id": "2",
            "regency_id": "",
            "market_id": "",
            "tipe_laporan": "1",
            "start_date": start_dt,
            "end_date": end_dt,
        }
        resp = requests.get(endpoint, params=params, headers=HEADERS, timeout=45)
        resp.raise_for_status()
        payload = resp.json()
        data_items = payload.get("data", [])
        for item in data_items:
            if item.get("level") != 2:
                continue
            comm_name = str(item.get("name", "")).strip()
            if comm_name not in targets:
                continue
            for key, val in item.items():
                if not re.fullmatch(r"\d{2}/\d{2}/\d{4}", key):
                    continue
                iso_dt = datetime.strptime(key, "%d/%m/%Y").strftime("%Y-%m-%d")
                raw_val = "" if val is None else str(val).strip()
                records[comm_name].append(
                    {
                        "tanggal": iso_dt,
                        "tanggal_raw": key,
                        "komoditas": comm_name,
                        "wilayah": "Sumatera Utara",
                        "tingkat_harga": "Konsumen (Pasar Tradisional)",
                        "satuan": "Rp/kg",
                        "harga_raw": raw_val,
                        "harga_rp_kg": parse_en_price_pihps(raw_val),
                        "sumber": "PIHPS Nasional Bank Indonesia",
                        "url_sumber": resp.url,
                        "tanggal_unduh": download_date,
                    }
                )
        print(f"[PIHPS BI] Fetched {start_dt}..{end_dt}")

    fieldnames = [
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
    for comm_name, out_path in targets.items():
        rows = sorted(records[comm_name], key=lambda r: r["tanggal"])
        write_csv_exclusive(out_path, fieldnames, rows)
        print(f"[PIHPS BI] Saved {len(rows)} rows -> {out_path}")


def main() -> int:
    """CLI entrypoint with strict overwrite protection for data/raw/."""
    parser = argparse.ArgumentParser(
        description="Fetch raw food price datasets without overwriting existing files in data/raw/."
    )
    parser.add_argument(
        "--source",
        choices=("all", "kementan", "pihps"),
        default="all",
        help="Which source to acquire (default: all).",
    )
    parser.add_argument(
        "--versioned",
        action="store_true",
        help="Write new timestamped snapshot files instead of failing on existing raw files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate overwrite protection and target paths without network calls or file writes.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    now_wib = datetime.now(tz=WIB)
    download_date = now_wib.date().isoformat()
    timestamp_tag = now_wib.strftime("%Y%m%d_%H%M%S")

    try:
        kementan_targets = (
            resolve_output_targets(KEMENTAN_TARGETS, args.versioned, timestamp_tag)
            if args.source in ("all", "kementan")
            else {}
        )
        pihps_targets = (
            resolve_output_targets(PIHPS_TARGETS, args.versioned, timestamp_tag)
            if args.source in ("all", "pihps")
            else {}
        )
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("DRY RUN OK. Planned output targets:")
        for target in [*kementan_targets.values(), *pihps_targets.values()]:
            print(f"  - {target}")
        return 0

    if kementan_targets:
        fetch_kementan_panel(kementan_targets, download_date, now_wib.date())
    if pihps_targets:
        fetch_pihps_bi(pihps_targets, download_date, now_wib.date())

    print("Reminder: register newly created files in data/raw/MANIFEST.csv and run scripts/verify_raw_manifest.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
