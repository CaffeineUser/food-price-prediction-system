"""T3.1 — tes unit src/data_loader.py. Semua I/O di ``tmp_path``; ``data/raw/`` dan mapping asli tidak disentuh.

Prinsip penulisan: tiap tes harus gagal HANYA karena mekanisme yang diuji. Mis. tes sha256 mengubah satu sel
tanpa mengubah jumlah baris, dan tes row_count mengubah manifest tanpa mengubah berkas, supaya satu
pemeriksaan tidak menutupi yang lain.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import os
from pathlib import Path

import pytest

from src import data_loader as dl
from src.errors import DataValidationError

pytestmark = pytest.mark.unit

LONG_HEADER = ["tanggal", "tanggal_raw", "komoditas", "wilayah", "tingkat_harga", "satuan",
               "harga_raw", "harga_rp_kg", "sumber", "url_sumber", "tanggal_unduh"]

_spec = importlib.util.spec_from_file_location(
    "verify_raw_manifest", Path(__file__).resolve().parents[2] / "scripts" / "verify_raw_manifest.py")
verify_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify_mod)

LABEL = "Panel Kementan"
PIHPS_LABEL = "PIHPS BI"
PIHPS_LEVEL = "Konsumen (Pasar Tradisional)"


def write_long(path: Path, prices: dict[str, str], *, comm="Beras Medium", region="Sumatera Utara",
               level="Konsumen", unit="Rp/kg", label=LABEL) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(LONG_HEADER)
        for day, price in prices.items():
            writer.writerow([day, day, comm, region, level, unit, price, price, label, "http://x", "2026-12-11"])
    return path


PRICES = {"2024-01-01": "13604", "2024-01-02": "13650", "2024-01-03": ""}


def span(start: int, end: int, price: str = "100") -> dict[str, str]:
    """Harga untuk 2024-01-<start>..<end>; ``price`` membedakan isi (dan sha256) antarberkas."""
    return {f"2024-01-{d:02d}": price for d in range(start, end + 1)}


def provenance(**over: str) -> dict[str, str]:
    base = {"source_name": "kementan_panel", "source_label": LABEL, "source_url": "http://x",
            "commodity": "Beras Medium", "region": "Sumatera Utara", "price_level": "Konsumen",
            "unit": "Rp/kg", "date_start_requested": "2024-01-01", "date_end_requested": "2024-01-03",
            "retrieved_at": "2026-12-11T21:39:29+07:00", "retrieved_by": "test", "method": "manual"}
    base.update(over)
    return base


def pihps(**over: str) -> dict[str, str]:
    return provenance(source_name="pihps_bi", source_label=PIHPS_LABEL, commodity="Cabai Merah Keriting",
                      price_level=PIHPS_LEVEL, **over)


def write_mapping(directory: Path) -> None:
    with (directory / "commodity_mapping.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(["source_name", "commodity_name_source", "price_level_source", "raw_unit", "notes"])
        w.writerow(["kementan_panel", "Beras Medium", "Konsumen", "Rp/kg", ""])
        w.writerow(["kementan_panel", "Cabai Merah Keriting", "Konsumen", "Rp/kg", ""])
        w.writerow(["pihps_bi", "Cabai Merah Keriting", PIHPS_LEVEL, "Rp/kg", ""])
    with (directory / "region_mapping.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(["source_name", "region_name_source", "notes"])
        w.writerow(["kementan_panel", "Sumatera Utara", ""])
        w.writerow(["kementan_panel", "Aceh", ""])
        w.writerow(["pihps_bi", "Sumatera Utara", ""])


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "MANIFEST.csv").write_bytes((",".join(dl.MANIFEST_COLUMNS) + "\r\n").encode())
    write_mapping(tmp_path)                              # mapping_dir bawaan = induk raw_dir
    return raw_dir


@pytest.fixture
def src_dir(tmp_path: Path) -> Path:
    d = tmp_path / "incoming"
    d.mkdir()
    return d


def snapshot(raw_dir: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in raw_dir.iterdir()}


def edit_manifest(raw_dir: Path, name: str, **changes: str) -> None:
    path = raw_dir / "MANIFEST.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["file_name"] == name:
            row.update(changes)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, dl.MANIFEST_COLUMNS, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)


def register_a(raw_dir: Path, src_dir: Path, name: str = "a.csv", prices=None, **prov) -> dl.RawRegistration:
    return dl.register_raw_file(write_long(src_dir / name, prices or PRICES), provenance(**prov), raw_dir=raw_dir)


# ----------------------------------------------------------------------------- detect_raw_format
def test_detect_long(src_dir):
    assert dl.detect_raw_format(write_long(src_dir / "a.csv", PRICES)) == "long"


def test_detect_wide(src_dir):
    p = src_dir / "w.csv"
    p.write_text("tanggal,beras,cabai\n2024-01-01,1,2\n", encoding="utf-8")
    assert dl.detect_raw_format(p) == "wide"


@pytest.mark.parametrize("content", ["foo,bar\n1,2\n", "tanggal\n2024-01-01\n", "", "komoditas,harga\na,1\n"])
def test_detect_unknown_rejected(src_dir, content):
    p = src_dir / "x.csv"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(DataValidationError):
        dl.detect_raw_format(p)


def test_detect_missing_file_rejected(src_dir):
    with pytest.raises(DataValidationError):
        dl.detect_raw_format(src_dir / "nope.csv")


# ----------------------------------------------------------------------------- registrasi pertama
def test_first_registration(raw, src_dir):
    src = write_long(src_dir / "kementan_x.csv", PRICES)
    result = dl.register_raw_file(src, provenance(), raw_dir=raw)
    assert result.status == "registered" and result.related_file is None
    assert result.sha256 == hashlib.sha256(src.read_bytes()).hexdigest()
    assert (raw / "kementan_x.csv").read_bytes() == src.read_bytes()

    (entry,) = dl.load_raw_manifest(raw)
    assert tuple(entry) == dl.MANIFEST_COLUMNS and len(entry) == 22
    assert entry["row_count"] == "3" and entry["valid_obs_count"] == "2"
    assert entry["date_start_actual"] == "2024-01-01" and entry["date_end_actual"] == "2024-01-03"
    assert entry["last_valid_obs_date"] == "2024-01-02"
    assert entry["date_range"] == "2024-01-01..2024-01-03"
    assert entry["file_size_bytes"] == str(src.stat().st_size)
    ok, messages = verify_mod.verify_manifest(raw, raw / "MANIFEST.csv")   # definisi sama dengan skrip V01
    assert ok, messages


def test_registration_in_place_does_not_copy(raw):
    src = write_long(raw / "fetched.csv", PRICES)
    result = dl.register_raw_file(src, provenance(), raw_dir=raw)
    assert result.status == "registered" and [e["file_name"] for e in dl.load_raw_manifest(raw)] == ["fetched.csv"]
    assert verify_mod.verify_manifest(raw, raw / "MANIFEST.csv")[0]


def test_derived_fields_cannot_be_overridden_by_caller(raw, src_dir):
    meta = provenance()
    meta.update({"file_name": "../evil.csv", "sha256": "0" * 64, "row_count": "999"})
    result = dl.register_raw_file(write_long(src_dir / "a.csv", PRICES), meta, raw_dir=raw)
    (entry,) = dl.load_raw_manifest(raw)
    assert result.file_name == "a.csv" and entry["row_count"] == "3" and entry["sha256"] == result.sha256


# ----------------------------------------------------------------------------- idempotensi (M-1)
def test_reregistration_is_idempotent(raw, src_dir):
    src = write_long(src_dir / "a.csv", PRICES)
    dl.register_raw_file(src, provenance(), raw_dir=raw)
    before = snapshot(raw)
    again = dl.register_raw_file(src, provenance(), raw_dir=raw)
    assert again.status == "already_registered"
    assert snapshot(raw) == before


def test_in_place_reregistration_is_idempotent(raw):
    src = write_long(raw / "a.csv", PRICES)
    dl.register_raw_file(src, provenance(), raw_dir=raw)
    before = snapshot(raw)
    assert dl.register_raw_file(src, provenance(), raw_dir=raw).status == "already_registered"
    assert snapshot(raw) == before


def test_reregistration_fails_when_raw_file_missing_and_does_not_restore(raw, src_dir):
    src = write_long(src_dir / "a.csv", PRICES)
    dl.register_raw_file(src, provenance(), raw_dir=raw)
    (raw / "a.csv").unlink()
    before = snapshot(raw)
    with pytest.raises(DataValidationError) as exc:
        dl.register_raw_file(src, provenance(), raw_dir=raw)
    assert exc.value.code == "E-RAW-INTEGRITY"
    assert not (raw / "a.csv").exists()                       # tidak dipulihkan otomatis
    assert snapshot(raw) == before


def test_reregistration_fails_when_raw_file_corrupted_and_does_not_overwrite(raw, src_dir):
    src = write_long(src_dir / "a.csv", PRICES)
    dl.register_raw_file(src, provenance(), raw_dir=raw)
    (raw / "a.csv").write_bytes(src.read_bytes().replace(b"13650", b"13651"))   # ukuran dan baris tetap
    before = snapshot(raw)
    with pytest.raises(DataValidationError) as exc:
        dl.register_raw_file(src, provenance(), raw_dir=raw)
    assert exc.value.code == "E-RAW-INTEGRITY"
    assert snapshot(raw) == before                            # berkas rusak dibiarkan, tidak ditimpa


def test_in_place_file_changed_since_registration_rejected(raw):
    src = write_long(raw / "a.csv", PRICES)
    dl.register_raw_file(src, provenance(), raw_dir=raw)
    src.write_bytes(src.read_bytes().replace(b"13650", b"13651"))
    with pytest.raises(DataValidationError) as exc:
        dl.register_raw_file(src, provenance(), raw_dir=raw)
    assert exc.value.code == "E-RAW-INTEGRITY"


def test_same_content_other_name_rejected(raw, src_dir):
    dl.register_raw_file(write_long(src_dir / "a.csv", PRICES), provenance(), raw_dir=raw)
    before = snapshot(raw)
    with pytest.raises(DataValidationError) as exc:
        dl.register_raw_file(write_long(src_dir / "b.csv", PRICES), provenance(), raw_dir=raw)
    assert exc.value.code == "E-RAW-DUPLICATE"
    assert snapshot(raw) == before


# ----------------------------------------------------------------------------- varian / overlap / terpisah (M-3)
def test_variant_same_range_different_hash(raw, src_dir):
    register_a(raw, src_dir)
    manifest_before = (raw / "MANIFEST.csv").read_bytes()
    changed = write_long(src_dir / "a.csv", {**PRICES, "2024-01-02": "99999"})    # nama sama, isi beda
    result = dl.register_raw_file(changed, provenance(retrieved_at="2026-12-12T08:00:00+07:00"), raw_dir=raw)

    assert result.status == "registered_variant" and result.related_file == "a.csv"
    assert result.file_name == "a__ambil-20261212_080000.csv"
    assert (raw / "a.csv").read_bytes() != changed.read_bytes()                    # berkas lama tidak ditimpa
    assert (raw / result.file_name).read_bytes() == changed.read_bytes()
    assert (raw / "MANIFEST.csv").read_bytes().startswith(manifest_before)         # append-only
    entries = dl.load_raw_manifest(raw)
    assert len(entries) == 2 and "VARIAN" in entries[1]["notes"]
    assert list(dl.unresolved_variants(entries).values()) == [("a.csv", result.file_name)]
    assert verify_mod.verify_manifest(raw, raw / "MANIFEST.csv")[0]


def test_overlapping_range_registered_as_overlap(raw, src_dir):
    register_a(raw, src_dir, "a.csv", span(1, 3, "100"))
    before = (raw / "MANIFEST.csv").read_bytes()
    result = register_a(raw, src_dir, "b.csv", span(3, 5, "200"), retrieved_at="2026-12-12T08:00:00+07:00")
    assert result.status == "registered_overlap" and result.related_file == "a.csv"
    assert result.file_name == "b__ambil-20261212_080000.csv"
    assert (raw / "MANIFEST.csv").read_bytes().startswith(before)
    entries = dl.load_raw_manifest(raw)
    assert "TUMPANG-TINDIH" in entries[1]["notes"] and "a.csv" in entries[1]["notes"]
    assert list(dl.unresolved_variants(entries).values()) == [("a.csv", result.file_name)]
    assert verify_mod.verify_manifest(raw, raw / "MANIFEST.csv")[0]


def test_contained_range_is_overlap(raw, src_dir):
    register_a(raw, src_dir, "a.csv", span(1, 7))
    assert register_a(raw, src_dir, "b.csv", span(3, 4, "7")).status == "registered_overlap"


def test_in_place_overlap_keeps_name(raw):
    write_long(raw / "a.csv", span(1, 3))
    dl.register_raw_file(raw / "a.csv", provenance(), raw_dir=raw)
    write_long(raw / "snap2.csv", span(2, 5, "9"))
    result = dl.register_raw_file(raw / "snap2.csv", provenance(), raw_dir=raw)
    assert result.status == "registered_overlap" and result.file_name == "snap2.csv"


def test_disjoint_and_adjacent_ranges_are_plain_registered(raw, src_dir):
    register_a(raw, src_dir, "a.csv", span(1, 3))
    adjacent = register_a(raw, src_dir, "b.csv", span(4, 6, "5"))               # mulai tepat sehari setelah akhir a
    far = register_a(raw, src_dir, "c.csv", span(20, 22, "6"))
    assert (adjacent.status, far.status) == ("registered", "registered")
    assert dl.unresolved_variants(dl.load_raw_manifest(raw)) == {}


def test_overlap_never_crosses_series_boundaries(raw, src_dir):
    register_a(raw, src_dir, "a.csv", span(1, 3))                               # kementan / Beras Medium
    other_commodity = dl.register_raw_file(
        write_long(src_dir / "c.csv", span(1, 3, "5"), comm="Cabai Merah Keriting"),
        provenance(commodity="Cabai Merah Keriting"), raw_dir=raw)
    other_source = dl.register_raw_file(
        write_long(src_dir / "p.csv", span(1, 3, "6"), comm="Cabai Merah Keriting", level=PIHPS_LEVEL,
                   label=PIHPS_LABEL), pihps(), raw_dir=raw)
    other_region = dl.register_raw_file(
        write_long(src_dir / "r.csv", span(1, 3, "7"), region="Aceh"), provenance(region="Aceh"), raw_dir=raw)
    assert [x.status for x in (other_commodity, other_source, other_region)] == ["registered"] * 3
    assert dl.unresolved_variants(dl.load_raw_manifest(raw)) == {}


def test_chained_overlaps_form_one_group_and_other_series_stay_apart(raw, src_dir):
    register_a(raw, src_dir, "a.csv", span(1, 3, "1"))
    register_a(raw, src_dir, "b.csv", span(3, 5, "2"))                          # beririsan dengan a
    register_a(raw, src_dir, "c.csv", span(5, 7, "3"))                          # beririsan dengan b, tidak dengan a
    dl.register_raw_file(write_long(src_dir / "z.csv", span(1, 3, "4"), comm="Cabai Merah Keriting"),
                         provenance(commodity="Cabai Merah Keriting"), raw_dir=raw)
    groups = dl.unresolved_variants(dl.load_raw_manifest(raw))
    assert len(groups) == 1
    (key, names), = groups.items()
    assert len(names) == 3 and names[0] == "a.csv" and key[-2:] == ("2024-01-01", "2024-01-07")


def test_variant_wins_over_overlap_when_both_present(raw, src_dir):
    register_a(raw, src_dir, "a.csv", span(1, 3, "1"))
    register_a(raw, src_dir, "b.csv", span(3, 5, "2"))
    result = register_a(raw, src_dir, "c.csv", span(3, 5, "9"), retrieved_at="2026-12-12T08:00:00+07:00")
    assert result.status == "registered_variant" and result.related_file == "b__ambil-20261211_213929.csv"
    assert "VARIAN" in dl.load_raw_manifest(raw)[-1]["notes"]


def test_undecided_groups_are_not_silently_loaded_or_merged(raw, src_dir):
    register_a(raw, src_dir, "a.csv", span(1, 3, "1"))
    ov = register_a(raw, src_dir, "b.csv", span(3, 5, "2"), retrieved_at="2026-12-12T08:00:00+07:00")
    free = register_a(raw, src_dir, "z.csv", span(20, 21, "3"))
    for name in ("a.csv", ov.file_name):
        with pytest.raises(DataValidationError) as exc:
            dl.load_raw_dataset(name, raw)
        assert exc.value.code == "E-RAW-VARIANT"
    frame = dl.load_raw_dataset(ov.file_name, raw, allow_undecided_variant=True)
    assert len(frame) == 3 and set(frame["harga_rp_kg"]) == {"2"}              # hanya berkas itu, tanpa gabungan
    assert len(dl.load_raw_dataset(free.file_name, raw)) == 2                  # berkas bebas tetap bisa dimuat


# ----------------------------------------------------------------------------- metadata <-> isi berkas (M-2)
@pytest.mark.parametrize("file_over", [
    {"comm": "Cabai Merah Keriting"}, {"region": "Aceh"}, {"level": "Produsen"}, {"unit": "Rp/ton"},
    {"label": "Sumber Lain"},
])
def test_provenance_must_match_file_content(raw, src_dir, file_over):
    before = snapshot(raw)
    src = write_long(src_dir / "a.csv", PRICES, **file_over)
    with pytest.raises(DataValidationError) as exc:
        dl.register_raw_file(src, provenance(), raw_dir=raw)
    assert exc.value.code == "E-RAW-METADATA"
    assert snapshot(raw) == before


@pytest.mark.parametrize("column,other", [("komoditas", "Cabai Merah Keriting"), ("wilayah", "Aceh"),
                                          ("tingkat_harga", "Produsen"), ("satuan", "Rp/ton"), ("sumber", "Lain")])
def test_file_mixing_identities_rejected(raw, src_dir, column, other):
    src = write_long(src_dir / "a.csv", PRICES)
    with src.open("r", encoding="utf-8", newline="") as h:
        rows = list(csv.reader(h))
    rows[-1][LONG_HEADER.index(column)] = other                                # satu baris beda identitas
    with src.open("w", encoding="utf-8", newline="") as h:
        csv.writer(h).writerows(rows)
    before = snapshot(raw)
    with pytest.raises(DataValidationError) as exc:
        dl.register_raw_file(src, provenance(), raw_dir=raw)
    assert exc.value.code == "E-RAW-METADATA" and "mencampur" in str(exc.value)
    assert snapshot(raw) == before


@pytest.mark.parametrize("prov_over,file_over", [
    ({"source_name": "sumber_tak_dikenal"}, {}),
    ({"commodity": "Telur Ayam Ras"}, {"comm": "Telur Ayam Ras"}),             # tidak ada di mapping
    ({"region": "Papua"}, {"region": "Papua"}),
    ({"unit": "Rp/ton"}, {"unit": "Rp/ton"}),
    ({"price_level": PIHPS_LEVEL}, {"level": PIHPS_LEVEL}),                    # tingkat harga PIHPS untuk Kementan
    ({"source_name": "pihps_bi", "price_level": PIHPS_LEVEL}, {"level": PIHPS_LEVEL}),   # Beras tidak ada di PIHPS
])
def test_metadata_must_exist_in_mapping(raw, src_dir, prov_over, file_over):
    before = snapshot(raw)
    src = write_long(src_dir / "a.csv", PRICES, **file_over)
    with pytest.raises(DataValidationError) as exc:
        dl.register_raw_file(src, provenance(**prov_over), raw_dir=raw)
    assert exc.value.code == "E-RAW-MAPPING"
    assert snapshot(raw) == before


def test_missing_mapping_file_refuses_registration(raw, src_dir):
    (raw.parent / "region_mapping.csv").unlink()
    with pytest.raises(DataValidationError) as exc:
        register_a(raw, src_dir)
    assert exc.value.code == "E-RAW-MAPPING"
    assert not (raw / "a.csv").exists()


def test_mapping_dir_can_be_given_explicitly(raw, src_dir, tmp_path):
    other = tmp_path / "maps"
    other.mkdir()
    write_mapping(other)
    (raw.parent / "commodity_mapping.csv").unlink()                            # bawaan tak bisa dipakai lagi
    result = dl.register_raw_file(write_long(src_dir / "a.csv", PRICES), provenance(), raw_dir=raw, mapping_dir=other)
    assert result.status == "registered"


# ----------------------------------------------------------------------------- bentrok nama / kegagalan
def test_name_conflict_rejected_without_overwrite(raw, src_dir):
    register_a(raw, src_dir)
    before = snapshot(raw)
    other_period = write_long(src_dir / "a.csv", span(20, 21))                  # rentang terpisah, nama sama
    with pytest.raises(DataValidationError) as exc:
        dl.register_raw_file(other_period, provenance(), raw_dir=raw)
    assert exc.value.code == "E-RAW-NAME-CONFLICT"
    assert snapshot(raw) == before


def test_orphan_file_on_disk_blocks_name(raw, src_dir):
    (raw / "a.csv").write_text("orphan", encoding="utf-8")
    with pytest.raises(DataValidationError):
        register_a(raw, src_dir)
    assert (raw / "a.csv").read_text(encoding="utf-8") == "orphan"


def test_orphan_with_variant_name_is_not_deleted_or_overwritten(raw, src_dir):
    register_a(raw, src_dir)
    orphan = raw / "a__ambil-20261212_080000.csv"
    orphan.write_text("orphan", encoding="utf-8")
    changed = write_long(src_dir / "a.csv", {**PRICES, "2024-01-02": "99999"})
    before = snapshot(raw)
    with pytest.raises(DataValidationError) as exc:
        dl.register_raw_file(changed, provenance(retrieved_at="2026-12-12T08:00:00+07:00"), raw_dir=raw)
    assert exc.value.code == "E-RAW-NAME-CONFLICT"
    assert snapshot(raw) == before


def test_copy_exclusive_refuses_existing_destination_without_deleting(tmp_path):
    src, dest = tmp_path / "s.csv", tmp_path / "d.csv"
    src.write_bytes(b"baru")
    dest.write_bytes(b"lama")
    with pytest.raises(DataValidationError) as exc:
        dl._copy_exclusive(src, dest)                  # langsung, tanpa pre-check register: membuktikan mode "xb"
    assert exc.value.code == "E-RAW-NAME-CONFLICT" and dest.read_bytes() == b"lama"


def test_copy_cleanup_never_deletes_a_file_it_did_not_create(tmp_path, monkeypatch):
    src, dest = tmp_path / "s.csv", tmp_path / "d.csv"
    src.write_bytes(b"baru")
    dest.write_bytes(b"lama")
    real_open = Path.open

    def deny_exclusive(self, mode="r", *a, **k):
        if self == dest and mode == "xb":
            raise PermissionError("terkunci")           # bukan FileExistsError
        return real_open(self, mode, *a, **k)

    monkeypatch.setattr(Path, "open", deny_exclusive)
    with pytest.raises(PermissionError):
        dl._copy_exclusive(src, dest)
    assert dest.read_bytes() == b"lama"                # kode lama menghapus berkas ini


def test_copy_failure_midway_removes_only_the_new_copy(raw, src_dir, monkeypatch):
    src = write_long(src_dir / "a.csv", PRICES)
    before = snapshot(raw)
    real_open, calls = Path.open, {"n": 0}

    def fail_second_read(self, mode="r", *a, **k):
        if self == src and mode == "rb":
            calls["n"] += 1
            if calls["n"] == 2:                         # 1 = hash sumber, 2 = pembacaan untuk penyalinan
                raise OSError("baca gagal")
        return real_open(self, mode, *a, **k)

    monkeypatch.setattr(Path, "open", fail_second_read)
    with pytest.raises(OSError):
        dl.register_raw_file(src, provenance(), raw_dir=raw)
    assert snapshot(raw) == before and calls["n"] == 2


def test_copy_hash_mismatch_removes_copy_and_keeps_manifest(raw, src_dir, monkeypatch):
    src = write_long(src_dir / "a.csv", PRICES)
    before = snapshot(raw)
    real_sha, calls = dl._sha256, {"n": 0}

    def bad_second_hash(path):
        calls["n"] += 1
        return real_sha(path) if calls["n"] == 1 else "0" * 64       # panggilan ke-2 = hash salinan

    monkeypatch.setattr(dl, "_sha256", bad_second_hash)
    with pytest.raises(DataValidationError) as exc:
        dl.register_raw_file(src, provenance(), raw_dir=raw)
    assert exc.value.code == "E-RAW-INTEGRITY" and "tidak identik" in str(exc.value)
    assert snapshot(raw) == before


def test_manifest_intact_when_registration_fails(raw, src_dir, monkeypatch):
    register_a(raw, src_dir)
    before = snapshot(raw)

    def boom(*args, **kwargs):
        raise OSError("disk penuh")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        register_a(raw, src_dir, "b.csv", span(20, 21))
    assert snapshot(raw) == before                       # manifest utuh, salinan baru dibuang, tidak ada .tmp


def test_stale_tmp_blocks_instead_of_being_overwritten(raw, src_dir):
    (raw / "MANIFEST.csv.tmp").write_text("sisa", encoding="utf-8")
    with pytest.raises(FileExistsError):
        register_a(raw, src_dir)
    assert not (raw / "a.csv").exists()
    assert (raw / "MANIFEST.csv.tmp").read_text(encoding="utf-8") == "sisa"


def test_wide_registration_unsupported_and_writes_nothing(raw, src_dir):
    p = src_dir / "w.csv"
    p.write_text("tanggal,beras,cabai\n2024-01-01,1,2\n", encoding="utf-8")
    before = snapshot(raw)
    with pytest.raises(DataValidationError):
        dl.register_raw_file(p, provenance(), raw_dir=raw)
    assert snapshot(raw) == before


@pytest.mark.parametrize("over", [{"method": "ftp"}, {"commodity": ""}, {"retrieved_at": "kemarin"},
                                  {"date_start_requested": "01/01/2024"}])
def test_invalid_metadata_rejected(raw, src_dir, over):
    before = snapshot(raw)
    with pytest.raises(DataValidationError):
        dl.register_raw_file(write_long(src_dir / "a.csv", PRICES), provenance(**over), raw_dir=raw)
    assert snapshot(raw) == before


def test_missing_metadata_key_rejected(raw, src_dir):
    meta = provenance()
    del meta["source_name"]
    with pytest.raises(DataValidationError):
        dl.register_raw_file(write_long(src_dir / "a.csv", PRICES), meta, raw_dir=raw)


# ----------------------------------------------------------------------------- pelestarian CRLF / LF
@pytest.mark.parametrize("eol", ["\r\n", "\n"])
def test_manifest_line_endings_preserved(raw, src_dir, eol):
    (raw / "MANIFEST.csv").write_bytes((",".join(dl.MANIFEST_COLUMNS) + eol).encode())
    register_a(raw, src_dir, "a.csv", span(1, 3))
    first = (raw / "MANIFEST.csv").read_bytes()
    register_a(raw, src_dir, "b.csv", span(20, 22, "5"))
    second = (raw / "MANIFEST.csv").read_bytes()
    assert second.startswith(first)
    if eol == "\r\n":
        assert second.count(b"\n") == second.count(b"\r\n") == 3             # tidak ada LF telanjang
    else:
        assert b"\r" not in second and second.count(b"\n") == 3
    assert len(dl.load_raw_manifest(raw)) == 2


def test_manifest_without_trailing_newline_gets_row_on_new_line(raw, src_dir):
    register_a(raw, src_dir, "a.csv", span(1, 3))
    path = raw / "MANIFEST.csv"
    path.write_bytes(path.read_bytes().rstrip(b"\r\n"))
    stripped = path.read_bytes()
    register_a(raw, src_dir, "b.csv", span(20, 22, "5"))
    assert path.read_bytes().startswith(stripped)
    assert [e["file_name"] for e in dl.load_raw_manifest(raw)] == ["a.csv", "b.csv"]


# ----------------------------------------------------------------------------- pembacaan dan integritas
def test_load_raw_dataset_returns_text_frame(raw, src_dir):
    register_a(raw, src_dir)
    frame = dl.load_raw_dataset("a.csv", raw)
    assert len(frame) == 3 and list(frame.columns) == LONG_HEADER
    assert frame["harga_rp_kg"].tolist() == ["13604", "13650", ""]              # kosong tetap '', bukan NaN


def test_sha256_detects_single_cell_change_with_same_row_count(raw, src_dir):
    register_a(raw, src_dir)
    path = raw / "a.csv"
    path.write_bytes(path.read_bytes().replace(b"13650", b"13651"))            # satu harga, ukuran sama
    with path.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 3                           # row_count tidak berubah
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_dataset("a.csv", raw)
    assert exc.value.code == "E-RAW-INTEGRITY" and "sha256" in str(exc.value)


@pytest.mark.parametrize("wrong", ["2", "4", "99"])
def test_manifest_row_count_mismatch_detected_when_file_is_intact(raw, src_dir, wrong):
    register_a(raw, src_dir)
    edit_manifest(raw, "a.csv", row_count=wrong)                                # berkas utuh: sha256 lolos
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_dataset("a.csv", raw)
    assert exc.value.code in ("E-RAW-INTEGRITY", "E-RAW-MANIFEST")
    assert "sha256" not in str(exc.value) and ("row_count" in str(exc.value))


def test_load_unregistered_or_missing_rejected(raw, src_dir):
    write_long(raw / "loose.csv", PRICES)
    with pytest.raises(DataValidationError):
        dl.load_raw_dataset("loose.csv", raw)                                  # ada di disk, tidak di manifest
    register_a(raw, src_dir)
    (raw / "a.csv").unlink()
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_dataset("a.csv", raw)
    assert exc.value.code == "E-RAW-INTEGRITY"


def test_load_unparseable_file_raises_typed_error(raw, src_dir):
    register_a(raw, src_dir)
    path = raw / "a.csv"
    bad = b"\xff\xfe\x00bukan-utf8\n"                                           # sha256 dicocokkan agar lolos cek hash
    sha = hashlib.sha256(bad).hexdigest()
    path.write_bytes(bad)
    edit_manifest(raw, "a.csv", sha256=sha)
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_dataset("a.csv", raw)
    assert exc.value.code in ("E-RAW-FORMAT", "E-RAW-MANIFEST")


# ----------------------------------------------------------------------------- manifest tidak valid (m-1)
def test_manifest_missing_rejected(tmp_path):
    with pytest.raises(DataValidationError):
        dl.load_raw_manifest(tmp_path)


def test_manifest_changed_schema_rejected(raw):
    (raw / "MANIFEST.csv").write_text("file_name,sha256\r\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        dl.load_raw_manifest(raw)


def test_manifest_duplicate_names_rejected(raw, src_dir):
    register_a(raw, src_dir)
    path = raw / "MANIFEST.csv"
    lines = path.read_bytes().split(b"\r\n")
    path.write_bytes(b"\r\n".join(lines[:2] + [lines[1]] + lines[2:]))          # baris valid yang sama dua kali
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_manifest(raw)
    assert exc.value.code == "E-RAW-MANIFEST" and "ganda" in str(exc.value)


@pytest.mark.parametrize("changes", [
    {"sha256": "xyz"}, {"sha256": "a" * 63}, {"row_count": "-1"}, {"row_count": "abc"}, {"row_count": "3.5"},
    {"file_size_bytes": ""}, {"valid_obs_count": "99"}, {"date_start_actual": "01/01/2024"},
    {"date_start_actual": "2024-02-01"}, {"date_range": "x..y"}, {"method": "ftp"}, {"retrieved_at": "kemarin"},
    {"commodity": ""}, {"source_name": " "},
])
def test_manifest_invalid_values_raise_typed_error(raw, src_dir, changes):
    register_a(raw, src_dir)
    edit_manifest(raw, "a.csv", **changes)
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_manifest(raw)
    assert exc.value.code == "E-RAW-MANIFEST"
    with pytest.raises(DataValidationError):                                    # bukan AttributeError/ValueError
        dl.load_raw_dataset("a.csv", raw)


def test_manifest_short_row_rejected(raw, src_dir):
    register_a(raw, src_dir)
    with (raw / "MANIFEST.csv").open("a", newline="", encoding="utf-8") as handle:
        handle.write("short.csv,x\r\n")
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_manifest(raw)
    assert exc.value.code == "E-RAW-MANIFEST"
    with pytest.raises(DataValidationError):
        dl.load_raw_dataset("a.csv", raw)


def test_manifest_row_with_extra_column_rejected_even_if_all_else_valid(raw, src_dir):
    register_a(raw, src_dir)
    path = raw / "MANIFEST.csv"
    header, row, _ = path.read_bytes().split(b"\r\n")
    path.write_bytes(header + b"\r\n" + row + b",kolom-liar\r\n")             # 22 kolom valid + 1 berlebih
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_manifest(raw)
    assert exc.value.code == "E-RAW-MANIFEST" and "berlebih" in str(exc.value)
    with pytest.raises(DataValidationError):
        dl.load_raw_dataset("a.csv", raw)


def test_manifest_empty_notes_allowed(raw, src_dir):
    register_a(raw, src_dir)
    edit_manifest(raw, "a.csv", notes="")
    assert dl.load_raw_manifest(raw)[0]["notes"] == ""


# ----------------------------------------------------------------------------- path traversal (m-2)
@pytest.mark.parametrize("name", ["../outside.csv", "..\\outside.csv", "sub/a.csv", "sub\\a.csv", "C:/x.csv",
                                  "/etc/x.csv", "..", ".", "", " a.csv", "a.csv "])
def test_load_rejects_unsafe_file_names(raw, src_dir, name):
    register_a(raw, src_dir)
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_dataset(name, raw)
    assert exc.value.code == "E-RAW-PATH"


def test_manifest_entry_with_traversal_rejected_and_outside_file_never_read(raw, src_dir):
    register_a(raw, src_dir)
    outside = write_long(raw.parent / "outside.csv", PRICES)
    edit_manifest(raw, "a.csv", file_name="../outside.csv", sha256=hashlib.sha256(outside.read_bytes()).hexdigest())
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_manifest(raw)
    assert exc.value.code == "E-RAW-PATH"
    with pytest.raises(DataValidationError):
        dl.load_raw_dataset("../outside.csv", raw)


def test_resolved_path_must_stay_inside_raw_dir(raw, src_dir, tmp_path, monkeypatch):
    """Simulasi symlink keluar: ``resolve()`` berkas terdaftar menunjuk ke luar ``raw_dir`` (symlink asli butuh hak
    istimewa di Windows, jadi dipalsukan di sini); sha256 isi luar sengaja identik agar hanya batas path yang menolak."""
    register_a(raw, src_dir)
    outside = tmp_path / "outside.csv"
    outside.write_bytes((raw / "a.csv").read_bytes())
    real_resolve, target = Path.resolve, raw / "a.csv"

    def fake_resolve(self, *a, **k):
        resolved = real_resolve(self, *a, **k)
        return real_resolve(outside) if resolved == real_resolve(target) else resolved

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(DataValidationError) as exc:
        dl.load_raw_dataset("a.csv", raw)
    assert exc.value.code == "E-RAW-PATH"
