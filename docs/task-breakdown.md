# Task Breakdown — Food Price Prediction System

> **Status:** v0.2.32 (direkonsiliasi terhadap kondisi aktual pada 2026-12-15: T2.1 fixture sintetis, T2.2 feature engineering, dan T2.3 tes anti-leakage fitur selesai; implementasi dan tes T2.4 tersedia, dengan verifikasi larangan parameter formal menunggu T2.11/T16; fase P1 `T1.1`–`T1.6` selesai; `T1.7` Gerbang 0 berstatus **`SIAP EDA DENGAN PEMBATASAN`** via persetujuan terbatas pemilik proyek `APPROVED BY PROJECT OWNER` sementara lisensi formal & sinkronisasi Kementan–Bapanas tetap `NOT VERIFIED`; **`T3.10` (EDA & pemeriksaan manual `docs/eda-plan.md`) selesai**; `T3.1`–`T3.12` selesai; OD-02, OD-05, OD-08, dan kriteria V14 ditetapkan; ketiga seri lulus Gerbang 1 untuk penggunaan pemodelan lokal akademik).
> **Dokumen induk:** `project-overview.md`
> **Dokumen acuan:** `requirements.md`, `data-specification.md` (v0.2.5), `ml-specification.md` (v0.2.3), `architecture.md` (v0.2), `ui-ux-specification.md` (v0.1), `implementation-plan.md` (v0.2), `eda-plan.md` (v0.2)
> **Tanggal penyusunan:** 11 Desember 2026
> **Fungsi dokumen:** Daftar pekerjaan utama untuk pengembang atau AI Agent. Dokumen ini **tidak mengubah** spesifikasi; ia memecah `implementation-plan.md` (T0–T9) menjadi task kecil yang dapat dieksekusi dan dilacak. Jika terjadi konflik, dokumen spesifikasi menang dan konflik dicatat di `data/DECISIONS.md`.

---

## 0. Cara Memakai Dokumen Ini

### 0.1 Konvensi

| Elemen | Aturan |
|---|---|
| ID task | `T{fase}.{no}` (mis. `T2.5`). Fase P0–P9 setara Tahap T0–T9 di `implementation-plan.md` |
| ID epic | `E{fase}.{no}` |
| Checklist | `- [ ]` belum, `- [x]` selesai. **Centang hanya dengan bukti** (keluaran tes, berkas, entri DECISIONS) |
| Estimasi | Jam kerja satu pengembang/AI Agent penuh waktu (1 hari = 8 jam). Estimasi bersifat usulan dan divalidasi ulang setelah Gerbang 0 |
| Paralel | `Ya` = dapat berjalan bersamaan dengan task lain yang dependensinya terpenuhi; `Tidak` = harus berurutan |
| Gerbang | Task bertanda **[GERBANG]** adalah titik berhenti; fase berikutnya tidak boleh dimulai bila gagal |
| Keputusan | `[KONFIRMASI KK-xx]` = keputusan yang belum ditetapkan dokumen mana pun; manusia memutuskan (Bagian 12) |

### 0.2 Definisi prioritas

| Prioritas | Arti |
|---|---|
| **Critical** | Berada di jalur kritis atau merupakan gerbang; keterlambatan menggeser seluruh proyek |
| **High** | Wajib untuk sasaran minimum (kebutuhan **HARUS**), tidak di jalur kritis |
| **Medium** | Kebutuhan **SEBAIKNYA**; boleh dikesampingkan dengan alasan tertulis di `DECISIONS.md` |
| **Low** | **BOLEH DIPANGKAS**; dibuang pertama bila waktu menipis |

### 0.3 Aturan kerja AI Agent (berlaku untuk semua task)

1. Baca bagian spesifikasi yang dirujuk task sebelum mengerjakan.
2. **Jangan mengarang hasil.** Tidak ada angka metrik, klaim "model X terbaik", atau status "selesai" tanpa keluaran kode yang benar-benar dijalankan.
3. **Hormati gerbang.** Bila gagal: berhenti, laporkan, jangan memakai data bulanan sebagai pengganti.
4. **Berhenti dan tanya manusia** bila: sumber data tak dapat diakses dari lingkungan kerja; ketentuan sumber melarang pengambilan otomatis; hasil tampak "terlalu bagus" (ml-spec §10.2); spesifikasi saling bertentangan atau ambigu terhadap data aktual.
5. Catat keputusan non-trivial di `data/DECISIONS.md` (format data-spec §12) dan perubahan model/data di `CHANGELOG.md` **pada saat task dikerjakan**, bukan di akhir proyek.
6. Jangan menambah teknologi/fitur di luar dokumen proyek. Ambang hanya dibaca lewat `Config`, tidak ditulis di kode.
7. Setiap task ditutup dengan: tes task lulus, deliverable ada, DoD dicentang berdasarkan bukti.

---

## 1. Ringkasan

### 1.1 Fase, usaha, dan gerbang

| Fase | Nama | Usaha (jam) | Hari-orang | Jendela (hari kerja) | Gerbang keluar |
|---|---|---|---|---|---|
| P0 | Fondasi repositori | 4 | 0,5 | H1 | Tes kosong berjalan; smoke test Gradio |
| P1 | Verifikasi sumber data | 12 | 1,5 | H1–H2 | **Gerbang 0** |
| P2 | Inti murni + tes anti-leakage | 20 | 2,5 | H2–H5 (diselingi P1) | **Gerbang 3** |
| P3 | Ingest, preprocessing, kualitas | 20 | 2,5 | H5–H7 | **Gerbang 1** |
| P4 | Fitur data nyata + split | 4 | 0,5 | H7 | **Gerbang 2** |
| P5 | Pelatihan, evaluasi, seleksi, kunci | 24 | 3,0 | H8–H10 | **Gerbang 4** |
| P6 | Uji akhir + artefak joblib | 8 | 1,0 | H11 | Muat ulang identik |
| P7 | Backend inferensi | 12 | 1,5 | H9–H12 | TA-xx lulus |
| P8 | Aplikasi Gradio + visualisasi | 12 | 1,5 | H12–H13 | UX-AC lulus |
| P9 | Integrasi + finalisasi | 12 | 1,5 | H14–H15 | Definition of Done |
| | **Total** | **128** | **16** | **±15 hari kerja** (dengan tumpang tindih) | |

Tidak ada penyangga eksplisit; penyangganya adalah task berprioritas **Low** (≈ 3–4 jam jika dipangkas semua).

### 1.2 Jalur kritis dan jalur paralel

```text
JALUR KRITIS:  P0 → P1 (G0) → P3 (G1) → P4 (G2) → P5 (G4) → P6 → P9

JALUR PARALEL:
  Lajur A (data)    : P1 → P3 → P4
  Lajur B (inti)    : P2 (sintetis; berjalan selama P1 menunggu akses/unduhan)   ── bertemu di P4
  Lajur C (artefak) : T6.3–T6.4 (save/load bundle) dapat dimulai sejak Gerbang 3, paralel dengan P5
  Lajur D (inferensi): P7 memakai fixture; paralel dengan P5–P6
  P8 mulai setelah P7 (bergantung `PredictionResponse` dan `service`); P9 menunggu P6 dan P8
```

### 1.3 Titik tinjauan manusia

| Kapan | Apa yang ditinjau |
|---|---|
| Akhir H2 | Hasil P1: Go / Persempit / Revisi frekuensi (KK-02) |
| H7 | Gerbang 1 dan 2; proyeksi baris layak latih (T3.7) |
| H10 | Gerbang 4, **sebelum** uji akhir dibuka |
| H15 | Definition of Done |

---

## 2. Cakupan Jaminan Kualitas Lintas Fase

| Fase | Task validasi/testing utama |
|---|---|
| P0 | T0.5 |
| P1 | T1.7 (Gerbang 0) |
| P2 | T2.3, T2.6, T2.8, T2.11, T2.12, T2.13 (Gerbang 3: T01–T11, T14–T16, TA-01, TA-02) |
| P3 | T3.9, T3.10, T3.12 (Gerbang 1) |
| P4 | T4.3, T4.4 (Gerbang 2) |
| P5 | T5.1 (uji kewarasan alat ukur), T5.4 (alarm), T5.11, T5.12 (Gerbang 4) |
| P6 | T6.7 (T12, T13, TA-09, TA-11, K13), T6.8 |
| P7 | T7.6, T7.7, T7.8 (TA-01–TA-12) |
| P8 | T8.7, T8.8, T8.9 (UX-AC-01–38) |
| P9 | T9.1, T9.2 (TA-13), T9.4 (UX-AC-39), T9.8, T9.9 |

---

# FASE P0 — Fondasi Repositori

**Tujuan:** kerangka kerja yang membuat pelanggaran spesifikasi sulit terjadi. **Rujukan:** architecture §2, §4.2, §11; NFR-MNT-001/002; NFR-REP-003. **Usaha:** 4 jam.

## E0 — Fondasi

### T0.1 — Struktur repositori, lingkungan, dan dokumen kerangka
- [x] **T0.1** | **Prioritas:** Critical | **Estimasi:** 1,0 jam | **Dependensi:** — | **Paralel:** Tidak (awal proyek)
- **Tujuan:** Menyediakan struktur direktori dan lingkungan terisolasi yang dapat direproduksi.
- **Langkah:**
  1. Buat direktori yang belum ada sesuai `architecture.md` §2 (`config/`, `data/processed/`, `data/reports/eda/{figures,metrics}/`, `models/`, `reports/figures/`, `logs/`, `src/`, `tests/{unit,integration,fixtures}/`, `notebooks/`). Catatan: `data/raw/` (`MANIFEST.csv`), `data/DECISIONS.md`, `data/data_spec_config.yaml`, `scripts/`, dan `docs/` sudah tersedia. Modul `src/*.py` dibuat saat dibutuhkan, bukan semuanya di muka.
  2. Buat `venv`; pasang pandas, numpy, scikit-learn, joblib, gradio, matplotlib, PyYAML, pytest (tanpa pustaka lain; `openpyxl` hanya bila nanti terbukti perlu).
  3. Pin versi persis ke `requirements.txt`; catat versi Python/pustaka di README.
  4. Buat kerangka `README.md`, `CHANGELOG.md`, `data/DECISIONS.md`, `.gitignore` (`logs/`, serta `data/raw`, `data/processed`, `models/` sesuai keputusan OA-06), `pytest.ini` dengan penanda `leakage`, `unit`, `integration`, `architecture`.
  5. Pindahkan dokumen spesifikasi ke `docs/` (OA-07, usulan) dan catat di `DECISIONS.md`.
- **Target:** `requirements.txt`, `README.md`, `CHANGELOG.md`, `data/DECISIONS.md`, `pytest.ini`, `.gitignore`, struktur direktori
- **Output:** Repositori kerangka yang dapat dipasang ulang dari nol.
- **DoD:**
  - [x] `pip install -r requirements.txt` berhasil di `venv` baru
  - [x] `pytest` berjalan (nol tes diperbolehkan) dan penanda terdaftar
  - [x] Versi Python dan pustaka tercatat **[KONFIRMASI KK-01]** (diputuskan: Python 3.12, Gradio 6.33.0; `data/DECISIONS.md` §6)
  - [x] Batasan tata kelola OML-08 terjaga: `.gitignore` mengecualikan `data/raw`, `data/processed`, `models/` (`*.joblib`); `DECISIONS.md` mencatat bahwa persetujuan eksperimen akademik lokal bukan kelulusan Gerbang 0 formal dan tidak mengizinkan publikasi/redistribusi; Gerbang 1 tetap wajib `PASS` per komoditas (T3.12)

### T0.2 — `config.py` dan tiga berkas konfigurasi
- [x] **T0.2** | **Prioritas:** Critical | **Estimasi:** 1,0 jam | **Dependensi:** T0.1 | **Paralel:** Ya (dengan T0.3, T0.4)
- **Tujuan:** Memusatkan seluruh ambang agar tidak tersebar di kode (AP-07).
- **Langkah:**
  1. Salin nilai [USULAN] apa adanya ke `data/data_spec_config.yaml` (data-spec §11), `config/ml_config.yaml` (ml-spec §13), `config/app_config.yaml` (architecture §11).
  2. Implementasikan `load_config() -> Config` immutable dengan validasi kunci dan rentang nilai.
  3. Implementasikan `Config.hash()` (hash ketiga berkas efektif).
- **Target:** `src/config.py`, `data/data_spec_config.yaml`, `config/ml_config.yaml`, `config/app_config.yaml`
- **Output:** Objek `Config` tervalidasi dan hash yang stabil.
- **DoD:**
  - [x] Konfigurasi tak valid (kunci hilang / nilai di luar rentang) memunculkan `ConfigError` yang jelas
  - [x] `Config.hash()` identik antar pemanggilan, berubah bila satu ambang diubah (tes unit)
  - [x] Tidak ada ambang yang ditulis tetap di kode

### T0.3 — `errors.py` dan `schemas.py`
- [x] **T0.3** | **Prioritas:** Critical | **Estimasi:** 1,0 jam | **Dependensi:** T0.1 | **Paralel:** Ya (dengan T0.2, T0.4)
- **Tujuan:** Hierarki eksepsi bertipe dan tipe data lintas modul.
- **Langkah:**
  1. `errors.py`: `FoodPriceError` (membawa `code`, `user_message`, `hint`, `log_detail`), cabang `OfflineError` dan `PredictionRefused`, seluruh kelas dan kode pada architecture §10.2 dan §10.3 (E-SEL-001 … E-UNEXPECTED; W-*), teks pesan ditempatkan di satu tempat.
  2. `schemas.py`: dataclass frozen `ForecastSpec`, `ForecastResult`, `ModelBundle` (dengan `to_spec()`), `PredictionResponse`, `PredictionOutcome`, `ErrorInfo`, `Warning`.
- **Target:** `src/errors.py`, `src/schemas.py`
- **Output:** Kontrak tipe yang dipakai semua modul.
- **DoD:**
  - [x] Setiap kode galat F-13 memiliki kelas, kode, dan pesan non-teknis (apa yang salah + apa yang dapat dilakukan)
  - [x] Pesan tidak memuat `/`, `\`, `Traceback`, atau `.py`
  - [x] `ForecastSpec` memiliki field sesuai architecture §4.3 dan ml-spec v0.2.1 §6.2, termasuk `train_price_min`/`train_price_max` (bukan `train_target_*`)
  - [x] Invarian `ForecastSpec`: `train_price_min/max` keduanya `None` atau keduanya ada dengan `0 < min ≤ max`; `ModelBundle.to_spec()` memetakan `metadata["train_price_min"/"train_price_max"]`

### T0.4 — Smoke test Gradio
- [x] **T0.4** | **Prioritas:** High | **Estimasi:** 0,75 jam | **Dependensi:** T0.1 | **Paralel:** Ya
- **Tujuan:** Memverifikasi lebih awal parameter Gradio yang diasumsikan UI spec §4 pada versi yang dipin.
- **Langkah:**
  1. Buat halaman sementara berisi `Dropdown`, `Button`, `Markdown` (dengan `<div>` HTML), `Dataframe(interactive=False)`, `Plot` (Matplotlib `Figure` OO), `Accordion`.
  2. Uji: `trigger_mode="once"`, `visible`/`interactive` pada tombol, HTML dalam Markdown, `Plot` menerima `Figure`.
  3. Catat parameter yang tidak tersedia beserta pengganti setara di `DECISIONS.md`; **buang** berkas smoke test.
- **Target:** berkas sementara (dibuang), `data/DECISIONS.md`
- **Output:** Daftar parameter Gradio yang terverifikasi dan pengganti.
- **DoD:**
  - [x] Setiap parameter yang diasumsikan UI spec §4 berstatus "tersedia" atau "diganti dengan X"
  - [x] Berkas smoke test tidak tertinggal di repo

### T0.5 — Validasi fase P0
- [x] **T0.5** | **Prioritas:** High | **Estimasi:** 0,25 jam | **Dependensi:** T0.2, T0.3, T0.4 | **Paralel:** Tidak
- **Tujuan:** Menutup fase dengan bukti.
- **Langkah:** Jalankan `pytest`; jalankan `Config.hash()` dua kali; periksa `requirements.txt` terpin; perbarui `CHANGELOG.md`.
- **Target:** `CHANGELOG.md`
- **Output:** Fase P0 ditutup.
- **DoD:**
  - [x] Checklist keluar fase P0 (implementation-plan §4) terpenuhi dengan bukti

---

# FASE P1 — Verifikasi Sumber Data (Gerbang 0)

**Tujuan:** memastikan data harian historis benar-benar dapat diperoleh dan digunakan sebelum investasi besar. **Risiko terbesar proyek (ASM-001, CON-014).** **Time-box: 2 hari.** **Rujukan:** data-spec §2, §3, §13; requirements OD-01–OD-04. **Usaha:** 12 jam.

## E1 — Verifikasi sumber dan Gerbang 0

### T1.1 — Periksa Panel Harga Bapanas & Kandidat Kementan
- [x] **T1.1** | **Prioritas:** Critical | **Estimasi:** 3,5 jam | **Dependensi:** T0.1 | **Paralel:** Ya (dengan T1.2, dan dengan seluruh P2)
- **Tujuan:** Mengetahui fakta berstatus [VERIFIKASI] tentang sumber utama.
- **Langkah:**
  1. Periksa ada/tidaknya ekspor CSV/XLSX atau endpoint yang dipakai halaman; batas rentang tanggal per permintaan; kedalaman arsip (target ≥ 365 hari harian, ideal ≥ 12 bulan).
  2. Catat pilihan tingkat harga, daftar nama komoditas dan wilayah sesuai nomenklatur sumber (varian cabai merah, definisi beras medium, satuan telur).
  3. Tuliskan temuan di `DECISIONS.md` dan `data-sources.md` tanpa berasumsi; butir yang belum terverifikasi (sinkronisasi resmi Kementan ↔ Bapanas) ditandai `PENDING`.
- **Target:** `data/DECISIONS.md`, `docs/data-sources.md`
- **Output:** Catatan temuan sumber (akses, kedalaman, nomenklatur, format).
- **DoD:**
  - [x] Setiap butir [VERIFIKASI] Bapanas & Kementan di `data-spec` §2.1 berstatus terkonfirmasi, gagal (reCAPTCHA/API 401), atau `PENDING` dengan bukti

### T1.2 — Ketentuan penggunaan dan `robots.txt`
- [x] **T1.2** | **Prioritas:** Critical | **Estimasi:** 1,0 jam | **Dependensi:** T0.1 | **Paralel:** Ya (dengan T1.1)
- **Tujuan:** Menentukan apakah pengambilan otomatis diizinkan (data-spec §2.2 langkah 2) dan hak pakai/atribusi (NFR-SEC-005).
- **Langkah:** Periksa syarat penggunaan/lisensi dan `robots.txt` Kementan & PIHPS BI secara terpisah; catat ketentuan lisensi (tidak ditemukan Terms of Use/lisensi tertulis -> **PENDING** izin redistribusi) dan teks atribusi.
- **Target:** `data/DECISIONS.md`, `docs/data-sources.md`
- **Output:** Dokumentasi `robots.txt`, keterbatasan akses, dan teks atribusi sumber.
- **DoD:**
  - [x] Metode akses (`scrape` HTML publik Kementan / `api` JSON publik PIHPS BI) dan hasil cek `robots.txt` tercatat dengan alasan
  - [x] Teks atribusi sumber tercatat dan ketiadaan lisensi tertulis ditandai jujur sebagai `PENDING`

### T1.3 — Sampel & akuisisi data mentah awal + manifest
- [x] **T1.3** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T1.1, T1.2 | **Paralel:** Tidak
- **Tujuan:** Mengetahui format nyata, format tanggal, format harga, token hilang, satuan, dan mendaftarkannya ke manifest.
- **Langkah:**
  1. Simpan berkas raw dari `scripts/fetch_datasets.py` di `data/raw/` (`kementan_panel_sumut_*.csv`) apa adanya.
  2. Buat `data/raw/MANIFEST.csv` (sha256, row_count, valid_obs_count, metode, notes) dan `scripts/verify_raw_manifest.py`.
- **Target:** `data/raw/*.csv`, `data/raw/MANIFEST.csv`, `scripts/verify_raw_manifest.py`
- **Output:** Berkas mentah terlindungi dan manifest terverifikasi.
- **DoD:**
  - [x] Berkas mentah tidak dimodifikasi; sha256 tercatat dan terverifikasi (`scripts/verify_raw_manifest.py` PASS)
  - [x] Catatan format (tanggal, harga, token hilang, satuan) tertulis di manifest `notes`/`DECISIONS.md`

### T1.4 — Evaluasi sumber pembanding PIHPS (deskriptif)
- [x] **T1.4** | **Prioritas:** High | **Estimasi:** 2,0 jam | **Dependensi:** T1.1, T1.3 | **Paralel:** Tidak
- **Tujuan:** Mengevaluasi PIHPS BI sebagai pembanding deskriptif terpisah tanpa penggabungan (data-spec §2.1).
- **Langkah:** Evaluasi PIHPS BI (`pihps_bi_sumut_*.csv`); verifikasi ketidaksiapan Gerbang 1 untuk kalender 7 hari (`28,68%` hilang karena hari kerja saja) dan pemisahan Medium I/II.
- **Target:** `data/DECISIONS.md`, `docs/dataset-audit.md`, `data/raw/pihps_bi_sumut_*.csv`
- **Output:** Keputusan pemisahan PIHPS BI hanya sebagai pembanding deskriptif (bukan *ground truth*).
- **DoD:**
  - [x] Hasil evaluasi PIHPS BI tercatat di `DECISIONS.md` dan `dataset-audit.md`

### T1.5 — Keputusan sumber, komoditas, wilayah, definisi harga; berkas mapping
- [x] **T1.5** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T1.3, T1.4 | **Paralel:** Tidak
- **Tujuan:** Menetapkan `OD-01`–`OD-04` dan membuat tabel pemetaan serta konfigurasi data.
- **Langkah:**
  1. Tetapkan arah sumber (`OD-01`, dengan butir `PENDING` verifikasi resmi & izin tertulis); definisi harga konsumen `Rp/kg` (`OD-03`).
  2. Tetapkan 3 komoditas Sumber A (`Beras Medium`, `Cabai Merah Keriting`, `Telur Ayam Ras`) dan pisahkan definisi PIHPS BI (`OD-04`); tetapkan Sumatera Utara (`OD-02`).
  3. Isi `data/commodity_mapping.csv`, `data/region_mapping.csv`, dan `data/data_spec_config.yaml`.
  4. Putuskan `OA-06` sementara (raw data tidak didistribusikan ulang publik sampai lisensi tertulis terkonfirmasi).
- **Target:** `data/commodity_mapping.csv`, `data/region_mapping.csv`, `data/data_spec_config.yaml`, `data/DECISIONS.md`
- **Output:** Mapping komoditas/wilayah, konfigurasi data, dan keputusan `OD-01`–`OD-04`, `OA-06`.
- **DoD:**
  - [x] Nama sumber → `commodity_id` terpetakan terpisah; tidak ada penggabungan kategori berbeda definisi
  - [x] Setiap keputusan tercatat beserta alasan

### T1.6 — Pengambilan penuh data mentah & proteksi anti-timpa
- [x] **T1.6** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T1.5 | **Paralel:** Tidak
- **Tujuan:** Mengamankan dataset mentah penuh dan mencegah penimpaan otomatis di masa depan.
- **Langkah:** Seluruh rentang (`2024-01-01..2026-12-10` Kementan dan `2023-01-02..2026-12-11` PIHPS) tercatat di `MANIFEST.csv`; perbarui `scripts/fetch_datasets.py` dengan mode eksklusif (`open("x")`) dan kewajiban flag `--versioned`.
- **Target:** `data/raw/*.csv`, `data/raw/MANIFEST.csv`, `scripts/fetch_datasets.py`
- **Output:** Dataset mentah lengkap, termanifes, dan terlindungi dari penimpaan otomatis.
- **DoD:**
  - [x] Semua 7 berkas mentah tercatat di manifest dengan `sha256` dan `row_count`
  - [x] Rentang tanggal yang benar-benar diperoleh tercatat dan `fetch_datasets.py` memblokir penimpaan bawaan

### T1.7 — **[GERBANG 0]** Validasi sumber data
- [ ] **T1.7** | **Prioritas:** Critical | **Estimasi:** 0,5 jam | **Dependensi:** T1.6 | **Paralel:** Tidak
- **Tujuan:** Memverifikasi seluruh kriteria Gerbang 0 di `docs/gate-0-readiness-report.md` sebelum EDA.
- **Langkah:** Periksa checklist Gerbang 0 (`data-spec` §13); dokumentasikan hasil pemeriksaan di `docs/gate-0-readiness-report.md` dan `data/DECISIONS.md`; **eskalasi ke pemilik proyek** untuk butir `PENDING` (izin/lisensi tertulis dan verifikasi resmi Bapanas ↔ Kementan).
- **Target:** `docs/gate-0-readiness-report.md`, `data/DECISIONS.md`, `.gitignore`
- **Output:** Laporan kesiapan Gerbang 0 (status formal: `PARTIAL / PENDING` pada lisensi & sinkronisasi `NOT VERIFIED`; status kesiapan dengan pengecualian pemilik proyek 2026-12-11: **`SIAP EDA DENGAN PEMBATASAN`**).
- **DoD:**
  - [ ] Sumber final terkonfirmasi termasuk lisensi formal & verifikasi sinkronisasi resmi *(tetap `NOT VERIFIED`; pengecualian penggunaan terbatas lokal `APPROVED BY PROJECT OWNER` tercatat di `DECISIONS.md`)*
  - [x] Data benar-benar harian (bukan bulanan/triwulanan)
  - [x] Komoditas terpetakan; varian dicatat; wilayah dan tingkat harga dicatat
  - [x] Semua berkas mentah ada di manifest dengan hash dan terlindungi `.gitignore`
  - [x] Keputusan pengecualian penggunaan terbatas pemilik proyek tercatat (`2026-12-11`, `SIAP EDA DENGAN PEMBATASAN`)

---

# FASE P2 — Inti Murni dan Tes Anti-Leakage (Gerbang 3)

**Tujuan:** menyelesaikan seluruh logika inti yang tidak butuh data nyata, plus bukti bebas-leakage, **sebelum model apa pun dievaluasi**. Memakai deret sintetis, sehingga **berjalan paralel dengan P1**. **Rujukan:** ml-spec §4, §6, §8, §10, §14; architecture §3.2, §4. **Usaha:** 20 jam.

## E2.1 — Fixture dan feature engineering

### T2.1 — Fixture sintetis
- [x] **T2.1** | **Prioritas:** Critical | **Estimasi:** 1,0 jam | **Dependensi:** T0.2 | **Paralel:** Ya (dengan P1)
- **Tujuan:** Data uji terkontrol untuk seluruh tes inti.
- **Langkah:** Buat fixture: (a) `y(d)=d`; (b) random walk ber-seed; (c) deret ber-celah (NaN terkontrol); (d) model dummy (`lag_1+1`, `lag_7`, keluaran negatif).
- **Target:** `tests/fixtures/`
- **Output:** Fixture dapat dipakai ulang.
- **DoD:**
  - [x] Fixture deterministik (seed diambil dari konfigurasi proyek) dan terdokumentasi singkat
- **Implementasi:** `tests/fixtures/synthetic.py` menyediakan tren `y(d)=d`, random walk dengan seed eksplisit, deret dengan gap pada posisi eksplisit, serta dummy `Lag1PlusOne`, `Lag7Value`, dan `NegativeOutput`. API serta contoh pemakaian dijelaskan di `tests/fixtures/README.md`.
- **Verifikasi (2026-12-14):** `pytest tests/unit/test_synthetic_fixtures.py -v -p no:cacheprovider --basetemp=.pytest-t21-fixtures` — 7 passed. Tes membuktikan output deterministik untuk seed konfigurasi, posisi NaN yang tepat, dan prediksi dummy.

### T2.2 — `feature_engineering.py`
- [x] **T2.2** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T2.1 | **Paralel:** Tidak
- **Tujuan:** Satu-satunya pembentuk fitur (AP-01, FR-FEA-005).
- **Langkah:**
  1. `FEATURE_NAMES` (9 fitur, urutan tetap), `MAX_LOOKBACK = 30`.
  2. `build_feature_frame(price)` sesuai kode acuan ml-spec §4.2: `assert` indeks harian kontinu terurut unik; `shift(1)` **sebelum** `rolling`; `min_periods` = ukuran jendela; `rolling_std_7` dengan `ddof=1`.
  3. `make_supervised(price, target_mode)`: gabungkan fitur + target, buang baris tak layak (9 fitur dan target non-NaN) dan **hitung** jumlah yang dibuang; mode `level` dan `diff_lag1`.
- **Target:** `src/feature_engineering.py`
- **Output:** Fungsi fitur tunggal untuk pelatihan, evaluasi, dan inferensi.
- **DoD:**
  - [x] Tidak ada I/O berkas, tidak mengimpor `joblib`/`gradio`/`matplotlib` (DR-03)
  - [x] Jumlah baris dibuang dilaporkan, tidak diisi (AC-F03.4, AC-F03.5)
- **Implementasi:** `build_feature_frame()` menghasilkan sembilan fitur berurutan pada setiap tanggal; `make_supervised()` menghasilkan kolom fitur dan `target`, serta mengembalikan jumlah baris yang dibuang sebagai tuple `(frame, dropped_rows)`. Rolling memakai `shift(1)` terlebih dahulu, jendela penuh, dan `ddof=1`; mode `diff_lag1` menggunakan `y(t) - lag_1(t)`. Modul tidak melakukan I/O dan hanya mengimpor pandas.
- **Verifikasi (2026-12-14):** `pytest tests/unit/test_feature_engineering.py -v -p no:cacheprovider --basetemp=.pytest-t22-features-final` — 10 passed tanpa warning; regression penuh `pytest -p no:cacheprovider --basetemp=.pytest-t22-full` — 706 passed tanpa warning. Tes fitur mencakup urutan katalog, nilai terkontrol, kedua mode target, gap/NaN, indeks yang melanggar kontrak, dan mode target yang tidak dikenal.

### T2.3 — Tes fitur (T01, T02)
- [x] **T2.3** | **Prioritas:** Critical | **Estimasi:** 1,0 jam | **Dependensi:** T2.2 | **Paralel:** Ya (dengan T2.4)
- **Tujuan:** Membuktikan tidak ada leakage pada fitur.
- **Langkah:** T01: pada `y(d)=d` periksa `lag_1(t)=t−1`, `rolling_mean_7(t)`=rata-rata `t−7…t−1`, `rolling_std_7` sesuai hitungan manual, tidak ada fitur memuat `y(t)`. T02: ubah semua `y(d)` untuk `d ≥ t` menjadi angka acak besar; fitur baris `t` harus tidak berubah.
- **Target:** `tests/unit/test_features_leakage.py` (penanda `leakage`)
- **Output:** Dua tes lulus.
- **DoD:**
  - [x] T01 dan T02 lulus; T02 gagal bila `shift(1)` sengaja dihapus (uji mutasi manual dicatat)
- **Implementasi:** `tests/unit/test_features_leakage.py` berisi T01 untuk nilai lag/rolling yang diketahui dan perubahan target pada tanggal `t`, serta T02 yang mengganti semua nilai mulai tanggal `t` dengan bilangan acak besar. Seed perturbasi dibaca dari konfigurasi proyek.
- **Verifikasi (2026-12-14):** `pytest -m leakage -p no:cacheprovider --basetemp=.pytest-t23-all-leakage` — 2 passed, 706 deselected. Uji mutasi manual mengganti sementara `past = series.shift(1)` menjadi `past = series`; T02 gagal pada perbandingan fitur rolling. Kode asli dipulihkan dan kedua tes kembali lulus.

## E2.2 — Estimator dan forecasting rekursif

### T2.4 — `estimators.py`
- [x] **T2.4** | **Prioritas:** Critical | **Estimasi:** 1,75 jam | **Dependensi:** T2.1 | **Paralel:** Ya (dengan T2.2, T2.3)
- **Tujuan:** Pabrik estimator dan baseline dengan antarmuka `predict` seragam.
- **Langkah:**
  1. `NaiveEstimator` (`predict` mengembalikan `lag_1`) dan `SeasonalNaive7Estimator` (`lag_7`).
  2. `make_estimator(name, params, seed)` untuk `LinearRegression` (Pipeline: `ColumnTransformer` one-hot `day_of_week` + `StandardScaler`, `fit` hanya pada latih), `RandomForestRegressor`, `GradientBoostingRegressor` dengan nilai awal ml-spec §5.
  3. **Tanpa** `oob_score`, `n_iter_no_change`, atau shuffle (K8).
- **Target:** `src/estimators.py`
- **Output:** Pabrik estimator dan dua baseline.
- **DoD:**
  - [x] `random_state` diambil dari `Config` (seed 42)
  - [x] Tidak ada parameter terlarang (diverifikasi T2.11/T16)
- **Implementasi:** baseline naive membaca `lag_1`/`lag_7`; factory membangun pipeline LinearRegression dengan one-hot untuk fitur kalender dan standardisasi fitur numerik, serta estimator RF/GB menggunakan parameter tetap dari konfigurasi, parameter terpilih, dan seed konfigurasi. Tidak ada proses `fit` di factory.
- **Verifikasi (2026-12-14):** `python -m pytest tests/unit/test_estimators.py -v -p no:cacheprovider --basetemp=.pytest-t24-estimators` — 9 passed; regresi penuh `python -m pytest -p no:cacheprovider --basetemp=.pytest-t24-full` — 717 passed.
- **Verifikasi T2.4 (2026-12-14):** `.venv` `python -m pytest tests/unit/test_estimators.py tests/unit/test_no_shuffle.py -v -p no:cacheprovider --basetemp=.pytest-t24-clear-final` ? 12 passed. Tes runtime memastikan RF tidak memakai OOB dan RF/GB tidak mengaktifkan early stopping; pemindai AST T16 tidak menemukan splitter acak atau parameter terlarang pada jalur train/split/estimator/evaluate. Pemeriksaan kode factory memastikan tidak ada pemanggilan `fit` atau argumen terlarang.
- **Status DoD:** seluruh DoD T2.4 terpenuhi; pemeriksaan formal yang tertunda dari T2.11/T16 kini selesai.

### T2.5 — `forecasting.py`: `recursive_forecast`
- [x] **T2.5** | **Prioritas:** Critical | **Estimasi:** 3,0 jam | **Dependensi:** T2.2, T2.4 | **Paralel:** Tidak
- **Tujuan:** Satu-satunya implementasi prediksi rekursif 7 hari (AP-01, AC-F07.3).
- **Langkah:**
  1. Signature `recursive_forecast(history, spec: ForecastSpec, horizon=7) -> ForecastResult` (OA-01; KK-03 **disetujui**, ml-spec v0.2.1 §6.2).
  2. Validasi kecukupan riwayat (ml-spec §6.3): indeks harian kontinu terurut unik, ≥ 30 hari, `y(T−29…T)` tanpa NaN, cocok dengan spesifikasi.
  3. Salin riwayat (asli tidak berubah); potong ke `MAX_LOOKBACK + 15` hari.
  4. Loop `h=1…7`: tambah baris `(T+h, NaN)`, `build_feature_frame(hist).iloc[-1]`, tolak bila fitur NaN, `predict`, kembalikan `diff_lag1` ke Rupiah, masukkan ke riwayat sementara.
  5. Tandai flag `negative`, `suspicious_jump` (ambang dari `Config`), dan `out_of_train_range` **tanpa mengubah nilai**; tidak ada clipping. `out_of_train_range` diperiksa terhadap **harga hasil rekonstruksi** (pada `diff_lag1`: `lag_1 + prediksi delta`), bukan terhadap output delta, memakai `spec.train_price_min/max` (harga aktual label latih, terlepas dari `target_mode`; dilewati bila keduanya `None`).
  6. Fungsi tidak mengetahui "hari ini" dan tidak mengakses harga setelah `T`.
- **Target:** `src/forecasting.py`
- **Output:** `ForecastResult` (tanggal, nilai, flag, metadata).
- **DoD:**
  - [x] Tidak ada I/O berkas; tidak mengimpor `joblib`/`gradio`/`matplotlib` (DR-03)
  - [x] Menerima `ForecastSpec`, bukan `ModelBundle` atau jalur (DR-04)
  - [x] `out_of_train_range` pada `diff_lag1` dihitung dari harga rekonstruksi, bukan delta (ml-spec T19)
  - [x] `horizon` di luar 1–7 ditolak tanpa angka
  - [x] Hasil identik bila dipanggil ulang (determinisme)

- **Implementasi:** `src/forecasting.py` memvalidasi riwayat dan spec, membuat forecast rekursif memakai `build_feature_frame`, membatasi lookback, menandai lonjakan/rentang harga training, dan menolak hasil nonpositif/nonterhingga.
- **Verifikasi (2026-12-14):** `python -m pytest tests/unit/test_forecasting_t25.py -v -p no:cacheprovider --basetemp=.pytest-t25-focused-final` (`.venv`) ? 8 passed. Mencakup range `diff_lag1` pada harga rekonstruksi, harga di atas rentang latih ditandai, horizon 0/8/negatif/non-integer/bool ditolak, dan hasil panggilan ulang identik. Smoke test `Lag1PlusOne` pada riwayat 1?40 juga menghasilkan `(41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0)`.

### T2.6 — Tes forecasting (T03, T04, T05, T06, T07, T08, T14, T15)
- [x] **T2.6** | **Prioritas:** Critical | **Estimasi:** 2,5 jam | **Dependensi:** T2.5 | **Paralel:** Tidak
- **Tujuan:** Bukti inti anti-leakage pada jalur prediksi dan kebenaran rekursi.
- **Langkah:** T03 (masking evaluasi: ubah aktual setelah `T` ? keluaran identik); T04 (fitur baris-per-baris jalur inferensi = `build_feature_frame` penuh); T05 (pemotongan lookback = tanpa pemotongan); T06 sesuai keputusan aktif di `data/DECISIONS.md` dan ml-spec ?14: dummy `lag_1+1`, `rolling_mean_7` dibanding hitungan rekursif manual, delta konstan `+1` pada `diff_lag1`, dummy `lag_7` yang memakai aktual untuk h?7, kesetaraan horizon 1 dengan elemen pertama horizon 7, serta penolakan horizon 0 dan 8 (langkah ke-8 di luar kontrak dan tidak diuji); T07 (riwayat asli tak berubah); T08 (naive ? tujuh nilai konstan = `y(T)`); T14 (riwayat < 30 hari atau NaN di `T?29?T` ditolak tanpa angka); T15 (nilai dummy ?0 ditolak).
- **Target:** `tests/unit/test_forecasting.py` (penanda `leakage`/`unit`)
- **Output:** Seluruh tes T03?T08, T14, dan T15 lulus mengikuti kontrak horizon publik 1?7.
- **DoD:**
  - [x] T03?T08, T14, T15 lulus mengikuti definisi tes yang disetujui (langkah ke-8 dikecualikan)
  - [x] T03 gagal bila fungsi sengaja diberi riwayat penuh (uji mutasi manual dicatat)
- **Implementasi:** `tests/unit/test_forecasting.py` membuktikan masking aktual setelah origin, kesetaraan seluruh fitur dengan `build_feature_frame`, invariansi pemotongan lookback, rekursi `lag_1+1`, rolling mean, delta `diff_lag1`, dan semantik lag_7 sesuai horizon sah, riwayat asli tidak berubah, baseline naive, penolakan riwayat kurang/tidak lengkap, dan guard keluaran negatif.
- **Verifikasi (2026-12-14):** `.venv` `python -m pytest tests/unit/test_forecasting.py tests/unit/test_forecasting_t25.py -v -p no:cacheprovider --basetemp=.pytest-t26-complete-final` ? 23 passed (15 tes T2.6 dan 8 tes T2.5). Uji mutasi T03 lulus: memberikan seri dengan nilai masa depan yang diubah langsung ke forecasting menghasilkan keluaran berbeda dari pemotongan yang benar.
- **Keputusan teknis:** mengikuti keputusan T06 yang telah disetujui (`data/DECISIONS.md`, entri ?Tes T06 disesuaikan dengan batas horizon 7?) dan ml-spec ?14. Horizon publik tetap 1?7; propagasi `lag_7` pada langkah ke-8 tidak diuji karena di luar kontrak. Rekursi dalam horizon dibuktikan melalui `lag_1+1` dan `rolling_mean_7`.

## E2.3 — Split dan evaluasi

### T2.7 — `splits.py`
- [x] **T2.7** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T0.2 | **Paralel:** Ya (dengan T2.2–T2.6)
- **Tujuan:** Pembagian kronologis, origin, dan lipatan expanding-window.
- **Langkah:** Implementasi `make_split(index, cfg) -> SplitPlan` (uji `max(ceil(0,15·n_cal), 66)`, validasi `max(ceil(0,15·n_cal), 36)`, latih sisanya); `origins(plan, block)` (jumlah origin = `n − 6`, origin validasi `T ∈ [train_end, val_end−7]`, uji `T ∈ [val_end, test_end−7]`); `expanding_folds(...)`; pemeriksaan Gerbang 2 (blok memenuhi minimum).
- **Target:** `src/splits.py`
- **Output:** `SplitPlan`, daftar origin, lipatan CV.
- **DoD:**
  - [x] Tidak ada pengacakan; tidak memakai metrik/target model
  - [x] Ukuran di bawah minimum menghasilkan `GateFailedError`, bukan dipaksa
- **Implementasi:** `src/splits.py` menyediakan `SplitPlan`, `make_split()` berdasarkan batas tanggal absolut konfigurasi, `origins()` untuk blok validasi/uji dengan seluruh target tujuh hari berada di blok, dan `expanding_folds()` untuk lipatan kronologis yang blok evaluasinya saling lepas. Ukuran proporsi memakai rentang kalender; tanggal label yang hilang tidak menggeser batas absolut. Horizon dan interval origin berasal dari konfigurasi. Pemeriksaan Gerbang 2 melempar `GateFailedError` bila ukuran minimum tidak terpenuhi.
- **Verifikasi (2026-12-14):** pemeriksaan manual dengan `.venv` pada indeks harian 2024-01-31 hingga 2026-12-10 menghasilkan split 731/157/157, 151 origin validasi dan 151 origin uji, serta 4 fold CV dengan 60 hari sesuai ml-spec §7.4. Seri dengan satu tanggal label hilang tetap dibagi di batas absolut; seri pendek 2025-12-01 hingga 2026-03-01 ditolak dengan `GateFailedError`. Pemeriksaan kode memastikan tidak ada shuffle, metrik, atau akses target model.

### T2.8 — Tes split (T09 sintetis)
- [x] **T2.8** | **Prioritas:** High | **Estimasi:** 0,75 jam | **Dependensi:** T2.7 | **Paralel:** Ya
- **Tujuan:** Memastikan split kronologis tanpa tumpang tindih target.
- **Langkah:** Pada deret sintetis, periksa `max(latih) < min(validasi) < min(uji)`, jumlah origin = `n−6`, target `T+1…T+7` seluruhnya dalam blok.
- **Target:** `tests/unit/test_splits.py`
- **Output:** T09 (sintetis) lulus.
- **DoD:**
  - [x] T09 lulus; kasus data terlalu pendek ditolak
- **Implementasi:** `tests/unit/test_splits.py` menguji urutan train/validation/test, ukuran split sintetis, jumlah origin (`n - horizon + 1`), bahwa seluruh target setiap origin berada dalam blok evaluasinya, dan penolakan seri terlalu pendek oleh Gerbang 2.
- **Verifikasi (2026-12-14):** `.venv` `python -m pytest tests/unit/test_splits.py -v -p no:cacheprovider --basetemp=.pytest-t28-t09-final` - 2 passed.
- **Keputusan teknis:** tes menggunakan kalender sintetis sesuai batas tanggal konfigurasi, sehingga dapat membuktikan tidak ada target evaluasi yang melintasi batas blok tanpa memakai harga atau hasil model.

### T2.9 — `evaluate.py` inti: `rolling_origin_eval`
- [x] **T2.9** | **Prioritas:** Critical | **Estimasi:** 2,5 jam | **Dependensi:** T2.5, T2.7 | **Paralel:** Tidak
- **Tujuan:** Evaluasi rolling-origin rekursif yang memanggil modul forecasting yang sama dengan aplikasi (FR-EVA-004).
- **Langkah:** Untuk tiap origin `T`: panggil `recursive_forecast(price.loc[:T], spec)`; bandingkan dengan aktual **di luar** fungsi; keluarkan DataFrame panjang `(origin, h, y, y_hat, target_status)`; kecualikan origin yang gagal validasi 6.3 dan catat jumlahnya; dukung `exclude_imputed_targets`.
- **Target:** `src/evaluate.py`
- **Output:** Fungsi evaluasi long-format.
- **DoD:**
  - [x] Tidak ada logika rekursif ditulis ulang di `evaluate.py` (TA-02)
  - [x] Jumlah origin dipakai dan dikecualikan dilaporkan
- **Implementasi:** `src/evaluate.py` memangkas `price` dengan `price.loc[:origin]` dan memanggil `forecasting.recursive_forecast` untuk setiap origin. Perbandingan aktual dilakukan sesudah hasil forecast diterima; target tanpa aktual dan target `imputed_ffill` (bila konfigurasi mengecualikannya) dikeluarkan per pasangan. Jumlah origin diminta/dipakai/dikecualikan dan pasangan yang dikeluarkan dicatat pada `DataFrame.attrs`. Status target disejajarkan melalui argumen opsional `target_status`.
- **Verifikasi (2026-12-14):** `.venv` `python -m pytest tests/unit/test_evaluate.py -v -p no:cacheprovider --basetemp=.pytest-t29-focused` - 3 passed. Tes memastikan pemanggilan bersama forecasting hanya menerima riwayat sampai origin, origin gagal validasi dihitung excluded, pasangan missing/imputed disaring, dan mode sensitivitas mempertahankan target imputasi.
- **Keputusan teknis:** status `imputed_ffill` diberikan terpisah dari harga agar kontrak dasar `rolling_origin_eval(price, spec, origins, cfg)` tetap sesuai architecture; tanpa status eksplisit semua target dianggap `observed`. Forecasting hanya bertanggung jawab membuat prediksi, sedangkan filtering dan pembandingan aktual dilakukan di evaluator.

### T2.10 — `compute_metrics` dan `classify_vs_naive`
- [x] **T2.10** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T2.9 | **Paralel:** Tidak
- **Tujuan:** Metrik per horizon dan klasifikasi terhadap naive.
- **Langkah:** MAE, RMSE, MAPE (`y > eps`, `eps=1`, jumlah dibuang dilaporkan), ME per `h=1…7` plus `macro` dan `pooled`, `n_h`; skill vs naive; kategori lebih baik (≥ 5%) / lebih buruk (≤ −5%) / setara; bootstrap blok CI **[Low, dikerjakan di T6.2]**. Metrik selalu dalam Rupiah (K13).
- **Target:** `src/evaluate.py`
- **Output:** `compute_metrics`, `classify_vs_naive`.
- **DoD:**
  - [x] Prediksi `diff_lag1` dikembalikan ke Rupiah sebelum metrik dihitung
  - [x] Ambang dibaca dari `Config`
- **Implementasi:** `compute_metrics()` menghitung MAE, RMSE, MAPE, ME per horizon, macro (rata-rata sederhana H1-H7), dan pooled. MAPE hanya memakai `y > mape_eps`; `mape_dropped` dan `n_mape` dilaporkan. `classify_vs_naive()` melaporkan skill per horizon dan macro serta kategori berdasarkan skill macro dengan ambang Config; CI upper delta dipakai bila tersedia. Prediksi `diff_lag1` yang diterima dari evaluator sudah direkonstruksi ke skala harga oleh forecasting.
- **Verifikasi (2026-12-14):** `.venv` `python -m pytest tests/unit/test_evaluate_metrics_t210.py tests/unit/test_evaluate.py -v -p no:cacheprovider --basetemp=.pytest-t210-focused-final` - 8 passed. Mencakup rumus manual, y<=eps, macro/pooled, kategori skill, kasus baseline MAE nol, dan rekonstruksi diff_lag1 ke Rupiah sebelum penghitungan metrik.
- **Keputusan teknis:** klasifikasi mengikuti ml-spec ?9.2 pada MAE_macro; skill tiap horizon tetap dikembalikan untuk pelaporan. CI bootstrap tidak dihitung di task ini (T6.2); bila batas CI atas diberikan, kategori lebih baik mensyaratkan nilainya < 0.

### T2.11 — Tes metrik dan anti-shuffle (T10, T11, T16)
- [x] **T2.11** | **Prioritas:** Critical | **Estimasi:** 1,25 jam | **Dependensi:** T2.10, T2.4 | **Paralel:** Tidak
- **Tujuan:** Alat ukur terbukti benar.
- **Langkah:** T10 (hitungan manual contoh kecil, kasus `y ≤ eps`, metrik di Rupiah untuk `diff_lag1`); T11 (pelatihan RF dengan seed sama → prediksi identik); T16 (pemindai kode: tidak ada `shuffle=True`, `train_test_split` acak, `KFold` acak, `oob_score`, `n_iter_no_change` pada jalur evaluasi).
- **Target:** `tests/unit/test_metrics.py`, `tests/unit/test_no_shuffle.py`
- **Output:** T10, T11, T16 lulus.
- **DoD:**
  - [x] T10, T11, T16 lulus
- **Implementasi:** `tests/unit/test_metrics.py` membandingkan metrik dengan hitungan manual, menguji batas `y <= eps`, dan memastikan `diff_lag1` sudah direkonstruksi ke Rupiah sebelum metrik. `tests/unit/test_estimator_reproducibility.py` melatih dua Random Forest dengan seed konfigurasi yang sama dan membandingkan prediksi. `tests/unit/test_no_shuffle.py` memindai AST modul train/splits/estimators/evaluate untuk splitter acak, `shuffle=True`, `oob_score`, dan `n_iter_no_change`.
- **Verifikasi (2026-12-14):** `.venv` `python -m pytest tests/unit/test_metrics.py tests/unit/test_no_shuffle.py tests/unit/test_estimator_reproducibility.py tests/unit/test_evaluate_metrics_t210.py -v -p no:cacheprovider --basetemp=.pytest-t211-focused` - 9 passed.
- **Keputusan teknis:** pemindai memeriksa AST pada jalur training/evaluasi, bukan pencarian teks, agar string dan komentar tidak menjadi false positive. Model Random Forest menggunakan seed dari `Config`, tanpa seed literal di tes.

## E2.4 — Tes arsitektur dan gerbang

### T2.12 — Tes arsitektur dini (TA-01, TA-02)
- [x] **T2.12** | **Prioritas:** High | **Estimasi:** 1,0 jam | **Dependensi:** T2.5, T2.9 | **Paralel:** Ya (dengan T2.11)
- **Tujuan:** Menegakkan batas modul sejak awal (S-5).
- **Langkah:** TA-01: pemindai `ast` untuk DR-01–DR-03, DR-05, DR-06 (modul online tidak mengimpor `train`, `evaluate`, `preprocessing`, `quality`, `data_loader`, `splits`, `estimators`; modul offline tidak mengimpor `gradio`/`app`/`service`/`presentation`; tak ada impor melingkar). TA-02: hanya satu definisi fungsi rekursif; spy memastikan `evaluate` memanggil `forecasting.recursive_forecast`.
- **Target:** `tests/unit/test_import_boundaries.py`, `tests/unit/test_single_implementation.py` (penanda `architecture`)
- **Output:** TA-01 dan TA-02 (kerangka; diperluas di P7).
- **DoD:**
  - [x] TA-01 dan TA-02 lulus pada kode saat ini
- **Implementasi:** `test_import_boundaries.py` memeriksa arah impor, dependensi terlarang, pemanggilan I/O di dua modul inti, notebook, dan siklus impor. `test_single_implementation.py` memastikan definisi rekursif hanya ada di `forecasting.py` serta evaluator memakai fungsi itu dengan history terpotong dan `Config` yang sama. `recursive_forecast` menerima `Config` melalui keyword-only injection supaya prediksi tidak membaca YAML; keputusan pemilik proyek tercatat di `data/DECISIONS.md`.
- **Verifikasi (2026-12-14):** `.venv` `python -m pytest tests/unit/test_import_boundaries.py tests/unit/test_single_implementation.py -v -p no:cacheprovider --basetemp=.pytest-t212-architecture-final` — 3 passed. Regression awal menemukan spy evaluator yang belum menerima `cfg`; setelah spy dan cakupan pemindai AST diselaraskan, `.venv` `python -m pytest -p no:cacheprovider --basetemp=.pytest-t212-final-regression` — **759 passed**.

### T2.13 — **[GERBANG 3]** Validasi inti murni
- [x] **T2.13** | **Prioritas:** Critical | **Estimasi:** 0,75 jam | **Dependensi:** T2.3, T2.6, T2.8, T2.11, T2.12 | **Paralel:** Tidak
- **Tujuan:** Gerbang bebas-leakage sebelum model apa pun dievaluasi.
- **Langkah:** Jalankan `pytest -m leakage` dan `-m unit`; ukur waktu satu evaluasi rekursif sebagai dasar estimasi P5; catat hasil; perbarui `CHANGELOG.md`; KK-03 (setujui `ForecastSpec`) **sudah tercatat disetujui** di `DECISIONS.md` §3–§4 (OA-01); verifikasi saja bahwa implementasi memakai `train_price_min/max`.
- **Target:** `CHANGELOG.md`, `data/DECISIONS.md`
- **Output:** Bukti Gerbang 3 dan waktu evaluasi.
- **DoD:**
  - [x] T01–T11 dan T14–T16 lulus; T02 dan T03 (bukti inti) lulus
  - [x] T12 dan T13 ditandai menunggu artefak (P6); T09 data nyata menunggu P4
  - [x] Waktu satu evaluasi tercatat
- **Implementasi/verifikasi kontrak:** `pytest -m leakage` dan `pytest -m unit` mencakup T01–T11 dan T14–T16; tes T2.8 membuktikan split T09 sintetis, sementara verifikasi pada data nyata tetap menjadi dependensi P4. T12/T13 tetap menunggu artefak di P6. OA-01/KK-03 di `data/DECISIONS.md` §4 diperiksa dan tetap DISETUJUI/FINAL. `src/forecasting.py`, `src/schemas.py`, serta tes T2.5/T19 menggunakan `train_price_min/max` sebagai rentang harga aktual.
- **Verifikasi (2026-12-14):** `.venv` `python -m pytest -m leakage -p no:cacheprovider --basetemp=.pytest-t213-leakage` — **17 passed**, 742 deselected; `.venv` `python -m pytest -m unit -p no:cacheprovider --basetemp=.pytest-t213-unit` — **738 passed**, 21 deselected. Benchmark satu `rolling_origin_eval` sintetis dengan baseline naive, 151 origin dan horizon konfigurasi 7, menghasilkan 1.057 baris forecast dalam **13,689979 detik** (waktu fungsi saja; impor dan setup tidak dihitung). Ini baseline lokal untuk estimasi P5, bukan hasil performa model/data nyata.

---

# FASE P3 — Pengumpulan, Preprocessing, dan Validasi Data (Gerbang 1)

**Tujuan:** menghasilkan Lapisan 1 (`prices_long_clean.csv`) yang bersih dengan kalender harian penuh dan laporan kualitas per seri. **Rujukan:** data-spec §4–§9, §13; requirements F-01, F-02. **Prasyarat mulai (OML-08, ml-spec v0.2.1 §0 butir 2 & §17; `data/DECISIONS.md` Bagian 4):** P3 **tidak menunggu Gerbang 0 `PASS`**. Ingest, preprocessing, dan pengembangan pipeline **lokal** (eksperimen akademik) boleh dimulai berdasarkan persetujuan pemilik proyek OML-08 walau Gerbang 0 formal masih `PARTIAL / PENDING`. Persetujuan ini adalah pengecualian pengelolaan risiko: Gerbang 0 formal **tetap tidak lulus** (lisensi formal dan sinkronisasi Kementan–Bapanas tetap `NOT VERIFIED`; T1.7 tidak dicentang), serta larangan publikasi/distribusi `data/raw/`, `data/processed/`, `data/reports/`, dan `models/`/`*.joblib` tetap berlaku. **Gerbang 1 (T3.12) tetap wajib `PASS` untuk setiap komoditas/seri sebelum pemodelan memakai data riil**; OML-08 tidak menggantikan atau melonggarkan Gerbang 1. **Usaha:** 20 jam.

## E3.1 — Ingest

### T3.1 — `data_loader.py` dan pendaftaran berkas mentah
- [x] **T3.1** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T1.7 *(status formal `PARTIAL / PENDING`; tidak menghalangi pekerjaan lokal berdasarkan OML-08, bukan kelulusan Gerbang 0)* | **Paralel:** Ya (dengan T3.2)
- **Tujuan:** Mendaftarkan berkas mentah tanpa mengubah isinya dan mendukung impor manual (FR-DAT-001–003, FR-DAT-009).
- **Langkah:**
  1. `register_raw_file()` (**KK-04 diputuskan 2026-12-12**, lihat `DECISIONS.md`): daftarkan berkas format panjang ke `data/raw/` **(datar, tanpa subfolder sumber)**: hitung `sha256` (dari byte), `row_count`, `valid_obs_count` (definisi sama dengan `verify_raw_manifest.py`), salin dengan mode eksklusif `"xb"` (berkas yang sudah di `data/raw/` hanya dicatat), tambahkan baris `MANIFEST.csv` 22 kolom (data-spec §2.4) secara append-only dan atomik; jangan menimpa berkas; pada seri yang sama (sumber, komoditas, wilayah, tingkat harga): rentang aktual identik dengan hash berbeda → `registered_variant`, rentang berbeda tetapi beririsan → `registered_overlap`, tidak beririsan → `registered` (varian/overlap dari luar `data/raw/` dinamai `{stem}__ambil-{YYYYMMDD_HHMMSS}.csv` + catatan; versi aktif **tidak** dipilih dan tidak ada berkas digabung; `unresolved_variants()` mengenali kelompoknya); metadata wajib cocok dengan isi CSV dan mapping; berkas yang sama didaftarkan ulang → `already_registered` hanya bila berkas di disk masih ada dan hash-nya sama (tidak menulis apa pun; hilang/rusak → galat tanpa pemulihan otomatis). Pendaftaran hanya lewat tindakan eksplisit; `train prepare` bersifat read-only secara bawaan (`load_raw_manifest()`, `load_raw_dataset()` memverifikasi sha256).
  2. Deteksi format lebar/panjang; tolak format tak dikenal dengan pesan jelas.
  3. Pengambilan otomatis hanya bila diizinkan (hasil T1.2).
- **Target:** `src/data_loader.py`, `data/raw/MANIFEST.csv`
- **Output:** Modul ingest offline.
- **DoD:**
  - [x] Isi berkas mentah tidak pernah diubah; tidak ada penimpaan *(tes `tests/unit/test_data_loader.py`: mode `"xb"`, bentrok nama ditolak, manifest lama utuh saat gagal)*
  - [x] Modul tidak diimpor dari `app.py`/`service.py` (DR-01) *(belum ada `app.py`/`service.py`; tidak ada modul `src/` yang mengimpor `data_loader`; tes arsitektur otomatis menyusul di fase yang membuatnya)*

## E3.2 — Preprocessing (fungsi murni, urutan tetap)

### T3.2 — Preprocessing A: muat, normalisasi, parse tanggal
- [x] **T3.2** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T1.7 *(status formal `PARTIAL / PENDING`; tidak menghalangi pekerjaan lokal berdasarkan OML-08, bukan kelulusan Gerbang 0)* | **Paralel:** Ya (dengan T3.1)
- **Tujuan:** Langkah 1–4 data-spec §9.
- **Langkah:** Muat `dtype=str`; normalisasi nama kolom dan teks (strip, spasi non-breaking, huruf); parse tanggal dengan **format eksplisit** dan tabel bulan Indonesia (Jan…Des, Agu/Agt, Okt); tanggal gagal parse atau tanggal masa depan relatif `retrieved_at` → BLOCK (bukan `NaT` dibuang diam-diam).
- **Target:** `src/preprocessing.py`
- **Output:** Fungsi murni langkah 1–4.
- **DoD:**
  - [x] Tidak ada `dayfirst` tebakan; kegagalan menyebut contoh baris *(tes: `dayfirst` tidak ada di signature maupun sumber; galat memuat jumlah, nomor baris, indeks, dan nilai mentah)*
  - [x] Fungsi tanpa I/O *(tes AST: tanpa impor `os`/`pathlib`/`io`/`csv`, tanpa `open`, `read_csv`, `now`/`today`)*

### T3.3 — Preprocessing B: parse harga, pemetaan, saring cakupan
- [x] **T3.3** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T3.2, T1.5 | **Paralel:** Tidak
- **Tujuan:** Langkah 5–7.
- **Langkah:** Parse harga (hapus `Rp`/spasi/titik ribuan, koma → titik, float64); token hilang (`""`, `-`, `–`, `N/A`, `NA`, `null`) → NaN; peringatan pola ganda `14.250` vs `14.25`; petakan via `commodity_mapping.csv`/`region_mapping.csv` (nama tak dikenal → BLOCK); saring hanya `series_id` yang diputuskan.
- **Target:** `src/preprocessing.py`
- **Output:** Fungsi murni langkah 5–7.
- **DoD:**
  - [x] Nilai `0` tidak diperlakukan sebagai token hilang otomatis *(tes parse: hasil `0.0`; validasi harga nol tetap T3.4)*
  - [x] Nama tak terpetakan menghentikan pipeline dengan daftar nama *(tes commodity/wilayah; pencocokan `casefold()` dan duplikasi ambigu)*
  - [x] Mapping mempertahankan label sumber dan menghasilkan identitas kanonis `commodity_id`, `region_id`, `price_level`, `unit`, dan `series_id`; kategori tingkat harga/satuan yang berbeda ditolak
  - [x] Filter memakai ID kanonis dan konfigurasi scope, serta melaporkan jumlah sebelum/sesudah dan baris yang dikeluarkan per alasan
  - [x] Parsing harga menghasilkan `float64`, memetakan token missing, menolak teks tak valid, mempertahankan nilai mentah, dan memberi peringatan yang dapat ditelusuri untuk pola angka mencurigakan
  - [x] Fungsi transformasi tidak melakukan I/O; mapping/config diterima dari pemanggil

### T3.4 — Preprocessing C: deduplikasi dan nilai tidak valid
- [x] **T3.4** | **Prioritas:** Critical | **Estimasi:** 1,25 jam | **Dependensi:** T3.3 | **Paralel:** Tidak
- **Tujuan:** Langkah 8–9 (data-spec §6, §7.3).
- **Langkah:** Duplikat identik → satu; harga sama dengan beda provenance → pilih `retrieved_at` terbaru dan log seluruh provenance; harga berbeda atau metadata ambigu → BLOCK; harga ≤ 0 → NaN + `invalid_removed`; teks tak dikenal tetap BLOCK oleh T3.3; outlier berurutan kalender hanya **ditandai** (`outlier_flag`) memakai threshold konfigurasi, tanpa mengubah harga; `assert` `(date, series_id)` unik.
- **Target:** `src/preprocessing.py`
- **Output:** Fungsi murni langkah 8–9 dengan `step_log` jumlah baris terdampak.
- **DoD:**
  - [x] Jumlah baris sebelum/sesudah setiap langkah dilaporkan (FR-PRE-006)
  - [x] Konflik harga tidak dirata-rata/dipilih otomatis; metadata ambigu dihentikan
  - [x] Nilai nonpositif ditandai `invalid_removed`; kegagalan parse T3.3 tetap fail-closed
  - [x] Outlier dan pasangan tanggal berlubang dicatat tanpa mengubah harga
  - [x] Hasil unik pada `(date, series_id)`; input tetap; hasil deterministik

### T3.5 — Preprocessing D: reindex harian, diagnosis celah, imputasi terbatas, segmentasi
- [x] **T3.5** | **Prioritas:** Critical | **Estimasi:** 2,5 jam | **Dependensi:** T3.4 | **Paralel:** Tidak
- **Tujuan:** Langkah 10–13; kalender harian penuh dengan celah eksplisit.
- **Langkah:** `pd.date_range(freq="D")` per seri; hanya tanggal tanpa baris sumber menjadi `missing` (baris sumber bertoken harga kosong berstatus `source_missing`); diagnosis celah (data-spec §7.1: persentase hilang, panjang celah median/p90/maks, pola akhir pekan/libur/temporal/lintas komoditas); `ffill(limit=3)` **hanya** untuk pola A/B dengan `is_imputed=True`, `obs_status=imputed_ffill` sesuai OD-06 final (2026-12-12); hitung `gap_length`; segmentasi pada celah > 7 hari (segmen < 60 hari tidak dipakai). **Dilarang** interpolasi, `bfill`, mean/median global.
- **Target:** `src/preprocessing.py`
- **Output:** DataFrame Lapisan 1 dan ringkasan diagnosis celah.
- **DoD:**
  - [x] T3.5-A — Reindex kalender harian dan diagnosis gap: PASS (verifikasi independen Model High)
  - [x] T3.5-B — Klasifikasi pola gap dan imputasi kausal: PASS WITH NOTES (verifikasi independen Model High); baca/salin `DataFrame.attrs["imputation_rejections"]` sebelum transformasi downstream
  - [x] T3.5-C — Segmentasi dan metadata kelayakan: PASS WITH NOTES (verifikasi independen Model High); orchestrator pipeline belum tersedia dan assertion dtype setiap field metadata belum eksplisit
  - [x] Tidak ada imputasi di luar `ffill(limit=3)` kausal per gap yang memenuhi aturan
  - [x] Kolom Layer 1 mengikuti kontrak data-spec §4.2; metadata segmen dikeluarkan terpisah

## E3.3 — Kualitas

### T3.6 — `quality.py`: pemeriksaan V01–V18
- [x] **T3.6** | **Prioritas:** Critical | **Estimasi:** 3,0 jam | **Dependensi:** T3.5 | **Paralel:** Tidak
- **Tujuan:** Audit otomatis dengan tingkat BLOCK/WARN (FR-DAT-004–008).
- **Langkah:** Implementasikan V01–V18 sesuai data-spec §8.1 dan kontrak `run_checks(df, cfg, context=None) -> QualityReport`/`QualityContext` §8.5. Terapkan definisi V07, V09–V10, V14–V18, serta status/severity pada spesifikasi. PIHPS BI hanya pembanding sekunder, bukan *ground truth* atau data latih; V18 hanya untuk atribut yang benar-benar sebanding, tanpa pencocokan varian otomatis, dan tidak pernah BLOCK. Modul read-only hanya **melaporkan**; orchestrator menghentikan pipeline untuk hasil BLOCK.
- **Target:** `src/quality.py`
- **Output:** `run_checks(df, cfg, context=None) -> QualityReport`.
- **DoD:**
  - [x] Setiap pemeriksaan menghasilkan ID, status, severity, pesan, dan details sesuai kontrak; pemeriksaan wajib BLOCK yang tak dapat dievaluasi fail-closed (review independen Model High: PASS WITH NOTES)
  - [x] Frekuensi bulanan/triwulanan ditolak oleh pemeriksaan kontinuitas kalender harian V08 (FR-DAT-005); dites eksplisit untuk data bulanan dan triwulanan.
- **Catatan verifikasi historis T3.6:** 72 tes quality lulus; regression 658 lulus; raw manifest PASS (7 berkas); `git diff --check` bersih. Review independen Model High: PASS WITH NOTES. Pada implementasi saat itu, report menyatakan `holiday_share`, `identical_removed`, dan `breakpoints` sebagai tidak tersedia (`None`); V14 kemudian mengisi `breakpoints` untuk kandidat pada T3.12.

### T3.7 — Laporan kualitas, `gate_status`, dan proyeksi baris layak latih
- [x] **T3.7** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T3.6 | **Paralel:** Tidak
- **Tujuan:** `quality_report_<id>.json` dan keputusan Gerbang 1 per seri.
- **Langkah:**
  1. Hasilkan JSON sesuai data-spec §8.3 dan `gate_status` menurut kriteria §8.4 (≥ 365 hari; ≤ 15% hilang sebelum imputasi; celah ≤ 14 hari; imputasi ≤ 10%; ≥ 200 baris latih; ≥ 60 baris uji; tanpa breakpoint tak terjelaskan).
  2. **Proyeksi baris layak latih** (tambahan implementation-plan T3.6): hitung jumlah baris yang lolos "9 fitur + target non-NaN" per seri setelah imputasi; satu hari kosong merusak ±15 baris berikutnya. Laporkan ke manusia bila margin tipis.
- **Target:** `src/quality.py`, `data/processed/quality_report_<series_id>.json`
- **Output:** Laporan kualitas per seri dan proyeksi baris layak.
- **DoD:**
  - [x] Seri yang gagal dilaporkan beserta alasan; tidak dipaksa lolos
  - [x] Proyeksi baris layak tersimpan di laporan
- **Catatan implementasi:** `run_checks()` menyimpan `eligible_rows` berdasarkan seluruh katalog fitur, label nonmissing, dan batas train/validasi/test dari konfigurasi; target `imputed_ffill` dikeluarkan dari label. `write_quality_reports(report, output_dir)` menulis JSON deterministik per seri. Gate gagal-aman bila kriteria wajib belum terbukti; pada implementasi awal sebelum T3.12, V14 masih `not_evaluated`. Kriteria dan hasil aktual V14 dicatat pada T3.12 di bawah. Margin jumlah baris dicatat tanpa menambahkan ambang baris tipis baru.

### T3.8 — `train prepare` dan penyimpanan Lapisan 1
- [x] **T3.8** | **Prioritas:** Critical | **Estimasi:** 1,25 jam | **Dependensi:** T3.1, T3.5, T3.7 | **Paralel:** Tidak
- **Tujuan:** Titik masuk `python -m src.train prepare` (NFR-REP-002).
- **Langkah:** Buat `RunContext` (config, seed, `run_id`, logger, jalur); jalankan T3.1→T3.7 berurutan; berhenti dengan **exit 2** bila Gerbang gagal; tulis `data/processed/prices_long_clean.csv` (UTF-8, urut `series_id`,`date`, tanpa indeks); log per `run_id` ke `reports/runs/`.
- **Target:** `src/train.py` (stage_prepare), `data/processed/prices_long_clean.csv`
- **Output:** Lapisan 1 kontrak K-A.
- **DoD:**
  - [x] Dua kali jalan dari raw yang sama menghasilkan berkas identik (AC-F02.1)
  - [x] Tidak ada berkas Lapisan 1 baru bila Gerbang gagal
- **Catatan implementasi/verifikasi:** `python -m src.train prepare` memverifikasi manifest, memproses seri target, menjalankan Quality V01–V18, menulis quality report per seri, lalu hanya menyimpan CSV Layer 1 setelah gate PASS. CSV diurutkan `series_id,date`, UTF-8 tanpa indeks, dan ditulis atomik. Jalur determinisme serta penolakan tulis saat gate gagal dites. Pada raw proyek saat ini prepare berakhir exit 2 karena V14 tetap `not_evaluated`; ketiga report tersimpan dan `prices_long_clean.csv` tidak dibuat. **Catatan saat T3.8 dijalankan:** OD-05/V16 masih pending dan kemudian ditetapkan pada T3.11. PIHPS V18 tetap `not_evaluated`: data mentah seperti `12,050` diparse sebagai desimal oleh aturan umum, sedangkan `harga_rp_kg` hasil akuisisi bernilai `12050`; penafsiran sumber belum diputuskan dan nilai pembanding tidak dipakai.

## E3.4 — Validasi dan keputusan

### T3.9 — Tes unit preprocessing dan kualitas
- [x] **T3.9** | **Prioritas:** Critical | **Estimasi:** 2,5 jam | **Dependensi:** T3.5, T3.6 | **Paralel:** Ya (dengan T3.8)
- **Tujuan:** Memastikan aturan data benar pada CSV fixture kecil.
- **Langkah:** Tes parse harga/tanggal Indonesia; dedup identik vs konflik; invalid → NaN; reindex harian; `ffill` berhenti di limit 3; segmentasi pada celah > 7; `(date, series_id)` unik; determinisme dua kali jalan; perluas T16 ke `preprocessing` (tidak ada interpolasi/`bfill`/mean global); BLOCK pada tanggal tak ter-parse dan nama tak terpetakan.
- **Target:** `tests/unit/test_preprocessing.py`, `tests/unit/test_quality.py`, `tests/fixtures/*.csv`
- **Output:** Tes lulus.
- **DoD:**
  - [x] Seluruh kasus di atas lulus; fixture mencakup format tanggal bulan Indonesia
- **Catatan implementasi/verifikasi:** Bukti T3.9 tersebar di `test_preprocessing.py` (format eksplisit/nama bulan Indonesia dan tanggal gagal parse), `test_preprocessing_b.py` (parser harga dan mapping tak dikenal), `test_preprocessing_c.py` (deduplikasi konflik/identik, invalidasi, keunikan, determinisme), `test_preprocessing_d.py` (reindex harian, diagnosis, imputasi kausal, segmentasi), `test_preprocessing_t39.py` (CSV fixture, batas OD-06 per gap, serta guard T16 terhadap interpolasi/`bfill`/mean global), dan `test_quality.py` (BLOCK pada tanggal yang tidak kontinu/tidak valid). Tidak ada perubahan produksi untuk T3.9.

### T3.10 — Pemeriksaan manual dan EDA (`docs/eda-plan.md`)
- [x] **T3.10** | **Prioritas:** High | **Estimasi:** 1,5 jam | **Dependensi:** T1.7 (`SIAP EDA DENGAN PEMBATASAN`), *(dijalankan secara read-only atas `data/raw/` sebelum `T3.8`)* | **Paralel:** Tidak
- **Tujuan:** Pemeriksaan manual sekali per seri (`data-spec` §8.2) dan pelaksanaan `docs/eda-plan.md`.
- **Langkah:** Plot seri penuh, per tahun, histogram; cek acak ≥ 20 titik (stratifikasi per tahun) terhadap tampilan situs sumber; tinjau 10 lonjakan terbesar, V12/V13/V14, dan 10 celah terpanjang; bandingkan secara deskriptif terhadap PIHPS BI (bukan *ground truth*, tanpa penggabungan); tandai Desember 2026 sebagai periode parsial. EDA dijalankan *read-only* di notebook **tanpa logika produksi** (DR-06).
- **Target:** `notebooks/exploratory_analysis.ipynb`, `scripts/eda.py`, `docs/eda-report.md`, `data/reports/eda/figures/`, `data/reports/eda/metrics/`
- **Output:** Temuan EDA dan grafik/metrik terdokumentasi pada lokasi baku (`VIZ-01`–`VIZ-07`, 16 berkas metrik, dan `63/63` titik spot-check `MATCH`). *(OD-06 telah final pada 2026-12-12: `ffill(limit=3)` kausal per celah dan `nan_tolerance_in_window=0`; T3.11 menangani OD-02/OD-05/OD-08.)*
- **DoD:**
  - [x] Temuan (breakpoint V14, plateau V13, lonjakan nyata V12 vs salah input, Desember 2026 parsial, spot-check 21 tanggal / 63 poin) tercatat per seri pada `docs/eda-report.md`
  - [x] Hash `sha256` berkas `data/raw/` tidak berubah sebelum dan sesudah EDA (`scripts/verify_raw_manifest.py`: `PASS (7 file(s) verified)`)

### T3.11 — Keputusan data final (OD-02, OD-05, OD-08; OD-06 sudah ditetapkan)
- [x] **T3.11** | **Prioritas:** Critical | **Estimasi:** 0,5 jam | **Dependensi:** T3.7, T3.10 | **Paralel:** Tidak
- **Tujuan:** Mengunci keputusan data **sebelum melihat metrik model**.
- **Langkah:** Tetapkan cakupan wilayah final (OD-02), unit model (OD-08), dan ambang usia data (OD-05); OD-06 telah ditetapkan pada 2026-12-12 dan tidak menunggu T3.11. Catat keputusan baru di `DECISIONS.md` dengan format data-spec §12; bila sebagian komoditas gagal Gerbang 1, **revisi ruang lingkup eksplisit di `project-overview.md`**.
- **Target:** `data/DECISIONS.md`, `docs/project-overview.md`
- **Output:** Keputusan data terkunci.
- **DoD:**
  - [x] OD-02, OD-05, dan OD-08 berstatus ditetapkan dengan alasan; OD-06 sudah ditetapkan (lihat `data/DECISIONS.md`)
- **Catatan implementasi/verifikasi T3.11:** OD-02 ditetapkan sebagai Sumatera Utara sejak T1.5. Pemilik proyek menyetujui OD-05 pada 2026-12-14: PASS ≤ 7 hari, WARN > 7 sampai 30 hari, BLOCK > 30 hari; V16 memakai umur terhadap `retrieved_at` WIB dan inference terhadap tanggal kini WIB. V16 dan tes batasnya telah diperbarui; konfigurasi 7/30 tidak berubah. Pemilik proyek juga menetapkan OD-08 pada 2026-12-14: satu model terpisah per `series_id`, dengan algoritma dapat dipilih berbeda per seri mengikuti OML-06. Pada saat itu, ketiga seri tetap dalam cakupan karena laporan Gerbang 1 berhenti pada V14 `not_evaluated`; keputusan/kriteria V14 dan kelulusan Gate diperbarui kemudian di T3.12. Semua keputusan T3.11 terdokumentasi; belum ada model dilatih atau metrik dihitung.

### T3.12 — **[GERBANG 1]** Validasi kualitas data
- [x] **T3.12** | **Prioritas:** Critical | **Estimasi:** 0,5 jam | **Dependensi:** T3.8, T3.9, T3.10, T3.11 | **Paralel:** Tidak
- **Tujuan:** Gerbang kualitas sebelum fitur dan model. `PASS` wajib **per komoditas/seri** sebelum pemodelan memakai data riil; persetujuan OML-08 tidak menggantikannya.
- **Langkah:** Periksa checklist Gerbang 1 (data-spec §13); jalankan `train prepare` ulang dari raw; konfirmasi `gate_status = PASS` per seri yang dilanjutkan.
- **Target:** `CHANGELOG.md`, `data/DECISIONS.md`
- **Output:** Keputusan Gerbang 1.
- **DoD:**
  - [x] `train prepare` berjalan ulang tanpa galat dan hasil identik
  - [x] V01–V18 tanpa BLOCK; `quality_report` `PASS` untuk setiap seri yang dilanjutkan
  - [x] Kriteria §8.4 terpenuhi per seri; seluruh tiga seri dipertahankan dalam cakupan
- **Kriteria V14 yang ditetapkan (2026-12-14):** median 90 hari kalender sebelum/sesudah; kandidat bila perubahan absolut ≥15%; tiap jendela butuh ≥77 observasi `observed` asli positif (diturunkan dari batas missing 15%). Median dapat memakai harga positif `observed` dan `imputed_ffill`, tetapi imputasi tidak dihitung sebagai observasi asli. Kandidat berstatus WARN dan perlu adjudikasi manual; kekurangan jendela/observasi menjadi `not_evaluated` dan tetap fail-closed. Ambang perubahan berasal dari analisis 90-hari EDA T3.10, bukan tuning terhadap hasil model.
- **Catatan implementasi/verifikasi (2026-12-14):** `train prepare` berhasil dijalankan ulang dari raw dan menghasilkan output deterministik. Ketiga report memiliki `gate_status=PASS` dan tidak ada BLOCK; beras medium serta telur ayam ras mendapat V14 PASS/WARN tanpa kandidat, cabai merah keriting mendapat V14 WARN/WARN dengan rentang kandidat yang telah ditinjau pada EDA T3.10 sebagai siklus harga/pasokan, bukan patahan pelaporan/definisi. V18 tetap `not_evaluated/WARN` sebab comparator otomatis tidak tersedia; cross-check deskriptif PIHPS yang terpisah telah dilakukan dan bukan ground truth. Raw manifest tetap PASS (7 berkas). Tidak ada model dilatih atau metrik model dihitung.

---

# FASE P4 — Fitur Data Nyata dan Split (Gerbang 2)

**Tujuan:** membangun Lapisan 2 dari data nyata dan **menetapkan tanggal batas split sebelum model apa pun dilatih**. **Rujukan:** ml-spec §7, §12; architecture §5.2. **Usaha:** 4 jam.

## E4 — Fitur dan split

### T4.1 — `train features`: Lapisan 2
- [x] **T4.1** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T3.12, T2.13 | **Paralel:** Tidak
- **Tujuan:** `features_<series_id>.csv` dari fungsi fitur yang sama dengan inferensi.
- **Langkah:** Baca Lapisan 1 → `build_feature_frame` → `make_supervised`; tulis `features_<id>.csv`; catat jumlah baris dibuang dan alasannya (AC-F03.4/05); kolom `any_imputed_in_window` hanya untuk analisis sensitivitas.
- **Target:** `src/train.py` (stage_features), `data/processed/features_<series_id>.csv`
- **Output:** Lapisan 2 per seri.
- **DoD:**
  - [x] Tidak ada nilai NaN pada baris yang tersimpan; jumlah dibuang tercatat
- **Implementasi:** `train features` membaca Lapisan 1, memvalidasi tanggal harian dan status/provenance harga, lalu menggunakan `make_supervised` (yang memakai `build_feature_frame`) untuk menyusun kolom Lapisan 2 ber-target level sesuai skema data. Hanya target `observed` disimpan; nilai `imputed_ffill` tetap boleh menjadi konteks fitur masa lalu. `any_imputed_in_window` dihitung terpisah dari 30 hari sebelum target dan tidak masuk katalog fitur model. Ringkasan input, baris dibuang per alasan/status, dan baris tersimpan dicatat di log run. CSV ditulis atomik per seri.
- **Verifikasi (2026-12-14):** tes terarah `.venv` `python -m pytest tests/unit/test_train_features.py tests/unit/test_train_prepare.py tests/unit/test_no_shuffle.py tests/unit/test_import_boundaries.py -v -p no:cacheprovider --basetemp=.pytest-t41-regression-final2` — **13 passed**. Percobaan awal memperbaiki setup direktori fixture dan ekspektasi nama log sebelum rangkaian final lulus. Eksekusi `.venv` `python -m src.train features` — exit code 0; tiga seri menghasilkan masing-masing 1.026 baris, 0 NaN, seluruh target berstatus `observed`. Per seri: 1.075 input; 45 baris observed dibuang karena fitur tidak lengkap; 4 target non-observed dibuang (3 `imputed_ffill`, 1 `source_missing`); total dibuang 49. `git diff --check` bersih.

### T4.2 — Tetapkan split dan tulis ke `DECISIONS.md` (Gerbang 2)
- [x] **T4.2** | **Prioritas:** Critical | **Estimasi:** 1,0 jam | **Dependensi:** T4.1, T2.7 | **Paralel:** Tidak
- **Tujuan:** Mengunci tanggal batas **sebelum pelatihan** (OD-07).
- **Langkah:** Hitung `n_cal`, ukuran blok, `train_end`, `val_end`, `test_end`, jumlah origin validasi/uji; tulis ke `DECISIONS.md` **dengan stempel waktu** beserta `config_hash`; seri yang tak memenuhi minimum **ditolak** dan dilaporkan.
- **Target:** `src/train.py`, `data/DECISIONS.md`
- **Output:** Entri keputusan split dan `SplitPlan` tersimpan.
- **DoD:**
  - [x] Uji ≥ 66 hari/60 origin; validasi ≥ 36 hari/30 origin; latih ≥ 200 baris layak
  - [x] Entri `DECISIONS.md` mendahului pelatihan pertama

### T4.3 — `train check` dan T09 data nyata
- [x] **T4.3** | **Prioritas:** Critical | **Estimasi:** 0,75 jam | **Dependensi:** T4.2 | **Paralel:** Tidak
- **Tujuan:** Menegakkan Gerbang 3 di CLI dan memverifikasi split nyata.
- **Langkah:** Implementasi sub-perintah `check` (menjalankan `pytest -m leakage`); jalankan T09 pada data nyata; buat `select` menolak berjalan bila `check` belum lulus atau entri split di `DECISIONS.md` tidak ada.
- **Target:** `src/train.py`, `tests/unit/test_splits.py`
- **Output:** `train check` dan T09 nyata lulus.
- **DoD:**
  - [x] T09 nyata: latih < validasi < uji, tanpa tumpang tindih target
  - [x] Seluruh tes `leakage` lulus ulang pada kode saat ini
- **Implementasi:** `train check` menjalankan `pytest -m leakage` pada interpreter aktif, memverifikasi ulang target Lapisan 2 terhadap `SplitPlan` tiap seri, lalu mencatat status Gerbang 3 di `reports/runs/gate3_check.json`. Status terikat pada fingerprint kode/tes dan `config_hash`; perubahan kode atau konfigurasi membuatnya kedaluwarsa. `train select` memeriksa status tersebut dan entri T4.2 di `DECISIONS.md`, lalu menolak bila prasyarat belum terpenuhi. Saat prasyarat terpenuhi, perintah menyatakan seleksi belum tersedia sampai kerangka T5.2 dibuat.
- **Verifikasi (2026-12-14):** `.venv` `python -m pytest tests/unit/test_train_check.py tests/unit/test_train_split.py tests/unit/test_splits.py -q -p no:cacheprovider --basetemp=.pytest-t43-focused` — **11 passed**. `.venv` `python -m src.train check` menjalankan tes leakage terkini: **21 passed, 750 deselected**, dan T09 nyata lulus untuk tiga seri tanpa target tumpang tindih (latih/validasi/uji = 712/157/157; origin validasi/uji = 151/151 per seri). `python -m src.train select` memverifikasi Gerbang 2/3 lalu berhenti dengan exit code 1 karena implementasi seleksi adalah T5.2. Tidak ada training.

### T4.4 — **[GERBANG 2]** Validasi split
- [x] **T4.4** | **Prioritas:** Critical | **Estimasi:** 0,75 jam | **Dependensi:** T4.3 | **Paralel:** Tidak
- **Tujuan:** Tinjauan manusia atas kelayakan baris latih dan split.
- **Langkah:** Periksa checklist Gerbang 2; laporkan margin baris layak ke manusia (H7); perbarui `CHANGELOG.md`.
- **Target:** `CHANGELOG.md`, `data/DECISIONS.md`
- **Output:** Persetujuan melanjutkan ke P5.
- **DoD:**
  - [x] Ukuran blok memenuhi minimum untuk setiap seri yang dilanjutkan (atau seri ditolak dan dilaporkan)
  - [x] Tanggal batas tertulis sebelum `select` pertama
- **Bukti tinjauan H7:** seluruh tiga seri berstatus Gerbang 1 `PASS`; masing-masing mencatat 712 label latih layak (minimum 200; margin +512), validasi 157 hari/151 origin (minimum 36 hari/30 origin; margin +121 hari/+121 origin), dan uji 157 hari/151 origin (minimum 66 hari/60 origin; margin +91 hari/+91 origin). OD-07 dicatat pukul 14:35:01 UTC sebelum pemeriksaan `select` pertama pukul 14:50:21 UTC. Tidak ada seri yang ditolak.
- **Persetujuan (2026-12-14):** pemilik proyek menyetujui hasil Gerbang 2 dan mengizinkan P5 dimulai. Persetujuan tercatat di `data/DECISIONS.md`; tidak ada training pada T4.4.

---

# FASE P5 — Pelatihan, Evaluasi, Seleksi, dan Penguncian (Gerbang 4)

**Tujuan:** membandingkan semua kandidat pada **validasi saja** dengan evaluasi rekursif, memilih model per seri, dan mengunci pilihan. **Uji akhir tertutup.** **Rujukan:** ml-spec §5, §8, §9, §12 langkah 4–8. **Usaha:** 24 jam.

## E5.1 — Baseline dan model awal

### T5.1 — Evaluasi baseline dan uji kewarasan alat ukur
- [x] **T5.1** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T4.4, T2.10 | **Paralel:** Tidak
- **Tujuan:** Memastikan alat ukur benar sebelum model dievaluasi (S-4).
- **Langkah:** Evaluasi naive dan seasonal naive (opsional, ml-spec §5.1) pada origin validasi; periksa: tujuh nilai konstan, `MAE_h` tumbuh wajar terhadap `h`, `n_h` sesuai perkiraan; simpan tabel baseline validasi.
- **Target:** `src/train.py` (stage_select), `reports/`
- **Output:** Tabel baseline validasi.
- **DoD:**
  - [x] Hasil naive sesuai harapan (konstan = `y(T)`); anomali ditelusuri sebelum lanjut
- **Hasil T5.1 (2026-12-14):** `train select` mengevaluasi naive dan seasonal naive melalui jalur rolling-origin rekursif bersama pada validasi saja, lalu menyimpan tabel dan ringkasan sanity lokal di `reports/` (diabaikan Git). Ketiga seri memperoleh `n_h=151` untuk setiap H1–H7. Prediksi naive konstan sama dengan `y(T)` pada semua 1.057 pasangan per seri; MAE per horizon cocok dengan hitung manual. MAE naive H1→H7 meningkat pada semua seri; rasio validasi beras 1,286, cabai 3,784, telur 1,605. Variasi beras H5 di bawah H4 sebesar Rp1,086 (rata-rata): penelusuran per origin menunjukkan 74 origin galat absolutnya menurun dan 75 meningkat, selisih total hanya -Rp164; tidak menunjukkan kerusakan hitung. Rasio beras validasi lebih rendah daripada tolok ukur EDA seluruh deret (~1,6×) karena periode dan populasi pengukuran berbeda; nilai EDA bukan ambang. Tidak memakai target uji.

### T5.2 — Kerangka `stage_select` dan penegakan prasyarat
- [x] **T5.2** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T4.3 | **Paralel:** Ya (dengan T5.1)
- **Tujuan:** Orkestrasi `train select` yang idempoten dan menolak bila prasyarat tak terpenuhi.
- **Langkah:** `RunContext` dipakai ulang; `select` menolak bila Gerbang 3 (`check`) atau entri split tidak ada; semua hasil ditulis ke `reports/`; log per `run_id`; seed dari `Config`; tidak memuat uji akhir (K7).
- **Target:** `src/train.py`
- **Output:** Sub-perintah `select` terkontrol.
- **DoD:**
  - [x] Menjalankan ulang dengan masukan dan seed sama menghasilkan keluaran identik
  - [x] Data uji akhir tidak dimuat pada jalur `select`
- **Hasil T5.2 (2026-12-14):** Orkestrasi `select` menggunakan `RunContext`, menulis dua artefak validasi secara atomik di `reports/`, dan mencatat `run_id`, seed Config, serta `config_hash` pada log per-run. Seed dicatat untuk keterlacakan; baseline sendiri deterministik dan tidak memakai generator acak. Waktu Gate 3 tidak dimasukkan ke laporan deterministik; fingerprint sumber/config menjadi bukti prasyarat yang stabil. Tes menjalankan stage dua kali dan membandingkan byte laporan, menguji penolakan bukti Gerbang 3 kedaluwarsa, serta memberi harga uji nonnumerik setelah `val_end` untuk membuktikan evaluator hanya menerima riwayat validasi. Verifikasi: 8 tes fokus, `train check` (21 tes leakage dan T09 nyata), dan `train select` aktual pada tiga seri dengan 151 origin per seri.

### T5.3 — Latih tiga algoritma konfigurasi awal dan evaluasi validasi
- [x] **T5.3** | **Prioritas:** Critical | **Estimasi:** 3,0 jam | **Dependensi:** T5.1, T5.2 | **Paralel:** Tidak
- **Tujuan:** Tabel perbandingan awal pada split yang sama (AC-F04.1, AC-F04.2).
- **Langkah:** Latih Linear Regression, RF, GB (nilai awal ml-spec §5) pada `target ≤ train_end`; evaluasi rekursif pada origin validasi; ukur MAE/RMSE/MAPE per horizon; `random_state=42`.
- **Target:** `src/train.py`, `reports/`
- **Output:** Tabel model × horizon pada validasi.
- **DoD:**
  - [x] Semua kandidat memakai split dan origin yang identik
  - [x] Waktu pelatihan tercatat (dasar NFR-PERF-004)
- **Hasil T5.3 (2026-12-15):** `train select` melatih Linear Regression, Random Forest, dan Gradient Boosting B0 untuk masing-masing tiga seri pada 712 label sampai `train_end=2026-01-30`; evaluasi rekursif memakai 151 origin dan 1.057 pasangan yang sama per kandidat/seri. Tabel metrik per horizon, macro, dan pooled tersimpan lokal di `reports/model_validation.csv` (diabaikan Git). Durasi `fit` dicatat di `reports/runs/<run_id>.log` untuk tiap seri/model. Seed berasal dari konfigurasi (42), nilai awal RF/GB dipetakan dari ml-spec ke konfigurasi setelah persetujuan; tidak ada tuning atau akses target uji.

### T5.4 — Pemeriksaan alarm "hasil terlalu bagus"
- [x] **T5.4** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T5.3 | **Paralel:** Tidak
- **Tujuan:** Mendeteksi kemungkinan leakage sebelum tuning (ml-spec §10.2).
- **Langkah:** Implementasikan pemeriksaan otomatis pada hasil validasi: skill vs naive `h=1` > **25%** (ml-spec §10.2 dan keputusan disetujui di `DECISIONS.md` §3; menggantikan angka 50% yang sudah usang di rincian task ini), serta `MAE_h7 <= MAE_h1`. Nilai dan status alarm dicatat per seri/model dalam laporan lokal. Dua indikator kualitatif (“validasi jauh di atas latih” dan “prediksi H1 hampir identik”) tidak dinilai sampai ada ambang/prosedur yang disetujui; jangan mengarang kriteria. Alarm adalah pemicu investigasi, bukan bukti leakage atau kriteria pemilihan. Bila ada alarm → **hentikan sebelum tuning, periksa T01–T03, tanya manusia**; catat hasil penelusuran di `DECISIONS.md`.
- **Target:** `src/evaluate.py`, `src/train.py`, `data/DECISIONS.md`
- **Output:** `reports/leakage_alarm_validation.json` (lokal/diabaikan Git), alarm per seri/model.
- **DoD:**
  - [x] Tidak ada alarm aktif, atau alarm ditelusuri dan dijelaskan secara tertulis
- **Hasil T5.4 (2026-12-15):** `train select` menulis `reports/leakage_alarm_validation.json` berdasarkan validasi saja. Sembilan kandidat (tiga model × tiga seri), masing-masing 151 origin/1.057 pasangan, tidak memicu alarm: skill H1 berada pada −25,69% hingga +8,78% (batas alarm >25%), dan seluruh `MAE_h7 > MAE_h1`. Kriteria mengikuti ml-spec §10.2; indikator kualitatif tanpa ambang disepakati tidak dinilai. Status agregat `clear`; tidak memakai target uji atau menjalankan tuning.

## E5.2 — Tuning dan seleksi

### T5.5 — Tuning Random Forest
- [x] **T5.5** | **Prioritas:** High | **Estimasi:** 2,5 jam | **Dependensi:** T5.4 | **Paralel:** Ya (dengan T5.6, T5.8)
- **Tujuan:** Grid 18 kombinasi (`max_depth`, `min_samples_leaf`, `max_features`).
- **Langkah:** Kriteria `MAE_macro` rekursif 7 hari pada validasi; tanpa `KFold` acak/`GridSearchCV` acak; simpan semua kombinasi dan skornya. Bila total waktu terlalu lama, kurangi grid **sebelum** melihat hasil.
- **Target:** `src/train.py`, `reports/tuning_<series_id>.csv`
- **Output:** Hasil tuning RF.
- **DoD:**
  - [x] Hanya data latih/validasi dipakai; semua kombinasi tercatat
- **Hasil T5.5 (2026-12-15):** `python -m src.train tune-rf` menjalankan grid penuh 18 kombinasi untuk masing-masing tiga seri; setiap kandidat dilatih hanya pada 712 target sampai `train_end=2026-01-30` dan dievaluasi rekursif pada validasi (151 origin, 1.057 pasangan). Masing-masing laporan `reports/tuning_<series_id>.csv` memuat 162 baris: 18 konfigurasi × H1–H7, macro, dan pooled. Output lokal diabaikan Git. Semua hasil memakai konfigurasi, seed, split, dan pasangan origin yang sama; tidak memakai target uji.
- **Rerun T5.5 setelah B* (2026-12-15):** setelah T5.8 mengunci varian per seri/model, `python -m src.train tune-rf` dijalankan ulang penuh (run `20261215T095601385845Z`), 18 konfigurasi × 3 seri. Enam laporan `reports/tuning_rf_<series_id>.csv` berisi 162 baris per seri dan mengunci `target_mode`, subset fitur, serta varian B* dari `reports/ablation_summary.json`. Setiap kandidat memakai 712 target latih, 151 origin/1.057 pasangan validasi, seed 42, dan hash konfigurasi yang sama; tidak menggunakan target uji.

### T5.6 — Tuning Gradient Boosting
- [x] **T5.6** | **Prioritas:** High | **Estimasi:** 2,0 jam | **Dependensi:** T5.4 | **Paralel:** Ya (dengan T5.5, T5.8)
- **Tujuan:** Grid 12 kombinasi (`n_estimators`, `learning_rate`, `max_depth`).
- **Langkah:** Seperti T5.5; **tanpa** `n_iter_no_change`/`validation_fraction`.
- **Target:** `src/train.py`, `reports/tuning_<series_id>.csv`
- **Output:** Hasil tuning GB.
- **DoD:**
  - [x] Hanya data latih/validasi dipakai; semua kombinasi tercatat
- **Hasil T5.6 (2026-12-15):** `python -m src.train tune-gb` menjalankan grid penuh 12 konfigurasi Gradient Boosting untuk masing-masing tiga seri; tiap kandidat dilatih pada 712 target hingga `train_end=2026-01-30` dan dievaluasi rekursif di validasi dengan 151 origin/1.057 pasangan. Setiap laporan `reports/tuning_gb_<series_id>.csv` memuat 108 baris (12 konfigurasi × H1–H7, macro, pooled). Parameter tetap berasal dari konfigurasi; tidak menggunakan early stopping/validasi acak. Semua laporan lokal diabaikan Git dan tidak ada target uji yang dipakai.
- **Rerun T5.6 setelah B* (2026-12-15):** `python -m src.train tune-gb` dijalankan ulang penuh (run `20261215T115152900753Z`), 12 konfigurasi × 3 seri. Setiap laporan `reports/tuning_gb_<series_id>.csv` berisi 108 baris dan memakai `target_mode`, subset fitur, serta varian B* untuk seri/model terkait. Metadata memverifikasi 712 target latih, 151 origin/1.057 pasangan validasi, seed 42, dan hash konfigurasi aktif; tidak ada early stopping, validasi acak, atau target uji.

### T5.7 — CV expanding-window dan stabilitas (K4a/K4b)
- [x] **T5.7** | **Prioritas:** High | **Estimasi:** 2,5 jam | **Dependensi:** T5.5, T5.6, KK-05 diputuskan | **Paralel:** Tidak
- **Tujuan:** Mengukur stabilitas antarlipatan dan antarhorizon.
- **Langkah:** **Putuskan `K` dan panjang blok sebelum melihat hasil** (pada data ±365 hari, turunkan `K` ke 3 bila blok tak muat; catat di `DECISIONS.md`); jalankan CV kronologis pada latih+validasi; hitung K4a (model < naive di ≥ 75% lipatan) dan K4b (tidak ada `MAE_h` > 1,10 × naive).
- **Target:** `src/splits.py`, `src/train.py`
- **Output:** Statistik stabilitas per kandidat.
- **DoD:**
  - [x] Konfigurasi CV tercatat sebelum hasil dilihat; uji akhir tidak terlibat
- **Hasil T5.7 awal (2026-12-15):** CV expanding-window K=4 dengan blok 60 hari diputuskan di KK-05 sebelum run; baseline awal dan grid RF/GB dievaluasi sebelum T5.8 mengunci B*.
- **Rerun T5.7 selaras B* (2026-12-16):** `python -m src.train cv-stability` kini membaca kontrak B* dari laporan T5.8 dan laporan tuning T5.5/T5.6, lalu melatih tiap kandidat grid dengan subset fitur dan `target_mode` B* pada setiap fold. Run `20261215T122257796689Z` selesai untuk tiga seri: 33 kandidat ML per seri (LR awal, RF/GB awal B0, dan 18 RF + 12 GB hasil tuning B*) × empat fold; laporan lokal `reports/cv_stability.csv` berisi 396 baris. Tiap fold memiliki 54 origin; fold 1 memiliki 371 pasangan setelah label imputasi dikecualikan dan fold 2–4 masing-masing 378. Audit mencocokkan fitur/mode/varian B* terhadap laporan ablasi dan tuning; config hash, seed, ambang 0,75/1,10, dan batas akhir `val_end=2026-07-06` juga cocok. Semua laporan hanya memakai latih+validasi. Tidak ada kandidat B* yang lulus K4a (0,75 win rate); K4b lulus untuk 22 kandidat Beras, 9 Cabai, dan 10 Telur. Karena tidak ada yang lulus K4a, tidak ada kandidat B* yang lulus K4a+K4b bersama-sama; hasil ini diteruskan apa adanya ke T5.9. Verifikasi: 16 tes fokus lulus, audit CV B* lulus, dan `train check` lulus dengan 21 tes leakage/T09. CSV/JSON tetap lokal dan diabaikan Git.

### T5.8 — Ablasi E1–E3 (opsional)
- [x] **T5.8** | **Prioritas:** Low | **Estimasi:** 3,0 jam | **Dependensi:** T5.4 | **Paralel:** Ya (dengan T5.5, T5.6)
- **Tujuan:** Menguji `diff_lag1` (E1), tanpa `month` (E2), tanpa `day_of_week` (E3) hanya pada validasi.
- **Langkah:** Jalankan varian; kembalikan prediksi `diff_lag1` ke Rupiah; catat hasil (jawab OML-01, OML-05). **[BOLEH DIPANGKAS]** (dampak dinyatakan di laporan).
- **Target:** `src/train.py`, `reports/tuning_<series_id>.csv`
- **Output:** Baris varian di tuning/seleksi.
- **DoD:**
  - [x] Varian hanya masuk model final bila terbukti lebih baik pada validasi, atau dilewati dengan alasan tercatat
- **Hasil T5.8 (2026-12-15):** `python -m src.train ablate` menjalankan protokol awal B0 → E1 → E2/E3 → E2+E3 hanya pada validasi; run final setelah kode stabil adalah `20261215T094514196888Z`. E1 memakai target `diff_lag1` dan prediksinya dinilai dalam Rupiah melalui `rolling_origin_eval`; B* ditetapkan per seri × algoritma sesuai ambang konfigurasi 0,98/1,02. E1 hanya diadopsi Cabai–Gradient Boosting; B* lainnya: Beras LR=E23, RF=E23, GB=E2; Cabai LR=E23, RF=E2; Telur LR/RF/GB=E23. Semua varian yang diwajibkan (termasuk yang ditolak) dicatat dengan alasan di `reports/tuning_<series_id>.csv`; laporan memuat 117/126/126 baris dan hanya split validation (151 origin, 1.057 pasangan per kandidat). Audit mandiri mengonfirmasi config hash, ambang, urutan pembanding, dan varian terpilih. Verifikasi: 63 tes fokus lulus; `train check` lulus dengan 21 tes leakage dan T09 untuk ketiga seri. Run ulang T5.5/T5.6 setelah B* sukses dan audit metadata enam laporan lulus. Ambang tidak diubah dan target uji tidak dipakai. Keputusan hasil dicatat di `data/DECISIONS.md`; keluaran laporan diabaikan Git.
- **Catatan dependensi T5.9:** laporan CV K4a/K4b T5.7 yang sudah ada dibuat untuk kandidat B0. Karena T5.5/T5.6 kini direrun memakai B*, bukti K4 untuk kandidat B* belum tersedia. Jalankan ulang T5.7 pada kandidat hasil tuning B* sebelum T5.9; checklist T5.7 berstatus selesai untuk run B0 sebelumnya, bukan validasi ulang B*.

### T5.9 — Seleksi K1–K6 per seri
- [x] **T5.9** | **Prioritas:** Critical | **Estimasi:** 3,0 jam | **Dependensi:** T5.5, T5.6, T5.7, T5.8 (bila dikerjakan) | **Paralel:** Tidak
- **Tujuan:** Pilih model per seri dengan kriteria berurutan (ml-spec §9.3).
- **Langkah:** Jalankan `python -m src.train select-models` setelah baseline, ablasi B*, tuning RF/GB, dan CV B* terbaru tersedia. Terapkan K1 (kelayakan teknis), K2 (kategori "lebih baik dari naive" ≥ 5%), K3 (`MAE_macro` validasi terendah), K4a/b, K5 (konsistensi RMSE/MAPE), K6 (pemutus seri ±2%: LR → RF → GB); bila tidak ada ML yang mengalahkan naive, tetap pilih kandidat teknis terbaik dan tulis `beats_naive=false` (OML-04). Bila K2 lulus tetapi semua kandidat gagal K4, tetap pilih menurut K3/K6 dan tandai kegagalan K4; ambang tidak dilonggarkan. Tulis `model_selection_<id>.json` (`locked: false`) beserta alasan tiap kriteria.
- **Target:** `src/train.py`, `reports/model_selection_<series_id>.json`
- **Output:** Keputusan seleksi per seri.
- **DoD:**
  - [x] Alasan tiap kriteria tertulis; Random Forest tidak dinyatakan terbaik tanpa bukti (AC-F04.5)
- **Catatan implementasi:** K4 T5.7 juga harus memuat Linear Regression dengan fitur/target B* hasil T5.8; baseline LR B0 tidak mewakili kandidat final. Perubahan T5.9 menambahkan LR-B* ke grid fold CV. Laporan CV yang ada harus dibuat ulang sebelum seleksi.
- **Hasil T5.9 (2026-12-17):** `python -m src.train select-models` membuat tiga laporan `model_selection_<series_id>.json`, masing-masing mencakup 31 kandidat (LR B* + 18 RF + 12 GB), split validasi dan CV latih+validasi, serta status `locked: false`. Hash konfigurasi `88ed4d217b02e1a5508b5be2a1a289672d70f913185b27fd55b763ee8dd6cb04`; Gerbang 3 lulus 21 pemeriksaan leakage/T09 untuk ketiga seri. Semua 31 kandidat per seri memiliki bukti K1–K6. Tidak ada kandidat mengalahkan naive pada K2; K4a dan K4b juga lulus 0 kandidat per seri. Sesuai keputusan fallback, laporan meneruskan kandidat teknis terbaik dengan `beats_naive=false`, tanpa melonggarkan ambang: Beras=`RandomForest_rf_18`, Cabai=`LinearRegression_Bstar`, Telur=`GradientBoosting_gb_03`. Pemilihan RF untuk Beras berdasarkan peringkat MAE/tie-break yang tercatat, bukan klaim bahwa RF unggul umum; RMSE/MAPE dan kegagalan K2/K4 ikut ditampilkan. Tes fokus: 8 lulus; `py_compile`, `train --help`, dan `git diff --check` lulus. Artefak laporan tetap lokal dan diabaikan Git.

## E5.3 — Penguncian

### T5.10 — `train lock` dan `--confirm-lock`
- [x] **T5.10** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T5.9 | **Paralel:** Tidak
- **Tujuan:** Mengunci seleksi sebelum uji akhir (Gerbang 4).
- **Langkah:** Tandai `locked: true`, simpan `config_hash`, `data_spec_version`, hash komit (bila git; OA-08); `train all` berhenti di `lock` menunggu `--confirm-lock`; catat di `DECISIONS.md`.
- **Target:** `src/train.py`, `reports/model_selection_<series_id>.json`, `data/DECISIONS.md`
- **Output:** Seleksi terkunci.
- **DoD:**
  - [x] Perubahan `config_hash` setelah kunci terdeteksi
- **Hasil T5.10 (2026-12-17):** tambahkan `train lock` yang memvalidasi laporan lengkap per seri, mencocokkan hash konfigurasi aktif, lalu memperbarui laporan secara atomik dengan `locked`, versi data, hash commit, dan status kebersihan worktree. `validate_selection_lock` menolak laporan belum terkunci atau hash yang berubah. `train all` menjalankan tahapan sampai seleksi dan berhenti di batas Gerbang 4; pemanggilan ulang dengan `--confirm-lock` hanya mengunci laporan yang ditinjau. Tiga laporan T5.9 lokal berhasil dikunci dengan hash konfigurasi `88ed4d217b02e1a5508b5be2a1a289672d70f913185b27fd55b763ee8dd6cb04`, data-spec `0.2`, commit `246dcda0f7533db889740ad910a8da390d4b89a1`; worktree ditandai kotor (peringatan OA-08). Verifikasi: 7 tes unit fokus lulus, `py_compile` dan bantuan CLI berhasil. Tidak membuka data uji.

### T5.11 — Tes penegakan Gerbang 4 dan reproduksibilitas
- [x] **T5.11** | **Prioritas:** Critical | **Estimasi:** 1,0 jam | **Dependensi:** T5.10 | **Paralel:** Tidak
- **Tujuan:** Membuktikan `final` tidak dapat dijalankan prematur (K7, K10).
- **Langkah:** Coba menjalankan `final` **sebelum** `lock` dan setelah mengubah satu ambang → harus ditolak (exit 3); jalankan ulang T11 (seed sama → hasil identik) dan T16 pada kode saat ini.
- **Target:** `tests/integration/test_train_gates.py`
- **Output:** Tes lulus.
- **DoD:**
  - [x] `final` menolak tanpa kunci dan saat `config_hash` berubah
- **Hasil T5.11 (2026-12-17):** tambahkan gerbang `final` yang memeriksa semua seri dan memetakan kunci hilang ke `E-SELECTION-NOT-LOCKED` serta hash berubah ke `E-LOCK-VIOLATION` (keduanya exit 3). Tes integrasi mencakup CLI pada kedua kondisi; tahap metrik final tetap ditunda ke T6.1. T11 dan T16 dijalankan ulang pada kode saat ini. Verifikasi: 7 tes fokus lulus, termasuk dua tes integrasi Gerbang 4, tiga tes lock T5.10, T11, dan T16; `py_compile`, bantuan CLI, dan `git diff --check` berhasil. Tidak ada data uji dibaca.

### T5.12 — **[GERBANG 4]** Validasi penguncian
- [x] **T5.12** | **Prioritas:** Critical | **Estimasi:** 0,5 jam | **Dependensi:** T5.11 | **Paralel:** Tidak
- **Tujuan:** Tinjauan manusia **sebelum uji akhir dibuka** (H10).
- **Langkah:** Periksa checklist Gerbang 4; laporkan temuan negatif (bila ada) apa adanya; perbarui `CHANGELOG.md`.
- **Target:** `CHANGELOG.md`, `data/DECISIONS.md`
- **Output:** Persetujuan membuka uji akhir.
- **DoD:**
  - [x] Semua kandidat dievaluasi pada split dan origin yang sama
  - [x] `tuning_<id>.csv` dan `model_selection_<id>.json` (terkunci) ada
  - [x] Tidak ada tuning/pemilihan memakai uji akhir
  - [x] Persetujuan pemilik proyek untuk membuka split uji dicatat di `data/DECISIONS.md`
- **Analisis Gerbang 4 (2026-12-18):** audit mencakup Beras, Cabai, dan Telur. Ketiga laporan seleksi terkunci, memakai config hash `88ed4d217b02e1a5508b5be2a1a289672d70f913185b27fd55b763ee8dd6cb04`, dan berisi 31 kandidat per seri. Semua laporan tuning berlabel validation dan memakai 151 origin pada rentang `2026-01-30` sampai `2026-06-29`; audit mencocokkan metrik MAE seluruh 93 kandidat dengan laporan tuning tanpa selisih. CV memakai train plus validation, empat fold dengan 54 origin per fold, berakhir pada `val_end=2026-07-06`. Tidak ditemukan penggunaan split uji untuk tuning/seleksi atau keluaran evaluasi final.
- **Temuan dan persetujuan:** Gerbang 3 lulus 21 tes leakage/T09 dengan fingerprint kode saat ini `21ed749dbf59e9c141cbeabc84c156e67212e33ec542ac3b96f2c5d02bac4c1`. CV dan laporan seleksi masih membawa fingerprint sebelumnya `f1b02ff55505015a8b6da9241b5d0910f4c57cbf1c290ac3b96f2c5d02bac4c1`; upaya `train all` berhenti saat tuning RF Cabai setelah `rf_05`. Temuan ini dilaporkan kepada pemilik proyek. Atas instruksi eksplisit pemilik untuk membuka split uji, Gerbang 4 disetujui untuk membuka split uji bagi evaluasi T6.1. Evaluasi metrik/prediksi uji belum dijalankan; T09 hanya memeriksa kronologi dan jumlah baris split.

---

# FASE P6 — Uji Akhir dan Artefak Joblib

**Tujuan:** menghitung metrik uji akhir **satu kali**, lalu menghasilkan artefak yang dapat ditelusuri. **Rujukan:** ml-spec §7.5, §9.5, §11; architecture §9; requirements F-06. **Usaha:** 8 jam.

> **Catatan paralelisme:** T6.3 dan T6.4 (`artifacts.py`) hanya bergantung pada kontrak tipe dan inti murni, sehingga **dapat dikerjakan sejak Gerbang 3, paralel dengan P5**. T6.1 menunggu Gerbang 4.

## E6.1 — Uji akhir

### T6.1 — `train final`: uji akhir semua kandidat
- [x] **T6.1** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T5.12 | **Paralel:** Tidak
- **Tujuan:** Metrik uji akhir yang jujur untuk **semua** kandidat (ml-spec §9.5).
- **Langkah:** Tolak jalan bila belum terkunci atau `config_hash` berubah; latih ulang pada `target ≤ val_end` dengan hiperparameter terkunci; evaluasi rekursif pada origin uji; hitung MAE/RMSE/MAPE/ME per horizon + macro + pooled + `n_h`, skill vs naive, kategori; sensitivitas dengan/tanpa target imputasi; bila alarm T5.4 aktif, wajibkan `--acknowledge-suspicious`. Bila hasil jelek: **jangan menyetel ulang**; bila bug ditemukan dan uji diulang, catat alasannya.
- **Target:** `src/train.py` (stage_final), `reports/`
- **Output:** Tabel metrik uji akhir per model × komoditas × horizon.
- **DoD:**
  - [x] Uji akhir dijalankan satu kali per versi terkunci *(run metrik berhasil `20261217T222457003024Z`, config hash terkunci; percobaan sebelumnya terhenti karena bug implementasi dan alasannya dicatat di `data/DECISIONS.md`, sesuai pengecualian task untuk pengulangan akibat bug)*
  - [x] Pernyataan lebih baik/setara/lebih buruk dari naive tersedia per model dan komoditas (AC-F05.6)
- **Implementasi:** `train final` menolak lock/hash/alarm yang tidak valid, membatasi eksekusi satu kali per lock dengan marker, refit seluruh 31 kandidat per seri sampai `val_end` menggunakan parameter terkunci, dan mengevaluasi rekursif pada origin uji bersama baseline naive. Hasil metrik menggabungkan sensitivitas target imputasi dengan label status; keluaran CSV/JSON atomik dan tetap lokal/diabaikan Git.
- **Hasil run final (2026-12-18):** 3 seri × 31 kandidat ML + naive; 151 origin × 7 horizon dan 1.057 pasangan per model/seri. Perbandingan kandidat terpilih pada MAE macro: Beras `RandomForest_rf_18` Rp60,48 vs naive Rp68,61 (lebih baik, skill 11,86%); Cabai `LinearRegression_Bstar` Rp2.759,92 vs Rp2.747,77 (setara, skill −0,44%); Telur `GradientBoosting_gb_03` Rp175,90 vs Rp192,91 (lebih baik, skill 8,82%). Evaluasi seluruh kandidat: Beras 28 lebih baik/3 setara; Cabai 30 lebih buruk/1 setara; Telur 20 lebih baik/11 setara. Label imputasi pada seluruh pasangan target uji adalah observed, jadi sensitivitas include/exclude imputasi identik.
- **Artefak lokal:** `reports/final_evaluation_metrics.csv` (1.728 baris metrik; MAE/RMSE/MAPE/ME dalam Rp/kg, `n`, `n_mape`, skill dan kategori per horizon/macro/pooled) serta `reports/final_evaluation_summary.json` (status, hash, window, unit, klasifikasi semua kandidat). Run `20261217T222457003024Z`; jendela target uji `2026-07-07`–`2026-12-10`.
- **Verifikasi:** `.venv` `python -m py_compile src/train.py`; `python -m pytest tests/integration/test_train_gates.py tests/unit/test_train_model_selection.py -q -p no:cacheprovider --basetemp=.pytest-t61-threaded-focused` — 6 passed; `git diff --check` berhasil. Audit keluaran memastikan 32 model/seri, 151 observasi per horizon/model, kedua sensitivitas, dan klasifikasi seluruh kandidat. Tidak ada tuning pasca-uji.

### T6.2 — Bootstrap blok untuk CI selisih MAE (opsional)
- [ ] **T6.2** | **Prioritas:** Low | **Estimasi:** 0,75 jam | **Dependensi:** T6.1 | **Paralel:** Ya (dengan T6.5, T6.6)
- **Tujuan:** Ketidakpastian estimasi metrik (origin berautokorelasi).
- **Langkah:** *Moving block bootstrap* (panjang blok 10, `n_boot=2000`, seed 42) pada origin; CI 95% selisih MAE vs naive. **[BOLEH DIPANGKAS]**.
- **Target:** `src/evaluate.py`
- **Output:** CI di laporan.
- **DoD:**
  - [ ] CI tersedia atau pemangkasan dinyatakan di laporan

## E6.2 — Artefak

### T6.3 — `artifacts.save_bundle`
- [x] **T6.3** | **Prioritas:** Critical | **Estimasi:** 1,25 jam | **Dependensi:** T2.13, T0.3 | **Paralel:** Ya (dengan P5)
- **Tujuan:** Penyimpanan artefak atomik dan dapat diverifikasi (F-06).
- **Langkah:** `validate_metadata` (kunci gabungan data-spec §4.4 + ml-spec §11 + architecture §9.2); `joblib.dump` payload dict (`bundle_format_version`, `model`, `metadata`) ke berkas sementara (`compress=3`); hitung sha256 dan tulis sidecar `.meta.json`; `os.replace` atomik; verifikasi muat ulang di **proses baru** (subprocess) dengan prediksi 7 hari identik; pindahkan versi lama ke `models/archive/`; tambahkan entri `CHANGELOG.md`; gagal di langkah mana pun → hapus berkas sementara, artefak lama utuh.
- **Target:** `src/artifacts.py`
- **Output:** `save_bundle`.
- **DoD:**
  - [x] Nama berkas `model_{series_id}.joblib` (hanya `[a-z0-9_]`)
  - [x] Tidak ada artefak setengah jadi pada kegagalan simulasi
- **Implementasi:** `src/artifacts.py` memvalidasi metadata gabungan data-spec/ml-spec dan `ForecastSpec`; menyimpan payload versi 1 dengan kompresi joblib 3, SHA-256, ukuran, serta sidecar registry. Bundle diverifikasi dengan prediksi 7 hari dalam proses Python baru sebelum dipublikasikan. Penggantian bundle lama mengarsipkan pasangan artefak/sidecar dan melakukan rollback bila commit aktif atau arsip gagal.
- **Verifikasi:** `.venv` `python -m py_compile src/artifacts.py tests/unit/test_artifacts_save.py`; `.venv` `python -m pytest tests/unit/test_artifacts_save.py tests/unit/test_schemas.py tests/unit/test_import_boundaries.py -q -p no:cacheprovider --basetemp=.pytest-t63-artifacts-final2`: 53 passed. `git diff --check` berhasil. Tes mencakup metadata invalid, nama file, muat ulang subprocess, arsip versi sebelumnya, kegagalan sidecar/arsip/verifikasi, pemulihan versi aktif, dan pembersihan file sementara.

### T6.4 — `artifacts.load_bundle` dan `FrozenEstimator`
- [x] **T6.4** | **Prioritas:** Critical | **Estimasi:** 1,25 jam | **Dependensi:** T6.3 | **Paralel:** Ya (dengan P5)
- **Tujuan:** Pemuatan aman untuk inferensi (FR-ART-004/005/007, NFR-SEC-002/003).
- **Langkah:** Jalur dibangun dari `series_id` tervalidasi + `models_dir` dan diverifikasi `resolve()` tetap di dalam `models/`; cek berkas ada → sha256 dan ukuran cocok sidecar → `joblib.load` (gagal → `ArtifactCorruptError`) → `bundle_format_version` → `validate_metadata` → `series_id` dan `feature_names` cocok → `W-LIB-VERSION` bila versi pustaka beda → bungkus `FrozenEstimator` (hanya `predict`), `n_jobs=1` untuk RF.
- **Target:** `src/artifacts.py`
- **Output:** `load_bundle` → `ModelBundle`.
- **DoD:**
  - [x] Tidak pernah menerima jalur/nama berkas dari pengguna
  - [x] Setiap kegagalan menghasilkan eksepsi bertipe (E-ART-001…005)
- **Implementasi:** `load_bundle` membentuk nama artefak dari `series_id` tervalidasi di direktori model, memastikan hasil `resolve()` tetap di dalam direktori tersebut, lalu memverifikasi sidecar, ukuran, SHA-256, payload, versi format, dan metadata sebelum mengembalikan `ModelBundle`. Estimator dibungkus `FrozenEstimator` yang hanya mengekspos `predict`; Random Forest memakai `n_jobs` runtime dari konfigurasi. Perbedaan versi pustaka mengeluarkan peringatan `W-LIB-VERSION`.
- **Verifikasi:** `.venv` `python -m pytest tests/unit/test_artifacts_save.py tests/unit/test_schemas.py tests/unit/test_import_boundaries.py -q -p no:cacheprovider --basetemp=.pytest-t64-load`: 57 passed dalam 88,15 detik; tes RF `python -m pytest tests/unit/test_artifacts_save.py::test_load_bundle_applies_configured_single_worker_to_random_forest -q -p no:cacheprovider --basetemp=.pytest-t64-rf`: 1 passed dalam 11,29 detik; tes containment path `python -m pytest tests/unit/test_artifacts_save.py::test_load_bundle_uses_series_id_only_and_types_missing_or_invalid_requests -q -p no:cacheprovider --basetemp=.pytest-t64-path`: 1 passed dalam 5,10 detik. `py_compile` dan `git diff --check` berhasil.

### T6.5 — Latih ulang sesuai kebijakan artefak dan simpan
- [x] **T6.5** | **Prioritas:** Critical | **Estimasi:** 0,5 jam | **Dependensi:** T6.1, T6.4, KK-06 disetujui | **Paralel:** Tidak
- **Tujuan:** Menghasilkan `models/model_<series_id>.joblib` final.
- **Langkah:** Terapkan keputusan OML-03 `refit_scope="train+val"`, `metrics_source="train+val"`; refit kandidat terkunci pada label hingga `val_end`, ambil metrik kandidat terpilih dan naive dari laporan T6.1 tanpa mengevaluasi ulang set uji; lengkapi metadata (`beats_naive`, `metrics_test`, `baseline_naive_metrics`, `eval`, `config_hash`, ringkasan `quality`, `library_versions`); simpan melalui T6.3.
- **Target:** `models/model_<series_id>.joblib`, `models/model_<series_id>.meta.json`, `CHANGELOG.md`
- **Output:** Artefak final per seri.
- **DoD:**
  - [x] Metadata jujur menyatakan model mana yang menghasilkan metrik
- **Implementasi:** `train artifacts` memvalidasi lock dan laporan T6.1, mengambil kandidat terpilih serta metrik uji/naive tanpa menjalankan evaluasi ulang, lalu refit kandidat yang sama sampai `val_end`. Metadata tiap bundle mencatat `refit_scope="train+val"`, `metrics_source="train+val"`, model terpilih, run ID evaluasi T6.1, alasan seleksi, metrik lengkap, baseline naive, kualitas Gerbang 1, split, konfigurasi, dan versi pustaka. Bundle disimpan melalui T6.3 dan ketiganya lolos verifikasi prediksi setelah muat ulang.
- **Artefak lokal:** run `20261218T013129711329Z`; tiga bundle v0.1.0 berada di `models/` (diabaikan Git). Beras `RandomForest_rf_18` MAE macro Rp60,48 vs naive Rp68,61 (`beats_naive=true`); cabai `LinearRegression_Bstar` Rp2.759,92 vs Rp2.747,77 (setara, `beats_naive=false`); telur `GradientBoosting_gb_03` Rp175,90 vs Rp192,91 (`beats_naive=true`). Nilai metrik adalah hasil T6.1 run `20261217T222457003024Z`, bukan hasil evaluasi ulang T6.5.
- **Verifikasi:** `python -m pytest tests/unit/test_train_artifacts.py tests/unit/test_train_model_selection.py tests/integration/test_train_gates.py -q -p no:cacheprovider --basetemp=.pytest-t65-regression`: 10 passed dalam 9,04 detik; `python -m py_compile src/train.py tests/unit/test_train_artifacts.py` dan `git diff --check` berhasil. `python -m src.train artifacts` selesai untuk ketiga seri; pemanggilan `load_bundle` memuat dan memvalidasi metadata seluruh artefak.

## E6.3 — Laporan dan validasi

### T6.6 - `train report`: `evaluation_report.md`
- [x] **T6.6** | **Prioritas:** High | **Estimasi:** 1,0 jam | **Dependensi:** T6.1 | **Paralel:** Ya (dengan T6.5)
- **Tujuan:** Laporan evaluasi sesuai ml-spec section 15.
- **Langkah:** Susun ringkasan data; tabel metrik seluruh kandidat; perbandingan vs naive; grafik MAE per horizon; sensitivitas imputasi; keputusan seleksi K1-K6; keterbatasan (ml-spec section 16). Grafik aktual-vs-prediksi H1/H7 dan contoh forecast kuartil MAE dinyatakan tidak tersedia karena T6.1 hanya menyimpan metrik agregat dan pemilik proyek memilih mempertahankan batas evaluasi satu-kali.
- **Target:** `reports/evaluation_report.md`, `reports/figures/`
- **Output:** Laporan evaluasi lokal yang merujuk pada run T6.1 terkunci.
- **DoD:**
  - [x] Tidak ada klaim "akurat" berdasarkan grafik, skor latih, atau satu angka agregat
  - [x] Jumlah origin, rentang, dan `n_h` dilaporkan (AC-F05.7)
- **Implementasi:** `train report` memvalidasi lock dan ringkasan/metrik final T6.1, lalu merender data/split, MAE/RMSE/MAPE/ME, `n`/`n_mape`, skill dan kategori vs naive, sensitivitas uji, ablasi E1-E3, bukti K1-K6, serta keterbatasan. Tiga heatmap MAE H1-H7 dibuat dari tabel metrik tersimpan menggunakan Matplotlib Agg. Tidak ada evaluator atau pembacaan ulang target uji. Sesuai keputusan pemilik proyek (lihat `data/DECISIONS.md`), grafik aktual-vs-prediksi H1/H7 dan contoh forecast kuartil tidak tersedia; laporan juga menyebut sensitivitas validasi tidak dapat dibandingkan karena pasangan keluaran sensitivitas tidak tersimpan.
- **Verifikasi:** `.venv` `python -m pytest tests/unit/test_reporting.py -q -p no:cacheprovider --basetemp=.pytest-t66-report`: 2 passed; `.venv` `python -m src.train report` berhasil menggunakan run T6.1 `20261217T222457003024Z` tanpa evaluasi ulang; `python -m py_compile src/train.py src/reporting.py tests/unit/test_reporting.py` dan `git diff --check` berhasil. Output Markdown dan PNG berada di `reports/` dan diabaikan Git sesuai tata kelola data lokal.

### T6.7 - Tes artefak (T12, T13, TA-09, TA-11, K13)
- [x] **T6.7** | **Prioritas:** Critical | **Estimasi:** 1,0 jam | **Dependensi:** T6.4 | **Paralel:** Ya (dengan T6.5)
- **Tujuan:** Artefak aman dan konsisten.
- **Langkah:** T12 (metadata tak lengkap / `feature_names` berbeda ditolak); T13 (prediksi sebelum simpan cocok dengan prediksi setelah muat dan pemeriksaan proses terpisah); TA-11 (kegagalan saat publikasi pasangan file); TA-09 sisi artefak (`series_id` dengan `../` ditolak); K13 (metrik `diff_lag1` dihitung pada skala harga Rupiah).
- **Target:** `tests/unit/test_artifacts_save.py`, `tests/unit/test_metrics.py`
- **Output:** Tes artefak dan metrik lulus.
- **DoD:**
  - [x] T12, T13, TA-09 (artefak), TA-11, K13 lulus
- **Implementasi:** Perjelas nama tes sesuai ID kriteria; tambahkan tes round-trip yang membandingkan tanggal dan nilai forecast sebelum penyimpanan dengan hasil `load_bundle` setelah saver memverifikasi payload melalui proses Python terpisah. Tes yang sudah ada memeriksa metadata/urutan fitur tidak valid, menolak traversal `series_id`, dan membuktikan kegagalan publikasi sidecar memulihkan artefak lama tanpa file sementara. Tes K13 menegaskan delta `diff_lag1` direkonstruksi menjadi harga sebelum MAE dihitung.
- **Verifikasi:** `.venv` `python -m pytest tests/unit/test_artifacts_save.py tests/unit/test_metrics.py tests/unit/test_schemas.py tests/unit/test_import_boundaries.py -q -p no:cacheprovider --basetemp=.pytest-t67-artifact-contract`: 61 passed dalam 157,67 detik.

### T6.8 - Validasi fase P6
- [x] **T6.8** | **Prioritas:** Critical | **Estimasi:** 0,25 jam | **Dependensi:** T6.5, T6.6, T6.7 | **Paralel:** Tidak
- **Tujuan:** Menutup fase dengan bukti.
- **Langkah:** Verifikasi checklist keluar P6 (implementation-plan section 10); perbarui `CHANGELOG.md`.
- **Target:** `CHANGELOG.md`, checklist keluar P6 di `docs/implementation-plan.md`.
- **Output:** P6 ditutup dengan verifikasi terdokumentasi.
- **DoD:**
  - [x] Metrik uji akhir semua kandidat tersimpan; klaim performa hanya berdasarkan tabel ini
  - [x] Artefak termuat ulang identik (AC-F06.2); metadata lengkap (AC-F06.3)
  - [x] Laporan memuat pernyataan vs naive per model dan komoditas
- **Verifikasi:** Audit read-only menemukan 1.728 baris metrik: 3 seri, 32 model per seri, 9 horizon/agregat, dan 2 sensitivitas; run final berstatus completed. Ketiga bundle final dimuat lewat `artifacts.load_bundle` dan validasi metadata/hash berhasil. Bukti kesamaan round-trip proses baru dirujuk dari T6.5/T6.7 (61 tes terarah lulus); laporan perbandingan naive dan keterbatasan tersedia. Checklist keluar P6 di `implementation-plan.md` dan `CHANGELOG.md` diperbarui. Pengecualian dua grafik yang bergantung prediksi per-origin tercatat di keputusan dan laporan T6.6.

---

# FASE P7 — Backend Inferensi

**Tujuan:** lapisan inferensi tanpa Gradio yang menjamin pemisahan training–inference dan penanganan gagal. **Rujukan:** architecture §3.3–3.4, §6, §7, §10; requirements F-07–F-09, F-13. **Dapat dimulai sebelum P6 selesai** memakai fixture artefak mini (paralel dengan P5/P6). **Usaha:** 12 jam.

## E7 — Backend inferensi

### T7.1 - Fixture artefak mini dan riwayat fixture
- [x] **T7.1** | **Prioritas:** High | **Estimasi:** 1,0 jam | **Dependensi:** T6.4 | **Paralel:** Ya (dengan P5, P6)
- **Tujuan:** Mengembangkan P7-P8 tanpa menunggu model final (S-7).
- **Langkah:** Buat artefak Random Forest mini pada data sintetis melalui `save_bundle`, CSV Layer 1 sintetis, dan varian fixture untuk kondisi gagal inferensi.
- **Target:** `tests/fixtures/models/`, `tests/fixtures/prices_long_clean.csv`
- **Output:** Fixture inferensi valid, varian gagal, dan manifest skenario.
- **DoD:**
  - [x] Fixture memetakan satu kasus untuk setiap kondisi gagal F-13 (AC-F13.1-F13.8); kondisi exception tak terduga dan clear-on-error dicatat sebagai setup injeksi untuk tes layanan.
- **Implementasi:** `tests/fixtures/build_inference_fixtures.py` membangun bundle sintetis yang tervalidasi oleh `artifacts.save_bundle`, enam CSV sejarah sintetis, serta model valid, missing, hash mismatch, metadata tidak lengkap, `series_id` mismatch, dan `feature_names` mismatch. `inference_scenarios.json` memetakan F-13.1-F13.8, termasuk jam referensi tetap untuk kasus stale dan setup injeksi bagi kondisi yang tidak dapat direpresentasikan sebagai berkas. Seluruh metrik nol dalam metadata fixture adalah placeholder skema, bukan klaim performa. Aturan `.gitignore` mengecualikan hanya lokasi fixture sintetis dari pola artefak model.
- **Verifikasi:** `.venv` `python -m tests.fixtures.build_inference_fixtures` selesai melalui `artifacts.save_bundle`; `.venv` `python -m pytest tests/unit/test_inference_fixtures.py -q -p no:cacheprovider --basetemp=.pytest-t71-fixtures`: 7 passed. `git diff --check` berhasil.

### T7.2 - `history.py`
- [x] **T7.2** | **Prioritas:** High | **Estimasi:** 1,5 jam | **Dependensi:** T7.1, T2.13 | **Paralel:** Ya (dengan T7.3)
- **Tujuan:** Pembaca riwayat read-only untuk inferensi (architecture section 3.3).
- **Langkah:** Baca `prices_long_clean.csv` per `series_id`; bentuk `pd.Series` harian kontinu sampai tanggal valid terakhir (`observed` atau `imputed_ffill`); kembalikan `unit`, `source_name`, `retrieved_at`, dan `data_spec_version` dari Config aktif; cache berdasarkan `(path, mtime)`; tidak menulis dan tidak memanggil preprocessing.
- **Target:** `src/history.py`, `tests/unit/test_history.py`
- **Output:** `load_history(series_id)` dan metadata sumber untuk lapisan layanan.
- **DoD:**
  - [x] File hilang/tak terbaca -> `HistoryNotFoundError` (E-DATA-001)
  - [x] Berkas yang berubah terbaca ulang tanpa restart
- **Implementasi:** `HistoryData` membawa seri kontinu dan metadata. Pembaca memakai path konfigurasi, memilih hanya satu seri, mempertahankan NaN pada celah, memotong baris sesudah tanggal valid terakhir, dan tidak memperbaiki/menulis CSV. Cache satu tabel berdasarkan path absolut dan `st_mtime_ns`; perubahan file otomatis memaksa pembacaan ulang. Sesuai keputusan pemilik di `data/DECISIONS.md`, versi yang dikembalikan berasal dari Config aktif karena skema CSV tidak menyimpannya; ini bukan bukti versi saat CSV dibuat.
- **Verifikasi:** `.venv` `python -m pytest tests/unit/test_history.py tests/unit/test_import_boundaries.py -q -p no:cacheprovider --basetemp=.pytest-t72-history`: 8 passed. `python -m py_compile src/history.py tests/unit/test_history.py` dan `git diff --check` berhasil.

### T7.3 — `registry.py`
- [x] **T7.3** | **Prioritas:** High | **Estimasi:** 1,5 jam | **Dependensi:** T7.1 | **Paralel:** Ya (dengan T7.2)
- **Tujuan:** Daftar pilihan UI yang hanya berisi seri valid (AC-F08.1–08.3).
- **Langkah:** Pindai `models/` (abaikan `archive/`), baca sidecar, validasi tiap artefak (fail-fast) dan simpan hasil di `ModelStore`; alasan penolakan ke log; sediakan `commodities()`, `regions(commodity)`, `resolve(commodity, region) -> series_id` (jalur tak pernah disusun dari input pengguna).
- **Target:** `src/registry.py`
- **Output:** Registry seri valid.
- **DoD:**
  - [x] Artefak tak valid dikecualikan dan dicatat, bukan menghentikan aplikasi
  - [x] Pilihan tak dikenal → `InvalidSelectionError`
- **Implementasi:** `registry.scan()` hanya menemukan bundle root-level `model_*.joblib`, memvalidasi bundle dan sidecar melalui `load_bundle`, serta menyimpan bundle valid dalam `ModelStore` read-only. Artefak gagal dicatat sebagai WARN dan pemindaian berlanjut; folder `archive/` tidak dipindai. `commodities()`, `regions()`, dan `resolve()` memakai ID metadata/indeks memori, sehingga input pilihan tidak pernah menjadi path.
- **Verifikasi:** `.venv` `python -m pytest tests/unit/test_registry.py tests/unit/test_import_boundaries.py -q -p no:cacheprovider --basetemp=.pytest-t73-registry`: 6 passed. `python -m py_compile src/registry.py tests/unit/test_registry.py` dan `git diff --check` berhasil.

### T7.4 — `service.predict` bagian 1: validasi, muat, kecocokan
- [x] **T7.4** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T7.2, T7.3 | **Paralel:** Tidak
- **Tujuan:** Langkah 1–6 architecture §6.2.
- **Langkah:** Validasi pilihan ulang di Python (E-SEL-001/002); `resolve` → `series_id`; muat riwayat dan bundle (cache `ModelStore`); cek kecocokan `metadata.series_id`, `unit`, `feature_names` = `FEATURE_NAMES`, `T ≥ data_end` (E-ART-004/005), `data_spec_version`; `Clock` dapat disuntik (zona `Asia/Jakarta`).
- **Target:** `src/service.py`
- **Output:** Alur validasi sampai kecocokan.
- **DoD:**
  - [x] Tidak mengimpor `gradio`/`presentation`/`train`/`preprocessing` (DR-01)
  - [x] Tidak ada jalur menuju `fit`
- **Implementasi:** `service.prepare_prediction()` memvalidasi ulang pilihan melalui `ModelStore`, mengambil riwayat melalui `history.load_history` dan bundle tervalidasi dari cache `ModelStore`, lalu memeriksa `series_id`, satuan, urutan `FEATURE_NAMES`, `data_spec_version`, serta `data_end <= T`. Ketidakcocokan menghasilkan `ArtifactMismatchError` E-ART-004/005. `PredictionContext` menyimpan konteks tervalidasi dan tanggal hari ini dari `Clock` yang dapat diinjeksi dan dinormalisasi ke zona waktu konfigurasi. Fungsi ini menyiapkan tahap awal; forecasting dan konversi ke `PredictionOutcome` berada di T7.5.
- **Verifikasi:** `.venv` `python -m pytest tests/unit/test_service.py tests/unit/test_registry.py tests/unit/test_history.py tests/unit/test_import_boundaries.py -q -p no:cacheprovider --basetemp=.pytest-t74-service`: 21 passed. `python -m py_compile src/service.py tests/unit/test_service.py` dan `git diff --check` berhasil.

### T7.5 — `service.predict` bagian 2: staleness, forecast, pagar, peringatan, respons
- [x] **T7.5** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T7.4, T6.4 | **Paralel:** Tidak
- **Tujuan:** Langkah 7–12 architecture §6.2 dan konversi eksepsi.
- **Langkah:** Kecukupan riwayat; staleness (peringatan 8–30 hari `W-STALE`, tolak > 30 `E-DATA-003`; ambang dari `Config`, OD-05); `recursive_forecast(history.loc[:T], spec)`; pagar (≤ 0 → `E-FOR-001`; lonjakan → `W-JUMP`; luar rentang → `W-OUT-OF-RANGE`); peringatan metadata (`W-NOT-BEAT-NAIVE`, `W-LIB-VERSION`, `W-MODEL-OLDER-THAN-DATA`); susun `PredictionResponse` (ringkasan, 7 estimasi, jendela grafik, info dari metadata, metrik per horizon, peringatan); semua eksepsi → `ErrorInfo`, tak terduga → `E-UNEXPECTED` + `incident_id` + traceback ke log; `service.predict` tidak pernah melempar ke pemanggil.
- **Target:** `src/service.py`
- **Output:** `service.predict(commodity, region) -> PredictionOutcome`.
- **DoD:**
  - [x] Nilai estimasi tidak diubah atau dipotong; hanya ditandai
  - [x] Pesan pengguna tanpa jalur berkas atau stack trace
- **Implementasi:** `service.predict()` kini mengembalikan `PredictionOutcome` untuk sukses, galat terduga, maupun galat tak terduga. Pemeriksaan umur mengikuti OD-05 dan Config (>7–30 hari peringatan, >30 hari ditolak); forecasting tetap memakai `recursive_forecast`; output nonpositif ditolak, sedangkan flag lonjakan/rentang menambah peringatan tanpa mengubah nilai. Respons menyertakan jendela riwayat, metadata, metrik per horizon, dan peringatan metadata. Galat tak terduga mendapat ID insiden dan traceback hanya ke log. Registry default di-cache sekali per hash konfigurasi; injeksi store, clock, dan pembaca riwayat tersedia untuk pengujian.
- **Verifikasi:** `.venv` `python -m pytest tests/unit/test_service.py tests/unit/test_artifacts_save.py tests/unit/test_forecasting.py tests/unit/test_forecasting_t25.py tests/unit/test_registry.py tests/unit/test_history.py tests/unit/test_import_boundaries.py -q -p no:cacheprovider --basetemp=.pytest-t75-service`: 63 passed. `py_compile` dan `git diff --check` berhasil.

### T7.6 — Tes kondisi gagal dan keamanan (TA-06, TA-08, TA-09, TA-10, TA-12, T14, T15)
- [x] **T7.6** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T7.5 | **Paralel:** Tidak
- **Tujuan:** Penanganan error menyeluruh (NFR-TST-003).
- **Langkah:** TA-06: berkas hilang, data < 30 hari, data usang 8 dan 31 hari, NaN di jendela, artefak tak cocok, artefak hilang/rusak, eksepsi tak terduga; TA-08: pesan tanpa `/`, `\`, `Traceback`, `.py`; TA-09: path traversal pada `registry`/`service`; TA-10: nilai info = metadata; TA-12: determinisme; T14, T15 pada tingkat service (nilai ≤ 0 ditolak).
- **Target:** `tests/integration/test_service_failures.py`, `tests/unit/test_service_security.py`
- **Output:** Tes lulus.
- **DoD:**
  - [x] Setiap AC-F13.1–13.7 memiliki tes yang lulus
- **Implementasi:** Tambahkan tes integrasi F13.1–F13.7 untuk data hilang/kurang/usang/bercelah, riwayat sebelum `data_end`, model mismatch, registry tanpa artefak valid, dan exception tak terduga. Tes unit keamanan membuktikan path traversal ditolak sebelum akses history, model info sama dengan metadata, hasil deterministik, serta estimasi nol/negatif/non-finite tidak menghasilkan respons. Pesan error diperiksa agar tidak membocorkan path atau traceback. Sesuai keputusan pemilik pada `data/DECISIONS.md`, mismatch fitur menghasilkan E-ART-004; loader menguji error artefak hilang/rusak, sedangkan service mengembalikan E-SEL-002 saat seri tidak masuk registry valid.
- **Verifikasi:** `.venv` `python -m pytest tests/integration/test_service_failures.py tests/unit/test_service_security.py tests/unit/test_inference_fixtures.py tests/unit/test_service.py tests/unit/test_registry.py -q -p no:cacheprovider --basetemp=.pytest-t76-service`: 43 passed. `py_compile` untuk tes dan generator fixture serta `git diff --check` berhasil.

### T7.7 — Tes arsitektur inferensi (TA-01–TA-05)
- [x] **T7.7** | **Prioritas:** High | **Estimasi:** 1,5 jam | **Dependensi:** T7.5 | **Paralel:** Ya (dengan T7.6)
- **Tujuan:** Membuktikan pemisahan training–inference dan kesetaraan evaluasi–aplikasi.
- **Langkah:** Perluas TA-01 (semua modul online); TA-02; TA-03 (untuk origin `T` yang sama `service.predict` dengan jam disuntik = `rolling_origin_eval`); TA-04 (monkeypatch `fit` melempar; seluruh `predict` lulus); TA-05 (aplikasi hanya menulis `logs/`); uji bahwa RF `n_jobs=1` memberi prediksi identik.
- **Target:** `tests/unit/test_import_boundaries.py`, `tests/integration/test_equivalence.py`, `tests/architecture/`
- **Output:** Tes lulus.
- **DoD:**
  - [x] TA-01–TA-05 lulus
- **Implementasi:** TA-01 dan TA-02 diperluas agar mencakup `app.py` di root repo (selain `src/*.py`), termasuk larangan impor `joblib`/`forecasting`/`history`/`feature_engineering` di `app.py`. TA-04 dan TA-05 diperluas untuk `app.on_predict`, `app.setup_logging`, `app.build_app`, `app.on_commodity_change`, dan `app.on_region_change` pada direktori proyek read-only dengan log hanya di `logs/app.log`.
- **Verifikasi (2026-12-18):** `.venv` `python -m pytest tests/unit/test_import_boundaries.py tests/unit/test_single_implementation.py tests/integration/test_equivalence.py tests/unit/test_inference_architecture.py -v -p no:cacheprovider --basetemp=.pytest-t77-recheck`: **10 passed**. Cakupan meliputi batas impor dan siklus, satu implementasi forecasting bersama evaluator/service, kesamaan forecast pada origin yang sama, `fit` yang dinonaktifkan untuk prediksi service dan handler app, tulis hanya ke log pada direktori proyek read-only, serta prediksi RF identik dengan `n_jobs=1`. `git diff --check` berhasil.

### T7.8 — Validasi fase P7
- [x] **T7.8** | **Prioritas:** High | **Estimasi:** 0,5 jam | **Dependensi:** T7.6, T7.7 | **Paralel:** Tidak
- **Tujuan:** Menutup fase.
- **Langkah:** Jalankan `pytest -m "unit or integration or architecture"`; TA-13 diukur dengan artefak ukuran realistis begitu tersedia (ditunda ke T9.2 bila artefak nyata belum ada); perbarui `CHANGELOG.md`.
- **Target:** `CHANGELOG.md`
- **Output:** P7 ditutup.
- **DoD:**
  - [x] Semua tes P7 lulus; `service.predict` tidak pernah melempar ke pemanggil
- **Verifikasi (2026-12-18):** `.venv` `python -m pytest -m "unit or integration or architecture" -p no:cacheprovider --basetemp=.pytest-t78-validation`: **907 passed, 40 deselected**. Suite mencakup unit, integrasi, dan arsitektur; tes service memastikan jalur sukses, penolakan terduga, dan kegagalan tak terduga dikembalikan sebagai `PredictionOutcome`. TA-13 belum diukur karena DoD menjadwalkan pengukuran dengan artefak ukuran realistis ke T9.2.

---

# FASE P8 — Aplikasi Gradio dan Visualisasi

**Tujuan:** antarmuka tipis yang merender `PredictionResponse` sesuai UI spec. **Rujukan:** ui-ux-specification; architecture §8. Bergantung pada P7. **Usaha:** 12 jam.

## E8.1 — Presentasi (fungsi murni)

### T8.1 — Formatter Rupiah, tanggal, persen
- [x] **T8.1** | **Prioritas:** High | **Estimasi:** 1,0 jam | **Dependensi:** T7.5 | **Paralel:** Ya (dengan T8.2–T8.4)
- **Tujuan:** Format konsisten (NFR-USA-004, UI spec §10.1).
- **Langkah:** `Rp 14.250/kg` (titik ribuan, tanpa desimal); `DD MMM YYYY` dengan bulan Indonesia (Jan, Feb, Mar, Apr, Mei, Jun, Jul, Agu, Sep, Okt, Nov, Des) **tanpa bergantung locale OS**; persen berkoma `3,2%`; "N hari yang lalu".
- **Target:** `src/presentation.py`
- **Output:** Formatter.
- **DoD:**
    - [x] Formatter hanya membulatkan tampilan, tidak mengubah nilai estimasi
  - **Implementasi:** Tambahkan formatter murni `format_rupiah`, `format_date_id`, `format_percent`, dan `format_days_ago` di `src/presentation.py`. Harga dibulatkan hanya saat membentuk teks, tanggal memakai tabel bulan Indonesia tetap tanpa locale OS, dan persen menerima nilai percent-point lalu memakai satu desimal berkoma.
  - **Verifikasi:** `.venv` `python -m pytest tests/unit/test_presentation.py -q -p no:cacheprovider --basetemp=.pytest-t81-presentation`: 27 passed. `python -m py_compile src/presentation.py tests/unit/test_presentation.py` dan `git diff --check` berhasil.

### T8.2 — Banner, ringkasan, tabel, galat, keterbatasan, CSS callout
- [x] **T8.2** | **Prioritas:** Critical | **Estimasi:** 2,5 jam | **Dependensi:** T8.1, T7.5 | **Paralel:** Ya (dengan T8.3, T8.4)
- **Tujuan:** UI-07, UI-08, UI-09, UI-13 dan galat.
- **Langkah:** `render_banner` (urutan UI spec §8.4; peringatan estimasi memuat tiga unsur: bukan harga aktual/resmi, bukan jaminan, galat dapat membesar di akhir horizon); `render_summary`; `render_table` (4 kolom, tepat 7 baris, label "Estimasi", keterangan di bawah); `render_limitations` (butir 1–6 dan 8; butir 7 hanya bila `n_imputed > 0`); `render_error` (struktur UI spec §8.2); CSS callout ringkas (ikon + label teks + garis tepi, kontras ≥ 4,5:1). Teks galat hanya dari `errors.py`.
- **Target:** `src/presentation.py`
- **Output:** Fungsi `render_*` murni.
- **DoD:**
  - [x] Tidak ada kata terlarang UI spec §10.3 ("akurat", "pasti", "dijamin", "rekomendasi", dll.)
  - [x] Fungsi dapat diuji tanpa Gradio
  - **Implementasi:** `src/presentation.py` kini menyediakan `render_banner`, `render_summary`, `render_table`, `render_limitations`, `render_error`, dan `callout_css`. Banner merender peringatan tetap lalu peringatan yang didukung sesuai urutan spesifikasi; tabel berupa DataFrame pandas tujuh hari dan renderer tidak mengimpor Gradio.
  - **Verifikasi:** `.venv` `python -m pytest tests/unit/test_presentation.py tests/unit/test_presentation_t82.py -q -p no:cacheprovider --basetemp=.pytest-t82-presentation`: 37 passed. `python -m py_compile src/presentation.py tests/unit/test_presentation.py tests/unit/test_presentation_t82.py` dan `git diff --check` berhasil.

### T8.3 — `render_figure` (Matplotlib OO)
- [x] **T8.3** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T8.1 | **Paralel:** Ya
- **Tujuan:** UI-10 (UI spec §6.3).
- **Langkah:** `matplotlib.figure.Figure` OO + backend `Agg`, latar putih, jendela 90 hari (`ui.plot_history_days`); aktual solid vs estimasi putus-putus + penanda (tidak hanya warna); garis vertikal `T` berlabel; celah data sebagai putus (tanpa interpolasi); judul, label sumbu bersatuan, tick sumbu X ≤ 6 berformat bulan Indonesia, legenda; keterangan teks di bawah grafik; nilai plot = nilai tabel.
- **Target:** `src/presentation.py`
- **Output:** `render_figure`.
- **DoD:**
  - [x] Tidak memakai `pyplot` global (atau `plt.close(fig)` di `finally`)
  - **Implementasi:** Tambahkan `render_figure` berbasis `Figure` dan `FigureCanvasAgg` tanpa `pyplot`. Jendela riwayat diterima lewat `history_days` dari `cfg.app["ui"]["plot_history_days"]`; grafik mempertahankan celah NaN, memakai garis aktual solid dan estimasi putus-putus berpenanda, serta menyamakan pembulatan estimasi dengan tabel.
  - **Verifikasi:** `.venv` `python -m pytest tests/unit/test_presentation.py tests/unit/test_presentation_t82.py tests/unit/test_presentation_t83.py -q -p no:cacheprovider --basetemp=.pytest-t83-presentation`: 44 passed. `python -m py_compile src/presentation.py tests/unit/test_presentation.py tests/unit/test_presentation_t82.py tests/unit/test_presentation_t83.py` dan `git diff --check` berhasil.

### T8.4 — `render_info` (UI-11)
- [x] **T8.4** | **Prioritas:** High | **Estimasi:** 0,75 jam | **Dependensi:** T8.1 | **Paralel:** Ya
- **Tujuan:** Informasi model dan data dari metadata (`AC-F12.1`, `AC-F12.4`; ringkasan UI-08 sudah ditangani `render_summary` di T8.2).
- **Langkah:** Subbagian Model dan Data (UI spec §7.1) seluruhnya dari `metadata`; baris `imputation` hanya bila `n_imputed > 0`; `beats_naive` dalam bahasa awam; catatan `W-LIB-VERSION`/`W-MODEL-OLDER-THAN-DATA` kecil.
- **Target:** `src/presentation.py`
- **Output:** `render_info`.
- **DoD:**
  - [x] Tidak ada nilai tertulis tetap; nilai berasal dari metadata
  - **Implementasi:** Tambahkan `render_info` yang menampilkan seluruh field UI-11 dari `response.model_info`; teks atribusi diterima dari `attribution.source_text` konfigurasi seperti ditetapkan UI spec §7.1. Versi pustaka dan peringatan umur model tampil kecil, pembanding naive memakai bahasa awam, dan baris imputasi hanya muncul bila `n_imputed > 0`. Metadata wajib yang hilang ditolak tanpa nilai pengganti.
  - **Verifikasi:** `.venv` `python -m pytest tests/unit/test_presentation.py tests/unit/test_presentation_t82.py tests/unit/test_presentation_t83.py tests/unit/test_presentation_t84.py -q -p no:cacheprovider --basetemp=.pytest-t84-presentation`: 49 passed. `python -m py_compile src/presentation.py tests/unit/test_presentation.py tests/unit/test_presentation_t82.py tests/unit/test_presentation_t83.py tests/unit/test_presentation_t84.py` dan `git diff --check` berhasil.

### T8.5 — `render_metrics` (UI-12, opsional)
- [x] **T8.5** | **Prioritas:** Low | **Estimasi:** 0,5 jam | **Dependensi:** T8.4 | **Paralel:** Ya
- **Tujuan:** Metrik per horizon (F-15, SEBAIKNYA).
- **Langkah:** Markdown berisi catatan periode uji, tabel MAE/MAPE `h=1…7` + rata-rata + kolom MAE tebakan sederhana (RD-06), keterangan istilah, catatan "bukan jaminan"; catatan `refit_scope`. Aktif bila `ui.show_horizon_metrics: true`. **[BOLEH DIPANGKAS]**.
- **Target:** `src/presentation.py`
- **Output:** `render_metrics`.
- **DoD:**
  - [x] Dipangkas dengan dampak dinyatakan, atau lulus UX-AC-22
  - **Implementasi:** Tambahkan `render_metrics` yang menampilkan periode dan jumlah origin uji, MAE/MAPE H1–H7 dan macro, serta MAE baseline naive. Renderer membaca hasil evaluasi dan provenance metadata; panel kosong bila `ui.show_horizon_metrics` menonaktifkannya. Service meneruskan metadata baseline/evaluasi/refit yang dibutuhkan tanpa mengubah struktur `horizon_metrics`.
  - **Verifikasi:** `.venv` `python -m pytest tests/unit/test_presentation.py tests/unit/test_presentation_t82.py tests/unit/test_presentation_t83.py tests/unit/test_presentation_t84.py tests/unit/test_presentation_t85.py tests/unit/test_service.py -q -p no:cacheprovider --basetemp=.pytest-t85-presentation`: 70 passed. `python -m py_compile src/presentation.py src/service.py tests/unit/test_presentation.py tests/unit/test_presentation_t82.py tests/unit/test_presentation_t83.py tests/unit/test_presentation_t84.py tests/unit/test_presentation_t85.py` dan `git diff --check` berhasil.

## E8.2 — Aplikasi

### T8.6 — `app.py`: layout, handler, startup
- [x] **T8.6** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T8.2, T8.3, T8.4, T0.4 | **Paralel:** Tidak
- **Tujuan:** `gr.Blocks` satu halaman sesuai UI spec §3.
- **Langkah:**
  1. Urutan: header → input → banner → ringkasan → tabel + grafik → accordion (Info terbuka; Metrik dan Keterbatasan tertutup) → footer atribusi (NFR-SEC-005).
  2. `on_predict` selalu mengembalikan 6 keluaran berurutan tetap; `cleared_outputs(banner)` saat gagal; dibungkus `try/except` sebagai jaring terakhir; tanpa `gr.State` untuk hasil.
  3. `on_commodity_change`: perbarui wilayah dan kosongkan hasil (RD-02); dropdown wilayah hanya bila > 1 wilayah valid, selain itu teks tetap; tombol nonaktif bila registry kosong; `trigger_mode="once"` (atau pengganti dari T0.4).
  4. Startup: `load_config` → logging (`RotatingFileHandler` 1 MB × 5) → `registry.scan` → cek riwayat → bangun UI → `launch(server_name="127.0.0.1", share=False)`.
  5. Tidak ada teks galat di `app.py`; tidak memuat joblib atau memanggil forecasting langsung.
- **Target:** `app.py`
- **Output:** Aplikasi dapat dijalankan dengan fixture.
- **DoD:**
  - [x] `app.py` hanya memanggil `service` dan `presentation` (DR-01)
  - [x] Aplikasi tidak crash saat registry kosong (UX-AC-29)
  - **Implementasi:** Buat `app.py` dengan startup konfigurasi → logging berotasi → registry → pemeriksaan berkas riwayat, layout satu halaman, pergantian wilayah/keterbatasan, dan peluncuran lokal dari konfigurasi. Handler prediksi mendelegasikan inferensi ke `service` dan seluruh tampilan ke `presentation`; keenam output tetap, dibersihkan saat penolakan maupun kegagalan render. Pilihan tanpa model tetap menampilkan banner informatif dan tombol nonaktif.
  - **Verifikasi:** `.venv` `python -m pytest tests/unit/test_app.py tests/unit/test_service.py tests/unit/test_presentation.py tests/unit/test_presentation_t82.py tests/unit/test_presentation_t83.py tests/unit/test_presentation_t84.py tests/unit/test_presentation_t85.py -q -p no:cacheprovider --basetemp=.pytest-t86-app`: 74 passed. `python -m py_compile app.py src/service.py src/presentation.py tests/unit/test_app.py tests/unit/test_service.py tests/unit/test_presentation.py tests/unit/test_presentation_t82.py tests/unit/test_presentation_t83.py tests/unit/test_presentation_t84.py tests/unit/test_presentation_t85.py` dan `git diff --check` berhasil.

### T8.7 — Tes otomatis presentasi dan app
- [x] **T8.7** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T8.6 | **Paralel:** Tidak
- **Tujuan:** Memverifikasi kriteria UI/UX yang dapat diotomatisasi.
- **Langkah:** Format `render_*` (7 baris tabel, tanggal berurutan dari `T+1`, `Rp 14.250`); tidak ada kata terlarang; UX-AC-13 (grafik = tabel); UX-AC-14 (≥ 100 render grafik tidak menumpuk `Figure` di `pyplot`); TA-07 (sukses lalu gagal → hanya banner); UX-AC-30 (satu komponen gagal render → seluruh keluaran gagal); UX-AC-26 (pesan galat tanpa jalur/traceback); UX-AC-05/06/07.
- **Target:** `tests/unit/test_presentation.py`, `tests/integration/test_app_handlers.py`
- **Output:** Tes lulus.
- **DoD:**
  - [x] Seluruh UX-AC bertanda **O** lulus
  - **Implementasi:** Tambahkan integrasi UI berbasis artefak/CSV sintetis untuk seluruh UX-AC berstatus O: pilihan registry, perilaku handler enam output, ringkasan/tabel/grafik/info/metrik/keterbatasan, semua galat BLOCK, clear-on-error, pemulihan setelah gagal, dan batas waktu prediksi hangat. Tambahkan verifikasi 100 render tanpa registry `pyplot`. Panel info kini juga menampilkan tanggal observasi terakhir dari `origin_date` sesuai UX-AC-18.
  - **Verifikasi:** `.venv` `python -m pytest tests/integration/test_app_handlers.py tests/unit/test_app.py tests/unit/test_presentation.py tests/unit/test_presentation_t82.py tests/unit/test_presentation_t83.py tests/unit/test_presentation_t84.py tests/unit/test_presentation_t85.py tests/unit/test_service.py tests/unit/test_registry.py -q -p no:cacheprovider --basetemp=.pytest-t87-ui`: 90 passed. Uji prediksi dan render hangat memenuhi batas UX-AC-40 (≤ 5 detik). `python -m py_compile` untuk modul/tes terkait dan `git diff --check` berhasil.

### T8.8 — Uji manual responsif, aksesibilitas, dan konten
- [ ] **T8.8** | **Prioritas:** High | **Estimasi:** 1,25 jam | **Dependensi:** T8.6 | **Paralel:** Ya (dengan T8.7)
- **Tujuan:** Verifikasi UX-AC bertanda **M**.
- **Langkah:** Uji pada lebar 360/768/1280 px: banner estimasi terlihat tanpa scroll (UX-AC-16), tidak ada scroll horizontal (UX-AC-31), urutan visual ponsel (UX-AC-32), target sentuh ≥ 44 px (UX-AC-33), keyboard (UX-AC-34), label dan ikon status (UX-AC-35), kontras (UX-AC-36), zoom 200% (UX-AC-37), bahasa Indonesia (UX-AC-38), klik ganda (UX-AC-08). Catat hasil di berkas uji manual.
- **Target:** `reports/manual_ui_test.md`
- **Output:** Catatan uji manual terdokumentasi.
- **DoD:**
  - [ ] Setiap UX-AC bertanda M memiliki catatan lulus/gagal beserta tindak lanjut
- **Progres (2026-12-18):** Catatan awal tersedia di `reports/manual_ui_test.md`. Aplikasi merespons HTTP 200, tetapi Chrome headless gagal saat inisialisasi GPU sehingga viewport, interaksi keyboard/sentuh, zoom, dan klik ganda belum terverifikasi; uji dengan tiga pengguna juga belum dilakukan (UX-AC-39 dijadwalkan T9.4). T8.8 dan DoD tetap belum dicentang.

### T8.9 — Validasi fase P8
- [ ] **T8.9** | **Prioritas:** High | **Estimasi:** 0,5 jam | **Dependensi:** T8.7, T8.8, T8.5 (bila dikerjakan) | **Paralel:** Tidak
- **Tujuan:** Menutup fase.
- **Langkah:** Jalankan alur pilih → Prediksi → hasil pada fixture dan, bila P6 selesai, pada artefak nyata; centang UX-AC-01–38 dengan bukti; perbarui `CHANGELOG.md`.
- **Target:** `CHANGELOG.md`
- **Output:** P8 ditutup.
- **DoD:**
  - [ ] UX-AC-01–UX-AC-38 terpenuhi (bukti: tes otomatis atau catatan manual)

---

# FASE P9 — Integrasi dan Finalisasi

**Tujuan:** membuktikan sistem berjalan utuh dari data mentah sampai tampilan, lalu menutup dokumentasi. **Rujukan:** requirements §10; architecture §12–13; implementation-plan §13. Bergantung pada P6 dan P8. **Usaha:** 12 jam.

## E9.1 — Integrasi dan pengujian menyeluruh

### T9.1 — Run bersih dari nol
- [ ] **T9.1** | **Prioritas:** Critical | **Estimasi:** 2,0 jam | **Dependensi:** T6.8, T8.9 | **Paralel:** Tidak
- **Tujuan:** Membuktikan README dapat direproduksi (AC-F14.1).
- **Langkah:** Di `venv` baru: `pip install -r requirements.txt` → `python -m src.train prepare` → `features` → `check` → `select` → `lock --confirm-lock` → `final` → `report` → `python app.py`. Perbaiki setiap langkah yang tidak berjalan.
- **Target:** `README.md`, `requirements.txt`
- **Output:** Urutan perintah terverifikasi.
- **DoD:**
  - [ ] Seluruh pipeline berhasil pada lingkungan bersih tanpa perbaikan manual di luar README

### T9.2 — Pengujian menyeluruh dan kinerja
- [ ] **T9.2** | **Prioritas:** Critical | **Estimasi:** 1,5 jam | **Dependensi:** T9.1 | **Paralel:** Tidak
- **Tujuan:** Seluruh tes dan kinerja pada artefak nyata.
- **Langkah:** Jalankan seluruh `pytest` (T01–T16, TA-01–TA-12); integrasi alur utuh pilihan → tabel + grafik; setiap kondisi gagal F-13 end-to-end; **TA-13**: `service.predict` setelah cache hangat ≤ 5 detik dengan artefak RF nyata (NFR-PERF-001); ukur waktu pelatihan (NFR-PERF-004).
- **Target:** `tests/`, `reports/`
- **Output:** Laporan hasil tes dan kinerja.
- **DoD:**
  - [ ] Semua tes lulus; TA-13 terukur dan tercatat (tidak diasumsikan)

### T9.3 — Segarkan data sebelum demo
- [ ] **T9.3** | **Prioritas:** High | **Estimasi:** 1,0 jam | **Dependensi:** T9.2 | **Paralel:** Ya (dengan T9.5–T9.7)
- **Tujuan:** Menghindari penolakan data usang saat demonstrasi (OOS-004, OD-05).
- **Langkah:** Daftarkan unduhan terbaru mendekati hari demo → `train prepare` (model tidak perlu dilatih ulang bila definisi data tidak berubah; architecture §7.3). Bila data terbaru tak tersedia dari sumber, jelaskan peringatan usang saat demo, jangan disembunyikan.
- **Target:** `data/raw/`, `data/processed/prices_long_clean.csv`, `data/DECISIONS.md`
- **Output:** Riwayat segar atau catatan keterbatasan.
- **DoD:**
  - [ ] Tanggal data terakhir dan perilaku staleness yang akan terlihat saat demo tercatat

### T9.4 — Uji kegunaan ringan
- [ ] **T9.4** | **Prioritas:** Low | **Estimasi:** 1,5 jam | **Dependensi:** T9.2 | **Paralel:** Ya (dengan T9.5–T9.7)
- **Tujuan:** UX-AC-39 (NFR-USA-002).
- **Langkah:** ≥ 3 orang non-teknis menyelesaikan alur tanpa petunjuk; catat kendala. **[BOLEH DIPANGKAS ke 1–2 orang; catat penyimpangan]**.
- **Target:** `reports/usability_notes.md`
- **Output:** Catatan kegunaan.
- **DoD:**
  - [ ] Hasil dan jumlah peserta tercatat jujur

## E9.2 — Dokumentasi dan penutupan

### T9.5 — README, laporan audit data, laporan evaluasi final
- [ ] **T9.5** | **Prioritas:** High | **Estimasi:** 2,0 jam | **Dependensi:** T9.1 | **Paralel:** Ya
- **Tujuan:** Dokumentasi sesuai AC-F14.1, AC-F14.3.
- **Langkah:** `README.md` (instalasi, pelatihan, menjalankan, struktur, atribusi data); rangkum laporan audit data dari `quality_report_*.json`; finalisasi `evaluation_report.md`; bagian keterbatasan data, metode, model.
- **Target:** `README.md`, `reports/evaluation_report.md`, `reports/data_audit_report.md`
- **Output:** Dokumentasi pengguna dan laporan.
- **DoD:**
  - [ ] Pengembang baru dapat memasang, melatih, dan menjalankan hanya dari README

### T9.6 — Audit `DECISIONS.md`, `CHANGELOG.md`, ketertelusuran
- [ ] **T9.6** | **Prioritas:** High | **Estimasi:** 1,0 jam | **Dependensi:** T9.1 | **Paralel:** Ya
- **Tujuan:** AC-F14.2, AC-F14.4, AC-F14.5, NFR-ACC-001.
- **Langkah:** Pastikan setiap keputusan penting (wilayah, definisi harga, penanganan missing, pemilihan model, kebijakan artefak) tercatat dengan alasan; `CHANGELOG.md` memuat versi model, tanggal, alasan; tuliskan penelusuran model → sumber → periode → versi → metrik.
- **Target:** `data/DECISIONS.md`, `CHANGELOG.md`, `README.md`
- **Output:** Catatan keputusan dan perubahan lengkap.
- **DoD:**
  - [ ] Peninjau dapat menelusuri satu prediksi sampai sumber data dan metriknya

### T9.7 — Sinkronisasi dokumen (FR-DOC-005)
- [ ] **T9.7** | **Prioritas:** High | **Estimasi:** 1,5 jam | **Dependensi:** T9.6 | **Paralel:** Tidak
- **Tujuan:** Dokumen dan kode konsisten.
- **Langkah:** `ml-specification.md` sudah v0.2.1 untuk `ForecastSpec` (OA-01; field `train_price_min/max`) — verifikasi kesesuaian dengan implementasi; beri status akhir pada tabel OD/OML/OA/RD/KK; perbarui `project-overview.md` bila cakupan berubah; ubah status "draf v0.1" sesuai kenyataan.
- **Target:** `docs/*.md`
- **Output:** Dokumen sinkron.
- **DoD:**
  - [ ] Tidak ada perbedaan tersisa antara spesifikasi dan kode yang tidak tercatat di `DECISIONS.md`

### T9.8 — Pemeriksaan akhir kejujuran
- [ ] **T9.8** | **Prioritas:** High | **Estimasi:** 0,5 jam | **Dependensi:** T9.5 | **Paralel:** Ya
- **Tujuan:** Tidak ada klaim berlebihan di UI dan laporan.
- **Langkah:** Cari kata terlarang ("akurat", "pasti", "dijamin", "rekomendasi", dll.) di UI, README, laporan; pastikan klaim performa hanya merujuk tabel uji akhir; pastikan peringatan `beats_naive=false` tampil bila berlaku.
- **Target:** `src/presentation.py`, `README.md`, `reports/`
- **Output:** Hasil pemeriksaan.
- **DoD:**
  - [ ] Nol kata terlarang; setiap klaim performa dapat ditelusuri ke tabel

### T9.9 — **[DEFINITION OF DONE]** Penutupan proyek
- [ ] **T9.9** | **Prioritas:** Critical | **Estimasi:** 1,0 jam | **Dependensi:** T9.2, T9.3, T9.4 (bila dikerjakan), T9.5–T9.8 | **Paralel:** Tidak
- **Tujuan:** Mencentang Definition of Done (requirements §10, implementation-plan §16.2) hanya dengan bukti.
- **Langkah:** Telusuri setiap butir DoD terhadap bukti; catat penyimpangan atau pemangkasan beserta dampaknya; tinjauan manusia akhir (H15).
- **Target:** `reports/definition_of_done.md`
- **Output:** Daftar DoD tercentang dengan bukti.
- **DoD:**
  - [ ] Seluruh butir DoD (Bagian 10.1) terpenuhi atau penyimpangan tertulis dan disetujui

---

## 10. Definition of Done Proyek (sasaran minimum)

### 10.1 Checklist akhir (diverifikasi di T9.9)

- [ ] Keputusan terbuka OD-01–OD-08 ditetapkan dan terdokumentasi (T1.5, T3.11, T4.2)
- [ ] Laporan audit data tersedia dan menyatakan kelayakan data harian per seri (T3.7, T9.5)
- [ ] Preprocessing dan feature engineering berjalan ulang dengan hasil identik, tanpa leakage (T3.8, T2.3, T2.6)
- [ ] Linear Regression, Random Forest, Gradient Boosting, dan naive dievaluasi pada split kronologis yang sama (T5.3, T6.1)
- [ ] MAE, RMSE, MAPE per komoditas dan per horizon h=1…7 dilaporkan pada data uji dengan tabel dan grafik; keterbatasan MAPE dijelaskan (T6.1, T6.6)
- [ ] Perbandingan terhadap naive dinyatakan eksplisit per model dan komoditas (T6.1, T6.6)
- [ ] Artefak `.joblib` bermetadata lengkap tersimpan dan termuat ulang identik (T6.3–T6.5, T6.7)
- [ ] Aplikasi Gradio menampilkan ringkasan, tabel 7 hari, grafik, info model/sumber, dan peringatan estimasi (T8.2–T8.6)
- [ ] Evaluasi dan aplikasi memakai implementasi rekursif yang sama (T2.12, T7.7)
- [ ] Seluruh kondisi gagal F-13 teruji; tidak ada prediksi tampil seolah valid (T7.6, T8.7)
- [ ] Training dan inference terpisah (TA-01, TA-04, TA-05) (T7.7)
- [ ] `README.md`, `requirements.txt` terpin, `DECISIONS.md`, `CHANGELOG.md`, laporan evaluasi, dan keterbatasan tersedia (T9.5, T9.6)
- [ ] Peninjau dapat menelusuri setiap prediksi ke sumber, periode, versi model, dan metrik (T9.6)

### 10.2 Hasil yang tetap dianggap berhasil

(a) Hanya sebagian komoditas lolos Gerbang 1 dan cakupan direvisi terdokumentasi; atau (b) tidak ada model ML yang mengalahkan naive, selama dilaporkan jujur dan aplikasi menampilkan peringatan `beats_naive=false`. Proyek **tidak** berhasil bila hasil dipoles, ambang dilonggarkan setelah melihat skor, atau data bulanan dipakai sebagai pengganti data harian.

---

## 11. Matriks Ketertelusuran

### 11.1 Fitur (requirements) → task

| Fitur | Task utama |
|---|---|
| F-01 Akuisisi & audit data | T1.1–T1.7, T3.1, T3.6, T3.7 |
| F-02 Preprocessing | T3.2–T3.5, T3.8, T3.9 |
| F-03 Feature engineering | T2.1–T2.3, T4.1 |
| F-04 Pelatihan & pembandingan | T2.4, T5.1–T5.10 |
| F-05 Evaluasi | T2.7–T2.11, T5.1, T5.4, T6.1, T6.2, T6.6 |
| F-06 Artefak model | T6.3–T6.5, T6.7 |
| F-07 Forecasting rekursif | T2.5, T2.6 |
| F-08 Pilihan komoditas/wilayah | T7.3, T7.4, T8.6 |
| F-09 Ringkasan data terakhir | T7.2, T7.5, T8.2 |
| F-10 Tabel 7 hari | T8.1, T8.2 |
| F-11 Grafik | T8.3, T8.7 |
| F-12 Info model, sumber, peringatan | T8.2, T8.4, T8.6 |
| F-13 Kondisi gagal | T0.3, T7.4–T7.6, T8.2, T8.7 |
| F-14 Dokumentasi & ketertelusuran | T0.1, T9.5–T9.7 (dan `DECISIONS`/`CHANGELOG` di setiap task) |
| F-15 Metrik per horizon di UI | T8.5 (Low) |

### 11.2 Gerbang → task penegak

| Gerbang | Task |
|---|---|
| Gerbang 0 | T1.7 |
| Gerbang 3 | T2.13, T4.3 (`train check`) |
| Gerbang 1 | T3.12 |
| Gerbang 2 | T4.2, T4.4 |
| Gerbang 4 | T5.10–T5.12; ditegakkan ulang di T6.1 |

### 11.3 Tes spesifikasi → task

| Tes | Task |
|---|---|
| T01, T02 | T2.3 |
| T03–T08, T14, T15 | T2.6 (T15 tingkat service: T7.6) |
| T09 | T2.8 (sintetis), T4.3 (nyata) |
| T10, T11, T16 | T2.11 (T16 diperluas di T3.9) |
| T12, T13 | T6.7 |
| TA-01, TA-02 | T2.12, T7.7 |
| TA-03, TA-04, TA-05 | T7.7 |
| TA-06, TA-08, TA-09, TA-10, TA-12 | T7.6 |
| TA-07 | T8.7 |
| TA-11 | T6.7 |
| TA-13 | T7.8 (jadwal), T9.2 (pengukuran) |
| UX-AC-01–38 | T8.7 (otomatis), T8.8 (manual), T8.9 |
| UX-AC-39 | T9.4 |
| UX-AC-40 | T9.2 |

### 11.4 Non-functional requirement → task

| NFR | Task |
|---|---|
| NFR-VAL-001–005 (validitas) | T2.3, T2.6, T5.4, T6.1, T6.6 |
| NFR-REP-001–003 (reproduksibilitas) | T0.1, T3.8, T5.2, T5.11, T9.1 |
| NFR-PERF-001–004 (kinerja) | T5.3, T7.8, T9.2 |
| NFR-REL-001–003 (keandalan) | T7.5, T7.6, T8.6, T8.7 |
| NFR-USA-001–006 (kegunaan) | T8.1–T8.8 |
| NFR-ACC-001–004 (akuntabilitas) | T6.5, T8.2, T8.4, T9.6 |
| NFR-MNT-001–005 (keterpeliharaan) | T0.1–T0.3, tes arsitektur |
| NFR-SEC-001–005 (keamanan) | T1.2, T6.4, T7.6, T8.6 |
| NFR-POR-001–003 (portabilitas) | T0.1, T9.1 |
| NFR-TST-001–003 (pengujian) | seluruh task validasi (Bagian 2) |

---

## 12. Keputusan yang Perlu Dikonfirmasi

Daftar OD/OML/OA/RD lengkap ada di dokumen spesifikasi. Berikut yang **menghambat task** dan tenggatnya.

| ID | Keputusan | Rekomendasi (belum disepakati) | Task terdampak | Tenggat |
|---|---|---|---|---|
| KK-01 | Versi Python dan Gradio yang dipin | **DIPUTUSKAN:** Python 3.12 (diuji 3.12.4), Gradio 6.33.0; diverifikasi smoke test T0.4 (`data/DECISIONS.md` §6) | T0.1, T0.4 | Akhir P0 |
| KK-02 | Tindakan bila data harian tidak memadai | Persempit komoditas/wilayah dulu; revisi frekuensi/horizon hanya bila tak ada pilihan lain (keputusan manusia) | T1.6, T1.7 | Akhir H2 |
| KK-03 | Menyetujui `ForecastSpec` (OA-01) | **DISETUJUI** (ml-spec v0.2; field `train_price_min/max` di v0.2.1; `data/DECISIONS.md` §4) | T2.5, T2.13, T9.7 | P2 |
| KK-04 | Bentuk antarmuka pendaftaran berkas mentah / unduhan manual | **DIPUTUSKAN 2026-12-12:** `register_raw_file()` dipanggil lewat tindakan eksplisit (bukan otomatis oleh `train prepare`, yang read-only secara bawaan); lokasi raw datar di `data/raw/`; **diperluas 2026-12-12:** status `registered_overlap` untuk snapshot beririsan dan validasi metadata terhadap isi berkas/mapping | T3.1 | Selesai |
| KK-05 | Konfigurasi CV (`K`, panjang blok) bila data pendek | Tetapkan setelah panjang data diketahui dan **sebelum** melihat hasil; turunkan `K` ke 3 bila perlu | T5.7 | Awal P5 |
| KK-06 | Kebijakan artefak akhir (OML-03) | **DISETUJUI 2026-12-18:** `refit_scope="train+val"`, `metrics_source="train+val"`; lihat `data/DECISIONS.md` | T6.5 | Selesai |
| KK-07 | Cakupan komoditas bila hanya tersedia 2 minggu | Kurangi ke 1–2 komoditas (Bagian 14) | seluruh P3, P5, P6 | Sebelum P1 selesai |

Keputusan dari spesifikasi yang harus final pada fase tertentu:

| Keputusan | Final pada task |
|---|---|
| OD-01, OD-03, OD-04, OA-06 | T1.5 |
| OD-02/OD-08 (sementara) | T1.5; final T3.11 |
| OD-05 | T3.11 |
| OD-06 | Final 2026-12-12 (`data/DECISIONS.md`): `ffill(limit=3)` kausal per celah, `nan_tolerance_in_window=0` |
| OD-07 | T4.2 |
| OML-01, OML-02, OML-05, OML-06, OML-07 | T5.7–T5.9 |
| OML-08 (keputusan tata kelola, bukan fitur; **tidak ada task/fase baru**) | **Prasyarat dan batasan di P0 (T0.1)**; Gerbang 1 per komoditas tetap diputuskan di T3.12. Disetujui pemilik proyek untuk eksperimen akademik lokal (preprocessing, training, evaluasi model); **tidak** menjadikan Gerbang 0 formal `PASS` dan **tidak** mengizinkan publikasi/redistribusi dataset, data terproses, maupun artefak model |
| OML-03 | T6.5 (KK-06) |
| OML-04 / OA-05 | T5.9 → ditampilkan di T7.5 dan T8.2 |
| OD-09, OD-10/OA-02 | T6.4, T7.2 |
| OA-07, OA-08 | T0.1, T5.10 |
| RD-01–RD-11 (UI) | T8.2–T8.6 |

---

## 13. Risiko dan Titik Perhatian per Fase

| Fase | Risiko utama | Task mitigasi |
|---|---|---|
| P1 | Arsip harian tidak tersedia / larangan scraping | T1.1, T1.2, T1.4, T1.7; time-box 2 hari |
| P2 | Leakage pada fitur atau evaluasi | T2.3, T2.6 (T02, T03 adalah bukti inti) |
| P3 | Akhir pekan/libur kosong → pola imputasi artifisial; satu celah merusak ±15 baris latih | T3.5, T3.7 (proyeksi baris layak), analisis sensitivitas di T6.1 |
| P4 | Blok uji terlalu pendek | T4.2 (minimum ukuran; seri ditolak bila tak memenuhi) |
| P5 | Overfitting ke validasi pendek; ambang diubah setelah melihat hasil; pohon tak mengekstrapolasi | T5.4, T5.7, T5.10, T5.11, T5.8 |
| P6 | Menyetel ulang setelah melihat uji akhir; artefak korup | T5.11, T6.1, T6.3, T6.7 |
| P7 | Evaluasi dan aplikasi menyimpang | T7.7 (TA-02, TA-03) |
| P8 | Hasil lama tertinggal setelah gagal; parameter Gradio tak tersedia | T8.6, T8.7, T0.4 |
| P9 | Demo gagal karena data usang; README tak reproduktif | T9.1, T9.3 |

---

## 14. Opsi Jadwal 2 Minggu (≈ 10 hari kerja)

Tidak layak bila seluruh cakupan dipertahankan: usaha minimum ±12 hari-orang walau semua task **Low** dibuang. Opsi yang masih memenuhi sasaran minimum: **kurangi cakupan ke 1–2 komoditas** (mengurangi beban P3, P5, P6 hampir proporsional) **[KONFIRMASI KK-07]**, ditambah pemangkasan berikut. Aturan project-overview §12: Gradio dan dokumentasi dikerjakan setelah pipeline data dan model dasar selesai.

| Task dipangkas | Konsekuensi yang harus dinyatakan di laporan |
|---|---|
| T5.8 (ablasi E1–E3) | Tidak ada bukti apakah `diff_lag1`/`month`/`day_of_week` membantu |
| T6.2 (bootstrap CI) | Kategori vs naive hanya berdasar ambang skill 5% |
| T8.5 (panel metrik UI-12) | Metrik tetap ada di laporan dan metadata |
| Seasonal naive di T5.1 | Pembanding tunggal naive (sesuai kriteria seleksi) |
| T9.4 (uji kegunaan) | Dilakukan 1–2 orang atau dicatat belum dilakukan |

**Tidak boleh dipangkas:** Gerbang 0–4 (T1.7, T2.13, T3.12, T4.4, T5.12), audit data (T3.6, T3.7), evaluasi rekursif kronologis (T2.9), perbandingan naive (T5.1, T6.1), tes T01–T03 dan T16 (T2.3, T2.6, T2.11), batas training–inference (T2.12, T7.7), clear-on-error (T8.6, T8.7), peringatan estimasi (T8.2), penolakan data usang/tidak cukup (T7.5, T7.6), dokumentasi keterbatasan (T6.6, T9.5).

---

## 15. Ringkasan Estimasi per Fase

| Fase | Task | Jam | Task Low (dapat dipangkas) |
|---|---|---|---|
| P0 | T0.1–T0.5 | 4,0 | — |
| P1 | T1.1–T1.7 | 12,0 (T1.4 kontingensi 2,0) | — |
| P2 | T2.1–T2.13 | 20,0 | — |
| P3 | T3.1–T3.12 | 20,0 | — |
| P4 | T4.1–T4.4 | 4,0 | — |
| P5 | T5.1–T5.12 | 24,0 | T5.8 (3,0) |
| P6 | T6.1–T6.8 | 8,0 | T6.2 (0,75) |
| P7 | T7.1–T7.8 | 12,0 | — |
| P8 | T8.1–T8.9 | 12,0 | T8.5 (0,5) |
| P9 | T9.1–T9.9 | 12,0 | T9.4 (1,5) |
| **Total** | | **128,0 jam = 16 hari-orang** | **5,75 jam** |

Estimasi divalidasi ulang di akhir P1 (setelah kondisi data nyata diketahui) dan di akhir P2 (setelah waktu satu evaluasi rekursif terukur di T2.13).

---

## 16. Riwayat Revisi

| Versi | Tanggal | Perubahan |
|---|---|---|
| 0.1 | 2026-12-11 | Draf awal berdasarkan seluruh dokumen proyek v0.1. **Belum ada task dikerjakan.** Estimasi dan rekomendasi KK-xx menunggu konfirmasi |
| 0.2 | 2026-12-11 | Rekonsiliasi status aktual fase P1 (`T1.1`–`T1.6` selesai dengan `MANIFEST.csv`, mapping CSV, `DECISIONS.md`, `data_spec_config.yaml`, proteksi anti-timpa, & pemeriksaan kepatuhan; `T1.7` Gerbang 0 berstatus `PENDING` izin tertulis & verifikasi sinkronisasi di `docs/gate-0-readiness-report.md`), penyelarasan lokasi keluaran EDA di `T3.10`, dan perapian `T8.4` |
| 0.2.1 | 2026-12-11 | Pencatatan penyelesaian `T3.10` (EDA & pemeriksaan manual sesuai `docs/eda-plan.md` di bawah otorisasi terbatas Gerbang 0: `notebooks/exploratory_analysis.ipynb`, `scripts/eda.py`, `docs/eda-report.md`, `data/reports/eda/figures/`, `data/reports/eda/metrics/`, dan verifikasi `sha256` pra/pasca EDA) |
| 0.2.2 | 2026-12-12 | Penyelarasan prasyarat Fase P3 dengan OML-08 (ml-spec v0.2.1, `DECISIONS.md` Bagian 4): kalimat "dimulai setelah Gerbang 0 lulus" diganti; `T3.1` dan `T3.2` memberi catatan bahwa dependensi `T1.7` berstatus `PARTIAL / PENDING` tidak menghalangi pekerjaan lokal; `T3.12` menegaskan Gerbang 1 wajib `PASS` per komoditas sebelum pemodelan data riil. Status `T1.7` dan Gerbang 0 formal tidak berubah; urutan dan dependensi lain tidak diubah |
| 0.2.3 | 2026-12-12 | Penyelesaian `T3.1` (`src/data_loader.py`, tes unit); KK-04 diputuskan (lokasi raw datar, `train prepare` read-only secara bawaan, pendaftaran eksplisit); teks `T3.1` dikoreksi dari `data/raw/<sumber>/` menjadi `data/raw/` datar |
| 0.2.4 | 2026-12-12 | Perbaikan korektif `T3.1` setelah review independen: `registered_overlap`, pengecekan disk pada registrasi ulang, validasi metadata terhadap isi CSV dan mapping, validasi baris manifest dan batas path; perluasan KK-04 dicatat di `DECISIONS.md`. T3.1 tetap `[x]`; tidak ada perubahan dependensi atau urutan |
| 0.2.5 | 2026-12-12 | Penyelesaian `T3.2` (`src/preprocessing.py`: `normalize_column_names`, `normalize_text`, `parse_date_column`; `tests/unit/test_preprocessing.py`). Tidak ada perubahan dependensi atau urutan |
| 0.2.6 | 2026-12-12 | Perbaikan korektif `T3.2` setelah review independen (R-01..R-08) dan keputusan pemilik proyek C-1..C-4; `map_columns_to_layer1` ditambahkan. T3.2 tetap `[x]`; tidak ada perubahan dependensi atau urutan |
| 0.2.7 | 2026-12-13 | Penyelesaian T3.3: parsing harga eksplisit dengan peringatan pola, mapping casefold berbasis tabel tanpa menimpa label sumber, serta filter scope berbasis ID dengan laporan jumlah. Tes unit; tidak ada perubahan mapping, konfigurasi, raw data, dependensi, atau urutan |
| 0.2.8 | 2026-12-13 | Penyelesaian T3.4: deduplikasi provenance, invalidasi harga nonpositif, penandaan outlier harian berurutan, validasi keunikan, dan `step_log`; 520 tes lulus; raw manifest PASS |
| 0.2.9 | 2026-12-13 | Penyelesaian T3.9: tambah CSV fixture kecil dengan bulan Indonesia, bukti batas imputasi OD-06 dan guard anti-leakage T16 untuk preprocessing; 435 tes fokus dan 674 tes regresi lulus; raw manifest PASS |
| 0.2.10 | 2026-12-14 | T3.11: rekam persetujuan OD-05 7/30 hari dan aktifkan evaluasi V16 serta cakupan inference yang sama |
| 0.2.11 | 2026-12-14 | Tuntaskan T3.11 setelah persetujuan OD-08: satu model per `series_id`; selaraskan keputusan, spesifikasi ML, gambaran proyek, dan DoD |
| 0.2.12 | 2026-12-14 | Verifikasi awal T3.12 terhadap raw saat itu: report deterministik tetapi semua seri FAIL karena V14 `not_evaluated`; menunggu persetujuan kriteria tanpa mengubah scope |
| 0.2.13 | 2026-12-14 | Tetapkan dan implementasikan kriteria V14 dari bukti EDA dan batas missing yang ada; tinjauan manual menjelaskan kandidat cabai sebagai siklus pasar; `train prepare` meluluskan Gerbang 1 untuk ketiga seri. T3.12 DoD dipenuhi; tidak ada training |
| 0.2.14 | 2026-12-14 | Selesaikan T2.1 dengan fixture reusable untuk tren, random walk seeded dari konfigurasi, gap NaN terkontrol, dan tiga dummy predictor; tambah dokumentasi serta tujuh tes unit. Tidak mengubah produksi atau dependensi |
| 0.2.15 | 2026-12-14 | Selesaikan T2.2 dengan satu modul feature engineering kausal, katalog sembilan fitur dan make_supervised untuk mode level/diff_lag1; jumlah baris tak layak dilaporkan. Tambah sepuluh tes unit; tidak ada I/O atau dependensi baru |
| 0.2.16 | 2026-12-14 | Selesaikan T2.3 dengan tes T01/T02 anti-leakage bertanda `leakage`; T02 lulus pada implementasi asli dan gagal pada mutasi yang menghapus shift sebelum rolling. Tidak mengubah produksi |
| 0.2.17 | 2026-12-14 | Implementasi awal T2.5; verifikasi tertunda karena interpreter awal tidak memiliki PyYAML |
| 0.2.18 | 2026-12-14 | Smoke test T2.5 berhasil melalui Python virtual environment proyek |
| 0.2.19 | 2026-12-14 | Clear T2.5 setelah delapan tes terarah membuktikan perilaku rentang harga, validasi horizon, dan determinisme |
| 0.2.20 | 2026-12-14 | Tambah sepuluh tes T2.6 dan bukti mutasi T03; status task ditahan pada konflik langkah lag_7 ke-8 versus horizon maksimal tujuh |
| 0.2.21 | 2026-12-14 | Selaraskan T06 dengan keputusan aktif horizon 1?7, lengkapi tes rolling_mean_7, diff_lag1, lag_7, dan batas horizon; clear T2.6 setelah 15 tes T2.6 dan 8 tes regresi T2.5 lulus |
| 0.2.22 | 2026-12-14 | Implementasikan split kronologis absolut, origin tujuh hari, expanding-window CV, dan guard Gerbang 2; bukti sintetis sesuai 731/157/157, 151 origin per blok, empat fold 60 hari, serta penolakan data pendek |
| 0.2.23 | 2026-12-14 | Sesuaikan hitung n_cal ke rentang kalender dan ambil horizon serta interval origin dari konfigurasi; verifikasi tanggal label hilang tidak menggeser split absolut |
| 0.2.24 | 2026-12-14 | Clear T2.8 setelah dua tes T09 membuktikan urutan split, cakupan target origin, jumlah origin per blok, dan penolakan seri pendek |
| 0.2.25 | 2026-12-14 | Implementasikan rolling-origin evaluation dengan pemotongan riwayat, filtering target imputasi per pasangan, dan pencatatan jumlah origin; tiga tes evaluator lulus |
| 0.2.26 | 2026-12-14 | Tambahkan metrik per horizon, macro dan pooled, pelaporan MAPE terbuang, skill vs naive dan klasifikasi dengan ambang Config; delapan tes metrik/evaluator lulus |
| 0.2.27 | 2026-12-14 | Clear T2.11 setelah tes T10 hitungan manual, T11 reproduksibilitas RF, dan T16 pemindai AST anti-shuffle lulus |
| 0.2.28 | 2026-12-14 | Clear T2.4 setelah verifikasi T16 serta tes runtime memastikan OOB dan early stopping tidak aktif pada estimator factory |
| 0.2.29 | 2026-12-14 | Tambah pemeriksaan batas arsitektur dan satu implementasi forecasting; inject `Config` untuk mencegah I/O YAML di fungsi inti sesuai keputusan pemilik proyek |
| 0.2.30 | 2026-12-14 | Clear T2.13: 17 tes leakage dan 738 tes unit lulus; verifikasi OA-01/KK-03 dan rentang `train_price_min/max`; ukur baseline 151 origin sintetis untuk estimasi runtime P5; T09 nyata menunggu P4 dan T12/T13 menunggu artefak P6 |
| 0.2.31 | 2026-12-14 | Clear T4.1: tambah stage CLI `train features`, keluaran Lapisan 2 per seri dari builder fitur bersama; simpan hanya target observed, log alasan/jumlah baris dibuang, dan flag imputasi untuk sensitivitas; 13 tes terkait lulus; hasil nyata lokal 1.026 baris tanpa NaN per seri |
| 0.2.32 | 2026-12-14 | Clear T4.2: tambah CLI `train split` dan SplitPlan JSON per seri; verifikasi 712 label latih aktual, blok 731/157/157, 151 origin validasi/uji, serta config_hash; perbarui T20/T18 dan catat keputusan sebelum training. Lima tes split dan regression penuh 765 tes lulus |
| 0.2.33 | 2026-12-14 | Clear T4.3: jalankan Gerbang 3 lewat CLI, verifikasi T09 pada target Lapisan 2 nyata, dan cegah `select` saat bukti Gate 2/3 hilang atau kedaluwarsa; 21 tes leakage dan 11 tes terarah lulus |
| 0.2.34 | 2026-12-14 | Tinjau bukti Gerbang 2 untuk tiga seri; margin minimum latih/validasi/uji terukur dan OD-07 mendahului `select`; rekomendasi lanjut P5 dicatat menunggu persetujuan pemilik proyek |
| 0.2.35 | 2026-12-14 | Clear T4.4 setelah pemilik proyek menyetujui hasil Gerbang 2 dan mengizinkan P5 dimulai; tidak ada perubahan split atau training pada task ini |
| 0.2.36 | 2026-12-14 | Clear T5.1: implementasikan evaluasi baseline validasi lewat forecasting rekursif bersama; verifikasi prediksi naive = y(T), MAE manual, n_h=151, dan telusuri variasi H4–H5 beras; tabel/diagnostik laporan lokal diabaikan Git |
| 0.2.37 | 2026-12-14 | Clear T5.2: stabilkan artefak `select` terhadap metadata runtime, catat seed/config pada log dan laporan, serta buktikan byte-identical rerun dan cutoff data sebelum uji akhir; prasyarat Gerbang 2/3 tetap ditegakkan |
| 0.2.38 | 2026-12-15 | Clear T5.3: latih tiga kandidat B0 per seri pada 712 label train dan evaluasi pada 151 origin validasi identik; catat durasi fit per model; petakan parameter awal ke config sesuai keputusan pemilik proyek |
