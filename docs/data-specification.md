# Data Specification — Food Price Prediction System

> **Status:** Spesifikasi v0.2.5 (kriteria V14 Gerbang 1 ditetapkan 14 Desember 2026; status Gerbang 0: **`SIAP EDA DENGAN PEMBATASAN`** berdasarkan persetujuan pengelolaan risiko pemilik proyek tanggal 11 Desember 2026 — butir lisensi formal & sinkronisasi Kementan–Bapanas tetap **`NOT VERIFIED`**)
> **Dokumen induk:** `project-overview.md`
> **Tanggal penyusunan:** 10 Desember 2026 (diperbarui 11 Desember 2026)
> **Fungsi dokumen:** Kontrak data antara tahap pengumpulan, preprocessing, pelatihan, evaluasi, dan inferensi aplikasi Gradio. Seluruh kode di `src/` harus mengikuti dokumen ini; jika kode dan dokumen berbeda, dokumen diperbarui dengan catatan perubahan (lihat Bagian 12 dan `data/DECISIONS.md`).

**Konvensi penanda status** yang dipakai di dokumen ini:

| Penanda | Arti |
|---|---|
| **[WAJIB]** | Aturan tetap, tidak boleh dilanggar |
| **[USULAN]** | Nilai awal yang masuk akal, boleh disesuaikan setelah audit data, perubahannya harus dicatat |
| **[VERIFIKASI]** | Fakta tentang sumber data yang belum dikonfirmasi dan harus dicek langsung sebelum implementasi |

---

## 1. Tujuan dan Prinsip Data

Dataset harus mendukung satu tugas: **memprediksi harga harian komoditas pangan satu hari ke depan, lalu menyusunnya secara rekursif menjadi estimasi tujuh hari**. Konsekuensinya:

1. **Satu baris = satu harga untuk satu kombinasi (tanggal, komoditas, wilayah, tingkat harga).** Tidak ada agregasi bulanan atau triwulanan yang diperlakukan sebagai harian. **[WAJIB]**
2. **Raw data tidak pernah diubah.** Semua perbaikan terjadi pada salinan di `data/processed/` melalui kode yang dapat dijalankan ulang. **[WAJIB]**
3. **Tidak ada informasi masa depan yang boleh masuk ke fitur.** Ini berlaku juga untuk penanganan data hilang (lihat Bagian 7). **[WAJIB]**
4. **Setiap keputusan pembersihan terdokumentasi dan terukur** (berapa baris terdampak, alasannya). **[WAJIB]**
5. **Jika data tidak memenuhi gerbang kelayakan (Bagian 8.4), cakupan proyek dipersempit atau frekuensi direvisi secara eksplisit,** bukan dipaksakan.

---

## 2. Sumber Dataset dan Metode Pengambilan

### 2.1 Status sumber (hasil pemeriksaan langsung 2026-12-11)

| Sumber | Peran | Frekuensi | Status kelayakan & catatan verifikasi |
|---|---|---|---|
| **Panel Harga Pangan Harian Kementan** — `https://datanonkom.pertanian.go.id/master/harga/panel?periode=harian` (portal menyatakan bersumber dari Panel Harga Badan Pangan Nasional) | **Sumber utama eksperimen lokal (`kementan_panel`)** | Harian 7 hari/minggu (`2024-01-01` s.d. `2026-12-10`, 1.075 hari kalender, kelengkapan 99,63%) | **Tersedia & memenuhi frekuensi harian (`PASS`).** `robots.txt` mengizinkan halaman tabel HTML (`Allow: /`), jalur `/export` dilarang (`Disallow: /*/export`) dan butuh login. Penggunaan lokal disetujui pemilik proyek pada **11 Desember 2026** (`APPROVED BY PROJECT OWNER` untuk eksperimen akademik lokal). **Lisensi formal/redistribusi & hubungan sinkronisasi Kementan–Bapanas tetap `NOT VERIFIED` (`PENDING`)** — dilarang mengklaim kesetaraan Bapanas tanpa bukti (lihat `data/DECISIONS.md` & `docs/data-sources.md` §4.1). |
| **Panel Harga Pangan Bapanas** — `https://panelharga.badanpangan.go.id/data/` & `data.badanpangan.go.id` | Kandidat awal (tidak diakses otomatis) | Web UI harian (tidak terunduh); `data.badanpangan.go.id` agregasi bulanan | **Terhalang CAPTCHA & autentikasi.** UI memakai Google reCAPTCHA dan API mengembalikan `401 Unauthorized` / butuh token `Bearer`. |
| **PIHPS Nasional (Bank Indonesia)** — `https://www.bi.go.id/hargapangan/` (`GetGridDataDaerah`) | **Sumber pembanding deskriptif (`pihps_bi`)** | Harian hari kerja saja (Senin–Jumat, `2023-01-02` s.d. `2026-12-10`, kehilangan kalender 28,68%) | **Tidak layak sebagai data latih kalender 7 hari** (`28,68% > 15%` Gerbang 1) dan beras medium terpecah menjadi Kualitas Medium I & II. Dipakai **hanya sebagai pembanding deskriptif**, bukan *ground truth* dan tidak digabung dengan Sumber A. Lisensi formal & izin redistribusi: **`NOT VERIFIED`** (*"Hak Cipta © 2022 PIHPS Nasional - Semua Hak Dilindungi"*). |
| **Portal Satu Data Indonesia (`data.go.id`) & SiHarapanku Sumut** | Tidak digunakan | CKAN API `404` / non-harian (tahunan-triwulanan) / DKI Jakarta / nilai `0` | **Tidak layak.** Tidak digunakan sebagai data latih maupun pemeriksaan silang `V18`. |

> Catatan: PIHPS BI dan Kementan/Bapanas adalah dua sistem berbeda dengan metodologi, cakupan pasar, cakupan hari (hari kerja vs 7 hari/minggu), dan nomenklatur yang berbeda. **Keduanya tidak boleh digabung dalam satu deret waktu.** PIHPS BI hanya berstatus pembanding deskriptif terpisah.

### 2.2 Prosedur penentuan sumber final (Gerbang 0)

Lakukan berurutan; berhenti pada langkah pertama yang berhasil memenuhi Gerbang Kelayakan Data (Bagian 8.4):

1. Periksa Panel Harga Bapanas: apakah ada fitur ekspor/unduh (CSV/XLSX) atau endpoint JSON yang dipakai halaman tersebut, dan berapa panjang rentang tanggal maksimum per permintaan.
2. Baca syarat penggunaan situs dan `robots.txt` sebelum melakukan pengambilan otomatis. Pengambilan otomatis hanya dilakukan jika diizinkan; bila tidak, gunakan unduhan manual resmi atau minta data ke penyedia.
3. Jika Bapanas tidak memenuhi syarat, evaluasi PIHPS dengan prosedur yang sama.
4. Jika keduanya gagal, **jangan** memakai data bulanan sebagai pengganti. Pilih salah satu: (a) kurangi komoditas/wilayah, (b) ubah frekuensi dan horizon proyek (mis. mingguan, 4 minggu ke depan) dan revisi `project-overview.md` secara eksplisit.

### 2.3 Metode pengambilan

- **Prioritas metode:** unduhan resmi (CSV/XLSX) → API resmi → pengambilan otomatis tabel halaman (hanya bila diizinkan) → input manual (hanya sebagai jalan terakhir, dengan dokumentasi).
- Pengambilan dilakukan **per komoditas × per wilayah × per potongan rentang tanggal**, mengikuti batas yang diterima sumber. Beri jeda antarpermintaan agar tidak membebani server.
- **Konvensi lokasi dan penamaan aktual `data/raw/`:** Ketujuh berkas awal dari `scripts/fetch_datasets.py` disimpan langsung di `data/raw/` dengan nama:
  - `kementan_panel_sumut_{beras_medium|cabai_merah_keriting|telur_ayam_ras}.csv`
  - `pihps_bi_sumut_{beras_medium_1|beras_medium_2|cabai_merah_keriting|telur_ayam_ras_segar}.csv`
- **Proteksi anti-timpa:** `scripts/fetch_datasets.py` **dilarang menimpa** berkas yang sudah ada (secara bawaan menolak jalan jika berkas target sudah tersedia). Pengambilan snapshot baru wajib memakai flag `--versioned` yang menghasilkan nama baru `{stem}__ambil-{YYYYMMDD_HHMMSS}.csv` dengan penciptaan berkas eksklusif (`open("x")`) dan didaftarkan sebagai baris baru di `MANIFEST.csv`.

### 2.4 Manifest pengambilan (wajib)

Setiap file raw dicatat di `data/raw/MANIFEST.csv` dan integritasnya diverifikasi menggunakan `scripts/verify_raw_manifest.py` (pemeriksaan `V01`):

| Kolom | Tipe | Keterangan |
|---|---|---|
| `file_name` | string | Nama file di `data/raw/` |
| `source_name` | string | `kementan_panel` / `pihps_bi` |
| `source_label` | string | Label sumber persis di dalam CSV mentah |
| `source_url` | string | URL halaman atau endpoint sumber |
| `commodity` | string | Nama komoditas asli di sumber |
| `region` | string | Wilayah asli di sumber (`Sumatera Utara`) |
| `price_level` | string | Tingkat harga asli (`Konsumen` / `Konsumen (Pasar Tradisional)`) |
| `unit` | string | Satuan (`Rp/kg`) |
| `date_start_requested`, `date_end_requested` | date | Rentang yang diminta saat akuisisi |
| `date_start_actual`, `date_end_actual` | date | Tanggal awal dan akhir pada berkas |
| `last_valid_obs_date` | date | Tanggal observasi harga valid terakhir |
| `date_range` | string | Ringkasan rentang tanggal (`YYYY-MM-DD..YYYY-MM-DD`) |
| `row_count` | int | Jumlah baris mentah |
| `valid_obs_count` | int | Jumlah observasi harga valid (non-kosong) |
| `retrieved_at` | datetime (ISO 8601, `Asia/Jakarta`) | Waktu pengambilan |
| `retrieved_by` | string | Orang/skrip yang mengambil (`scripts/fetch_datasets.py`) |
| `method` | enum | `download` / `api` / `scrape` / `manual` |
| `file_size_bytes` | int | Ukuran berkas aktual dalam byte |
| `sha256` | string | Hash SHA-256 berkas aktual untuk deteksi perubahan |
| `notes` | string | Anomali, keterbatasan, catatan missing rows |

**Pengambilan ulang:** jika data periode yang sama diambil lagi dan hash berbeda, simpan sebagai file baru (jangan menimpa), catat perbedaannya, dan tentukan versi mana yang dipakai.

**Snapshot beririsan (KK-04, diperluas 2026-12-12):** perbandingan hanya dilakukan pada identitas seri yang sama (`source_name`, `commodity`, `region`, `price_level`). Rentang tanggal aktual identik dengan hash berbeda berstatus `registered_variant`; rentang berbeda tetapi beririsan berstatus `registered_overlap`; rentang tidak beririsan (termasuk bersebelahan) didaftarkan biasa. Varian dan overlap diberi catatan di `notes`, tidak digabung, dan versi aktifnya ditetapkan manusia (dicatat di `DECISIONS.md`) sebelum dipakai. Metadata pendaftaran wajib cocok dengan isi berkas (`komoditas`, `wilayah`, `tingkat_harga`, `satuan`, `sumber`) dan dengan `commodity_mapping.csv`/`region_mapping.csv`.

---

## 3. Cakupan: Komoditas, Wilayah, Tingkat Harga

### 3.1 Komoditas

Nama komoditas **harus sesuai nomenklatur yang benar-benar ada di sumber**. Tabel berikut mencerminkan pemetaan terkonfirmasi di `data/commodity_mapping.csv` (keputusan `OD-04`):

| `commodity_id` (internal) | Nama kanonis proyek | Nama sumber (Kementan — target pemodelan) | Padanan pembanding PIHPS BI (`is_modeling_target=false`, tidak digabung) |
|---|---|---|---|
| `beras_medium` | Beras Medium | `Beras Medium` (terpisah dari `Beras Medium Non SPHP` & `Beras SPHP`) | `Beras Kualitas Medium I` (`beras_kualitas_medium_1`), `Beras Kualitas Medium II` (`beras_kualitas_medium_2`) — definisi berbeda, tidak identik |
| `cabai_merah_keriting` | Cabai Merah Keriting | `Cabai Merah Keriting` (terpisah dari `Cabai Merah Besar`) | `Cabai Merah Keriting` (`cabai_merah_keriting_pihps`) — pasar tradisional hari kerja |
| `telur_ayam_ras` | Telur Ayam Ras | `Telur Ayam Ras` (`Rp/kg`) | `Telur Ayam Ras Segar` (`telur_ayam_ras_segar`, `Rp/kg`) — definisi survei berbeda (selisih rata-rata ~Rp 2.650/kg) |

Aturan: **[WAJIB]** tabel pemetaan `(source_name, commodity_name_source)` → `commodity_id` disimpan di `data/commodity_mapping.csv`, dan jika ada nama sumber yang tidak terpetakan, pipeline berhenti dengan galat (bukan menebak). Pemetaan wajib memisahkan nama asli sumber dan nama kanonis proyek serta tidak menganggap komoditas berbeda definisi sebagai identik.

### 3.2 Wilayah

- Ditetapkan **satu cakupan provinsi** sesuai keputusan `OD-02`: **Sumatera Utara** (`region_id = sumut`, dipetakan di `data/region_mapping.csv`: `wilayah=12` di Kementan dan `province_id=2` di PIHPS BI). **[WAJIB]**
- Pemilihan satu provinsi menjaga konsistensi geografis sepanjang periode (`2024-01-01` s.d. `2026-12-10`) dan menghindari patahan struktural akibat perubahan jumlah provinsi/pasar pelapor pada rata-rata nasional.
- Antarmuka hanya menampilkan wilayah tetap **"Sumatera Utara"** (tidak menawarkan dropdown wilayah palsu; `AC-F08.2`).

### 3.3 Tingkat harga

- **[WAJIB]** Satu tingkat harga untuk seluruh seri target: **Konsumen / Eceran** (`price_level = konsumen_eceran`, parameter `level=3` pada Sumber A) dalam satuan **Rp/kg** (`unit = kg`) sesuai keputusan `OD-03`.
- Dilarang mencampur harga produsen, pedagang besar, pasar modern, dan eceran dalam satu seri, serta dilarang mencampur `Konsumen` Sumber A dengan `Konsumen (Pasar Tradisional)` Sumber B.

---

## 4. Struktur Data dan Data Dictionary

Pipeline memakai tiga lapisan data.

```text
data/raw/                      -> Lapisan 0: apa adanya dari sumber (immutable)
data/processed/prices_long_clean.csv   -> Lapisan 1: deret harga bersih, 1 baris = 1 tanggal-seri
data/processed/features_<id>.csv       -> Lapisan 2: tabel fitur+target per seri (turunan Lapisan 1)
data/processed/quality_report_<id>.json -> Laporan audit per seri
```

### 4.1 Lapisan 0 — Raw

Berkas mentah aktual di `data/raw/*.csv` disimpan dalam format panjang (*long*) 11 kolom yang dihasilkan oleh `scripts/fetch_datasets.py`:

| Kolom raw aktual | Contoh nilai | Keterangan |
|---|---|---|
| `tanggal` | `2024-01-01` | Tanggal ISO `YYYY-MM-DD` hasil konversi saat akuisisi |
| `tanggal_raw` | `01-01-2024` (Kementan) / `02/01/2023` (PIHPS) | String tanggal asli persis dari sumber |
| `komoditas` | `Beras Medium` | Nama komoditas asli persis di sumber |
| `wilayah` | `Sumatera Utara` | Nama wilayah asli |
| `tingkat_harga` | `Konsumen` / `Konsumen (Pasar Tradisional)` | Tingkat harga asli |
| `satuan` | `Rp/kg` | Satuan harga asli |
| `harga_raw` | `13.604`, `15,550`, `-` | String harga mentah asli sumber (dipertahankan apa adanya) |
| `harga_rp_kg` | `13604` atau kosong | Nilai numerik hasil parsing awal akuisisi |
| `sumber`, `url_sumber`, `tanggal_unduh` | string | Metadata penelusuran asal baris |

Aturan `preprocessing.py` terhadap Lapisan 0: mem-parse ulang `tanggal_raw` dan `harga_raw` secara deterministik dan memverifikasi konsistensinya terhadap `tanggal` dan `harga_rp_kg` (ketidakcocokan memicu peringatan/error audit), serta tetap menolak format berkas tak dikenal.

### 4.2 Lapisan 1 — `prices_long_clean.csv` (kontrak utama)

| Kolom | Tipe | Wajib | Nullable | Aturan / Keterangan |
|---|---|---|---|---|
| `date` | date (`YYYY-MM-DD`) | Ya | Tidak | Tanggal kalender lokal Indonesia, tanpa jam dan zona waktu. Unik per seri |
| `commodity_id` | string | Ya | Tidak | Salah satu nilai di `commodity_mapping.csv` |
| `commodity_name_source` | string | Ya | Tidak | Nama persis di sumber, untuk keterlacakan |
| `region_id` | string | Ya | Tidak | Mis. `nasional`, `sumut` (slug huruf kecil) |
| `region_name_source` | string | Ya | Tidak | Nama persis di sumber |
| `price_level` | enum | Ya | Tidak | `konsumen_eceran` (nilai tetap per dataset) |
| `price_idr` | float64 | Ya | **Ya** | Harga dalam rupiah per `unit`. `NaN` jika tidak ada observasi valid |
| `unit` | enum | Ya | Tidak | `kg` (beras, cabai, telur; telur bisa `kg` atau `butir`, tetapkan satu) |
| `obs_status` | enum | Ya | Tidak | `observed`, `source_missing`, `missing`, `imputed_ffill`, `invalid_removed` (lihat Bagian 7) |
| `is_imputed` | bool | Ya | Tidak | `True` hanya jika `obs_status = imputed_ffill` |
| `gap_length` | int | Ya | Tidak | Panjang rentetan hari tanpa observasi yang mencakup baris ini (0 jika `observed`) |
| `source_name` | string | Ya | Tidak | `kementan_panel` / `pihps_bi` |
| `source_file` | string | Ya | Kondisional | Nama file raw asal; null hanya pada baris sintetis `missing` tanpa baris sumber |
| `retrieved_at` | datetime | Ya | Kondisional | Salinan dari manifest; null hanya pada baris sintetis `missing` tanpa baris sumber |

Satu seri diidentifikasi oleh `series_id = {commodity_id}__{region_id}__{price_level}`.

**[WAJIB]** Lapisan 1 berisi **kalender harian penuh** dari tanggal pertama sampai terakhir observasi untuk setiap seri (termasuk baris `missing`), sehingga celah terlihat eksplisit dan lag berbasis hari kalender benar.

### 4.3 Lapisan 2 — `features_<series_id>.csv`

| Kolom | Tipe | Definisi |
|---|---|---|
| `date` | date | Tanggal target (hari yang diprediksi) |
| `target` | float64 | `price_idr` pada `date` |
| `lag_1` | float64 | `price_idr(t-1)` |
| `lag_7` | float64 | `price_idr(t-7)` |
| `lag_14` | float64 | `price_idr(t-14)` |
| `lag_30` | float64 | `price_idr(t-30)` |
| `rolling_mean_7` | float64 | Rata-rata `price_idr` pada `t-7 … t-1` (digeser 1 hari) |
| `rolling_mean_14` | float64 | Rata-rata pada `t-14 … t-1` |
| `rolling_std_7` | float64 | Simpangan baku sampel pada `t-7 … t-1` |
| `day_of_week` | int 0–6 | Senin = 0 |
| `month` | int 1–12 | Bulan kalender |
| `any_imputed_in_window` | bool | **[USULAN]** `True` jika ada nilai `imputed_ffill` dalam jendela 30 hari fitur (untuk analisis sensitivitas, tidak harus menjadi fitur model) |

Aturan konstruksi:

- Semua fitur dibuat dengan `shift(1)` atau lebih **sebelum** operasi `rolling`. Contoh yang benar: `s.shift(1).rolling(7).mean()`.
- Baris dengan fitur atau target `NaN` **dibuang dari set pelatihan/evaluasi** (tidak diisi), dan jumlahnya dicatat.
- Fungsi pembuat fitur yang sama (`src/feature_engineering.py`) dipakai untuk pelatihan **dan** inferensi rekursif. **[WAJIB]**

### 4.4 Metadata artefak model (`.joblib`)

Wajib tersimpan di dalam artefak, sesuai `project-overview.md` bagian 7.3:

```python
metadata = {
    "series_id": "beras_medium__nasional__konsumen_eceran",
    "commodity_id": "...", "region_id": "...", "price_level": "...", "unit": "kg",
    "source_name": "...", "source_retrieved_at": "YYYY-MM-DD",
    "data_start": "YYYY-MM-DD", "data_end": "YYYY-MM-DD",
    "n_observed": 0, "pct_missing": 0.0, "n_imputed": 0,
    "imputation_rule": "ffill_max_3_days",
    "feature_names": [...],              # urutan kolom persis seperti saat latih
    "algorithm": "RandomForestRegressor", "hyperparameters": {...},
    "model_version": "v0.1.0", "trained_at": "YYYY-MM-DDTHH:MM:SS+07:00",
    "split": {"train_end": "...", "val_end": "...", "test_end": "..."},
    "metrics_test": {"MAE": 0, "RMSE": 0, "MAPE": 0, "per_horizon": {...}},
    "baseline_naive_metrics": {...},
    "data_spec_version": "0.1",
    "min_history_days": 30, "max_staleness_days": 7,
}
```

---

## 5. Format Tanggal, Angka, dan Satuan

### 5.1 Tanggal

- **Format internal:** ISO 8601 `YYYY-MM-DD`, dtype `datetime64[ns]` di pandas (dinormalisasi ke tengah malam). **[WAJIB]**
- **Format sumber** (mis. `DD/MM/YYYY`, nama bulan Indonesia seperti "Agu", "Okt", "Des") **di-parse dengan format eksplisit**, bukan `dayfirst` tebakan. Tabel nama bulan Indonesia: `Jan, Feb, Mar, Apr, Mei, Jun, Jul, Agu/Agt, Sep, Okt/Nov, Des`. Tanggal yang gagal di-parse **menghentikan** pipeline dan dilaporkan; tidak boleh diubah menjadi `NaT` lalu dibuang diam-diam.
- Tanggal diasumsikan zona `Asia/Jakarta` (WIB), tanpa komponen jam.
- Tanggal di masa depan relatif terhadap `retrieved_at` dianggap tidak valid (hari yang sama dengan `retrieved_at` sah). Perbandingan berdasarkan tanggal kalender Asia/Jakarta.
- Aturan `retrieved_at` (keputusan pemilik proyek, 2026-12-12): `YYYY-MM-DD` diterima sebagai tanggal kalender Asia/Jakarta; datetime ISO 8601 dengan offset diterima dan dikonversi ke Asia/Jakarta; datetime yang memuat waktu tanpa zona waktu ditolak; `None`/`NaN`/`NaT` dan nilai tak valid ditolak. Kegagalan: `DataValidationError` berkode `E-PRE-DATE`.
- Tanggal sumber yang memuat komponen waktu dinormalisasi ke tengah malam (setara `.dt.normalize()`) sebelum validasi masa depan; kolom mentah dipertahankan. Tahun di luar rentang `datetime64[ns]` (1677-09-21..2262-04-11) ditolak dengan galat bertipe, bukan dibuang.

### 5.2 Harga

- **Satuan:** rupiah (IDR) per satuan fisik komoditas, disimpan sebagai angka murni tanpa simbol atau pemisah ribuan. **[WAJIB]**
- **Parsing format Indonesia:** titik hanya menjadi pemisah ribuan dengan pengelompokan tiga digit yang valid; koma menjadi pemisah desimal. Hapus `Rp` dan spasi, buang titik pemisah ribuan yang valid, ganti koma desimal dengan titik, lalu konversi ke float. Titik dengan pengelompokan tidak valid (mis. `14.25`) ditolak, bukan ditebak sebagai desimal. Keputusan pemilik proyek 2026-12-13 menggantikan aturan ambigu sebelumnya.
- **Token nilai-hilang di sumber** yang harus dipetakan ke `NaN`: `""`, `"-"`, `"–"`, `"N/A"`, `"NA"`, `"null"`. Nilai `0` **bukan** token hilang otomatis; harga nol diperlakukan sebagai tidak valid (Bagian 7.3).
- Presisi: simpan apa adanya (biasanya bilangan bulat rupiah). Tidak ada pembulatan pada Lapisan 1.

### 5.3 Satuan fisik

| Komoditas | Satuan baku | Catatan |
|---|---|---|
| Beras Medium (`beras_medium`) | Rp/kg | Terkonfirmasi pada Sumber A (`Rp/kg`) |
| Cabai Merah Keriting (`cabai_merah_keriting`) | Rp/kg | Varian tunggal dipilih (`OD-04`); terkonfirmasi `Rp/kg` |
| Telur Ayam Ras (`telur_ayam_ras`) | Rp/kg | Terkonfirmasi `Rp/kg` pada Sumber A dan Sumber B (`denomination: "kg"`) |

Jika satuan berubah di tengah periode, **jangan dikonversi diam-diam**: tandai sebagai *breakpoint definisi* dan pilih (a) memotong data pada titik perubahan atau (b) mengonversi dengan faktor terdokumentasi.

---

## 6. Penanganan Duplikasi

Duplikasi dievaluasi pada kunci `(date, commodity_id, region_id, price_level)`.

| Kasus | Deteksi | Tindakan |
|---|---|---|
| **Duplikat identik** (semua kolom sama) | `df.duplicated(keep=False)` | Hapus salinan, simpan satu. Catat jumlahnya |
| **Harga sama, provenance berbeda** | Kunci sama dan harga sama; hanya kolom provenance berbeda | Simpan satu observasi dari `retrieved_at` terbaru; catat semua provenance dalam `step_log`. Tanggal-only dibandingkan sebagai kalender WIB; timestamp ber-offset dibandingkan sebagai instant; tanggal-only dan timestamp pada hari WIB sama, tie, atau metadata lain berbeda → BLOCK untuk investigasi. Datetime berjam tanpa zona ditolak. |
| **Duplikat konflik** (kunci sama, harga berbeda) | Grup dengan `(date, series_id)` sama dan harga berbeda | BLOCK; jangan dirata-rata atau dipilih diam-diam. Investigasi versi, subkomoditas tersamar, atau konflik lain dan catat keputusan di `DECISIONS.md` |
| **Tumpang tindih antar file raw** (potongan rentang bersinggungan) | Cek rentang tanggal di manifest | Deduplikasi dengan aturan di atas; hitung berapa hari yang tumpang tindih |
| **Seri ganda** (nama komoditas berbeda di sumber, maksudnya sama) | Audit `commodity_mapping.csv` | Putuskan eksplisit di tabel pemetaan; jangan digabung otomatis berdasarkan kemiripan teks |

**[WAJIB]** Setelah deduplikasi, `(date, series_id)` harus unik; ini dicek dengan `assert`.

---

## 7. Penanganan Data Hilang dan Nilai Tidak Valid

Prinsip: **tidak ada interpolasi otomatis** (sesuai `project-overview.md` bagian 5). Interpolasi linear/spline memakai nilai setelah celah, sehingga membocorkan masa depan ke fitur dan **dilarang**. Satu-satunya pengisian yang diperbolehkan adalah *forward fill* terbatas, yang kausal (hanya memakai masa lalu), dan hanya setelah pola kehilangan data dianalisis.

### 7.1 Langkah 1 — Diagnosis pola kehilangan data (wajib sebelum memutuskan)

Hitung dan simpan di `quality_report`:

- `pct_missing_total` = hari kosong / total hari kalender dalam rentang.
- Distribusi **panjang celah** (rentetan hari kosong berurutan): median, p90, maksimum, jumlah celah per panjang.
- **Pola hari dalam minggu**: apakah kosong terkonsentrasi pada Sabtu/Minggu (indikasi sumber hanya mencatat hari kerja)?
- **Pola kalender**: apakah kosong terkonsentrasi pada libur nasional / cuti bersama / Idulfitri?
- **Pola temporal**: apakah ketersediaan menurun di awal/akhir periode (mis. pelaporan baru dimulai kemudian)?
- Apakah kosong bersamaan lintas komoditas (masalah sistem sumber) atau spesifik per komoditas?

### 7.2 Langkah 2 — Keputusan berdasarkan pola

| Pola ditemukan | Keputusan **[USULAN]** | Konsekuensi |
|---|---|---|
| **A. Celah pendek acak** (≤ 3 hari berurutan) | `forward fill` dengan batas `limit = 3`; tandai `obs_status = imputed_ffill`, `is_imputed = True` | Harga diasumsikan tetap sampai observasi berikutnya; hitung jumlah dan persentase imputasi |
| **B. Akhir pekan/libur sistematis kosong** | Pilihan 1: **forward fill** akhir pekan/libur dari hari kerja terakhir (karena harga pasar tradisional praktis tidak berubah dalam pelaporan) dengan `limit = 3` dan tanda imputasi. Pilihan 2: **ubah horizon ke hari kerja** dan revisi dokumen induk. Pilihan 1 mempertahankan horizon 7 hari kalender sesuai rancangan | Dokumentasikan; fitur `day_of_week` perlu dievaluasi karena nilainya terpengaruh pola imputasi |
| **C. Celah sedang** (4–7 hari) | **Tidak diisi.** Baris tetap `missing`. Fitur yang jendelanya mencakup celah menghasilkan `NaN` dan baris dibuang dari pelatihan | Kehilangan sebagian sampel, tetapi tidak ada nilai buatan yang panjang |
| **D. Celah panjang** (> 7 hari) | **Tidak diisi.** Seri dipecah menjadi **segmen kontinu**; fitur dihitung per segmen (tidak melintasi celah). Segmen yang < `min_segment_days` (**[USULAN]** 60 hari) tidak dipakai untuk pelatihan | Dilaporkan sebagai batas kualitas |
| **E. Kehilangan di akhir seri** (tanggal terakhir tidak terbaru) | Tidak diisi. Gunakan aturan `max_staleness_days` di Bagian 10 | Aplikasi memberi peringatan |
| **F. Kehilangan dominan** (> 20% total, atau pola tidak dapat dijelaskan) | Seri **ditolak** untuk pemodelan harian (Gerbang Kelayakan gagal) | Persempit cakupan atau ubah frekuensi |

Seluruh ambang di atas (3, 7, 60, 20%) berstatus **[USULAN]**; ubah hanya dengan catatan di `DECISIONS.md` dan **sebelum** melihat hasil evaluasi model, agar ambang tidak disetel demi skor.

### 7.3 Nilai tidak valid (bukan sekadar hilang)

Token missing resmi dari T3.3 pada baris sumber tetap memiliki baris dan provenance sumber, dengan `price_idr = NaN` dan `obs_status = source_missing`. Status `missing` hanya untuk tanggal tanpa baris sumber yang dibuat saat reindex; pada baris sintetis itu `source_file` dan `retrieved_at` null. `source_missing` bukan gap kalender dan tidak boleh diimputasi. `invalid_removed` juga tetap terpisah dan tidak boleh diimputasi.

| Pemeriksaan | Kriteria **[USULAN]** | Tindakan |
|---|---|---|
| Harga ≤ 0 | `price_idr <= 0` | Ubah ke `NaN`, `obs_status = invalid_removed`, catat |
| Harga non-numerik | Teks nonmissing gagal diparse T3.3 | BLOCK dengan `DataValidationError`; hanya token missing resmi dari T3.3 menjadi `NaN` |
| Di luar rentang masuk akal | Di luar `[floor, ceiling]` per komoditas, ditentukan dari data + konteks (mis. harga < 20% atau > 500% median seri) | **Tandai untuk tinjauan manual**; jangan hapus otomatis |
| Lonjakan ekstrem harian | `|Δ% harian|` > `outlier.daily_change_flag_pct`; hanya pasangan tanggal kalender berurutan dievaluasi | Tandai `outlier_flag`; harga tidak dihapus/diubah. Pasangan yang terpisah oleh tanggal berlubang dihitung di `step_log` |
| Nilai konstan berkepanjangan | Harga identik ≥ N hari (mis. ≥ 30) | Peringatan: kemungkinan data tidak diperbarui (stale) di sumber |

**Perlakuan outlier:** harga cabai merah dapat benar-benar melonjak tajam (kejutan pasokan/cuaca). Lonjakan **nyata tidak boleh dibuang** karena itu justru sinyal yang ingin dipelajari. Hapus hanya jika terbukti kesalahan input (mis. salah digit, `1.250` vs `12.500`), dengan bukti dari hari sekitar atau sumber pembanding, dan catat tiap kasus.

---

## 8. Validasi Kualitas Data

### 8.1 Pemeriksaan otomatis (dijalankan oleh `src/data_loader.py` / `src/preprocessing.py`)

Setiap pemeriksaan memiliki ID, tingkat keparahan, dan tindakan. **BLOCK** = pipeline berhenti; **WARN** = lanjut tetapi dilaporkan.

| ID | Pemeriksaan | Keparahan | Tindakan jika gagal |
|---|---|---|---|
| **V01** | File raw ada dan tercatat di `MANIFEST.csv`; `sha256` cocok | BLOCK | Hentikan |
| **V02** | Kolom wajib ada dan nama dikenal | BLOCK | Hentikan, tampilkan kolom yang hilang |
| **V03** | Semua tanggal ter-parse; tidak ada tanggal setelah `QualityContext.reference_date` yang dinormalisasi ke Asia/Jakarta | BLOCK | Hentikan |
| **V04** | Seluruh nama komoditas/wilayah ada di tabel pemetaan | BLOCK | Hentikan, tampilkan nama tak dikenal |
| **V05** | Satu `price_level` dan satu `unit` per seri | BLOCK | Hentikan |
| **V06** | `(date, series_id)` unik setelah deduplikasi | BLOCK | Hentikan |
| **V07** | `observed` dan `imputed_ffill` memiliki harga numerik positif; `imputed_ffill` konsisten dengan `is_imputed=True`; `missing`, `source_missing`, dan `invalid_removed` memiliki `price_idr=NaN`. Status/provenance harus konsisten dengan §4.2 | BLOCK | Hentikan |
| **V08** | Kalender harian kontinu (tanpa tanggal terlewat di Lapisan 1) | BLOCK | Hentikan |
| **V09** | Persentase hari tanpa harga observasi asli valid: status `missing`, `imputed_ffill`, `source_missing`, dan `invalid_removed` dibagi total hari kalender per seri; setiap tanggal dihitung sekali. Kategori tetap dilaporkan terpisah | BLOCK jika > `gate.max_pct_missing_raw`; selain itu PASS |
| **V10** | Panjang gap kalender asli dari `gap_length` sebelum imputasi, dihitung atas seluruh rentang seri termasuk gap yang membatasi segmen | 0–7 hari PASS; 8–14 hari WARN; >14 hari BLOCK |
| **V11** | Rentang tanggal ≥ minimum | BLOCK | Seri ditolak |
| **V12** | Lonjakan harian ekstrem | WARN | Tinjau manual |
| **V13** | Harga konstan terlalu lama | WARN | Tinjau manual |
| **V14** | Skrining perubahan median menggunakan jendela 90 hari kalender di tiap sisi kandidat. Median memakai harga positif `observed` atau `imputed_ffill`; kecukupan tiap jendela dihitung dari harga positif `observed` asli minimal `ceil(90 × (1 - gate.max_pct_missing_raw))` = 77 hari. Kandidat bila perbedaan median absolut mencapai `gate.v14_shift_warn_pct` = 15% dari median sebelum | Tanpa kandidat: PASS/WARN. Dengan kandidat: WARN/WARN. Tidak cukup cakupan atau observasi: `not_evaluated`/WARN | Kandidat adalah sinyal untuk tinjauan manual, bukan bukti otomatis patahan sumber/definisi. V14 tidak menghasilkan BLOCK; Gate 1 tidak PASS bila V14 `not_evaluated` atau kandidat belum ditinjau |
| **V15** | Jumlah hari `obs_status=imputed_ffill` dibagi total hari kalender per seri | > `gate.max_pct_imputed` BLOCK; selain itu PASS |
| **V16** | Umur tanggal observasi asli valid terakhir terhadap tanggal `retrieved_at` dalam kalender Asia/Jakarta | Umur ≤ 7 hari PASS; > 7 sampai 30 hari WARN; > 30 hari BLOCK. Jika tanggal observasi/retrieval tidak dapat ditentukan, `not_evaluated` WARN |
| **V17** | Rentang tanggal lintas seri: laporkan tanggal awal/akhir, irisan kalender, hari irisan, dan cakupan tiap seri | Rentang identik PASS; irisan parsial atau kosong WARN; tanpa ambang minimum |
| **V18** | Perbandingan deskriptif Kementan–PIHPS BI hanya untuk wilayah, level, satuan, varian komoditas, dan tanggal yang benar-benar sebanding; tidak digabung dan bukan *ground truth* | WARN; `not_evaluated` jika tidak tersedia/tidak sebanding; tidak pernah BLOCK |

V03 menerima tanggal acuan eksplisit melalui `QualityContext`; pemeriksaan tidak membaca jam sistem secara tersembunyi. Untuk V14, V16, V18, atau pemeriksaan lain yang belum dapat dijalankan, gunakan status `not_evaluated` dan alasan yang jelas, dengan severity sesuai tabel.

### 8.2 Pemeriksaan manual (sekali per seri)

- Plot seri penuh, plot per tahun, dan plot histogram harga. Tinjau visual untuk patahan, plateau, dan lonjakan.
- Cek acak ≥ 20 titik data (stratifikasi per tahun) terhadap tampilan situs sumber.
- Tinjau 10 lonjakan terbesar dan 10 celah terpanjang beserta penjelasannya.
- Periksa catatan/perubahan metodologi di situs sumber (perubahan pasar pelapor, perubahan definisi).
- Untuk setiap rentang kandidat V14, cocokkan dengan catatan sumber dan pola pasar/pembanding yang tersedia; catat apakah ada perubahan definisi/pelaporan yang belum terjelaskan. Pergerakan harga saja bukan bukti patahan struktural.

### 8.3 Keluaran: `quality_report_<series_id>.json`

```json
{
  "series_id": "...",
  "source": {"name": "...", "files": ["..."], "retrieved_at": "..."},
  "date_range": {"start": "...", "end": "...", "calendar_days": 0},
  "observations": {"observed": 0, "missing": 0, "imputed": 0, "invalid_removed": 0,
                   "pct_missing": 0.0, "pct_imputed": 0.0},
  "gaps": {"count": 0, "median_len": 0, "p90_len": 0, "max_len": 0,
           "weekend_share": 0.0, "holiday_share": 0.0},
  "duplicates": {"identical_removed": 0, "conflicting": 0},
  "price_stats": {"min": 0, "p1": 0, "median": 0, "p99": 0, "max": 0},
  "outliers_flagged": 0,
  "breakpoints": [],
  "checks": [{"check_id": "V01", "status": "pass", "severity": "BLOCK", "message": "...", "details": {}}],
  "gate_status": "PASS | FAIL",
  "decisions": ["..."]
}
```

Setiap hasil pemeriksaan memiliki `check_id`, `status` (`pass`, `warn`, `block`, `not_evaluated`), `severity` (`WARN` atau `BLOCK`), `message`, dan `details`. `block` hanya berpasangan dengan severity BLOCK; `warn` hanya dengan WARN; `pass` memakai severity pemeriksaan; `not_evaluated` mempertahankan severity pemeriksaan. V18 selalu WARN. `quality.py` menghasilkan report; orchestrator yang menghentikan pipeline pada BLOCK.

### 8.4 Gerbang Kelayakan Data (Gerbang 1)

Seri hanya boleh masuk pemodelan jika **semua** kriteria Gerbang 1 terpenuhi. Ambang missing 15%, gap maksimum 14 hari, imputasi 10%, dan kriteria skrining V14 ditetapkan final untuk T3.12. Kandidat V14 dapat berstatus WARN tanpa menggagalkan Gate 1 setelah tinjauan manual §8.2 mendokumentasikan penjelasan yang memadai; V14 `not_evaluated` tetap menggagalkan Gate 1. Kriteria lain yang masih berlabel usulan tidak menjadi keputusan final hanya karena tercantum di tabel.

| Kriteria | Ambang |
|---|---|
| Rentang data harian | ≥ 365 hari kalender (target dokumen induk: ≥ 12 bulan) |
| Persentase hari tanpa observasi asli | ≤ 15% (dihitung **sebelum** imputasi) |
| Celah terpanjang | ≤ 14 hari (celah lebih panjang memecah seri jadi segmen; tiap segmen ≥ 60 hari) |
| Persentase nilai imputasi | ≤ 10% dari total hari |
| Sampel layak latih setelah pembuatan fitur | ≥ 200 baris, dan ≥ 60 baris pada set uji akhir |
| Definisi harga, satuan, wilayah | Konsisten sepanjang periode; kandidat V14 ditinjau manual dan tidak ada patahan sumber/definisi yang belum terjelaskan |

Raw availability menghitung hari `missing`, `imputed_ffill`, `source_missing`, atau `invalid_removed` (unik per tanggal); imputasi tetap tidak dianggap observasi asli. Persentase imputasi dihitung terpisah dari jumlah hari `imputed_ffill` terhadap total hari kalender.

### 8.5 Kontrak pemeriksaan

Kontrak fungsi: `run_checks(df, cfg, context=None) -> QualityReport`. `QualityContext` opsional dan eksplisit menyediakan `reference_date`, informasi raw manifest/files, mapping komoditas/wilayah, serta DataFrame PIHPS BI. Tidak ada I/O eksternal tersembunyi. Fungsi read-only dan deterministik. Pemeriksaan wajib BLOCK yang tidak dapat dievaluasi menghasilkan `not_evaluated` dengan severity BLOCK (fail-closed); V18 tetap `not_evaluated` WARN bila pembanding tidak ada/tidak sebanding.

Hasil gerbang dicatat per komoditas. Jika hanya sebagian komoditas lolos, lanjutkan dengan yang lolos dan revisi ruang lingkup secara eksplisit di `project-overview.md`.

Kriteria V14 yang disetujui untuk T3.12: jendela kalender 90 hari di sebelum dan sesudah tanggal kandidat; perubahan median absolut minimal 15%; minimal 77 harga observasi asli positif per sisi, diturunkan dari batas kehilangan observasi mentah 15% pada konfigurasi. Harga `imputed_ffill` boleh berkontribusi pada median agar skrining selaras dengan seri Lapisan 1, tetapi tidak menambah hitungan minimum observasi asli. Semua jendela penuh harus memenuhi minimum agar hasil dapat dievaluasi. Kandidat menghasilkan WARN dan wajib ditinjau manual; setelah review T3.10 menyimpulkan pergerakan cabai yang terdeteksi merupakan siklus pasar yang paralel dengan PIHPS, tanpa patahan pelaporan/definisi yang belum terjelaskan, WARN tersebut tidak menggagalkan Gate 1. Kekurangan data menghasilkan `not_evaluated` dan Gate 1 tetap gagal-aman.

---

## 9. Aturan Preprocessing

Urutan eksekusi **tetap**; setiap langkah berupa fungsi murni yang dapat diuji dan dijalankan ulang secara deterministik.

| # | Langkah | Aturan |
|---|---|---|
| 1 | **Muat raw** | Baca dengan `dtype=str` agar tidak ada konversi diam-diam; catat jumlah baris |
| 2 | **Normalisasi nama kolom** | Huruf kecil, spasi → `_`, hapus diakritik/spasi ganda; petakan ke skema Lapisan 1 (T3.2: hanya penggantian nama murni `komoditas`→`commodity_name_source` dan `wilayah`→`region_name_source`; field lain diturunkan dari mapping/manifest pada langkah 5–7) |
| 3 | **Bersihkan teks** | `strip()`, ganti spasi non-breaking; pencocokan nama komoditas/wilayah tanpa membedakan huruf besar/kecil memakai kunci `casefold()` pada langkah 6 (label asli/kanonis mapping tidak ditimpa) |
| 4 | **Parse tanggal** | Format eksplisit (Bagian 5.1); gagal → BLOCK |
| 5 | **Parse harga** | Aturan Bagian 5.2; token hilang → `NaN`; konversi float64 |
| 6 | **Petakan komoditas/wilayah** | Melalui `commodity_mapping.csv`; tak dikenal → BLOCK |
| 7 | **Saring cakupan** | Hanya `series_id` yang diputuskan (komoditas, wilayah, tingkat harga) |
| 8 | **Deduplikasi** | Bagian 6 |
| 9 | **Nilai tidak valid dan outlier** | Bagian 7.3; harga `<= 0` → `NaN` + `invalid_removed`; outlier hanya ditandai |
| 10 | **Reindex kalender harian penuh** | `pd.date_range(start, end, freq="D")` per seri; hari tak ada baris → `missing` |
| 11 | **Diagnosis celah** | Bagian 7.1 |
| 12 | **Imputasi terbatas (opsional, sesuai keputusan)** | Hanya `ffill(limit=N)` dan hanya untuk pola A/B; tandai `is_imputed` |
| 13 | **Hitung `gap_length`, segmentasi** | Pecah seri pada celah > ambang |
| 14 | **Validasi V01–V18** | Hasilkan `quality_report` |
| 15 | **Simpan Lapisan 1** | CSV UTF-8, urut `series_id`, `date`; tanpa indeks |
| 16 | **Bangun fitur (Lapisan 2)** | Bagian 4.3; buang baris `NaN`; catat jumlah |

**Hal yang dilarang saat preprocessing:**

- Interpolasi linear/spline/bfill/mean-imputation global pada seri.
- Normalisasi/standardisasi yang dihitung dari **seluruh** data (termasuk periode uji). Random Forest dan Gradient Boosting tidak memerlukan penskalaan; jika Linear Regression diskalakan, `fit` scaler **hanya pada data latih** (gunakan `Pipeline`).
- Mengacak urutan data.
- Transformasi log atau diferensiasi diterapkan diam-diam. Jika dipakai, harus tercatat di metadata, dan hasil prediksi harus dikembalikan ke satuan harga asli (Rp) sebelum dihitung metriknya.
- Menghapus lonjakan ekstrem hanya karena membuat skor lebih baik.

### 9.1 Pembagian data (rujukan Bagian 8.1 dokumen induk)

- Pembagian **kronologis**, ditetapkan oleh tanggal batas yang disimpan di metadata. **[USULAN]** awal: latih 70% awal, validasi 15% berikutnya, uji akhir 15% terakhir; dengan minimal 60 hari pada uji akhir agar metrik per horizon bermakna.
- Setelah pemilihan model dan hiperparameter selesai, model final **boleh dilatih ulang pada latih+validasi**, tetapi set uji akhir **tidak** pernah dipakai untuk memilih fitur atau hiperparameter.
- Untuk evaluasi lebih kuat: `TimeSeriesSplit` atau *rolling forecasting origin*. Setiap lipatan harus menjalankan **prediksi rekursif 7 hari** dengan harga aktual hari ke-1…7 disembunyikan.
- Imputasi `ffill` bersifat kausal sehingga aman sebelum pembagian; imputasi yang bergantung pada statistik keseluruhan (mis. median) **tidak boleh** dilakukan sebelum pembagian.

---

## 10. Kontrak Data untuk Inferensi (Aplikasi Gradio)

Agar aplikasi konsisten dengan pelatihan:

1. Aplikasi memuat **`prices_long_clean.csv`** (atau berkas riwayat yang setara) untuk `series_id` terpilih dan memuat artefak `.joblib` yang cocok.
2. **Validasi sebelum prediksi** (semua BLOCK menghasilkan pesan galat yang jelas, tanpa angka prediksi):

| Kondisi | Respons |
|---|---|
| File riwayat atau artefak tidak ditemukan | Pesan "data/model tidak tersedia" |
| `series_id` pilihan ≠ `metadata.series_id` | Tolak |
| Riwayat observasi < `min_history_days` (≥ 30 hari terisi, kebutuhan `lag_30`) | Tolak |
| Umur tanggal data terakhir terhadap tanggal hari ini (Asia/Jakarta) | Umur ≤ 7 hari tidak usang; > 7 sampai 30 hari tampilkan peringatan menonjol; > 30 hari tolak prediksi. Batas berasal dari `inference.max_staleness_days_warn` dan `inference.max_staleness_days_block` |
| Fitur tidak dapat dibentuk (ada `NaN` pada jendela fitur terakhir) | Tolak, jelaskan celah data |
| Nama/urutan fitur ≠ `metadata.feature_names` | Tolak |

3. Prediksi rekursif memakai **fungsi fitur yang sama** dengan pelatihan; nilai hasil prediksi dimasukkan ke riwayat sementara dan ditandai sebagai `forecast` (bukan `observed`).
4. Tampilkan: tanggal data terakhir, harga terakhir, sumber, tanggal pengambilan data, versi model, dan peringatan bahwa hasil adalah estimasi.

---

## 11. Struktur File Pendukung

```text
data/
├── raw/
│   ├── kementan_panel_sumut_*.csv   # 3 file Sumber A apa adanya (immutable)
│   ├── pihps_bi_sumut_*.csv         # 4 file Sumber B pembanding deskriptif (immutable)
│   └── MANIFEST.csv                 # metadata + sha256 seluruh 7 file raw
├── reports/
│   ├── dataset-audit.csv
│   └── eda/
│       ├── figures/
│       └── metrics/
├── processed/
│   ├── prices_long_clean.csv
│   ├── features_<series_id>.csv
│   └── quality_report_<series_id>.json
├── commodity_mapping.csv            # source_name, commodity_name_source, commodity_id, canonical_name, unit, is_modeling_target, notes
├── region_mapping.csv               # source_name, region_name_source, source_region_code, region_id, canonical_region_name, is_modeling_target, notes
├── DECISIONS.md                     # log keputusan data (OD-01..OD-04, tanggal, alasan, dampak)
└── data_spec_config.yaml            # konfigurasi cakupan & ambang (v0.2)
```

`data/data_spec_config.yaml` (diselaraskan dengan v0.2, semua ambang di satu tempat agar tidak tersebar di kode):

```yaml
data_spec_version: "0.2"
scope:
  primary_source_candidate: kementan_panel
  comparison_source_descriptive: pihps_bi
  region_id: sumut
  region_name: Sumatera Utara
  price_level: konsumen_eceran
  unit: kg
  commodities: [beras_medium, cabai_merah_keriting, telur_ayam_ras]
price_level: konsumen_eceran
frequency: D
ffill_limit_days: 3
max_gap_days_before_segment: 7
min_segment_days: 60
gate:
  min_calendar_days: 365
  max_pct_missing_raw: 0.15
  max_calendar_gap_days: 14
  max_pct_imputed: 0.10
  min_train_rows: 200
  min_test_rows: 60
  v14_median_window_days: 90
  v14_shift_warn_pct: 15
inference:
  min_history_days: 30
  nan_tolerance_in_window: 0
  max_staleness_days_warn: 7
  max_staleness_days_block: 30
outlier:
  daily_change_flag_pct: 0.50   # per-komoditas dapat berbeda
  constant_streak_warn_days: 30
```

---

## 12. Tata Kelola Data, Keterbatasan, dan Pengendalian Perubahan

- **Hak pakai dan atribusi:** Per **11 Desember 2026**, lisensi formal dan izin redistribusi sumber berstatus **`NOT VERIFIED`**. Pemilik proyek menyetujui penggunaan terbatas dataset Kementan **hanya untuk eksperimen akademik lokal** sebagai keputusan pengelolaan risiko (`APPROVED BY PROJECT OWNER`), bukan izin formal dari penyedia data. Atribusi sumber (nama portal, instansi, URL, tanggal akses) wajib dicantumkan di aplikasi, README, dan laporan. `data/raw/`, `data/processed/`, dan `models/` (`*.joblib`) dikecualikan dari repositori publik lewat `.gitignore` dan dilarang didistribusikan ulang.
- **Privasi:** dataset hanya berisi harga komoditas agregat; tidak ada data pribadi.
- **Keterbatasan yang harus dinyatakan dalam laporan:**
  - Harga adalah laporan/agregasi sumber, bukan transaksi aktual di setiap pasar.
  - Perubahan jumlah pelapor atau metodologi sumber dapat menimbulkan patahan yang tidak berasal dari pasar.
  - Imputasi `ffill` mengasumsikan harga tetap, sehingga menyamarkan volatilitas pada hari yang diisi.
  - Cakupan satu wilayah tidak dapat digeneralisasi ke wilayah lain.
  - Event eksternal (cuaca ekstrem, kebijakan harga/operasi pasar, hari raya) tidak dimodelkan; fitur yang tersedia hanya riwayat harga dan kalender sederhana.
- **Fitur kalender yang mungkin ditambahkan kemudian (bukan bagian v0.1):** penanda hari raya keagamaan dan libur nasional, karena komoditas seperti cabai dan telur cenderung bergerak menjelang hari raya. Tambahkan hanya jika datanya tersedia secara kausal (kalender libur diketahui sebelumnya) dan setelah versi dasar selesai.
- **Pengendalian perubahan:** setiap perubahan pada ambang, definisi komoditas, wilayah, atau aturan imputasi dicatat di `data/DECISIONS.md` dengan format:

```text
[YYYY-MM-DD] Keputusan: ...
Alasan: ...
Dampak (baris/seri terdampak): ...
Versi spesifikasi: 0.x -> 0.y
```

- **Versioning:** naikkan `data_spec_version` setiap perubahan aturan yang memengaruhi Lapisan 1 atau 2; model lama yang dilatih dengan versi spesifikasi berbeda ditandai di metadata.

---

## 13. Daftar Periksa Sebelum Pemodelan (Gerbang 0 dan 1)

**Gerbang 0 — Sumber (rincian di `docs/gate-0-readiness-report.md` · Status: `SIAP EDA DENGAN PEMBATASAN`)**

Pemisahan status pemeriksaan per **11 Desember 2026**:
- Pemilihan sumber: **`APPROVED`** (`kementan_panel` sebagai sumber utama eksperimen lokal; `pihps_bi` pembanding deskriptif terpisah)
- Ketersediaan unduhan dataset: **`PASS`** (7 berkas di `data/raw/`, harian/hari kerja terverifikasi)
- Persetujuan penggunaan internal proyek: **`APPROVED BY PROJECT OWNER`** (11 Desember 2026 — pengecualian penggunaan terbatas ruang lingkup akademik lokal, bukan izin formal penyedia data)
- Lisensi formal dan izin redistribusi: **`NOT VERIFIED`**
- Hubungan dan sinkronisasi Kementan–Bapanas: **`NOT VERIFIED`**

Checklist kriteria Gerbang 0:

- [ ] Sumber final dipilih dan akses data (unduhan/API/izin formal) terkonfirmasi penuh *(Pemilihan sumber `APPROVED`, ketersediaan unduhan `PASS`, penggunaan lokal `APPROVED BY PROJECT OWNER`; namun lisensi formal & hubungan sinkronisasi Kementan–Bapanas tetap `NOT VERIFIED` / `PENDING` — dicatat sebagai pengecualian penggunaan terbatas lokal di `data/DECISIONS.md`)*
- [x] Data benar-benar harian, bukan bulanan/triwulanan *(Sumber A harian 7 hari/minggu, 1.075 hari kalender)*
- [x] Komoditas dipetakan; varian cabai dan definisi beras/telur dipilih dan dicatat *(`data/commodity_mapping.csv` & `DECISIONS.md` OD-04)*
- [x] Wilayah dan tingkat harga dipilih dan dicatat *(`data/region_mapping.csv` & `DECISIONS.md` OD-02, OD-03)*
- [x] Semua file raw tercatat di `MANIFEST.csv` dengan hash *(`data/raw/MANIFEST.csv` + `scripts/verify_raw_manifest.py` terverifikasi PASS untuk 7 berkas; `.gitignore` melindungi `data/raw/`, `data/processed/`, `models/`)*

**Gerbang 1 — Kualitas**

- [x] Preprocessing langkah 1–16 berjalan ulang tanpa galat dari raw (T3.12)
- [x] Pemeriksaan V01–V18 selesai; tidak ada BLOCK (T3.12)
- [x] `quality_report` dibuat untuk setiap seri dan `gate_status = PASS` (T3.12)
- [x] Pemeriksaan manual (8.2) selesai dan temuan dicatat di `docs/eda-report.md`
- [x] Keputusan imputasi dan segmentasi tercatat di `DECISIONS.md`
- [x] Tanggal batas latih/validasi/uji ditetapkan **sebelum** melihat metrik model (OD-07)
- [x] Cross-check deskriptif PIHPS dilakukan terpisah dalam T3.10; sumber tidak digabungkan dan PIHPS bukan ground truth

---

## 14. Riwayat Revisi

| Versi | Tanggal | Perubahan |
|---|---|---|
| 0.1 | 2026-12-10 | Draf awal berdasarkan `project-overview.md`; seluruh nilai bertanda [USULAN]/[VERIFIKASI] menunggu audit data aktual |
| 0.2 | 2026-12-11 | Rekonsiliasi Gerbang 0 terhadap kondisi aktual: penetapan `OD-01`–`OD-04` (dengan catatan PENDING verifikasi resmi & lisensi tertulis), struktur aktual `data/raw/*.csv`, perluasan skema `MANIFEST.csv`, pemetaan terpisah Kementan vs PIHPS BI, serta pembaruan `V18` dan `data_spec_config.yaml` |
| 0.2.1 | 2026-12-11 | Pencatatan keputusan pemilik proyek (11 Desember 2026): pengecualian penggunaan terbatas eksperimen akademik lokal (`APPROVED BY PROJECT OWNER`), pemisahan status Gerbang 0 (`NOT VERIFIED` pada lisensi formal & sinkronisasi Kementan–Bapanas), proteksi `.gitignore`, serta status `SIAP EDA DENGAN PEMBATASAN` |
| 0.2.2 | 2026-12-12 | Penambahan aturan snapshot beririsan (`registered_overlap`) dan validasi metadata pendaftaran terhadap isi berkas dan mapping pada §2.4 (perluasan KK-04; lihat `DECISIONS.md`). Tidak ada perubahan skema manifest 22 kolom maupun cakupan data |
| 0.2.3 | 2026-12-12 | Klarifikasi hasil keputusan pemilik proyek untuk T3.2: aturan `retrieved_at`, normalisasi tengah malam, tahun di luar rentang (§5.1); pencocokan `casefold()` (§9 langkah 3) dan cakupan pemetaan kolom T3.2 (§9 langkah 2). Tidak ada perubahan skema atau cakupan data |
| 0.2.4 | 2026-12-14 | Finalisasi OD-05: batas freshness 7/30 hari; V16 memakai tanggal observasi asli valid terakhir terhadap tanggal akuisisi WIB, sedangkan inference membandingkan tanggal terakhir dengan tanggal kini WIB. Tidak mengubah skema Lapisan 1/2 atau nilai konfigurasi yang sudah sama |
| 0.2.5 | 2026-12-14 | Finalisasi kriteria V14 T3.12: jendela median 90 hari, kandidat ≥15%, minimum 77 observasi asli per sisi turunan dari batas missing 15%; kandidat perlu tinjauan manual, dan V14 `not_evaluated` tetap fail-closed. Gate 1 lulus hanya bila tinjauan tidak menemukan patahan yang belum terjelaskan |
