# EDA Plan — Food Price Prediction System

> **Status:** Rencana EDA v0.2 (direkonsiliasi pasca-keputusan pemilik proyek 2026-12-11; status kesiapan: `SIAP EDA DENGAN PEMBATASAN` — hanya dalam ruang lingkup eksperimen akademik lokal sesuai `docs/gate-0-readiness-report.md`)  
> **Dokumen acuan:** `project-overview.md`, `requirements.md`, `data-specification.md` (v0.2), `ml-specification.md` (v0.1), `data-sources.md`, `dataset-audit.md`, `gate-0-readiness-report.md`  
> **Tanggal penyusunan:** 11 Desember 2026  
> **Fungsi dokumen:** Panduan pelaksanaan Exploratory Data Analysis (EDA) sebelum preprocessing permanen, feature engineering produksi, dan pelatihan model. Seluruh aktivitas EDA bersifat **read-only** terhadap `data/raw/`.

---

## 1. Tujuan EDA

EDA bertujuan memahami karakteristik statistik, kualitas temporal, dan dinamika deret waktu harga pangan harian agar keputusan preprocessing (`Gerbang 1`) dan hipotesis pemodelan tujuh hari ke depan memiliki dasar empiris, tanpa melakukan kebocoran data (*data leakage*) atau pelatihan model.

Secara khusus, EDA menjawab pertanyaan berikut:

1. **Verifikasi kualitas lanjutan (melengkapi `dataset-audit.md`):**
   - Bagaimana pola pasti dari 4 tanggal kalender yang hilang pada Sumber A (`2024-12-25`, `2024-12-26`, `2025-01-01`, `2026-01-01`), dan berapa proyeksi pasti jumlah baris layak latih (`9 fitur + target non-NaN` dengan `MAX_LOOKBACK = 30`) sebelum dan sesudah `ffill(limit=3)`?
   - Apakah terdapat *breakpoint* struktural (V14), harga konstan berkepanjangan (V13), atau lonjakan harian ekstrem (> 35% / > 50% pada kalender penuh, V12) yang merupakan sinyal pasar nyata vs kesalahan input?
2. **Kesesuaian karakteristik seri terhadap prediksi 7 hari ke depan:**
   - Seberapa kuat autokorelasi pada `lag_1`, `lag_7`, `lag_14`, dan `lag_30`, serta seberapa dekat perilaku masing-masing komoditas dengan *random walk* (implikasi terhadap kesulitan mengalahkan *naive forecast*)?
   - Apakah terdapat pola musiman mingguan (`day_of_week`) pada data 7 hari/minggu dan pola musiman tahunan (`month`) yang konsisten di tahun 2024, 2025, dan 2026?
   - Bagaimana distribusi harga dan besar pergerakan kumulatif `h = 1…7` hari kalender (terutama untuk menilai potensi keterbatasan ekstrapolasi pada model berbasis pohon dan perlunya uji `target_mode = diff_lag1`)?
3. **Perbandingan deskriptif lintas sumber (tanpa penggabungan):**
   - Bagaimana perbandingan deskriptif arah tren, volatilitas, dan periode lonjakan ekstrem antara **Sumber A (Kementan)** dan **Sumber B (PIHPS Bank Indonesia)** pada periode tumpang-tindih (`2024-01-01` s.d. `2026-12-10`) serta konteks historis `2023` dari Sumber B? **Penegasan:** PIHPS BI hanya digunakan sebagai **pembanding deskriptif** dan **bukan *ground truth*** untuk Sumber A.

---

## 2. Dataset dan Aturan Pemisahan Sumber

### 2.1 Dataset yang Dianalisis

| Peran | Sumber & File | Komoditas | Wilayah & Tingkat Harga | Rentang & Frekuensi |
|---|---|---|---|---|
| **Kandidat Dataset Utama** | Sumber A — Panel Harga Pangan Harian Kementan (halaman menyebut sumber Bapanas):<br>- `data/raw/kementan_panel_sumut_beras_medium.csv`<br>- `data/raw/kementan_panel_sumut_cabai_merah_keriting.csv`<br>- `data/raw/kementan_panel_sumut_telur_ayam_ras.csv` | - `Beras Medium`<br>- `Cabai Merah Keriting`<br>- `Telur Ayam Ras` | Sumatera Utara · Konsumen (`Rp/kg`) | `2024-01-01` s.d. `2026-12-10` (1.075 hari kalender / ~35,3 bulan; harian 7 hari/minggu; **Desember 2026 merupakan periode parsial 10 hari**) |
| **Pembanding Deskriptif (Bukan Ground Truth)** | Sumber B — PIHPS Nasional Bank Indonesia:<br>- `data/raw/pihps_bi_sumut_beras_medium_1.csv`<br>- `data/raw/pihps_bi_sumut_beras_medium_2.csv`<br>- `data/raw/pihps_bi_sumut_cabai_merah_keriting.csv`<br>- `data/raw/pihps_bi_sumut_telur_ayam_ras_segar.csv` | - `Beras Kualitas Medium I`<br>- `Beras Kualitas Medium II`<br>- `Cabai Merah Keriting`<br>- `Telur Ayam Ras Segar` | Sumatera Utara · Konsumen Pasar Tradisional (`Rp/kg`) | `2023-01-02` s.d. `2026-12-10` (valid) / `2026-12-11` (baris `-`) (~47,3 bulan; hanya hari kerja Senin–Jumat; **Desember 2026 merupakan periode parsial**) |

### 2.2 Aturan Perlindungan Data dan Batasan EDA

1. **Perlindungan data mentah:** Berkas di `data/raw/*.csv` hanya dibaca (*read-only*). EDA dilarang menulis ulang, menimpa, atau menghapus berkas di `data/raw/`, dan wajib memverifikasi hash `sha256` terhadap `data/raw/MANIFEST.csv` (`scripts/verify_raw_manifest.py`) sebelum serta sesudah eksekusi.
2. **Pemisahan mutlak sumber & peran PIHPS BI:** Sumber A dan Sumber B tidak boleh digabungkan menjadi satu deret waktu. **PIHPS BI hanya berperan sebagai pembanding deskriptif dan bukan *ground truth* bagi Sumber A**, karena cakupan pasar tradisional hari kerja, definisi komoditas yang terpecah (`Medium I`/`II`, `Telur Ayam Ras Segar`), serta selisih sistematis survei berbeda dari Sumber A.
3. **Penandaan periode parsial Desember 2026:** Rentang `2026-12-01` s.d. `2026-12-10` (10 hari kalender) adalah **periode parsial (belum genap 1 bulan)**. Seluruh agregasi bulanan (`month = 12` pada tahun 2026) dan grafik musiman wajib memberi penanda eksplisit *[Parsial: 1–10 Des 2026]* serta tidak menyetarakan statistik Desember 2026 dengan bulan penuh.
4. **Tidak ada preprocessing permanen:** Semua reindexing kalender (`freq="D"`), simulasi `ffill`, dan perhitungan lag/rolling selama EDA hanya dilakukan di memori notebook/skrip eksplorasi, bukan menulis kontrak `data/processed/prices_long_clean.csv` atau `features_*.csv` (yang menjadi tanggung jawab `src/preprocessing.py` dan `src/feature_engineering.py`).
5. **Tidak ada pelatihan model & *data snooping*:** EDA tidak melatih model ML, tidak melakukan *tuning*, dan tidak memilih tanggal split berdasarkan bentuk kurva di akhir periode (tanggal batas tetap ditentukan oleh aturan proporsi kronologis pada `ml-specification.md` §7.2).
6. **Tidak mengimpor notebook ke `src/`:** Notebook EDA hanya untuk eksplorasi (DR-06); logika produksi tetap ditulis di modul `src/`.

### 2.3 Prasyarat Sebelum Menjalankan EDA

Sebelum eksekusi EDA dimulai, prasyarat Gerbang 0 berikut harus berstatus terpenuhi/disetujui (lihat status terkini pada [`docs/gate-0-readiness-report.md`](gate-0-readiness-report.md)):

- [x] Dokumentasi keputusan `OD-01` s.d. `OD-04` di [`data/DECISIONS.md`](../data/DECISIONS.md) (sumber utama kandidat Kementan, pembanding PIHPS BI, Sumatera Utara, konsumen `Rp/kg`, varian `Cabai Merah Keriting`).
- [x] Pembuatan [`data/raw/MANIFEST.csv`](../data/raw/MANIFEST.csv) dengan `sha256` seluruh 7 berkas mentah + [`scripts/verify_raw_manifest.py`](../scripts/verify_raw_manifest.py) (`V01`), [`data/commodity_mapping.csv`](../data/commodity_mapping.csv), [`data/region_mapping.csv`](../data/region_mapping.csv) (`V04`), dan [`data/data_spec_config.yaml`](../data/data_spec_config.yaml).
- [x] Dokumentasi pemeriksaan `robots.txt`, ketentuan penggunaan/lisensi, atribusi, dan keterbatasan akses di [`docs/data-sources.md`](data-sources.md) §4 (`NFR-SEC-005`).
- [x] **Otorisasi penggunaan terbatas (2026-12-11):** Pemilik proyek menyetujui penggunaan terbatas dataset Kementan untuk eksperimen akademik lokal (`APPROVED BY PROJECT OWNER` di `data/DECISIONS.md`), sementara lisensi formal dan sinkronisasi Kementan–Bapanas tetap berstatus `NOT VERIFIED` (`SIAP EDA DENGAN PEMBATASAN`).

---

## 3. Variabel yang Dianalisis

### 3.1 Variabel Dasar dari Dataset Mentah

| Variabel | Tipe | Peran di EDA |
|---|---|---|
| `tanggal` | `datetime64[ns]` (`YYYY-MM-DD`) | Indeks kronologis; dasar reindexing kalender harian penuh (`freq="D"`) |
| `tanggal_raw` | `string` | Verifikasi konsistensi format tanggal asli sumber |
| `komoditas` | `string` | Pengelompokan per komoditas (tidak digabung) |
| `wilayah` | `string` | Verifikasi keseragaman wilayah (`Sumatera Utara`) |
| `tingkat_harga` | `string` | Verifikasi keseragaman tingkat konsumen |
| `satuan` | `string` | Verifikasi keseragaman satuan (`Rp/kg`) |
| `harga_raw` | `string` | Inspeksi nilai asli sumber dan token kosong (`'-'`) |
| `harga_rp_kg` | `float64` (nullable) | Variabel target utama (`y_t`) dalam satuan Rupiah/kg |
| `sumber` | `string` | Pemisahan Sumber A vs Sumber B |

### 3.2 Variabel Turunan Eksplorasi (In-Memory, Kausal)

| Variabel Turunan | Definisi | Tujuan Analisis |
|---|---|---|
| `is_missing` | `harga_rp_kg.isna()` setelah reindex harian penuh | Mengukur kelengkapan kalender dan posisi celah |
| `gap_length` | Panjang rentetan hari kosong berurutan | Memverifikasi kepatuhan batas `ffill(limit=3)` dan tidak adanya celah > 7 hari |
| `delta_1d`, `pct_change_1d` | `y_t - y_{t-1}`, `(y_t / y_{t-1}) - 1` | Analisis volatilitas harian, lonjakan ekstrem (> 35% & > 50%), dan distribusi inovasi `diff_lag1` |
| `delta_h` (`h = 1…7`) | `y_{t+h} - y_t` | Mengukur rentang perubahan aktual 1–7 hari ke depan (baseline variabilitas horizon) |
| `lag_1`, `lag_7`, `lag_14`, `lag_30` | `y_{t-k}` | Memeriksa kekuatan hubungan linear/nonlinier dengan fitur lag spesifikasi ML |
| `rolling_mean_7`, `rolling_mean_14`, `rolling_std_7` | Statistik pada `y.shift(1)` | Memahami tren lokal dan klaster volatilitas |
| `day_of_week`, `month`, `year` | Atribut kalender `tanggal` (`0–6`, `1–12`, `2024–2026`) | Mengevaluasi efek hari dalam minggu, musiman bulanan, dan konsistensi antartahun |

---

## 4. Metode Analisis

### 4.1 Audit Kualitas Lanjutan & Diagnosis Celah (`data-spec` §7.1, §8.1, §8.2)

1. **Reindex kalender harian penuh:** Buat rentang kontinu `2024-01-01` s.d. `2026-12-10` (1.075 hari) untuk ketiga komoditas Sumber A.
2. **Analisis pola missing:** Verifikasi tanggal hilang (`2024-12-25`, `2024-12-26`, `2025-01-01`, `2026-01-01`), cek apakah semua komoditas hilang bersamaan (masalah sistem portal pada hari libur), hitung distribusi panjang celah (maks = 2 hari).
3. **Simulasi dampak fitur & proyeksi baris layak:** Hitung jumlah baris layak setelah `MAX_LOOKBACK = 30` dengan toleransi `NaN = 0` untuk dua skenario: (a) tanpa imputasi (4 hari hilang merusak jendela beberapa minggu setelahnya) vs (b) dengan `ffill(limit=3)` kausal (`obs_status = imputed_ffill`), lalu konfirmasi keterpenuhan `≥ 200` baris latih dan `≥ 60` origin uji (`Gerbang 1` & `Gerbang 2`).
4. **Pemeriksaan V12, V13, V14:**
   - **V12:** Cek perubahan harian `|Δ%| > 35%` dan `> 50%` pada kalender penuh (Sumber A dan Sumber B).
   - **V13:** Cek panjang rentetan harga identik berturut-turut (ambang ≥ 30 hari).
   - **V14:** Hitung perbandingan median bergulir 90 hari sebelum vs 90 hari sesudah di sepanjang seri untuk mendeteksi potensi *breakpoint* struktural (membedakan perubahan rezim pasar dari perubahan definisi/pelapor).
5. **Verifikasi titik acak manual:** Pilih ≥ 20 tanggal acak terstratifikasi lintas tahun (2024, 2025, 2026) dan verifikasi kesesuaian nilai terhadap tampilan tabel portal sumber (`data-spec` §8.2).

### 4.2 Analisis Statistik Deskriptif & Distribusi

1. Hitung statistik ringkas (`count`, `mean`, `std`, `CV`, `min`, `P1`, `Q1`, `median`, `Q3`, `P99`, `max`, `skewness`, `kurtosis`) per komoditas secara keseluruhan dan **per tahun (2024, 2025, 2026)**, dengan menandai **Desember 2026 sebagai periode parsial (10 hari: `2026-12-01` s.d. `2026-12-10`)**.
2. Bandingkan rentang `[min, max]` antar tahun (mis. periode awal 2024–2025 vs 2026) untuk menilai risiko *out-of-range* bagi model berbasis pohon (`RandomForestRegressor`, `GradientBoostingRegressor`) yang tidak dapat mengekstrapolasi di luar rentang latih.
3. Hitung statistik distribusi `delta_1d` (`y_t - y_{t-1}`) guna menilai kestabilan target diferensiasi (`diff_lag1`).

### 4.3 Analisis Deret Waktu & Pola Prediktif (Horizon 7 Hari)

1. **Tren & perubahan rezim:** Identifikasi fase naik, turun, dan puncak harga tiap komoditas (mis. kenaikan Beras Medium pertengahan 2025, volatilitas tinggi Cabai Merah Keriting, fluktuasi Telur Ayam Ras).
2. **Musiman mingguan (`day_of_week`):** Uji perbedaan rata-rata/median harga dan perubahan harian (`delta_1d`) antara Senin–Minggu pada Sumber A untuk mengetahui apakah efek akhir pekan/hari pasar nyata muncul di data 7 hari/minggu.
3. **Musiman bulanan (`month`):** Bandingkan pola bulanan (Jan–Des) lintas tahun 2024, 2025, dan 2026 (~3 siklus tahun) untuk mengevaluasi konsistensi fitur `month` (`OML-05`), dengan memberi penanda bahwa **Desember 2026 hanya mencakup 10 hari (periode parsial)**.
4. **Autokorelasi (ACF & PACF):** Hitung ACF dan PACF hingga lag 35 pada level harga (`y_t`) dan selisih pertama (`delta_1d`) untuk mengukur persistensi harga serta apakah terdapat korelasi sisa di lag 7, 14, atau 30.
5. **Pertumbuhan simpangan per horizon (`h = 1…7`):** Hitung `MAE_naive_h = mean(|y_{t+h} - y_t|)` dan persentil error *naive* untuk `h = 1…7` pada skala keseluruhan sebagai tolok ukur variabilitas alamiah 7 hari ke depan (tanpa memilih parameter model).

### 4.4 Analisis Perbandingan Deskriptif Lintas Sumber (Sumber A vs Sumber B)

1. Pada irisan 765 hari kerja (`2024-01-01` s.d. `2026-12-10`), analisis distribusi selisih `Sumber A − Sumber B`, korelasi bergulir (*rolling correlation* 60 hari), dan arah perubahan harian bersama pada tanggal yang sama **sebagai pembandingan deskriptif (PIHPS BI bukan *ground truth* bagi Sumber A)**.
2. Tinjau periode `2023` pada Sumber B (yang tidak tercakup di Sumber A) dan kejadian lonjakan Des 2025 pada Cabai/Telur sebagai konteks historis volatilitas pasar Sumatera Utara.

---

## 5. Rencana Visualisasi

Seluruh visualisasi dibuat menggunakan Matplotlib (disimpan dengan resolusi terbaca, judul, satuan `Rp/kg`, dan label tanggal jelas):

| ID | Visualisasi | Komoditas / Sumber | Tujuan Keputusan |
|---|---|---|---|
| **VIZ-01** | **Deret waktu penuh (`2024–2026`)** dengan penanda 4 tanggal hilang & ringkasan median tahunan | 3 komoditas Sumber A | Melihat tren, regime shift, klaster volatilitas, dan posisi celah |
| **VIZ-02** | **Overlay deret tahunan (`2024` vs `2025` vs `2026`)** pada sumbu bulan (Jan–Des), dengan penanda **Des 2026 parsial (1–10 Des)** | 3 komoditas Sumber A | Menilai konsistensi pola musiman bulanan (`month`, `OML-05`) |
| **VIZ-03** | **Histogram & boxplot** harga (`Rp/kg`) serta perubahan harian (`delta_1d`, `pct_change_1d`) | 3 komoditas Sumber A | Menilai skewness, ekor berat (*heavy tail*), dan kewajaran lonjakan |
| **VIZ-04** | **Boxplot/strip plot per `day_of_week`** (Senin–Minggu) untuk `delta_1d` dan level harga | 3 komoditas Sumber A | Menguji keberadaan pola mingguan nyata pada data 7 hari/minggu (`E3`) |
| **VIZ-05** | **Plot ACF & PACF (lag 1–35)** untuk level `y_t` dan `delta_1d`, plus *scatter* `y_t` vs `lag_1` & `lag_7` | 3 komoditas Sumber A | Menilai kedekatan ke *random walk* dan relevansi `lag_1/7/14/30` |
| **VIZ-06** | **Volatilitas bergulir (`rolling_std_7`)** dan kurva error alamiah `|y_{t+h} - y_t|` untuk `h = 1…7` | 3 komoditas Sumber A | Memahami periode berisiko tinggi dan pertumbuhan variabilitas horizon 1–7 |
| **VIZ-07** | **Perbandingan deskriptif paralel Sumber A vs Sumber B** (`2023–2026`) & scatter selisih pada 765 tanggal irisan *(PIHPS hanya pembanding deskriptif, bukan ground truth)* | Kementan vs PIHPS BI | Membandingkan arah tren secara deskriptif, mendokumentasikan alasan larangan penggabungan |

---

## 6. Keluaran (Deliverables) EDA

Setelah Gerbang 0 terpenuhi dan seluruh langkah EDA dijalankan, keluaran berikut wajib dihasilkan pada struktur lokasi baku:

1. **Notebook eksplorasi:** `notebooks/exploratory_analysis.ipynb` yang dapat dijalankan ulang secara *read-only* terhadap `data/raw/*.csv`, bebas logika produksi (`src/` tidak bergantung pada notebook).
2. **Laporan temuan EDA:** `docs/eda-report.md` yang memuat:
   - Hasil verifikasi lanjutan V12, V13, V14, dan pengecekan 20 titik acak ke sumber.
   - Tabel statistik deskriptif per komoditas dan per tahun (dengan penandaan **Desember 2026 sebagai periode parsial**).
   - Proyeksi jumlah baris layak latih (`Gerbang 1` & `Gerbang 2`) sebelum/sesudah `ffill(limit=3)`.
   - Temuan autokorelasi, pola mingguan/bulanan, regime shift, dan lonjakan valid.
   - Ringkasan perbandingan deskriptif Sumber A vs Sumber B (tanpa penggabungan, menegaskan PIHPS bukan *ground truth*).
3. **Direktori gambar EDA:** `data/reports/eda/figures/` (berkas PNG untuk `VIZ-01` s.d. `VIZ-07`).
4. **Direktori metrik & tabel EDA:** `data/reports/eda/metrics/` (berkas CSV/JSON ringkasan statistik deskriptif, proyeksi baris layak latih, korelasi/ACF, dan perbandingan deskriptif Sumber A vs Sumber B).
5. **Catatan keputusan ke `data/DECISIONS.md`:**
   - Penetapan final aturan missing data `OD-06` (`ffill(limit=3)` pada 4 hari libur nasional, `nan_tolerance_in_window = 0`).
   - Penetapan batas `train_end`, `val_end`, `test_end` (`OD-07`) secara kronologis sesuai proporsi `ml-specification.md` §7.2 (dilakukan di Tahap 4 sebelum pelatihan).
   - Catatan hipotesis pemodelan awal yang akan diuji pada validasi (`E1: diff_lag1`, `E2: month`, `E3: day_of_week`).

---

## 7. Checklist Keluar Tahap EDA

- [ ] Otorisasi terbatas Gerbang 0 pada `docs/gate-0-readiness-report.md` (`SIAP EDA DENGAN PEMBATASAN`) dipatuhi sepenuhnya sepanjang EDA (ruang lingkup lokal, atribusi dicantumkan, tidak ada klaim lisensi formal atau sinkronisasi Kementan–Bapanas).
- [ ] Seluruh berkas di `data/raw/` memiliki hash `sha256` yang tidak berubah sebelum dan sesudah EDA (`scripts/verify_raw_manifest.py` PASS).
- [ ] Sumber A dan Sumber B tetap terpisah; PIHPS hanya dianalisis sebagai pembanding deskriptif (bukan *ground truth*), dan Desember 2026 ditandai sebagai periode parsial.
- [ ] Seluruh analisis §4.1–§4.4 dan visualisasi `VIZ-01`–`VIZ-07` selesai dijalankan pada `data/raw/` dan disimpan ke `notebooks/exploratory_analysis.ipynb`, `docs/eda-report.md`, `data/reports/eda/figures/`, serta `data/reports/eda/metrics/`.
- [ ] Pemeriksaan manual 20 titik acak, V12, V13, dan V14 terdokumentasi.
- [ ] Proyeksi baris layak latih memadai untuk `Gerbang 1` dan `Gerbang 2`.
- [ ] Belum ada preprocessing permanen ke `data/processed/` dan belum ada model yang dilatih saat EDA selesai.
