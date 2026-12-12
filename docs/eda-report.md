# Laporan Exploratory Data Analysis (EDA) — Food Price Prediction System

> **Proyek:** Food Price Prediction System  
> **Tanggal pelaksanaan EDA:** 2026-12-11  
> **Status otorisasi pra-EDA:** **`SIAP EDA DENGAN PEMBATASAN`** (Keputusan Pemilik Proyek **11 Desember 2026** — eksperimen akademik lokal saja; lisensi formal & sinkronisasi Kementan–Bapanas tetap **`NOT VERIFIED`**)  
> **Dokumen acuan:** [`docs/eda-plan.md`](eda-plan.md) (v0.2), [`docs/data-specification.md`](data-specification.md) (v0.2.1), [`docs/ml-specification.md`](ml-specification.md) (v0.1), [`docs/gate-0-readiness-report.md`](gate-0-readiness-report.md)  
> **Artefak eksekusi:** [`notebooks/exploratory_analysis.ipynb`](../notebooks/exploratory_analysis.ipynb) · [`scripts/eda.py`](../scripts/eda.py)  
> **Direktori keluaran:** [`data/reports/eda/figures/`](../data/reports/eda/figures/) (`VIZ-01`–`VIZ-07`) · [`data/reports/eda/metrics/`](../data/reports/eda/metrics/)

---

## 1. Ringkasan Eksekutif & Cakupan Kepatuhan EDA

EDA dijalankan secara **read-only** terhadap tujuh berkas CSV mentah pada `data/raw/` dengan kepatuhan penuh terhadap [`docs/eda-plan.md`](eda-plan.md) dan pembatasan Gerbang 0:

1. **Dataset utama (Sumber A — Panel Harga Pangan Harian Kementan, Sumatera Utara, Konsumen, `Rp/kg`):** tiga seri target (`Beras Medium`, `Cabai Merah Keriting`, `Telur Ayam Ras`) pada rentang **`2024-01-01` s.d. `2026-12-10`** (`1.075` hari kalender / ~35,3 bulan; `1.071` observasi valid per seri).
2. **Pembanding deskriptif terpisah (Sumber B — PIHPS Bank Indonesia, Pasar Tradisional, `Rp/kg`):** empat seri pembanding (`Beras Kualitas Medium I`, `Beras Kualitas Medium II`, `Cabai Merah Keriting`, `Telur Ayam Ras Segar`) pada rentang **`2023-01-02` s.d. `2026-12-10`** (observasi valid) / `2026-12-11` (baris `'-'`). **Sumber B tidak digabungkan dengan Sumber A dan tidak diperlakukan sebagai *ground truth*.**
3. **Periode parsial Desember 2026:** Rentang **`2026-12-01` s.d. `2026-12-10`** (10 hari) ditandai eksplisit sebagai `[Parsial: 1–10 Des 2026]` di seluruh tabel dan visualisasi.
4. **Kebersihan pipeline:** Tidak ada penulisan ke `data/processed/`, tidak ada pelatihan model atau tuning hiperparameter, dan tidak ada perubahan otomatis terhadap `docs/ml-specification.md`.
5. **Verifikasi integritas SHA-256:** Seluruh 7 berkas di `data/raw/` diverifikasi **sebelum** dan **sesudah** EDA menggunakan [`scripts/verify_raw_manifest.py`](../scripts/verify_raw_manifest.py) dan dinyatakan **`PASS (7 file(s) verified)`** tanpa perubahan bit apa pun.

---

## 2. Hasil Audit Kualitas Lanjutan & Diagnosis Celah (§4.1)

Sumber tabel: [`missing_diagnosis.csv`](../data/reports/eda/metrics/missing_diagnosis.csv), [`feature_row_eligibility_projection.csv`](../data/reports/eda/metrics/feature_row_eligibility_projection.csv), [`v12_v13_checks.csv`](../data/reports/eda/metrics/v12_v13_checks.csv), [`v14_breakpoints_90d.csv`](../data/reports/eda/metrics/v14_breakpoints_90d.csv), [`top10_daily_jumps.csv`](../data/reports/eda/metrics/top10_daily_jumps.csv), [`spot_check_21_points.csv`](../data/reports/eda/metrics/spot_check_21_points.csv).

### 2.1 Diagnosis Pola Kehilangan Data (Sumber A)

- **Tanggal hilang identik lintas ketiga komoditas:** Tepat **4 hari kalender** (`0,3721%` dari `1.075` hari) hilang secara bersamaan pada ketiga komoditas:
  1. `2024-12-25` s.d. `2024-12-26` — **celah 2 hari** (Hari Raya Natal & Cuti Bersama; tanggal tidak terbit pada tabel portal).
  2. `2025-01-01` — **celah 1 hari** (Tahun Baru; baris ada di portal dengan token `harga_raw = '-'`).
  3. `2026-01-01` — **celah 1 hari** (Tahun Baru; tanggal tidak terbit pada tabel portal).
- **Statistik celah:** Total `3` celah; median panjang = `1,0` hari; `P90` = `1,8` hari; maksimum = **`2` hari** (memenuhi syarat `≤ 3` hari untuk `ffill(limit=3)` dan jauh di bawah batas `> 7` hari segmentasi / `> 14` hari Gerbang 1).
- **Hari akhir pekan:** `0` hari hilang pada Sabtu/Minggu — mengonfirmasi bahwa Sumber A benar-benar berfrekuensi **7 hari/minggu**.

### 2.2 Simulasi Dampak Fitur & Proyeksi Baris Layak (`MAX_LOOKBACK = 30`, `nan_tolerance = 0`)

| Komoditas | Skenario | Hari Kalender | Hari Diimputasi | Baris Layak Latih (`9 fitur + target`) | Dibuang Total (`Warmup` + `Pasca-Warmup`) | Tanggal Layak Pertama | Proyeksi Blok Latih / Val / Uji (hari) | Proyeksi Origin Val / Uji | Lolos Gerbang 1 (`≥200` latih, `≥60` origin uji) |
|---|---|---:|---:|---:|---:|---|---|---:|---|
| **Ketiga Komoditas** *(identik)* | Tanpa imputasi | 1.075 | 0 (`0,00%`) | **1.004** | **71** (`30 + 41`) | `2024-01-31` | `731 / 157 / 157` | `151 / 151` *(terpotong celah di blok)* | Ya (tetapi kehilangan 41 baris pasca-warmup) |
| **Ketiga Komoditas** *(identik)* | **`ffill(limit=3)` kausal** | 1.075 | **4** (`0,37%`) | **1.045** | **30** (`30 + 0`) | `2024-01-31` | **`731 / 157 / 157`** | **`151 / 151`** | **PASS** (`731 ≥ 200`, `151 ≥ 60`) |

**Temuan penting:** Meskipun hanya 4 hari yang hilang, skenario *tanpa imputasi* membuang **41 baris valid pasca-warmup** karena sifat ketat `min_periods` jendela 14/30 hari dan `lag_1/7/14/30`. Dengan `ffill(limit=3)` kausal (`0,37%` baris, jauh di bawah batas `10%`), seluruh **1.045 baris pasca-warmup** terselamatkan tanpa kebocoran masa depan.

### 2.3 Pemeriksaan V12, V13, V14, & 10 Lonjakan Terbesar

- **V12 (Lonjakan harian ekstrem):**
  - **Sumber A:** `0` lonjakan `> 35%` dan `0` lonjakan `> 50%` pada ketiga komoditas. Lonjakan harian absolut persentase terbesar per komoditas:
    - `Beras Medium`: `+4,80%` (`+Rp 667`, `2024-02-02`: `13.906 → 14.573`) dan `-3,96%` (`-Rp 550`, `2024-12-28`: `13.900 → 13.350`).
    - `Cabai Merah Keriting`: `+26,87%` (`+Rp 15.796`, `2025-09-08`: `58.793 → 74.589`) dan `+26,13%` (`+Rp 9.667`, `2024-12-28`).
    - `Telur Ayam Ras`: `+6,39%` (`+Rp 1.705`, `2025-04-02`: `26.667 → 28.372`) dan `-6,22%` (`-Rp 1.813`, `2024-12-24`).
  - **Sumber B (hari kerja):** `3` lonjakan `> 35%` (`0` `> 50%`) pada `Cabai Merah Keriting` (`+49,75%` pada `2025-09-08`, `+39,24%` pada `2026-08-18`, `+36,96%` pada `2025-09-01`). Hal ini mengonfirmasi bahwa lonjakan `2025-09-08` pada Cabai Sumber A (`+26,87%`) merupakan guncangan pasar nyata karena terjadi bersamaan di kedua sumber independen.
- **V13 (Harga konstan berkepanjangan, ambang `≥ 30` hari):**
  - **Sumber A:** Maksimum streak harga identik hanya **2 hari** pada data observasi (atau **3 hari** pasca-`ffill` saat Natal `2024-12-24..26`). Tidak ada indikasi data *stale* (`v13_warn_ge_30 = False`).
  - **Sumber B:** `Beras Kualitas Medium II` mencatat **35 hari berturut-turut** pada `Rp 15.900/kg` hingga `2026-12-09` (`v13_warn_ge_30 = True`), sesuai catatan audit awal.
- **V14 (Deteksi pergeseran struktural median 90 hari sebelum vs sesudah):**
  - `Beras Medium`: pergeseran maksimum positif **`+5,28%`** (`+Rp 738,5/kg` sekitar `2025-05-28`: median `13.975,0 → 14.713,5`) dan negatif **`-4,66%`** (`-Rp 686,0/kg` sekitar `2025-09-10`: `14.713,5 → 14.027,5`); `0` hari dengan `|pergeseran| ≥ 15%`. Ini mencerminkan siklus kenaikan beras pertengahan 2025 (puncak Agu 2025 `Rp 15.228/kg`), bukan perubahan satuan/definisi.
  - `Telur Ayam Ras`: pergeseran maksimum positif **`+5,23%`** (`+Rp 1.506,0/kg` sekitar `2025-10-20`: `28.783,0 → 30.289,0`) dan negatif **`-3,71%`** (`-Rp 1.087,5/kg` sekitar `2026-06-12`: `29.302,0 → 28.214,5`); `0` hari dengan `|pergeseran| ≥ 15%`. Tidak ada *breakpoint* definisi.
  - `Cabai Merah Keriting`: pergeseran median 90 hari sangat besar — maksimum positif **`+169,09%`** (`+Rp 46.533,5/kg` sekitar `2025-07-30`: `27.520,5 → 74.054,0`) dan negatif **`-49,04%`** (`-Rp 35.626,5/kg` sekitar `2025-12-13`: `72.653,5 → 37.027,0`); `732` hari memiliki `|pergeseran| ≥ 15%`. Pergeseran ini terkonfirmasi paralel oleh pergerakan PIHPS BI (`r = 0,9577`) sehingga merupakan siklus pasokan hortikultura nyata, **bukan** *breakpoint* pelaporan atau satuan.

### 2.4 Verifikasi Acak Terstratifikasi (21 Tanggal × 3 Komoditas = 63 Titik)

Dipilih secara deterministik (`seed=42`) **21 tanggal acak** (7 tanggal tahun 2024, 7 tanggal tahun 2025, 7 tanggal tahun 2026) dan diverifikasi langsung terhadap tampilan tabel HTML publik `https://datanonkom.pertanian.go.id/master/harga/panel` (`Allow: /` di `robots.txt`):
- **Hasil:** **`63 / 63` titik (`100%` `MATCH`)** memiliki string mentah dan nilai Rp/kg yang identik antara `data/raw/kementan_panel_sumut_*.csv` dan portal sumber (lihat [`spot_check_21_points.csv`](../data/reports/eda/metrics/spot_check_21_points.csv)).

---

## 3. Ringkasan Statistik Deskriptif, Risiko Ekstrapolasi, & Distribusi `delta_1d` (§4.2)

Sumber tabel: [`descriptive_stats_by_year.csv`](../data/reports/eda/metrics/descriptive_stats_by_year.csv), [`range_extrapolation_risk.csv`](../data/reports/eda/metrics/range_extrapolation_risk.csv), [`delta_1d_stats.csv`](../data/reports/eda/metrics/delta_1d_stats.csv).

### 3.1 Ringkasan per Komoditas dan Tahun (Observasi Asli Sumber A)

| Komoditas | Periode | `n` | Mean (Rp/kg) | Std (Rp/kg) | CV (%) | Min | Q1 | Median | Q3 | Max | Skewness | Kurtosis |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Beras Medium** | **Keseluruhan (`2024–2026`)** | 1.071 | 14.019,52 | 274,62 | 1,96% | 13.350 | 13.870 | 13.977 | 14.078 | 15.228 | 2,19 | 6,30 |
| Beras Medium | 2024 (Penuh) | 364 | 13.937,38 | 144,79 | 1,04% | 13.350 | 13.863 | 13.955 | 14.032 | 14.573 | -0,35 | 1,39 |
| Beras Medium | 2025 (Penuh) | 364 | 14.185,75 | 369,40 | 2,60% | 13.500 | 13.947 | 14.032 | 14.265 | 15.228 | 1,44 | 1,24 |
| Beras Medium | `2026-01..2026-11` (11 bln penuh) | 333 | 13.929,15 | 157,63 | 1,13% | 13.601 | 13.802 | 13.943 | 14.030 | 14.465 | 0,48 | 0,25 |
| Beras Medium | `2026-12-01..10` **[Parsial 10 hari]** | 10 | 13.967,70 | 66,93 | 0,48% | 13.885 | 13.927 | 13.958 | 14.001 | 14.106 | 0,84 | 0,73 |
| **Cabai Merah Keriting** | **Keseluruhan (`2024–2026`)** | 1.071 | 44.445,53 | 15.260,51 | **34,34%** | 22.046 | 33.058 | 40.868 | 53.927 | 84.263 | 0,72 | -0,37 |
| Cabai Merah Keriting | 2024 (Penuh) | 364 | 40.074,57 | 11.557,73 | 28,84% | 22.814 | 30.159 | 38.539 | 48.603 | 76.949 | 0,66 | -0,05 |
| Cabai Merah Keriting | 2025 (Penuh) | 364 | 48.641,98 | 17.074,03 | 35,10% | 24.047 | 34.411 | 47.126 | 60.961 | 84.263 | 0,41 | -0,86 |
| Cabai Merah Keriting | `2026-01..2026-11` (11 bln penuh) | 333 | 43.832,28 | 14.946,68 | 34,10% | 22.046 | 33.864 | 39.344 | 53.938 | 77.566 | 0,79 | -0,49 |
| Cabai Merah Keriting | `2026-12-01..10` **[Parsial 10 hari]** | 10 | **71.219,10** | 2.225,08 | 3,12% | 68.817 | 69.473 | 70.157 | 73.478 | 74.371 | 0,50 | -1,78 |
| **Telur Ayam Ras** | **Keseluruhan (`2024–2026`)** | 1.071 | 28.346,99 | 908,04 | 3,20% | 26.311 | 27.715 | 28.083 | 28.887 | 32.437 | 1,15 | 1,79 |
| Telur Ayam Ras | 2024 (Penuh) | 364 | 27.710,04 | 451,52 | 1,63% | 26.311 | 27.446 | 27.724 | 27.929 | 29.418 | 0,29 | 1,77 |
| Telur Ayam Ras | 2025 (Penuh) | 364 | 28.668,20 | 1.012,73 | 3,53% | 26.667 | 27.882 | 28.586 | 29.010 | 32.437 | 1,24 | 1,57 |
| Telur Ayam Ras | `2026-01..2026-11` (11 bln penuh) | 333 | 28.714,36 | 776,53 | 2,70% | 27.093 | 28.093 | 28.696 | 29.244 | 30.946 | 0,50 | -0,18 |
| Telur Ayam Ras | `2026-12-01..10` **[Parsial 10 hari]** | 10 | 27.607,20 | 108,87 | 0,39% | 27.437 | 27.555 | 27.612 | 27.702 | 27.736 | -0,50 | -1,08 |

### 3.2 Risiko *Out-of-Range* (Model Berbasis Pohon) & Distribusi `delta_1d`

- **Perbandingan rentang `2024–2025` vs `2026`:**
  - `Beras Medium`: seluruh harga `2026` (`13.601–14.465`) berada **di dalam** rentang `2024–2025` (`13.350–15.228`, `0,0%` *out-of-range*).
  - `Telur Ayam Ras`: seluruh harga `2026` (`27.093–30.946`) berada **di dalam** rentang `2024–2025` (`26.311–32.437`, `0,0%` *out-of-range*).
  - `Cabai Merah Keriting`: **`2,33%`** hari di `2026` (Apr 2026, hingga `Rp 22.046/kg`) berada di bawah minimum `2024–2025` (`Rp 22.814/kg`). Selain itu, pada potensi lipatan validasi/expanding-window di pertengahan 2025 (saat Beras naik ke `15.228` atau Cabai ke `84.263`), model pohon dalam mode `level` tidak dapat mengekstrapolasi melampaui nilai maksimum latihnya.
- **Distribusi perubahan harian `delta_1d` (`y_t − y_{t-1}`, `n = 1.074`):**
  - `Beras Medium`: mean `+0,38`, median `+0,50`, std `80,86` Rp/kg (`P1 = -229,24`, `P99 = +195,51`), kurtosis `16,76` (ekor berat simetris di sekitar nol).
  - `Cabai Merah Keriting`: mean `+30,30`, median `-28,00`, std `1.708,35` Rp/kg (`P1 = -4.628,88`, `P99 = +5.063,33`), skewness `+1,32`, kurtosis `10,83` (kenaikan tajam lebih ekstrem daripada penurunan harian).
  - `Telur Ayam Ras`: mean `+0,35`, median `-3,00`, std `244,07` Rp/kg (`P1 = -598,00`, `P99 = +634,51`), kurtosis `12,15`.

---

## 4. Analisis Deret Waktu & Pola Prediktif Horizon 7 Hari (§4.3)

Sumber tabel: [`weekly_day_of_week_stats.csv`](../data/reports/eda/metrics/weekly_day_of_week_stats.csv), [`weekly_kruskal_tests.csv`](../data/reports/eda/metrics/weekly_kruskal_tests.csv), [`monthly_stats_2024_2026.csv`](../data/reports/eda/metrics/monthly_stats_2024_2026.csv), [`acf_pacf_lags_1_35.csv`](../data/reports/eda/metrics/acf_pacf_lags_1_35.csv), [`horizon_naive_error_growth.csv`](../data/reports/eda/metrics/horizon_naive_error_growth.csv).

### 4.1 Tren & Perubahan Rezim

- **Beras Medium:** Relatif stabil di kisaran `Rp 13.700–14.200/kg` sepanjang 2024 dan paruh awal 2025, mengalami kenaikan rezim bertahap pada Jun–Agu 2025 hingga puncak **`Rp 15.228/kg`** (Agu 2025), lalu kembali ke kisaran `Rp 13.601–14.465/kg` pada 2026 (`13.967,70` rata-rata 1–10 Des 2026).
- **Cabai Merah Keriting:** Sangat siklis dan volatil (`CV = 34,34%`) dengan tiga gelombang lonjakan utama: Feb–Mar 2024 (`Rp 76.949/kg`), Sep–Okt 2025 (`Rp 84.263/kg`), serta Okt–Des 2026 (`Rp 77.566/kg` di Okt; `Rp 71.219,10/kg` rata-rata `[Parsial: 1–10 Des 2026]`), diselingi fase palung hingga `Rp 22.046–24.047/kg` (Okt–Nov 2024, Jul 2025, Apr 2026).
- **Telur Ayam Ras:** Puncak musiman akhir/awal tahun pada Des 2024–Jan 2025 (`Rp 30.439/kg`), puncak lebih tinggi pada Des 2025 (`Rp 32.437/kg`), dan tren melandai dari Jan 2026 (`30.145/kg`) menuju Nov–Des 2026 (`27.607–27.626/kg`).

### 4.2 Musiman Mingguan (`day_of_week`)

- **Uji Kruskal-Wallis pada level harga:** Tidak signifikan pada seluruh komoditas (`Beras p = 0,8669`, `Cabai p = 0,9993`, `Telur p = 0,9962`).
- **Uji Kruskal-Wallis pada `delta_1d`:**
  - **Signifikan** pada `Beras Medium` (`H = 24,37, p = 0,000447`: Senin mean `-Rp 22,98` vs Minggu mean `+Rp 19,13`) dan `Cabai Merah Keriting` (`H = 23,81, p = 0,000565`: Senin mean `+Rp 631,49`, median `+Rp 439` vs Jumat/Sabtu mean `-Rp 145,76 / -Rp 159,22`).
  - **Tidak signifikan** pada `Telur Ayam Ras` (`H = 10,38, p = 0,109692`).
- **Ketiadaan artefak `ffill` akhir pekan:** Persentase hari dengan `delta_1d == 0` hanya `0%–2,6%` di seluruh hari Senin–Minggu (Sabtu/Minggu memiliki `0%–0,65%` perubahan nol), membuktikan Sumber A melakukan pembaruan harga nyata di akhir pekan. Meski demikian, efek mingguan relatif kecil terhadap variabilitas total sehingga ablasi `E3` (tanpa `day_of_week`) tetap layak diuji pada validasi.

### 4.3 Musiman Bulanan (`month`)

- Tersedia ~35,3 bulan (~3 siklus tahunan: 2024, 2025, Jan–Nov 2026 + `[Parsial: 1–10 Des 2026]`).
- Konsistensi antar tahun lemah–sedang: puncak `Beras Medium` pada Jul–Agu 2025 (`14.821–14.971`) tidak berulang di Jul–Agu 2024 (`14.020–14.068`) maupun Jul–Agu 2026 (`13.987`); puncak `Cabai Merah Keriting` bergeser antara Mar 2024, Sep–Okt 2025, dan Okt–Des 2026; sementara `Telur Ayam Ras` cenderung memuncak Des–Jan di 2024/2025 namun menurun pada Nov–Des 2026 (`[Parsial: 1–10 Des 2026]`). Oleh karena itu, ablasi **`E2` (tanpa `month`)** pada `ml-specification.md` §4.5 penting dipertahankan untuk diuji di validasi (`OML-05`).

### 4.4 Autokorelasi (ACF & PACF Lag 1–35)

*(Catatan teknis: karena pustaka `statsmodels` tidak terpasang pada lingkungan Python ini, ACF sampel dihitung langsung via korelasi empiris dan PACF via persamaan Yule-Walker menggunakan `scipy.linalg.solve_toeplitz`; pita kepercayaan 95% *white noise* adalah `±0,0598`.)*

| Komoditas | `ACF(1)` Level | `ACF(7)` Level | `ACF(14)` Level | `ACF(30)` Level | `PACF(1..3)` Level | `ACF(1)` `delta_1d` | `ACF(2..6)` `delta_1d` | Implikasi Pemodelan |
|---|---|---|---|---|---|---|---|---|
| **Beras Medium** | `0,9558` | `0,9002` | `0,8277` | `0,5950` | `0,9558 / 0,3332 / 0,2480` | **`-0,3543`** | `-0,1061` (lag 2), `+0,0734` (lag 7) | Korelasi negatif kuat pada `delta_1d(lag 1)` mengindikasikan *mean-reversion* harian di sekitar tren lokal; kombinasi `lag_1` + `rolling_mean_7/14` berpotensi mengungguli *naive*. |
| **Cabai Merah Keriting** | `0,9919` | `0,9045` | `0,7813` | `0,5237` | `0,9919 / -0,1689 / -0,0897` | **`+0,2090`** | `+0,1569, +0,1092, +0,1492, +0,0759, +0,1621` | Autokorelasi positif jangka pendek (lag 1–6) menunjukkan momentum tren beberapa hari; mendukung pengujian `E1` (`diff_lag1`), meski pembalikan rezim tajam tetap menantang di horizon 4–7. |
| **Telur Ayam Ras** | `0,9632` | `0,8994` | `0,8157` | `0,6190` | `0,9632 / 0,3331 / 0,1184` | **`-0,3523`** | Rata-rata dalam batas ±CI, sedikit sinyal di lag 20–27 (`0,087–0,106`) | Mirip Beras Medium: *bounce* harian negatif (`-0,3523`), sehingga rata-rata bergulir pendek (`rolling_mean_7/14`) relevan untuk meredam noise 1 hari. |

### 4.5 Pertumbuhan Simpangan Alamiah per Horizon (`h = 1…7`, Tolok Ukur Naive)

| Komoditas | `h = 1` MAE (`MAPE`) | `h = 2` MAE | `h = 3` MAE | `h = 4` MAE | `h = 5` MAE | `h = 6` MAE | `h = 7` MAE (`MAPE`) | `h = 7` Persentil-90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Beras Medium** | Rp 49,46 (`0,353%`) | Rp 56,85 | Rp 59,61 | Rp 64,88 | Rp 68,79 | Rp 75,28 | **Rp 77,67** (`0,552%`) | Rp 158,00 |
| **Cabai Merah Keriting** | Rp 1.120,79 (`2,520%`) | Rp 1.789,06 | Rp 2.416,66 | Rp 2.981,46 | Rp 3.497,73 | Rp 4.009,10 | **Rp 4.515,28** (`10,209%`) | Rp 9.959,80 |
| **Telur Ayam Ras** | Rp 162,37 (`0,570%`) | Rp 182,71 | Rp 205,90 | Rp 217,12 | Rp 233,63 | Rp 250,13 | **Rp 263,62** (`0,923%`) | Rp 574,80 |

---

## 5. Perbandingan Deskriptif Lintas Sumber: Sumber A vs Sumber B (§4.4)

Sumber tabel: [`cross_source_descriptive_comparison.csv`](../data/reports/eda/metrics/cross_source_descriptive_comparison.csv), [`source_b_2023_context.csv`](../data/reports/eda/metrics/source_b_2023_context.csv).

> **Penegasan:** PIHPS Bank Indonesia (Sumber B) hanya digunakan sebagai **pembanding deskriptif terpisah** dan **bukan *ground truth*** bagi Sumber A (Kementan). Kedua sumber tidak digabungkan.

| Pasangan Pembandingan (`n = 765` hari kerja irisan, `2024-01-01..2026-12-10`) | Pearson `r` | Spearman `ρ` | Rata-rata Selisih (`A − B`) | MAE Antar Sumber | Corr Bergulir 60h (Min / Med / Max) | Kesepakatan Arah Harian (Semua / Non-Nol) |
|---|---:|---:|---:|---:|---|---|
| Beras Medium vs Beras Kualitas Medium I (PIHPS BI) | `0,1995` | `0,2743` | -Rp 496,57/kg | Rp 551,21/kg | `-0,3482` / `0,4317` / `0,9830` | `10,47%` / `55,56%` |
| Beras Medium vs Beras Kualitas Medium II (PIHPS BI) | `0,2198` | `0,2300` | -Rp 781,53/kg | Rp 787,65/kg | `-0,5018` / `0,4385` / `0,9823` | `11,91%` / `61,15%` |
| Cabai Merah Keriting: Kementan vs PIHPS BI | **`0,9577`** | **`0,9801`** | -Rp 830,35/kg | Rp 2.513,09/kg | `0,5971` / `0,9639` / `0,9887` | `70,29%` / `72,96%` |
| Telur Ayam Ras vs Telur Ayam Ras Segar (PIHPS BI) | **`0,8347`** | `0,8067` | **-Rp 2.649,71/kg** | Rp 2.649,71/kg | `-0,1197` / `0,6815` / `0,9550` | `22,12%` / `52,32%` |

- **Interpretasi pembandingan:**
  - **Beras:** Pada akhir 2025–2026, harga Beras Kualitas Medium I & II PIHPS bertahan naik di kisaran `Rp 15.000–16.000/kg`, sedangkan `Beras Medium` Kementan kembali ke `Rp 13.700–14.200/kg` — membuktikan perbedaan definisi mutu/sampel pasar dan alasan mutlak larangan penggabungan.
  - **Cabai Merah Keriting:** Dinamika tren sangat sejalan (`ρ = 0,9801`), namun PIHPS Pasar Tradisional lebih ekstrem saat lonjakan pasokan (Des 2025 mencapai `Rp 135.600/kg` di PIHPS vs selisih `-Rp 67.427/kg` terhadap Kementan).
  - **Telur Ayam Ras:** Sumber A konsisten lebih rendah di seluruh 765 tanggal (`selisih maks = -Rp 506`, rata-rata `-Rp 2.649,71/kg`) akibat perbedaan definisi produk (`Telur Ayam Ras` vs `Telur Ayam Ras Segar`) dan cakupan pasar survei.
- **Konteks historis tahun `2023` (Sumber B, `n = 258` hari kerja):** Memberikan latar belakang bahwa sebelum 2024, harga pasar tradisional Sumut berada pada rentang `Rp 12.050–15.800` (Medium I), `Rp 12.150–13.750` (Medium II), `Rp 18.450–64.150` (Cabai Merah Keriting), dan `Rp 28.350–33.000` (Telur Ayam Ras Segar).

---

## 6. Inventaris Visualisasi (`VIZ-01` s.d. `VIZ-07`)

Seluruh tujuh visualisasi wajib tersedia di `data/reports/eda/figures/`:

| ID | Berkas | Ringkasan Isi |
|---|---|---|
| **VIZ-01** | [`viz_01_full_timeseries.png`](../data/reports/eda/figures/viz_01_full_timeseries.png) | Deret waktu penuh `2024–2026`, garis 4 tanggal hilang, median tahunan, dan arsiran `[Parsial: 1–10 Des 2026]` |
| **VIZ-02** | [`viz_02_yearly_monthly_overlay.png`](../data/reports/eda/figures/viz_02_yearly_monthly_overlay.png) | Overlay rata-rata bulanan `2024` vs `2025` vs `2026` dengan penanda lingkaran pada `Des 2026 (Parsial 1–10 Des)` |
| **VIZ-03** | [`viz_03_distributions_boxplots.png`](../data/reports/eda/figures/viz_03_distributions_boxplots.png) | Histogram level harga (`Rp/kg`), histogram `delta_1d`, dan boxplot `% perubahan harian` |
| **VIZ-04** | [`viz_04_day_of_week_patterns.png`](../data/reports/eda/figures/viz_04_day_of_week_patterns.png) | Boxplot Senin–Minggu untuk level harga dan `delta_1d` |
| **VIZ-05** | [`viz_05_acf_pacf_scatter.png`](../data/reports/eda/figures/viz_05_acf_pacf_scatter.png) | ACF & PACF lag 1–35 (`y_t` dan `delta_1d`) serta scatter `y_t` vs `lag_1` & `lag_7` |
| **VIZ-06** | [`viz_06_volatility_horizon_growth.png`](../data/reports/eda/figures/viz_06_volatility_horizon_growth.png) | Volatilitas bergulir (`rolling_std_7`) dan kurva pertumbuhan MAE & P90 *naive* pada `h = 1…7` |
| **VIZ-07** | [`viz_07_cross_source_descriptive.png`](../data/reports/eda/figures/viz_07_cross_source_descriptive.png) | Perbandingan paralel Sumber A vs Sumber B (`2023–2026`) dan scatter 765 tanggal irisan *(bukan ground truth)* |

---

## 7. Masalah dan Keterbatasan Analisis

1. **Ketergantungan lisensi & sinkronisasi (`NOT VERIFIED`):** Penggunaan dataset tetap terikat pada otorisasi lokal pemilik proyek tanggal **11 Desember 2026** (`SIAP EDA DENGAN PEMBATASAN`).
2. **Desember 2026 parsial:** Hanya mencakup `10` hari (`2026-12-01` s.d. `2026-12-10`), yang secara statistik menggeser rata-rata bulan Des 2026 (terutama Cabai di `Rp 71.219,10/kg`) sehingga tidak dapat dibandingkan setara dengan bulan penuh.
3. **Ketiadaan pustaka `statsmodels` & `nbformat`/`nbconvert`:** PACF dihitung secara ekuivalen lewat metode Yule-Walker menggunakan `scipy.linalg.solve_toeplitz`; eksekusi notebook dilakukan via `jupyter_client` langsung ke kernel `ipykernel`.
4. **Efek `ffill(limit=3)` pada 4 hari libur:** Menyamarkan volatilitas pada `2024-12-25`, `2024-12-26`, `2025-01-01`, dan `2026-01-01` (meski porsinya hanya `0,37%`), serta menghasilkan 1 periode 3 hari konstan pada Natal 2024.
5. **Risiko ekstrapolasi model berbasis pohon & autokorelasi residual:** Model `RandomForestRegressor` dan `GradientBoostingRegressor` dengan target `level` tidak dapat mengekstrapolasi di luar rentang latih (kritis saat menguji pada rezim puncak/palung baru), dan prediksi rekursif 7 hari pada Cabai menghadapi pertumbuhan error cepat (`MAE naive` naik dari `Rp 1.120,79` di `h=1` menjadi `Rp 4.515,28` di `h=7`).

---

## 8. Rekomendasi Kesiapan Menuju Finalisasi Data Decisions & ML Specification

Hasil EDA mendukung langkah lanjutan berikut (masih memerlukan konfirmasi/eksekusi pada fase P3–P4 tanpa melonggarkan aturan gerbang):

1. **Kunci `OD-06` (`data/DECISIONS.md` pada T3.11):** Data empiris mendukung kuat penetapan **`ffill(limit=3)` kausal** dengan **`nan_tolerance_in_window = 0`**, karena menyelamatkan `41` baris pasca-warmup akibat 4 hari libur tanpa melebihi batas celah 3 hari dan menyisakan `1.045` baris layak (`731` latih / `157` val / `157` uji).
2. **Validasi ablasi `E1`, `E2`, `E3` (`ml-specification.md` §4.5):**
   - Pertahankan **`E1` (`target_mode = diff_lag1`)** untuk RF/GB, terutama pada `Cabai Merah Keriting` (momentum `delta_1d` lag 1–6 positif serta `2,33%` data 2026 berada di bawah min 2024–2025) dan saat rezim naik pada `Beras Medium`.
   - Pertahankan **`E2` (tanpa `month`)** dan **`E3` (tanpa `day_of_week`)** pada evaluasi validasi, karena musiman bulanan tidak stabil antar-tahun dan `day_of_week` tidak signifikan pada level harga (hanya lemah-moderat pada `delta_1d` Beras & Cabai).
3. **Finalisasi `ml-specification.md` (v0.1 → v0.2):** Selaraskan catatan panjang data aktual (`~35,3` bulan / `1.075` hari kalender, bukan asumsi data pendek `365` hari), tanda tangan `ForecastSpec` (`OA-01`), serta kesiapan ukuran split kronologis (`731 / 157 / 157` hari, memenuhi `Gerbang 1` & `Gerbang 2`).
4. **Target evaluasi imputasi (`OML-02`):** Karena hanya ada **4** hari imputasi (`0,37%`, bukan akhir pekan sistematis), pengecualian target imputasi (`exclude_imputed_targets = true`) dengan laporan sensitivitas tetap aman dan tidak mengurangi jumlah pasangan evaluasi secara signifikan.
