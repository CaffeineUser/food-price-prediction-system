# CHANGELOG — Food Price Prediction System

Log perubahan **data, spesifikasi, model, dan lingkungan** (AC-F14.4). Keputusan teknis dan tata kelola dicatat terpisah di [`data/DECISIONS.md`](data/DECISIONS.md); berkas ini merangkum perubahan yang terlihat pada keluaran proyek.

Format: tanggal ISO, terbaru di atas. Setiap entri model/data wajib menyebut versi spesifikasi (`ml-spec`, `data-spec`) dan, bila ada, `series_id`.

## [Belum dirilis]

### 2026-12-14
- **T2.4 estimator DoD clearance:** lengkapi verifikasi formal parameter terlarang setelah T2.11/T16; tes runtime memastikan OOB dan early stopping tidak aktif pada estimator factory. Verifikasi: 12 tes estimator dan anti-shuffle lulus.
- **T2.11 metric and anti-shuffle tests:** tambah hitungan manual T10 termasuk `diff_lag1`, uji reproduksibilitas RF dengan seed konfigurasi, dan pemindaian AST T16 untuk larangan split acak/OOB/early stopping. Verifikasi: 9 tes terarah lulus.
- **T2.10 evaluation metrics:** tambahkan MAE/RMSE/MAPE/ME per horizon, macro dan pooled; laporkan pasangan MAPE yang dikecualikan; hitung skill versus naive dan klasifikasi dari ambang konfigurasi. Verifikasi: delapan tes metrik dan evaluator lulus, termasuk rekonstruksi diff_lag1 ke Rupiah.
- **T2.9 rolling-origin evaluation:** tambahkan evaluator yang memanggil forecasting bersama dengan riwayat dipotong pada origin, membandingkan aktual di luar forecasting, menyaring target missing/imputed, serta mencatat jumlah origin dan pasangan yang dikecualikan. Verifikasi: 3 tes evaluator lulus.
- **T2.8 split tests:** tambahkan tes sintetis T09 untuk urutan kronologis, cakupan target tujuh hari per origin, jumlah origin tiap blok, dan penolakan data pendek. Verifikasi: 2 passed.
- **T2.7 chronological splits:** tambahkan split tanggal absolut, origin validasi/uji, expanding-window CV, dan penolakan Gerbang 2 untuk ukuran blok di bawah minimum. Ukuran proporsi memakai rentang kalender dan horizon/step diambil dari konfigurasi. Verifikasi sintetis: split 731/157/157, 151 origin per blok, empat lipatan evaluasi 60 hari, dan seri pendek ditolak.
- **T2.6 tes forecasting:** lengkapi tes T03?T08, T14, dan T15; selaraskan T06 dengan keputusan aktif bahwa horizon publik maksimum 7, dan verifikasi propagasi melalui `lag_1+1` serta `rolling_mean_7`. Verifikasi: 15 tes T2.6 dan 8 tes regresi T2.5 lulus; uji mutasi T03 menunjukkan seri yang tidak dipotong mengubah hasil.
- **T2.4 estimator factory:** tambahkan baseline `lag_1`/`lag_7`, pipeline LinearRegression dengan transformasi fitur kalender dan numerik, serta factory Random Forest/Gradient Boosting memakai parameter model dan seed dari konfigurasi. Tidak melakukan fitting atau mengubah konfigurasi/data. Verifikasi: 9 tes estimator dan 717 tes regresi lulus.
- **T2.3 tes anti-leakage fitur:** tambah tes T01 untuk nilai fitur manual dan T02 untuk perturbasi seluruh target sejak cutoff; catat uji mutasi yang membuktikan T02 gagal tanpa `shift(1)`. Seluruh tes `leakage`: 2 passed.
- **T2.2 feature engineering:** tambah satu implementasi kausal untuk sembilan fitur dan pembentukan supervised frame mode `level`/`diff_lag1`; jumlah baris tak layak dilaporkan. Verifikasi: 10 tes fitur dan 706 tes regression lulus tanpa warning; tidak ada I/O atau dependensi baru.
- **T2.1 fixture sintetis:** tambah deret tren, random walk dengan seed dari konfigurasi, gap NaN terkontrol, dan dummy predictor untuk `lag_1 + 1`, `lag_7`, serta keluaran negatif. Verifikasi fixture: 7 tes lulus; tidak mengubah produksi atau data.
- **Quality regression warnings:** tetapkan parsing tanggal Layer 1 pada format ISO 8601 secara eksplisit dan gunakan `Series.dt.day_of_week` yang tidak deprecated. Regression penuh kini berjalan tanpa warning.
- **T3.11 OD-05/OD-08:** tetapkan PASS ≤ 7 hari, WARN > 7 sampai 30 hari, dan BLOCK > 30 hari untuk freshness V16 serta inference; tetapkan satu model terpisah per `series_id`. Status OML-06 tentang strategi algoritma tidak berubah. V16 membandingkan observasi asli valid terakhir dengan tanggal `retrieved_at` WIB. Tidak ada model dilatih atau metrik dihitung.
- **T3.12 Gerbang 1:** pemilik proyek menetapkan skrining V14 90 hari, kandidat pergeseran median ≥15%, dan minimum 77 observasi asli per jendela (turunan batas missing 15%). Kandidat cabai ditinjau memakai EDA T3.10 dan dijelaskan sebagai siklus harga/pasokan. `train prepare` berhasil, deterministik, tanpa BLOCK, dan ketiga seri mendapat `gate_status=PASS`; V18 tetap `not_evaluated/WARN` sebagai pembanding nonblocking. T3.12 DoD terpenuhi; tidak ada training atau evaluasi model.

### 2026-12-13
- **T3.9 tes preprocessing dan quality:** tambah CSV fixture kecil untuk tanggal bulan Indonesia dan harga Indonesia; tegaskan batas imputasi OD-06 per gap serta larangan interpolasi, `bfill`, dan pengisian harga dengan mean global. Tes T3.9 menggunakan cakupan T3.2–T3.6 yang telah tersedia; tidak mengubah produksi. Verifikasi: 435 tes fokus dan 674 tes regresi lulus; manifest PASS (7 berkas).
- **T3.8 `train prepare`:** tambahkan RunContext dan CLI offline yang memverifikasi manifest, menjalankan ingest/preprocessing/quality berurutan, menyimpan quality report, dan menghentikan penulisan Lapisan 1 saat Gerbang 1 gagal. Output CSV sukses ditulis deterministik dan atomik; log per run disimpan di `reports/runs/`.
- **T3.7 laporan kualitas dan proyeksi Gerbang 1:** tambahkan proyeksi baris dengan seluruh katalog fitur dan split tanggal konfigurasi, keluarkan target imputasi dari label, simpan margin train/test, dan tulis JSON deterministik per seri. Gate mencatat alasan gagal dan tetap FAIL bila V14 belum dapat memverifikasi breakpoint; tidak ada ambang baru.

### 2026-12-13
- **Spesifikasi T3.6 difinalisasi:** definisikan status/severity QualityReport, V07, raw availability V09, gap V10, imputasi V15, date range V17, V03 reference date, V18 `not_evaluated` WARN, serta kontrak eksplisit QualityContext. OD-05/V16 dan kriteria V14 tetap pending.
- **Penyelarasan V18 untuk T3.6:** task-breakdown kini menetapkan PIHPS BI sebagai pembanding deskriptif sekunder hanya pada atribut yang sebanding; bukan ground truth/data latih dan tidak menyamakan varian otomatis.
- **Preprocessing D (T3.5) selesai:** reindex kalender harian dan diagnosis missing gap; klasifikasi pola A/B serta imputasi kausal `ffill(limit=3)` per gap; segmentasi pada gap > 7 hari dan kelayakan segmen minimal 60 hari. Verifikasi independen: T3.5-A PASS, T3.5-B PASS WITH NOTES, T3.5-C PASS WITH NOTES. Regression T3.5-C: 570 passed; raw manifest PASS (7 berkas). Tidak ada perubahan raw dataset atau manifest. Notes: salin rejection attrs sebelum transformasi downstream; orchestrator belum tersedia dan assertion dtype metadata segmen belum eksplisit.
- **Koreksi kontrak status T3.5:** tambahkan `source_missing` untuk baris sumber dengan token harga kosong agar berbeda dari tanggal sintetis `missing`; provenance sumber tetap dipertahankan. Perjelas nullability provenance dan status gap pada spesifikasi, keputusan, dan task-breakdown.
- **Preprocessing C (T3.4):** deduplikasi aman berbasis provenance, invalidasi harga nonpositif, dan penandaan outlier harian tanpa mengubah harga; `step_log` mencatat penghapusan, invalidasi, provenance gabungan, flag, dan pasangan gap.
- Verifikasi T3.4: 520 tes lulus; `verify_raw_manifest.py` PASS untuk 7 berkas.
- **T3.4 corrective:** klasifikasikan tanggal-only, timestamp ber-offset, dan datetime naif sebelum membandingkan provenance; tambah validasi tie/gap tanggal lokal dan tes regresi.

### 2026-12-13
- **Preprocessing B (T3.3):** `parse_price_column` mem-parse harga Indonesia ke `float64` dengan token missing eksplisit, mempertahankan kolom mentah, menolak nilai tak terparse, dan mengembalikan peringatan yang dapat ditelusuri untuk pola titik mencurigakan. `map_source_names` mencocokkan mapping dengan `casefold()` tanpa menimpa label sumber dan membuat identitas/`series_id` kanonis; `filter_scope` memakai ID dari konfigurasi dan melaporkan jumlah baris per alasan. 498 tes lulus; `verify_raw_manifest.py` PASS untuk 7 berkas. Tidak ada data raw yang diproses atau diubah, dan mapping/konfigurasi tidak diubah.

### 2026-12-12
- **Lingkungan (T0.1):** struktur direktori fondasi dibuat; `requirements.txt` dipin (lihat README untuk versi Python/pustaka); `pytest.ini` dengan penanda `leakage`, `unit`, `integration`, `architecture`.
- **Spesifikasi:** `docs/ml-specification.md` v0.2.1 (kontrak `ForecastSpec` dengan `train_price_min/max`, `MAE_macro`, T06, alarm leakage); keputusan OML-08 (persetujuan pemilik proyek untuk eksperimen akademik lokal; bukan kelulusan Gerbang 0 formal).
- **Data:** tidak ada perubahan pada `data/raw/` (7 berkas, `verify_raw_manifest.py` PASS). Perbaikan format `data/commodity_mapping.csv` dan `data/region_mapping.csv` (kutip pada kolom `notes`; nilai tidak berubah).
- **Konfigurasi (T0.2):** `config/ml_config.yaml`, `config/app_config.yaml`, dan `src/config.py` (`load_config()`, `Config.hash()`); nilai ambang tidak berubah.
- **Kontrak tipe (T0.3):** `src/errors.py` (hierarki eksepsi + katalog pesan) dan `src/schemas.py` (dataclass frozen, `ForecastSpec` dengan `train_price_min/max`).
- **Gradio (T0.4):** smoke test pada Gradio 6.33.0; parameter yang berbeda (`show_copy_button` → `buttons`, `css` ke `launch`) dicatat di `data/DECISIONS.md`; berkas smoke test dibuang.
- **Fase P0 ditutup (T0.5):** T0.1–T0.5 selesai; 110 tes lulus; `Config.hash()` stabil; empat penanda pytest terdaftar; dependensi langsung terpin persis. KK-01 diputuskan: Python 3.12 (diuji 3.12.4), Gradio 6.33.0.
- **Ingest (T3.1):** `src/data_loader.py` (`detect_raw_format`, `register_raw_file`, `load_raw_manifest`, `load_raw_dataset`, `unresolved_variants`) dan `tests/unit/test_data_loader.py`. KK-04 diputuskan (raw datar, `prepare` read-only, pendaftaran eksplisit, varian periode sama tidak dipilih otomatis). `data/raw/` dan `MANIFEST.csv` tidak berubah (7 berkas, `verify_raw_manifest.py` PASS). Spesifikasi data tidak berubah.
- **Ingest (koreksi T3.1):** `registered_overlap` untuk snapshot beririsan (KK-04 diperluas); registrasi ulang memeriksa berkas di disk; metadata dicocokkan dengan isi CSV dan mapping; baris manifest dan nama berkas divalidasi (batas path); cleanup penyalinan hanya menghapus berkas yang dibuat sendiri. data-spec 0.2.2. `data/raw/` dan `MANIFEST.csv` tidak berubah.
- **Preprocessing A (T3.2):** `src/preprocessing.py` (normalisasi nama kolom, normalisasi teks, parse tanggal berformat eksplisit dengan nama bulan Indonesia dan validasi terhadap `retrieved_at`) dan `tests/unit/test_preprocessing.py`. Tidak ada perubahan pada `data/raw/` maupun spesifikasi.
- **Preprocessing A (koreksi T3.2):** tahun di luar rentang `datetime64[ns]` kini galat bertipe; `retrieved_at` fail-closed (missing, naif, atau tak valid ditolak; date-only dan ber-offset diterima); tanggal ber-jam dinormalisasi ke tengah malam; validasi argumen (`max_examples`, `columns`/`casefold`, kolom duplikat); `casefold()` sungguhan; `map_columns_to_layer1`; karakter tak terlihat ditulis sebagai escape. data-spec 0.2.3.
- **Model:** belum ada model yang dilatih.

### 2026-12-11
- Akuisisi 7 dataset mentah (Sumber A Kementan, Sumber B PIHPS BI) dan `data/raw/MANIFEST.csv`; EDA (`docs/eda-report.md`); spesifikasi data v0.2.1 dan ML v0.1 → v0.2.
