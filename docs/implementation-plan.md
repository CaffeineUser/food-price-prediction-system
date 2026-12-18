# Implementation Plan — Food Price Prediction System

> **Status:** Rencana implementasi v0.2 (direkonsiliasi terhadap kondisi aktual Tahap 1 / Gerbang 0 pada 2026-12-11; Tahap 0 `src/`/`venv` belum dimulai, sedangkan akuisisi awal `scripts/`, audit `data/reports/dataset-audit.csv`, dan artefak tata kelola Gerbang 0 sudah tersedia).
> **Dokumen induk:** `project-overview.md`
> **Dokumen acuan:** `requirements.md`, `data-specification.md` (v0.2), `ml-specification.md` (v0.1), `architecture.md` (v0.2), `ui-ux-specification.md` (v0.1), `eda-plan.md` (v0.2)
> **Tanggal penyusunan:** 11 Desember 2026
> **Fungsi dokumen:** Panduan urutan kerja bagi pengembang atau AI Agent. Dokumen ini **tidak mengubah** spesifikasi; ia menetapkan *kapan*, *dalam urutan apa*, dan *dengan bukti apa* spesifikasi diimplementasikan. Jika konflik dengan dokumen spesifikasi, spesifikasi menang dan konflik dicatat di `data/DECISIONS.md`.

**Penanda yang dipakai**

| Penanda | Arti |
|---|---|
| **[GERBANG]** | Titik berhenti. Tahap berikutnya tidak boleh dimulai sebelum kriteria lulus |
| **[KONFIRMASI KK-xx]** | Keputusan belum ditetapkan dokumen mana pun; rekomendasi diberikan, manusia yang memutuskan (daftar di Bagian 13) |
| **[BOLEH DIPANGKAS]** | Dapat dikurangi bila waktu menipis, tanpa melanggar kriteria minimum |
| `OD-xx`, `OML-xx`, `OA-xx`, `RD-xx`, `T01–T16`, `TA-xx`, `UX-AC-xx` | ID dari dokumen spesifikasi, dirujuk, tidak didefinisikan ulang |

---

## Daftar Isi

1. Tujuan dan Strategi Implementasi
2. Prasyarat Lingkungan dan Dependensi
3. Peta Ketergantungan dan Urutan Tahap
4. Tahap 0 — Fondasi Repositori
5. Tahap 1 — Verifikasi Sumber Data (Gerbang 0)
6. Tahap 2 — Inti Murni dan Tes Anti-Leakage (Gerbang 3)
7. Tahap 3 — Pengumpulan, Preprocessing, dan Validasi Data (Gerbang 1)
8. Tahap 4 — Feature Engineering Data Nyata dan Split (Gerbang 2)
9. Tahap 5 — Pelatihan, Evaluasi, Seleksi, dan Penguncian (Gerbang 4)
10. Tahap 6 — Uji Akhir dan Artefak Joblib
11. Tahap 7 — Backend Inferensi
12. Tahap 8 — Aplikasi Gradio dan Visualisasi
13. Tahap 9 — Integrasi dan Finalisasi
14. Keputusan yang Perlu Dikonfirmasi
15. Estimasi Waktu, Deliverable, dan Opsi 2 Minggu
16. Kriteria Keberhasilan
17. Ketertelusuran
18. Riwayat Revisi

---

## 1. Tujuan dan Strategi Implementasi

### 1.1 Tujuan

Menghasilkan, dalam 2–3 minggu, sistem yang: (1) memiliki dataset harian yang terdokumentasi dan lolos gerbang kualitas; (2) membandingkan Linear Regression, Random Forest, Gradient Boosting, dan naive forecast secara kronologis tanpa leakage; (3) menyimpan model terpilih sebagai artefak `.joblib` bermetadata; (4) menyajikan estimasi 7 hari lewat Gradio dengan peringatan dan penanganan gagal yang benar. Sasaran adalah **kebenaran metodologi dan kejujuran pelaporan**, bukan angka akurasi tertentu (NFR-VAL-005).

### 1.2 Strategi (diturunkan dari ketergantungan teknis)

| # | Strategi | Alasan |
|---|---|---|
| S-1 | **Data dulu, model kemudian.** Tidak ada model dilatih sebelum Gerbang 0 dan 1 lulus untuk seri terkait | Seluruh proyek gagal jika data harian tidak ada (ASM-001, CON-014). Ini risiko terbesar |
| S-2 | **Bangun inti murni paralel dengan akuisisi data, memakai deret sintetis.** `feature_engineering`, `forecasting`, `estimators` (naive), `splits`, metrik tidak bergantung pada data nyata | Memanfaatkan waktu tunggu verifikasi data dan memastikan Gerbang 3 (tes leakage) siap sebelum model pertama dievaluasi |
| S-3 | **Satu implementasi bersama** untuk `build_feature_frame` dan `recursive_forecast`; evaluasi dan aplikasi hanya mengimpornya | AP-01, NFR-VAL-003 |
| S-4 | **Evaluator dibangun sebelum model.** Naive dan seasonal naive dievaluasi dulu sebagai uji kewarasan alat ukur | Alat ukur yang salah membuat semua hasil tidak berarti |
| S-5 | **Training dan inference dipisah sejak hari pertama**: batas impor diuji otomatis (TA-01) sebelum `app.py` ditulis | AP-02, CON-009 |
| S-6 | **Tanggal split dan ambang ditetapkan tertulis sebelum model dilatih; uji akhir dibuka sekali setelah penguncian** | ml-spec §0 aturan 3–4, K7, K10 |
| S-7 | **Backend inferensi dan UI dikembangkan terhadap artefak fixture**, sehingga dapat dimulai saat pelatihan berjalan tanpa menunggu model final | Memendekkan jalur kritis |
| S-8 | **Bila pemodelan menghasilkan temuan negatif (ML tidak mengalahkan naive), laporkan apa adanya.** Jangan melonggarkan ambang | ml-spec §9.4, OML-04 |
| S-9 | **Tidak menambah teknologi/fitur di luar dokumen** | Ketentuan proyek |

### 1.3 Aturan kerja bagi AI Agent

1. Sebelum tiap tahap, baca bagian dokumen spesifikasi yang dirujuk pada tahap itu.
2. Jangan menulis angka metrik, klaim "model X terbaik", atau status "selesai" tanpa keluaran dari kode yang benar-benar dijalankan.
3. Hormati **[GERBANG]**: bila gagal, berhenti dan laporkan; jangan memakai data bulanan sebagai pengganti.
4. Catat setiap keputusan non-trivial di `data/DECISIONS.md` (format data-spec §12). Catat perubahan model/data di `CHANGELOG.md`.
5. **Berhenti dan tanyakan manusia** bila: akses ke sumber data tidak dapat dilakukan dari lingkungan kerja (butuh unduhan manual); ketentuan penggunaan sumber melarang pengambilan otomatis; hasil terlihat "terlalu bagus" (ml-spec §10.2); dokumen spesifikasi saling bertentangan atau ambigu terhadap data aktual.
6. Setiap tahap ditutup dengan: tes tahap itu lulus, deliverable ada, entri `DECISIONS.md`/`CHANGELOG.md` diperbarui, checklist keluar tahap dicentang berdasarkan bukti.

---

## 2. Prasyarat Lingkungan dan Dependensi

### 2.1 Lingkungan

| Item | Spesifikasi | Status |
|---|---|---|
| OS | Windows, macOS, atau Linux; CPU saja (NFR-POR-001/002) | — |
| Python | Versi 3.x yang didukung seluruh pustaka terpilih. **Rekomendasi:** satu versi minor stabil terbaru yang didukung scikit-learn dan Gradio pada saat instalasi; catat di README | **[KONFIRMASI KK-01]** |
| Lingkungan terisolasi | `venv` | — |
| Akses jaringan | Dibutuhkan untuk memeriksa sumber data dan memasang paket. Bila agen tidak dapat mengakses situs sumber, pengembang mengunduh manual (data-spec §2.3, prioritas metode) | Diperiksa di Tahap 1 |
| Perangkat uji responsif | Peramban dengan mode lebar 360/768/1280 px | Tahap 8 |

### 2.2 Dependensi

Hanya pustaka yang tertulis di dokumen proyek, ditambah pendukung teknis yang dipersyaratkan langsung oleh spesifikasi (YAML untuk konfigurasi, pytest untuk tes).

| Pustaka | Dasar dalam dokumen | Catatan |
|---|---|---|
| pandas, numpy | project-overview §7.4 | — |
| scikit-learn | idem | Pipeline, `ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, RF, GB, LR |
| joblib | idem | Artefak |
| gradio | idem | **Pin versi dan jalankan smoke test (Tahap 0)** |
| matplotlib | idem | OO API + backend `Agg` |
| PyYAML | `*.yaml` pada data-spec §11, ml-spec §13, architecture §11 | Pembaca konfigurasi |
| pytest | ml-spec §14, architecture §12 | Penanda: `leakage`, `unit`, `integration`, `architecture` |
| openpyxl | **Bersyarat**: hanya bila data mentah berformat `.xlsx` (data-spec §2.3 menyebut CSV/XLSX) | Tambahkan hanya jika diperlukan; catat di `DECISIONS.md` |
| Jupyter | Opsional (project-overview) | Hanya EDA; tidak menjadi dependensi modul (DR-06) |

**Tidak ditambahkan:** pustaka scraping/HTTP, basis data, framework web lain, pustaka forecasting khusus, MLflow, Docker, CI eksternal. `import-linter` berstatus SEBAIKNYA (DR-05); gunakan uji `ast` sebagai gantinya agar tidak menambah dependensi.

`requirements.txt` dipin dengan versi persis setelah instalasi pertama (FR-DOC-002, NFR-REP-003).

### 2.3 Hal yang harus tersedia sebelum Tahap 3

Akses sah ke data harian (unduhan resmi/API/izin atau unduhan manual), diverifikasi di Tahap 1.

---

## 3. Peta Ketergantungan dan Urutan Tahap

### 3.1 Graf ketergantungan

```text
T0 Fondasi ──┬──► T1 Sumber data (G0) ──► T3 Ingest+Preprocess+Quality (G1) ──► T4 Fitur nyata+Split (G2)
             │                                                                          │
             └──► T2 Inti murni + tes leakage (G3) ─────────────────────────────────────┤
                  (sintetis; paralel dengan T1)                                         ▼
                                                                         T5 Baseline→Model→Tuning→Seleksi→KUNCI (G4)
                                                                                        │
                                                       T7 Backend inferensi ◄─ fixture  ▼
                                                       T8 Gradio UI         ◄─ fixture  T6 Uji akhir + Artefak joblib
                                                            └───────────────┬──────────┘
                                                                            ▼
                                                                  T9 Integrasi + finalisasi
```

### 3.2 Ringkasan tahap

| Tahap | Nama | Bergantung pada | Gerbang keluar | Fitur (requirements) |
|---|---|---|---|---|
| T0 | Fondasi repositori | — | Tes kosong berjalan; smoke test Gradio | — |
| T1 | Verifikasi sumber data | T0 | **Gerbang 0** | F-01 (sebagian) |
| T2 | Inti murni + tes leakage | T0 (bukan T1) | **Gerbang 3** | F-03, F-05 (metrik), F-07 |
| T3 | Ingest, preprocessing, kualitas | T1 | **Gerbang 1** | F-01, F-02 |
| T4 | Fitur nyata + split | T2, T3 | **Gerbang 2** | F-03, F-05 |
| T5 | Pelatihan–seleksi–kunci | T4 (G3 dan G2 lulus) | **Gerbang 4** | F-04, F-05 |
| T6 | Uji akhir + artefak | T5 terkunci | Muat ulang identik | F-05, F-06 |
| T7 | Backend inferensi | T2; T6 untuk uji akhir | TA-xx lulus | F-07 – F-09, F-13 |
| T8 | Gradio + visualisasi | T7 | UX-AC lulus | F-08 – F-12, F-15 |
| T9 | Integrasi + finalisasi | T6, T8 | Definition of Done | F-14 |

Pemetaan ke tujuan pengguna: pengumpulan/validasi/preprocessing = T1, T3; feature engineering dan pipeline ML = T2, T4; pelatihan/evaluasi/seleksi = T5; Joblib = T6; Gradio = T8; testing = bagian "Verifikasi" setiap tahap + T9; estimasi = Bagian 15; kriteria berhasil = Bagian 16.

---

## 4. Tahap 0 — Fondasi Repositori

**Tujuan:** kerangka kerja yang membuat pelanggaran spesifikasi sulit terjadi. **Rujukan:** architecture §2, §11, §4.2; NFR-MNT-001/002.

**Tugas**

1. Buat struktur direktori architecture §2 (direktori kosong boleh dibuat bertahap; modul dibuat saat dibutuhkan, bukan semuanya di muka).
2. Buat `venv`, pasang dependensi (Bagian 2.2), pin ke `requirements.txt`. Catat versi Python/pustaka (NFR-REP-003).
3. `src/config.py`: memuat `data/data_spec_config.yaml`, `config/ml_config.yaml`, `config/app_config.yaml` dari nilai [USULAN] di dokumen; validasi rentang; `Config.hash()`. Salin nilai dari data-spec §11, ml-spec §13, architecture §11 apa adanya.
4. `src/errors.py` (hierarki §10.2 beserta kode dan teks pesan) dan `src/schemas.py` (dataclass `ForecastSpec`, `ForecastResult`, `PredictionResponse`, `ErrorInfo`, `Warning`).
5. `data/DECISIONS.md`, `CHANGELOG.md`, `README.md` kerangka; `pytest.ini` dengan penanda.
6. **Smoke test Gradio (dibuang setelahnya):** satu halaman minimal pada versi terpin berisi `Dropdown`, `Button`, `Markdown` (dengan `<div>` HTML), `Dataframe(interactive=False)`, `Plot` (Matplotlib `Figure`), `Accordion`. Tujuan: memverifikasi parameter yang diasumsikan UI spec §4 (`trigger_mode`, `visible`/`interactive` pada tombol, HTML dalam Markdown). Catat parameter yang tidak tersedia beserta pengganti setaranya di `DECISIONS.md`.

**Verifikasi / keluar tahap**

- [x] `pytest` berjalan (boleh nol tes), `Config.hash()` stabil antar pemanggilan. *(Bukti T0.5: 110 tes lulus; hash identik antar pemanggilan dan antar proses.)*
- [x] `requirements.txt` terpin; smoke test Gradio terdokumentasi. *(Bukti T0.5: 8 dependensi `==` cocok dengan terpasang; hasil smoke test di `data/DECISIONS.md` §6.)*

| Risiko | Mitigasi |
|---|---|
| Parameter Gradio dalam UI spec tidak ada pada versi terpin | Smoke test di T0, bukan di T8; catat pengganti di `DECISIONS.md` |
| Konfigurasi tersebar di kode | Semua ambang hanya dibaca lewat `Config` (NFR-MNT-002) |

---

## 5. Tahap 1 — Verifikasi Sumber Data (Gerbang 0)

**Tujuan:** memastikan data harian historis benar-benar dapat diperoleh dan digunakan sebelum investasi besar pada tahap lain. **Rujukan:** data-spec §2, §3, §13 (Gerbang 0); requirements §9 (OD-01 – OD-04). Tahap ini adalah **risiko terbesar proyek**; beri batas waktu keras.

**Tugas (urut, berhenti pada langkah pertama yang memenuhi Gerbang Kelayakan, data-spec §2.2)**

1. **Pemeriksaan Panel Harga Bapanas:** apakah ada ekspor CSV/XLSX atau endpoint yang dipakai halaman; batas rentang tanggal per permintaan; kedalaman arsip (target ≥ 365 hari harian, ideal ≥ 12 bulan); pilihan tingkat harga; daftar nama komoditas dan wilayah sesuai nomenklatur sumber. *Jangan berasumsi*: seluruh poin ini berstatus [VERIFIKASI] di dokumen.
2. **Baca ketentuan penggunaan dan `robots.txt`** sebelum pengambilan otomatis apa pun. Jika tidak jelas atau melarang → pakai unduhan manual resmi dan **minta pengembang** mengunduh.
3. **Ambil sampel kecil / akuisisi raw:** Simpan berkas apa adanya di `data/raw/` (`kementan_panel_sumut_*.csv` dan `pihps_bi_sumut_*.csv`) sesuai `data-spec` §2.3, lalu catat di `data/raw/MANIFEST.csv` (sha256, row_count, metode, notes) dan lindungi dari penimpaan (`scripts/fetch_datasets.py --versioned`, `scripts/verify_raw_manifest.py`).
4. **Putuskan dan catat** (`data/DECISIONS.md`):
   - `OD-01` sumber & metode akses (kandidat utama: Panel Harga Pangan Harian Kementan; pembanding deskriptif: PIHPS BI; verifikasi resmi & izin tertulis ditandai `PENDING`); `OD-03` definisi harga (`Konsumen`, `Rp/kg`);
   - `OD-04` pemetaan komoditas ke nomenklatur sumber: `Beras Medium`, `Cabai Merah Keriting`, `Telur Ayam Ras` (dipisahkan dari komoditas PIHPS BI);
   - `OD-02` cakupan wilayah: `Sumatera Utara` (`sumut`);
   - isi `data/commodity_mapping.csv`, `data/region_mapping.csv`, dan `data/data_spec_config.yaml`.
5. PIHPS BI dievaluasi terpisah sebagai pembanding deskriptif (`28,68%` hilang kalender karena hanya hari kerja → tidak layak untuk pemodelan kalender 7 hari dan **tidak digabung** dengan Sumber A).
6. Jika sumber kandidat utama gagal pada Gerbang 0/1 → **jangan** memakai data bulanan sebagai pengganti. Pilihan data-spec §2.2: (a) kurangi komoditas/wilayah, atau (b) ubah frekuensi/horizon proyek dan revisi `project-overview.md` secara eksplisit. Keputusan ini milik manusia **[KONFIRMASI KK-02]**.

**Pengambilan penuh:** telah dilakukan pada `2026-12-11` (`scripts/fetch_datasets.py`) dan tercatat di `data/raw/MANIFEST.csv`. Pengambilan ulang wajib memakai `--versioned` agar tidak menimpa berkas lama (`data-spec` §2.4).

**Verifikasi / keluar tahap [GERBANG 0] (data-spec §13, rincian di `docs/gate-0-readiness-report.md`)**

- [ ] Sumber final dipilih dan akses terkonfirmasi (unduhan/API/izin) *(status **PENDING** pada izin/lisensi tertulis & verifikasi sinkronisasi resmi Kementan ↔ Bapanas)*.
- [x] Data benar-benar harian, bukan bulanan/triwulanan *(Sumber A harian 7 hari/minggu, 1.075 hari kalender)*.
- [x] Komoditas terpetakan; varian cabai, definisi beras/telur dicatat *(`data/commodity_mapping.csv`, `DECISIONS.md` OD-04)*.
- [x] Wilayah dan tingkat harga dicatat *(`data/region_mapping.csv`, `DECISIONS.md` OD-02 & OD-03)*.
- [x] Semua berkas raw tercatat di `MANIFEST.csv` dengan hash *(`data/raw/MANIFEST.csv` & `scripts/verify_raw_manifest.py` PASS)*.
- [x] Catatan status Gerbang 0 tertulis di `data/DECISIONS.md` dan `docs/gate-0-readiness-report.md`.

| Risiko | Mitigasi |
|---|---|
| Arsip harian tidak tersedia atau terbatas rentang per permintaan | Pengambilan terpotong per rentang; jika kedalaman < 365 hari → keputusan KK-02 pada akhir tahap |
| Larangan pengambilan otomatis | Unduhan manual resmi; `method = manual` di manifest |
| Struktur situs berubah (ASM-005) | Simpan raw lokal; catat tanggal pengambilan |
| Tahap melebar tanpa batas | **Time-box 2 hari.** Bila belum jelas di akhir H2, eskalasi ke manusia dengan opsi KK-02 |

---

## 6. Tahap 2 — Inti Murni dan Tes Anti-Leakage (Gerbang 3)

**Tujuan:** menyelesaikan seluruh logika inti yang tidak butuh data nyata, plus bukti bebas-leakage, sebelum model apa pun dievaluasi. **Rujukan:** ml-spec §4, §6, §8, §10, §14; architecture §3.2, §4. Dapat dikerjakan paralel/diselingi dengan T1 (tidak bergantung data nyata).

**Fixture sintetis (`tests/fixtures/`):** (a) `y(d)=d` (hari ke-d) untuk tes nilai diketahui; (b) *random walk* ber-seed; (c) deret ber-celah (NaN terkontrol); (d) model *dummy* (`lag_1+1`, `lag_7`, nilai negatif).

**Urutan implementasi (ditentukan ketergantungan)**

| # | Modul | Isi | Tes yang menutup tahap ini |
|---|---|---|---|
| 2.1 | `feature_engineering.py` | `FEATURE_NAMES`, `MAX_LOOKBACK=30`, `build_feature_frame` (kode acuan ml-spec §4.2: `shift(1)` sebelum `rolling`, `min_periods` = jendela), `make_supervised(price, target_mode)` yang membuang baris tak layak sambil **menghitung** jumlahnya | T01, T02, T04, T05 |
| 2.2 | `estimators.py` | `NaiveEstimator` (mengembalikan `lag_1`), `SeasonalNaive7Estimator` (`lag_7`), `make_estimator(name, params, seed)`, pipeline Linear (one-hot `day_of_week` + `StandardScaler`, `fit` hanya pada latih). **Tanpa** `oob_score` dan `n_iter_no_change` | T08 (bersama 2.3), T16 |
| 2.3 | `forecasting.py` | `recursive_forecast(history, spec: ForecastSpec, horizon=7)`: salinan riwayat, pemotongan ke `MAX_LOOKBACK+15`, validasi kecukupan (≥ 30 hari, `y(T−29…T)` tanpa NaN), loop 7 langkah dengan baris placeholder NaN, pengembalian `diff_lag1` ke Rupiah, **flag** (`negative`, `suspicious_jump`, `out_of_train_range`) tanpa mengubah nilai; `out_of_train_range` diperiksa terhadap **harga hasil rekonstruksi** (bukan delta `diff_lag1`) memakai `spec.train_price_min/max` (harga aktual label latih, terlepas dari `target_mode`; invarian `0 < min ≤ max` atau keduanya `None`) | T03, T06, T07, T08, T14, T15 (bagian flag) |
| 2.4 | `splits.py` | Ukuran blok (ml-spec §7.2: uji `max(ceil(0,15·n_cal), 66)`, validasi `max(ceil(0,15·n_cal), 36)`), tanggal batas, daftar origin (`n−6` origin per blok `n` hari), lipatan expanding-window; pemeriksaan Gerbang 2 | T09 |
| 2.5 | `evaluate.py` (inti) | `rolling_origin_eval` (memanggil `recursive_forecast(price.loc[:T], …)` dan membandingkan dengan aktual **di luar** fungsi), `compute_metrics` (MAE, RMSE, MAPE, ME per horizon + macro + pooled; MAPE dengan `eps=1`; opsi `exclude_imputed_targets`), `classify_vs_naive` (ambang 5% / −5%) | T10, T11 (dengan estimator) |
| 2.6 | Tes arsitektur dini | TA-01 (batas impor), TA-02 (hanya satu definisi fungsi rekursif; evaluasi dan service memanggil yang sama) dibuat sekarang sebagai kerangka dan diperluas di T7 | TA-01, TA-02 |

**Catatan keputusan implementasi**

- Pagar keluaran: `forecasting` hanya **menandai** (`negative`, `suspicious_jump`, out-of-range); keputusan menolak (`ForecastGuardError`) berada di `service` sesuai architecture §6.2 langkah 10. Tes T15 dijalankan pada dua tingkat: flag di `forecasting`, penolakan di `service` (T7).
- Perbedaan tanda tangan terhadap ml-spec §6.2 (`ForecastSpec` vs `ModelBundle`) adalah OA-01; **DISETUJUI (KK-03 terpenuhi)** dan ml-spec sudah diperbarui (v0.2, koreksi `train_price_min/max` di v0.2.1; lihat `data/DECISIONS.md` §4). Kontrak aktif: `ForecastSpec` memuat `train_price_min/max`; artefak model hasil training wajib memiliki kedua nilai positif dengan `min ≤ max` (ml-spec §11, T12, T19).

**Verifikasi / keluar tahap [GERBANG 3]**

- [ ] T01–T11, T14–T16 lulus (`pytest -m leakage` dan `unit`). T12, T13 menunggu artefak (T6); T09 diperluas dengan data nyata di T4.
- [ ] T02 (perturbasi masa depan) dan T03 (masking evaluasi) lulus — ini bukti inti anti-leakage.
- [ ] Naive lewat modul rekursif menghasilkan tujuh nilai konstan = `y(T)` (T08).
- [ ] Tidak ada `shuffle`, `train_test_split` acak, `KFold` acak, `oob_score`, `n_iter_no_change` pada jalur evaluasi (T16).

| Risiko | Mitigasi |
|---|---|
| Rolling memuat target (leakage) | `shift(1)` sebelum `rolling`; T01, T02 |
| Lag berbasis baris, bukan hari | Input wajib berindeks harian kontinu; `assert` di `build_feature_frame` |
| Dua implementasi fitur (latih vs inferensi) | T04 (kesetaraan baris-per-baris), TA-02 |
| Evaluasi memberi aktual masa depan ke fungsi | Fungsi hanya diberi `price.loc[:T]`; T03 |
| Pemotongan riwayat mengubah hasil | T05 membuktikan identik |
| Evaluator lambat (ratusan origin × 7 langkah × tuning) | Pemotongan lookback; ukur waktu satu evaluasi di T2 dan catat sebagai dasar estimasi T5 |

---

## 7. Tahap 3 — Pengumpulan, Preprocessing, dan Validasi Data (Gerbang 1)

**Tujuan:** menghasilkan Lapisan 1 (`prices_long_clean.csv`) yang bersih, kalender harian penuh, dan laporan kualitas per seri. **Rujukan:** data-spec §4–§9, §13; requirements F-01, F-02. Dimulai setelah Gerbang 0 lulus.

**Urutan implementasi**

| # | Pekerjaan | Detail |
|---|---|---|
| 3.1 | `data_loader.py` | Fungsi mendaftarkan berkas mentah ke `data/raw/` **tanpa mengubah isi** dan memperbarui `MANIFEST.csv` (sha256, row_count). Deteksi format lebar/panjang; tolak format tak dikenal. Pengambilan otomatis hanya bila diizinkan (hasil T1). Bentuk antarmuka CLI/fungsi untuk mendaftarkan unduhan manual tidak dirinci dokumen **[KONFIRMASI KK-04: rekomendasi fungsi `register_raw_file()` yang dipanggil `train prepare`]** |
| 3.2 | `preprocessing.py` (fungsi murni, langkah 1–13 data-spec §9) | Muat `dtype=str`; normalisasi kolom/teks; **parse tanggal dengan format eksplisit** (bulan Indonesia; gagal → BLOCK, bukan `NaT` diam-diam); parse harga (titik ribuan, koma desimal, token hilang → NaN, peringatan pola `14.250` vs `14.25`); petakan via `commodity_mapping.csv` (tak dikenal → BLOCK); saring cakupan; deduplikasi (identik → satu; konflik → **tidak dirata-rata**, selidiki/`invalid_removed`); nilai ≤ 0 → NaN + `invalid_removed`; reindex kalender harian penuh; diagnosis celah; `ffill(limit=3)` hanya pola A/B; hitung `gap_length`; segmentasi |
| 3.3 | `quality.py` | V01–V18 (BLOCK/WARN), diagnosis pola celah (data-spec §7.1: panjang celah, akhir pekan, libur, temporal, lintas komoditas), `quality_report_<id>.json`, `gate_status` per kriteria data-spec §8.4 |
| 3.4 | `train prepare` | Menjalankan 3.1–3.3 berurutan; berhenti dengan kode keluar 2 bila Gerbang gagal; menulis `prices_long_clean.csv` (UTF-8, urut `series_id`, `date`, tanpa indeks) |
| 3.5 | Pemeriksaan manual & EDA (`docs/eda-plan.md`) | Plot seri penuh/per tahun/histogram; cek acak ≥ 20 titik vs tampilan situs sumber; tinjau 10 lonjakan terbesar dan 10 celah terpanjang; periksa catatan perubahan metodologi sumber. Keluaran ke `notebooks/exploratory_analysis.ipynb`, `docs/eda-report.md`, `data/reports/eda/figures/`, dan `data/reports/eda/metrics/` (**tanpa** logika produksi, PIHPS hanya pembanding deskriptif, Desember 2026 ditandai parsial) |
| 3.6 | **Proyeksi baris layak latih** (tambahan rencana ini) | Di `quality`/EDA, hitung estimasi jumlah baris yang lolos kriteria "9 fitur + target non-NaN" per seri setelah imputasi. Alasan di bawah |
| 3.7 | Penetapan keputusan | OD-02 final (wilayah), OD-08 final (satu model per `series_id`), OD-06 (penanganan celah/toleransi jendela), OD-05 (ambang usia data). Seluruh ambang **dikunci sebelum melihat metrik model** (data-spec §7.2) |

**Mengapa 3.6 penting.** Toleransi NaN pada jendela fitur adalah 0 (ml-spec §4.3). Satu hari tak terisi membuat `NaN` pada baris `t+1…t+14` (rolling 14 hari), `t+30` (`lag_30`), dan beberapa lag lain, atau sekitar 15 baris. Seri yang lolos "≤ 15% hari hilang" dan "celah ≤ 14 hari" tetap dapat gagal kriteria "≥ 200 baris layak latih" dan "≥ 60 baris uji". Selain itu, dengan data tepat ±365 hari, split ml-spec §7.2 hanya menyisakan sekitar 217 baris latih bila hampir tidak ada celah. **Hitung dini; jika margin tipis, laporkan ke manusia sebelum T5**, bukan setelah tuning.

**Tes tahap ini (unit, dengan CSV fixture kecil):** parse harga/tanggal Indonesia; dedup identik vs konflik; invalid → NaN; reindex harian; `ffill` berhenti di limit 3; segmentasi pada celah > 7; `(date, series_id)` unik; **determinisme** — dua kali jalan, keluaran identik (AC-F02.1); tidak ada interpolasi/`bfill` (T16 diperluas ke modul `preprocessing`).

**Verifikasi / keluar tahap [GERBANG 1] (data-spec §13)**

- [ ] `train prepare` berjalan ulang dari raw tanpa galat; hasil identik pada dua kali jalan.
- [ ] V01–V18 selesai tanpa BLOCK; `quality_report_<id>.json` ada untuk tiap seri dengan `gate_status = PASS`.
- [ ] Kriteria §8.4 terpenuhi per seri: ≥ 365 hari; ≤ 15% hilang (sebelum imputasi); celah terpanjang ≤ 14 hari; imputasi ≤ 10%; ≥ 200 baris layak latih; ≥ 60 baris uji; tanpa breakpoint tak terjelaskan.
- [ ] Pemeriksaan manual selesai, temuan dicatat; keputusan imputasi/segmentasi di `DECISIONS.md`.
- [ ] Seri yang gagal dilaporkan; **ruang lingkup direvisi eksplisit** di `project-overview.md` bila sebagian komoditas gagal (data-spec §8.4).

| Risiko | Mitigasi |
|---|---|
| Akhir pekan/libur sistematis kosong → `ffill` menciptakan pola "harga sama di akhir pekan" | Tandai `is_imputed`; evaluasi mengecualikan target imputasi + analisis sensitivitas (ml-spec §8.2); ablasi E3 |
| Lonjakan cabai dianggap outlier lalu dibuang | Lonjakan nyata tidak dibuang; hanya `outlier_flag` (data-spec §7.3) |
| Patahan karena perubahan pelapor/definisi | V14; catat breakpoint; potong data atau konversi terdokumentasi |
| Unit telur berubah di tengah periode | Tidak dikonversi diam-diam; pilih potong atau faktor konversi terdokumentasi |
| Ambang diubah setelah melihat skor | Ambang dikunci di T3; perubahan hanya dengan catatan dan sebelum metrik uji |
| Format tanggal bulan Indonesia gagal ter-parse | Tabel bulan eksplisit; gagal → BLOCK dengan contoh baris |

---

## 8. Tahap 4 — Feature Engineering Data Nyata dan Split (Gerbang 2)

**Tujuan:** membangun Lapisan 2 dari data nyata dan **menetapkan tanggal batas split sebelum model apa pun dilatih**. **Rujukan:** ml-spec §7, §12 langkah 1–2; architecture §5.2 (`train features`).

**Tugas**

1. `train features`: baca `prices_long_clean.csv` → `build_feature_frame` (fungsi yang sama dengan T2) → `features_<id>.csv`; catat jumlah baris dibuang dan alasannya.
2. Hitung `n_cal`, ukuran blok, `train_end`, `val_end`, `test_end`, jumlah origin validasi/uji (ml-spec §7.2–7.3).
3. **Tulis tanggal batas ke `DECISIONS.md` sebelum pelatihan** (OD-07 ditetapkan di sini). Simpan juga hash konfigurasi.
4. Jalankan T09 pada data nyata (latih < validasi < uji, tanpa tumpang tindih target).

**Verifikasi / keluar tahap [GERBANG 2]**

- [ ] Ukuran blok memenuhi minimum (uji ≥ 66 hari/60 origin; validasi ≥ 36 hari/30 origin; latih ≥ 200 baris layak). Jika tidak, seri **ditolak** dan dilaporkan; tidak dipaksa.
- [ ] Tanggal batas tertulis di `DECISIONS.md` dengan stempel waktu **sebelum** `train select` pertama dijalankan.
- [ ] `train check` (`pytest -m leakage`) lulus ulang pada kode saat ini (Gerbang 3 tetap hijau).

| Risiko | Mitigasi |
|---|---|
| Blok uji terlalu pendek, metrik per horizon tidak bermakna | Aturan ukuran minimum; jika data < ±302 hari target layak, seri tidak lolos |
| Kebocoran lewat penetapan tanggal setelah melihat skor | Penulisan ke `DECISIONS.md` mendahului pelatihan; ditegakkan di `train select` (menolak bila entri tidak ada) |

---

## 9. Tahap 5 — Pelatihan, Evaluasi, Seleksi, dan Penguncian (Gerbang 4)

**Tujuan:** membandingkan semua kandidat pada **validasi saja** dengan evaluasi rekursif, memilih model per seri, dan mengunci pilihan. **Rujukan:** ml-spec §5, §8, §9, §12 langkah 4–8. Uji akhir **tertutup** pada tahap ini.

**Urutan (jangan ditukar)**

| # | Langkah | Keluaran |
|---|---|---|
| 5.1 | **Uji kewarasan alat ukur:** evaluasi naive dan seasonal naive pada validasi. Periksa: tujuh nilai konstan, `MAE_h` tumbuh wajar terhadap `h`, jumlah `n_h` sesuai perkiraan | Tabel baseline validasi |
| 5.2 | Latih LinearRegression, RF, GB dengan konfigurasi awal (ml-spec §5) pada `target ≤ train_end`; evaluasi rekursif pada origin validasi; `random_state=42` | Tabel perbandingan awal (model × horizon) |
| 5.3 | **Periksa alarm hasil terlalu bagus** (ml-spec §10.2) sebelum melanjutkan: skill vs naive > 50% pada `h=1`; galat tidak naik dari `h=1` ke `h=7`; skor validasi jauh di atas skor latih. Bila ada → hentikan, periksa kode (T01–T03), minta manusia | Catatan di `DECISIONS.md` |
| 5.4 | Tuning terbatas: RF (18 kombinasi), GB (12 kombinasi); kriteria `MAE_macro` rekursif 7 hari pada validasi, atau CV expanding-window bila validasi tunggal tidak stabil. Simpan semua kombinasi dan skornya | `reports/tuning_<id>.csv` |
| 5.5 | Ablasi E1 (`diff_lag1` untuk RF/GB), E2 (tanpa `month`), E3 (tanpa `day_of_week`) — hanya pada validasi **[BOLEH DIPANGKAS]** | Baris tambahan di tuning/seleksi |
| 5.6 | Seleksi per seri dengan kriteria K1–K6 berurutan (ml-spec §9.3), termasuk kategori vs naive (≥ 5% lebih baik, ≤ −5% lebih buruk) | `reports/model_selection_<id>.json` (`locked: false`) |
| 5.7 | `train lock`: tandai `locked: true`, simpan `config_hash`, `data_spec_version`; catat di `DECISIONS.md` | **Gerbang 4** |

**Catatan implementasi**

- **Kelayakan CV untuk K4a.** Kriteria stabilitas (K4a) membutuhkan expanding-window `K=4`, blok ≥ 36 hari. Pada data ±365 hari, latih+validasi ±270 baris: empat blok memakai ±144 hari, menyisakan sekitar 125 baris latih pada lipatan pertama, di bawah ambang kelayakan latih. Bila data sependek ini, **putuskan sebelum melihat hasil** apakah `K` diturunkan (mis. 3) atau blok diperpendek; catat di `DECISIONS.md` **[KONFIRMASI KK-05, terkait OML-07]**.
- **Tidak ada kriteria longgar.** Bila tidak ada model ML yang "lebih baik dari naive", seri tetap diteruskan dengan `beats_naive=false` (OML-04); ambang tidak diubah agar lolos.
- **Linear Regression** bukan "model buruk yang pasti kalah": dengan `lag_1` ia mendekati random walk. Tie-break K6 memihak model yang lebih sederhana (LR → RF → GB). RF tidak dinyatakan terbaik tanpa bukti.
- Waktu tuning: ukur biaya satu evaluasi di T2; jika total > beberapa menit per seri, kurangi grid **sebelum** melihat hasil, bukan sesudahnya.

**Tes/verifikasi:** T11 (reproduksibilitas dengan seed sama), T09, T10, T16 ulang pada kode saat ini. Setelah seleksi, `train final` harus menolak berjalan bila seleksi belum terkunci (K7) — uji dengan mencoba menjalankannya sebelum `lock`.

**Verifikasi / keluar tahap [GERBANG 4]**

- [ ] Semua kandidat (3 algoritma + naive + seasonal naive) dievaluasi pada split dan origin yang sama.
- [ ] `tuning_<id>.csv`, `model_selection_<id>.json` ada; alasan pemilihan per kriteria tertulis.
- [ ] Tidak ada tuning/pemilihan yang memakai uji akhir (K7); seleksi `locked: true`; `config_hash` tercatat.
- [ ] Hasil negatif (bila ada) tercatat apa adanya.

| Risiko | Mitigasi |
|---|---|
| Overfitting ke validasi pendek | Grid kecil (sengaja); CV kronologis; K4a/K4b |
| Pohon tidak mengekstrapolasi saat tren menembus rentang latih | Laporkan ME (bias); ablasi E1; peringatan out-of-range di aplikasi |
| Tuning memakai KFold/early stopping/OOB | Dilarang; T16 |
| Mengubah ambang setelah melihat hasil | K10: hash konfigurasi berubah memblokir `final` |
| Kesalahan menumpuk (rekursif) dianggap bug | Wajar; laporkan per horizon (CON-011); alarm hanya bila galat sama sekali tidak naik |

---

## 10. Tahap 6 — Uji Akhir dan Artefak Joblib

**Tujuan:** menghitung metrik uji akhir **satu kali**, lalu menghasilkan artefak yang dapat ditelusuri. **Rujukan:** ml-spec §7.5, §9.5, §11; architecture §9; requirements F-06.

**Tugas**

1. **`train final`** (menolak jalan jika belum terkunci atau `config_hash` berubah): latih ulang pada `target ≤ val_end` dengan hiperparameter terkunci → evaluasi rekursif pada origin uji untuk **semua kandidat** → tabel metrik per model × komoditas × horizon (MAE, RMSE, MAPE, ME; macro dan pooled; `n_h`), skill vs naive, kategori lebih baik/setara/lebih buruk, sensitivitas dengan/tanpa target imputasi. Bootstrap blok untuk CI selisih MAE vs naive **[BOLEH DIPANGKAS]**.
2. Bila hasil uji jelek: **jangan menyetel ulang**. Laporkan. Bila ditemukan bug dan uji harus diulang, catat alasannya di `DECISIONS.md` (ml-spec §0 aturan 4).
3. **Kebijakan artefak akhir (OML-03, final 2026-12-18):** pakai `refit_scope="train+val"` dan `metrics_source="train+val"`; artefak memakai refit terkunci yang sama dengan evaluasi T6.1 dan menyimpan identitas run sumber metrik. Keputusan pemilik proyek tercatat di `data/DECISIONS.md`.
4. `artifacts.py`: `save_bundle` (validasi metadata → `joblib.dump` ke berkas sementara → sha256 + sidecar `.meta.json` → `os.replace` atomik → **verifikasi muat ulang di proses baru** membandingkan prediksi 7 hari → arsipkan versi lama ke `models/archive/` → entri `CHANGELOG.md`); `load_bundle` (jalur dari `series_id` tervalidasi, cek sha256, `bundle_format_version`, metadata lengkap, `feature_names` = `FEATURE_NAMES`, peringatan versi pustaka, `FrozenEstimator`, `n_jobs=1` untuk RF). Metadata gabungan data-spec §4.4 + ml-spec §11 + architecture §9.2.
5. `train report`: `reports/evaluation_report.md` memuat 7 unsur ml-spec §15 (ringkasan data, tabel metrik, perbandingan naive, grafik, sensitivitas, keputusan pemilihan, keterbatasan) dan grafik `figures/`. Pilih contoh forecast 7 hari berdasarkan kuartil MAE, bukan yang tampak bagus.

**Tes tahap ini:** T12 (metadata tak lengkap/`feature_names` beda ditolak), T13 (prediksi sebelum simpan = sesudah muat di proses baru), TA-11 (kegagalan di tengah simpan; artefak lama utuh, tak ada berkas sementara), TA-09 untuk jalur, dan tes metrik dihitung di Rupiah untuk `diff_lag1` (K13).

**Verifikasi / keluar tahap**

- [x] Metrik uji akhir untuk semua kandidat tersimpan; klaim performa hanya berdasarkan tabel ini (NFR-VAL-004).
- [x] `models/model_<series_id>.joblib` + sidecar ada; muat ulang identik (AC-F06.2); metadata lengkap (AC-F06.3).
- [x] `evaluation_report.md` memuat pernyataan eksplisit lebih baik/setara/lebih buruk dari naive per model dan komoditas, serta bagian keterbatasan.
- [x] `CHANGELOG.md` diperbarui.

**Validasi keluar P6 (T6.8, 2026-12-18):** run T6.1 `20261217T222457003024Z` memiliki 1.728 baris untuk 3 seri, masing-masing 32 model (31 kandidat ML + naive), 9 horizon/agregat, dan 2 sensitivitas. Ketiga bundle final berhasil dimuat lewat `artifacts.load_bundle`; pemeriksaan lock/config hash, metadata, metrik model dan baseline berhasil. Kesamaan prediksi muat ulang dibuktikan oleh verifikasi proses baru saat penyimpanan T6.5 dan tes round-trip sintetis T6.7 (61 tes terarah lulus). Laporan T6.6 memuat perbandingan naive per kandidat/seri serta keterbatasan; grafik aktual-vs-prediksi dan contoh forecast yang tidak tersedia telah dinyatakan eksplisit sesuai keputusan pemilik proyek.

| Risiko | Mitigasi |
|---|---|
| Menyetel ulang model setelah melihat uji | Gerbang 4 + penolakan `final` bila hash berubah |
| Artefak setengah jadi/korup | Penulisan atomik, verifikasi proses baru |
| Pickle tidak kompatibel antar versi pustaka | `library_versions` di metadata + `W-LIB-VERSION`; `requirements.txt` terpin |
| Artefak yatim saat refactor modul | Payload dict berisi estimator sklearn standar, bukan kelas buatan sendiri (architecture §9.1) |
| Metrik di metadata bukan milik model aplikasi | `refit_scope` + `metrics_source` dan catatan di UI (UI spec §7.2) |

---

## 11. Tahap 7 — Backend Inferensi

**Tujuan:** lapisan inferensi tanpa Gradio yang menjamin pemisahan training–inference dan penanganan gagal. **Rujukan:** architecture §3.3–3.4, §6, §7, §10; requirements F-07 – F-09, F-13. **Dapat dimulai sebelum T6 selesai** memakai artefak fixture mini (`tests/fixtures/`), diselingi selama pelatihan berjalan.

**Urutan implementasi**

| # | Modul | Isi |
|---|---|---|
| 7.1 | `history.py` | Baca `prices_long_clean.csv` (read-only) per `series_id`, bentuk `pd.Series` harian sampai `T`, kembalikan `unit`, sumber, `retrieved_at`; cache `(path, mtime)` |
| 7.2 | `registry.py` | Pindai `models/`, baca sidecar, validasi artefak (fail-fast), simpan alasan penolakan ke log; sediakan `commodities()` dan `regions(commodity)`; petakan pilihan → `series_id` (jalur tak pernah disusun dari input pengguna) |
| 7.3 | `service.py` | `predict(commodity, region)` sesuai langkah architecture §6.2: validasi pilihan → riwayat → artefak (cache) → kecocokan (`series_id`, `unit`, `feature_names`, `T ≥ data_end`) → staleness (`Clock` dapat disuntik, zona `Asia/Jakarta`; peringatan 8–30 hari, tolak > 30) → `recursive_forecast` → pagar (≤ 0 → tolak; lonjakan, out-of-range → peringatan) → peringatan dari metadata (`beats_naive=false`, versi pustaka, model lebih tua dari data) → `PredictionResponse`. Semua eksepsi menjadi `ErrorInfo`; eksepsi tak terduga → `E-UNEXPECTED` + `incident_id`; tidak ada impor `gradio`/`presentation` |
| 7.4 | Perluasan tes arsitektur | TA-01 (batas impor), TA-02, TA-03 (evaluasi = service untuk origin sama dengan jam disuntik), TA-04 (tidak ada `fit` online: monkeypatch `fit`), TA-05 (hanya menulis `logs/`) |

**Tes tahap ini:** TA-06 (seluruh kondisi gagal F-13: berkas hilang, data < 30 hari, data usang 8 dan 31 hari, NaN di jendela, artefak tak cocok, artefak hilang/rusak, eksepsi tak terduga), TA-08 (pesan tanpa `/`, `\`, `Traceback`, `.py`), TA-09 (path traversal), TA-10 (nilai info = metadata), TA-12 (determinisme), T14, T15 (tingkat service), dan uji bahwa RF `n_jobs=1` memberi prediksi identik.

**Verifikasi / keluar tahap**

- [ ] Seluruh `pytest -m "unit or integration or architecture"` lulus.
- [ ] `service.predict` tidak pernah melempar ke pemanggil (selalu `PredictionOutcome`).
- [ ] TA-13 (waktu ≤ 5 detik setelah cache hangat) diukur dengan artefak ukuran realistis begitu tersedia (T6/T9).

| Risiko | Mitigasi |
|---|---|
| Staleness membuat aplikasi menolak saat demo | Lihat risiko T9: segarkan data mendekati demo; data usang adalah perilaku yang benar |
| Evaluasi dan aplikasi menyimpang | TA-02, TA-03 |
| Aplikasi tak sengaja melatih | Batas impor (TA-01), `FrozenEstimator`, TA-04 |
| Riwayat lebih lama dari `data_end` model | Tolak `E-ART-005` (architecture §7.3) |

---

## 12. Tahap 8 — Aplikasi Gradio dan Visualisasi

**Tujuan:** antarmuka tipis yang merender `PredictionResponse` sesuai UI spec. **Rujukan:** ui-ux-specification (seluruh), architecture §8; requirements F-08 – F-12, F-15.

**Urutan implementasi**

| # | Pekerjaan | Detail |
|---|---|---|
| 8.1 | `presentation.py` (fungsi murni, uji tanpa Gradio) | Formatter `Rp 14.250/kg`, tanggal `DD MMM YYYY` (bulan Indonesia, tanpa locale OS), persen berkoma; `render_banner` (urutan UI spec §8.4; tiga unsur teks peringatan estimasi), `render_summary`, `render_table` (4 kolom, 7 baris), `render_figure`, `render_info`, `render_metrics`, `render_limitations`, `render_error`; CSS callout ringkas (ikon + label teks) |
| 8.2 | Grafik | Matplotlib **OO API** `Figure`, backend `Agg`, latar putih, jendela 90 hari, aktual solid vs estimasi putus-putus + penanda, garis `T`, celah data sebagai putus (tanpa interpolasi), label sumbu bersatuan, legenda, keterangan teks di bawah. Nilai grafik = nilai tabel |
| 8.3 | `app.py` | `gr.Blocks` satu halaman (urutan UI spec §3.1); `on_predict` selalu mengembalikan **6 keluaran berurutan tetap** (`cleared_outputs` saat gagal); `on_commodity_change` (perbarui wilayah, kosongkan hasil — RD-02); dropdown wilayah hanya bila > 1 wilayah valid, selain itu teks tetap; tombol nonaktif bila registry kosong; tanpa `gr.State` untuk hasil; `launch(server_name="127.0.0.1", share=False)` |
| 8.4 | Seluruh teks galat/peringatan dari `errors.py` | Tidak ada string galat di `app.py` |
| 8.5 | Opsional UI-12 (metrik per horizon) | Jika `ui.show_horizon_metrics: true`; **[BOLEH DIPANGKAS]** — SEBAIKNYA (F-15) |

**Tes dan verifikasi**

- Otomatis: `render_*` (format, 7 baris tanggal berurutan, kata terlarang UI spec §10.3 tidak ada), TA-07 (sukses lalu gagal → hanya banner), UX-AC-14 (≥ 100 render grafik tidak menumpuk `Figure` di `pyplot`), UX-AC-13 (grafik = tabel), UX-AC-30 (kegagalan render satu komponen = seluruh keluaran gagal).
- Manual terdokumentasi (UX-AC-16, 31–37): lebar 360/768/1280 px, banner estimasi terlihat tanpa scroll, tidak ada scroll horizontal, navigasi keyboard, kontras, zoom 200%.

**Verifikasi / keluar tahap**

- [ ] UX-AC-01 – UX-AC-38 terpenuhi (bukti: tes otomatis atau catatan uji manual).
- [ ] Alur pilih → Prediksi → hasil berjalan pada artefak fixture dan (setelah T6) artefak nyata.

| Risiko | Mitigasi |
|---|---|
| Hasil lama tertinggal setelah gagal | Struktur keluaran tetap + TA-07 |
| UI memuat logika prediksi/validasi | `app.py` hanya memanggil `service` dan `presentation` (DR-01) |
| Kebocoran memori grafik | `Figure` OO, tanpa `pyplot` global |
| Peringatan estimasi terdorong keluar layar | Banner selalu paling atas; maks. 4 peringatan tambahan, ringkas |
| Parameter Gradio tidak tersedia | Sudah dipetakan di T0; gunakan pengganti yang tercatat |

---

## 13. Tahap 9 — Integrasi dan Finalisasi

**Tujuan:** membuktikan sistem berjalan utuh dari data mentah sampai tampilan, lalu menutup dokumentasi. **Rujukan:** requirements §10 (Definition of Done), F-14; architecture §12–13.

**Tugas**

1. **Jalankan bersih dari nol** di `venv` baru: `pip install -r requirements.txt` → `python -m src.train prepare` → `features` → `check` → `select` → `lock` (konfirmasi eksplisit pengembang) → `final` → `report` → `python app.py`. Perbaiki langkah README yang tidak berjalan.
2. **Pengujian menyeluruh:** seluruh `pytest` (T01–T16, TA-01–TA-13); integrasi alur utuh pilihan → tabel + grafik; setiap kondisi gagal F-13 end-to-end; TA-13 (≤ 5 detik) dengan artefak nyata.
3. **Segarkan data sebelum demo.** Aplikasi membandingkan `T` dengan hari ini (peringatan > 7 hari, tolak > 30 hari; OD-05) dan data tidak diperbarui otomatis (OOS-004). Jalankan `prepare` dengan unduhan terbaru mendekati hari demonstrasi; model tidak perlu dilatih ulang selama definisi data tidak berubah (architecture §7.3). Bila data terbaru tidak tersedia dari sumber, jelaskan peringatan usang pada demo, bukan menyembunyikannya.
4. **Uji kegunaan ringan (UX-AC-39):** ≥ 3 orang non-teknis menyelesaikan alur tanpa petunjuk; catat kendala **[BOLEH DIPANGKAS ke 1–2 orang bila waktu habis; catat penyimpangan]**.
5. **Dokumentasi:** `README.md` (instalasi, pelatihan, menjalankan; AC-F14.1), laporan audit data, `evaluation_report.md`, bagian keterbatasan (AC-F14.3), `DECISIONS.md` lengkap (AC-F14.5), `CHANGELOG.md` (AC-F14.4), penelusuran model → sumber → periode → versi → metrik (AC-F14.2, NFR-ACC-001).
6. **Sinkronisasi dokumen (FR-DOC-005):** perbarui `project-overview.md` bila cakupan berubah; ml-spec v0.2.1 untuk `ForecastSpec` (OA-01; sudah diterapkan, verifikasi bahwa tidak ada referensi `train_target_min/max` aktif); tabel keputusan terbuka (OD/OML/OA) diberi status akhir; ubah status dokumen dari "draf v0.1" sesuai kenyataan.
7. **Checklist Definition of Done** requirements §10: centang hanya dengan bukti.
8. **Pemeriksaan akhir kejujuran:** cari di UI dan laporan kata terlarang ("akurat", "pasti", "dijamin", dll.); pastikan tidak ada klaim performa tanpa tabel uji akhir.

**Verifikasi / keluar tahap**

- [ ] Run-from-scratch berhasil pada lingkungan bersih.
- [ ] Definition of Done (Bagian 16) terpenuhi atau penyimpangan tertulis dan disetujui.

| Risiko | Mitigasi |
|---|---|
| Langkah README tidak dapat direproduksi | Run bersih di T9 sebelum dinyatakan selesai |
| Demo gagal karena data usang | Langkah 3 |
| Dokumen dan kode berbeda | Langkah 6, `DECISIONS.md` |
| Waktu habis sebelum dokumentasi | Tulis `DECISIONS.md` dan `CHANGELOG.md` **sepanjang tahap**, bukan di akhir |

---

## 14. Keputusan yang Perlu Dikonfirmasi

Daftar OD/OML/OA lengkap ada di dokumen spesifikasi. Di bawah ini hanya yang **menghambat jalur kritis**, beserta tenggatnya, ditambah keputusan baru yang muncul dari rencana ini.

### 14.1 Keputusan baru dari rencana ini

| ID | Keputusan | Rekomendasi | Tenggat |
|---|---|---|---|
| KK-01 | Versi Python dan Gradio yang dipin | **DIPUTUSKAN:** Python 3.12 (diuji 3.12.4), Gradio 6.33.0; diverifikasi smoke test T0.4 | Akhir T0 |
| KK-02 | Tindakan bila data harian tidak memadai (persempit komoditas/wilayah atau revisi frekuensi/horizon) | Persempit lebih dulu; revisi frekuensi hanya bila tidak ada pilihan lain. Keputusan manusia | Akhir T1 (H2) |
| KK-03 | Menyetujui `ForecastSpec` (OA-01) | **DISETUJUI** (ml-spec v0.2; koreksi field `train_price_min/max` di v0.2.1; `data/DECISIONS.md` §4) | T2 |
| KK-04 | Bentuk antarmuka pendaftaran berkas mentah/unduhan manual | Fungsi `register_raw_file()` + dipanggil `train prepare` | T3 |
| KK-05 | Konfigurasi CV (`K`, panjang blok) bila data pendek | Tentukan setelah panjang data diketahui dan **sebelum** melihat hasil; turunkan `K` ke 3 bila perlu | Awal T5 |
| KK-06 | Kebijakan artefak akhir (OML-03) | **DISETUJUI 2026-12-18:** `refit_scope="train+val"`, `metrics_source="train+val"`; lihat `data/DECISIONS.md` | Selesai |

### 14.2 Keputusan dari spesifikasi yang harus final pada tahap tertentu

| Keputusan | Rekomendasi (dari dokumen) | Final pada |
|---|---|---|
| OD-01 sumber & akses; OD-03 definisi harga; OD-04 komoditas | Kementan `datanonkom` (kandidat utama) + PIHPS BI (pembanding deskriptif); Konsumen `Rp/kg`; Beras Medium, Cabai Merah Keriting, Telur Ayam Ras *(izin tertulis & sinkronisasi Bapanas masih PENDING)* | T1 (`DECISIONS.md`) |
| OD-02/OD-08 wilayah dan unit model | Provinsi Sumatera Utara (`sumut`, OD-02 final); satu model terpisah per `series_id` (OD-08 final) | T1 (OD-02), T3.11 (OD-08) |
| OD-05 ambang usia data; OD-06 celah dan toleransi | OD-05 final: PASS ≤ 7 hari, WARN > 7 sampai 30 hari, BLOCK > 30 hari; OD-06 `ffill(limit=3)` kausal per celah dan `nan_tolerance_in_window=0` | T3 (`data/DECISIONS.md`) |
| OD-07 split dan jumlah origin | 70/15/15 dengan minimum ukuran (§7.2) | T4 |
| OML-01 – OML-02, OML-05 – OML-07 | Uji pada validasi; target imputasi dikecualikan + sensitivitas; `month` bergantung panjang data; ambang pakai [USULAN] | T5 |
| OML-08 otorisasi pemodelan lokal (keputusan tata kelola, **bukan** fitur dan **bukan** tahap baru) | **DISETUJUI pemilik proyek** untuk eksperimen akademik lokal (preprocessing, training, evaluasi model) — prasyarat dan batasan sejak **T0** (dicatat di `DECISIONS.md`; larangan publikasi dijaga `.gitignore`). **Tidak** menjadikan Gerbang 0 formal `PASS` (lisensi/sinkronisasi Kementan–Bapanas tetap `NOT VERIFIED`) dan **tidak** mengizinkan publikasi atau redistribusi dataset, data terproses, maupun artefak model. **Gerbang 1 tetap wajib `PASS` per komoditas** (diputuskan di T3) sebelum T4 dan seterusnya | T0 (prasyarat); Gerbang 1 di T3 |
| OML-04/OA-05 peringatan bila ML tidak mengalahkan naive | Banner + panel info | T5–T8 |
| OD-09 versi pustaka; OD-10/OA-02 sumber riwayat | Peringatan; berkas data terproses | T6–T7 |
| OA-06 `data/` dan `models/` di-commit? | Tidak di-commit biasa; manifest, mapping, DECISIONS di-commit (tergantung lisensi sumber) | T1 |
| RD-01 – RD-11 (UI) | Gunakan rekomendasi UI spec | T8 |

---

## 15. Estimasi Waktu, Deliverable, dan Opsi 2 Minggu

### 15.1 Asumsi

Satu pengembang/AI Agent penuh waktu; estimasi adalah **usulan** dan akan tervalidasi setelah Tahap 1 menunjukkan kondisi data nyata. Total usaha ≈ 16 hari-orang; dengan tumpang tindih (T2 selama T1 menunggu; T7 selama pelatihan berjalan) menjadi ±15 hari kerja. **Tidak ada penyangga eksplisit**: penyangganya adalah daftar [BOLEH DIPANGKAS].

### 15.2 Jadwal 3 minggu

| Tahap | Usaha (hari) | Jendela | Deliverable utama |
|---|---|---|---|
| T0 Fondasi | 0,5 | H1 | Struktur repo, `config/errors/schemas`, `requirements.txt` terpin, smoke test Gradio, `DECISIONS.md` |
| T1 Sumber data | 1,5 | H1–H2 | Sampel raw + `MANIFEST.csv`, mapping komoditas/wilayah, keputusan Go/Persempit/Revisi — **Gerbang 0** |
| T2 Inti murni | 2,5 | H2–H5 (diselingi T1) | `feature_engineering`, `forecasting`, `estimators`, `splits`, `evaluate` (inti), T01–T16 lulus — **Gerbang 3** |
| T3 Data | 2,5 | H5–H7 | `data_loader`, `preprocessing`, `quality`, `prices_long_clean.csv`, `quality_report_<id>.json`, EDA — **Gerbang 1** |
| T4 Fitur + split | 0,5 | H7 | `features_<id>.csv`, tanggal batas di `DECISIONS.md` — **Gerbang 2** |
| T5 Pemodelan | 3 | H8–H10 | Baseline validasi, tabel perbandingan, `tuning_<id>.csv`, `model_selection_<id>.json` terkunci — **Gerbang 4** |
| T6 Uji akhir + artefak | 1 | H11 | Metrik uji akhir, `.joblib` + sidecar, `evaluation_report.md` |
| T7 Backend inferensi | 1,5 | H9–H12 (mulai dengan fixture saat pelatihan berjalan) | `history`, `registry`, `service`, TA-xx lulus |
| T8 Gradio | 1,5 | H12–H13 | `presentation.py`, `app.py`, UX-AC lulus |
| T9 Integrasi | 1,5 | H14–H15 | Run bersih, README, dokumentasi, DoD |

**Titik tinjauan manusia:** akhir H2 (Gerbang 0/KK-02), H7 (Gerbang 1 dan 2; kelayakan baris latih), H10 (Gerbang 4; sebelum membuka uji akhir), H15 (DoD).

**Kesesuaian dengan project-overview §12:** Minggu 1 (data, eksplorasi, fitur) bergeser sekitar dua hari ke Minggu 2 karena Gerbang 3 (tes leakage) dan evaluator wajib selesai sebelum pemodelan; ini sesuai CON-008 (validasi tidak dikorbankan demi antarmuka).

### 15.3 Opsi 2 minggu (≈ 10 hari kerja)

Tidak layak bila seluruh cakupan dipertahankan: usaha minimum ±12 hari-orang walaupun semua butir [BOLEH DIPANGKAS] dibuang. Opsi yang masih memenuhi sasaran minimum: **kurangi cakupan ke 1–2 komoditas** (mengurangi beban T3, T5, T6 secara hampir proporsional) **[KONFIRMASI KK-07]**, dan terapkan pemangkasan berikut. Aturan project-overview §12: Gradio dan dokumentasi dikerjakan setelah pipeline data dan model dasar selesai.

| Dipangkas | Konsekuensi yang harus dinyatakan di laporan |
|---|---|
| Ablasi E1–E3 | Tidak ada bukti apakah `diff_lag1`/`month`/`day_of_week` membantu |
| Bootstrap CI selisih MAE | Kategori vs naive hanya berdasar ambang skill 5% |
| Panel metrik per horizon di UI (UI-12/F-15) | Metrik tetap ada di laporan dan metadata |
| Seasonal naive | Pembanding tunggal naive (sesuai kriteria seleksi) |
| Uji kegunaan ≥ 3 orang | Dilakukan 1–2 orang atau dicatat belum dilakukan |

**Tidak boleh dipangkas** (melanggar sasaran minimum): Gerbang 0–4, audit data, evaluasi rekursif kronologis, perbandingan naive, tes T01–T03 dan T16, batas training–inference, clear-on-error, peringatan estimasi, penolakan data usang/tidak cukup, dokumentasi keterbatasan.

---

## 16. Kriteria Keberhasilan

Mengikuti project-overview §13 dan requirements §10. **Tidak ada ambang akurasi numerik**; kelayakan model ditentukan dari perbandingan terhadap naive (NFR-VAL-005).

### 16.1 Kriteria proses (per tahap)

| Tahap | Bukti keberhasilan |
|---|---|
| T1 | Gerbang 0: sumber harian terkonfirmasi, mapping, manifest |
| T2 | Gerbang 3: T01–T16 relevan lulus |
| T3 | Gerbang 1: `gate_status = PASS`, pemeriksaan manual selesai |
| T4 | Gerbang 2: ukuran split memenuhi, tanggal batas tertulis sebelum pelatihan |
| T5 | Gerbang 4: seleksi terkunci tanpa menyentuh uji akhir |
| T6 | Metrik uji akhir dibuat satu kali; artefak termuat ulang identik |
| T7–T8 | TA-xx dan UX-AC lulus |
| T9 | Run bersih berhasil |

### 16.2 Definition of Done (sasaran minimum)

- [ ] Keputusan terbuka OD-01 – OD-08 ditetapkan dan terdokumentasi.
- [ ] Laporan audit data tersedia dan menyatakan kelayakan data harian per seri.
- [ ] Preprocessing dan feature engineering berjalan ulang dengan hasil identik, tanpa leakage (AC-F02.1, AC-F03.2, NFR-VAL-001).
- [ ] Linear Regression, Random Forest, Gradient Boosting, dan naive dievaluasi pada split kronologis yang sama.
- [ ] MAE, RMSE, MAPE per komoditas dan per horizon (h = 1…7) dilaporkan pada data uji, dengan tabel dan grafik; keterbatasan MAPE dijelaskan.
- [ ] Perbandingan terhadap naive dinyatakan eksplisit per model dan komoditas.
- [ ] Artefak `.joblib` bermetadata lengkap tersimpan dan termuat ulang identik.
- [ ] Aplikasi Gradio menampilkan ringkasan data terakhir, tabel 7 hari, grafik, info model/sumber, dan peringatan estimasi.
- [ ] Evaluasi dan aplikasi memakai **implementasi rekursif yang sama** (TA-02, TA-03).
- [ ] Seluruh kondisi gagal F-13 teruji; tidak ada prediksi yang tampil seolah valid.
- [ ] Training dan inference terpisah (TA-01, TA-04, TA-05 lulus).
- [ ] `README.md`, `requirements.txt` terpin, `DECISIONS.md`, `CHANGELOG.md`, laporan evaluasi, dan keterbatasan tersedia.
- [ ] Peninjau dapat menelusuri setiap prediksi ke sumber data, periode, versi model, dan metrik (NFR-ACC-001).

### 16.3 Hasil yang tetap dianggap berhasil

Proyek tetap memenuhi sasaran minimum bila: (a) hanya sebagian komoditas lolos Gerbang 1 dan cakupan direvisi terdokumentasi; atau (b) tidak ada model ML yang mengalahkan naive, selama hal itu dilaporkan jujur dan aplikasi menampilkan peringatan `beats_naive=false`. Proyek **tidak** berhasil bila hasil dipoles, ambang dilonggarkan setelah melihat skor, atau data bulanan dipakai sebagai pengganti harian.

---

## 17. Ketertelusuran

| Fitur (requirements) | Tahap | Modul utama |
|---|---|---|
| F-01 Akuisisi & audit | T1, T3 | `data_loader`, `quality` |
| F-02 Preprocessing | T3 | `preprocessing` |
| F-03 Feature engineering | T2, T4 | `feature_engineering` |
| F-04 Pelatihan & pembandingan | T2, T5 | `estimators`, `train` |
| F-05 Evaluasi | T2, T4, T5, T6 | `splits`, `evaluate` |
| F-06 Artefak | T6 | `artifacts` |
| F-07 Forecasting rekursif | T2 | `forecasting` |
| F-08 – F-09 Pilihan & ringkasan | T7, T8 | `registry`, `history`, `service`, `app` |
| F-10 – F-12 Tabel, grafik, info | T8 | `presentation`, `app` |
| F-13 Kondisi gagal | T7, T8 | `errors`, `service`, `app` |
| F-14 Dokumentasi | T0–T9 (berkelanjutan), T9 final | `README`, `DECISIONS`, `CHANGELOG` |
| F-15 Metrik per horizon di UI | T8 [BOLEH DIPANGKAS] | `presentation` |

| Gerbang | Didefinisikan di | Ditegakkan oleh |
|---|---|---|
| 0, 1 | data-spec §13 | T1; `train prepare` |
| 2 | ml-spec §7.2, §12 | `train features` |
| 3 | ml-spec §12, §14 | `train check`; `select` menolak berjalan bila gagal |
| 4 | ml-spec §12 | `train lock`; `final` menolak bila belum terkunci/hash berubah |

---

## 18. Riwayat Revisi

| Versi | Tanggal | Perubahan |
|---|---|---|
| 0.1 | 2026-12-11 | Draf awal berdasarkan seluruh dokumen proyek v0.1. Semua estimasi dan rekomendasi KK-xx menunggu konfirmasi; belum ada tahap yang dikerjakan |
| 0.2 | 2026-12-11 | Rekonsiliasi status aktual Tahap 1 / Gerbang 0 (`MANIFEST.csv`, mapping CSV, `DECISIONS.md`, `data_spec_config.yaml`, kepatuhan sumber, `docs/gate-0-readiness-report.md`) serta penyelarasan lokasi keluaran EDA (`docs/eda-report.md`, `notebooks/exploratory_analysis.ipynb`, `data/reports/eda/{figures,metrics}/`) |
