# Architecture — Food Price Prediction System

> **Status:** Draf arsitektur v0.1 (belum divalidasi terhadap data aktual)
> **Dokumen induk:** `project-overview.md`
> **Dokumen acuan:** `requirements.md`, `data-specification.md` (v0.1), `ml-specification.md` (v0.1)
> **Tanggal penyusunan:** 11 Desember 2026
> **Fungsi dokumen:** Menetapkan bagaimana komponen sistem dibangun, apa tanggung jawab tiap modul, bagaimana data dan prediksi mengalir, serta bagaimana kegagalan ditangani. Dokumen ini adalah kontrak struktur kode: jika implementasi menyimpang, dokumen diperbarui dengan catatan di `data/DECISIONS.md`.

**Konvensi penanda** (sama dengan dokumen spesifikasi lain):

| Penanda | Arti |
|---|---|
| **[WAJIB]** | Aturan tetap, diturunkan langsung dari requirements/spesifikasi; tidak boleh dilanggar |
| **[USULAN]** | Keputusan desain awal yang masuk akal; boleh diubah dengan catatan di `DECISIONS.md` |
| **[KEPUTUSAN TERBUKA]** | Belum ditetapkan; lihat Bagian 14 (OA-xx) |

---

## Daftar Isi

1. Arsitektur Keseluruhan
2. Struktur Direktori
3. Tanggung Jawab Setiap Modul
4. Aturan Dependensi Antarmodul
5. Alur Data dan Alur Training
6. Alur Prediksi (Inferensi)
7. Pemisahan Training dan Inference
8. Interaksi Gradio dengan Model
9. Penyimpanan Model `.joblib`
10. Penanganan Kesalahan
11. Konfigurasi
12. Strategi Pengujian Arsitektur
13. Kinerja, Logging, dan Operasional
14. Keputusan Arsitektur Terbuka
15. Ketertelusuran terhadap Dokumen Lain
16. Riwayat Revisi

---

## 1. Arsitektur Keseluruhan

### 1.1 Gambaran umum

Sistem terdiri dari **dua bidang (plane) yang dipisahkan tegas** dan hanya terhubung lewat **dua kontrak berkas**:

- **Bidang offline (training pipeline):** mengambil data, mengaudit, membersihkan, membangun fitur, melatih, mengevaluasi, memilih model, dan menulis artefak. Dijalankan oleh pengembang lewat CLI.
- **Bidang online (inference app):** antarmuka Gradio yang memuat artefak terlatih dan riwayat harga terproses, lalu menjalankan prediksi rekursif 7 hari. **Tidak pernah melatih** dan **tidak pernah menyentuh data mentah**.

Dua kontrak yang menjadi satu-satunya jembatan antar bidang:

| Kontrak | Lokasi | Ditulis oleh | Dibaca oleh | Rujukan |
|---|---|---|---|---|
| **K-A: Riwayat harga bersih (Lapisan 1)** | `data/processed/prices_long_clean.csv` | Pipeline offline | Aplikasi (read-only) | data-spec §4.2, §10 |
| **K-B: Artefak model** | `models/model_<series_id>.joblib` (+ sidecar) | Pipeline offline | Aplikasi (read-only) | ml-spec §11, Bagian 9 dokumen ini |

### 1.2 Diagram konteks dan komponen

```text
                         ┌───────────────────────────────────────────────┐
                         │  Sumber data eksternal (A-04)                 │
                         │  Kementan (kandidat utama; data Bapanas)      │
                         │  PIHPS BI (pembanding deskriptif, terpisah)   │
                         └──────────────────────┬────────────────────────┘
                                        │ unduhan resmi / API / manual
 ╔══════════════════════════════════════▼═══════════════════════════════════════╗
 ║                         BIDANG OFFLINE  (pengembang, CLI)                    ║
 ║                                                                              ║
 ║  data_loader ─► preprocessing ─► quality (V01–V18, Gerbang 0/1)              ║
 ║       │               │                │                                     ║
 ║       ▼               ▼                ▼                                     ║
 ║  data/raw/      data/processed/    quality_report_<id>.json                  ║
 ║  + MANIFEST        prices_long_clean.csv  ◄───────────── (K-A) ──────────┐   ║
 ║                          │                                               │   ║
 ║                          ▼                                               │   ║
 ║              feature_engineering.build_feature_frame  (SATU implementasi)│   ║
 ║                          │                                               │   ║
 ║        splits ─► train ◄─┴─► evaluate ──► forecasting.recursive_forecast │   ║
 ║                   │             │         (SATU implementasi)            │   ║
 ║                   ▼             ▼                                        │   ║
 ║              artifacts ──► models/*.joblib (+ .meta.json)  ◄── (K-B) ──┐ │   ║
 ║                            reports/*.json|csv|md                       │ │   ║
 ╚════════════════════════════════════════════════════════════════════════│═│═══╝
                                                                          │ │
 ╔════════════════════════════════════════════════════════════════════════│═│═══╗
 ║                         BIDANG ONLINE  (pengguna akhir, Gradio)        │ │   ║
 ║                                                                        │ │   ║
 ║   app.py (Gradio Blocks)  ──►  service.py (orkestrasi inferensi)       │ │   ║
 ║        │                          │                                    │ │   ║
 ║        │ render                   ├─ registry  ◄───── membaca ─────────┘ │   ║
 ║        ▼                          ├─ artifacts (load + validasi) ◄───────┘   ║
 ║   presentation.py                 ├─ history  (baca K-A, read-only)          ║
 ║   (tabel, grafik, teks)           └─ forecasting.recursive_forecast          ║
 ╚══════════════════════════════════════════════════════════════════════════════╝
```

### 1.3 Prinsip arsitektur

| ID | Prinsip | Konsekuensi struktural | Sumber |
|---|---|---|---|
| AP-01 | **Satu implementasi** untuk logika yang harus identik | `build_feature_frame` dan `recursive_forecast` masing-masing hanya ada di satu modul; evaluasi dan aplikasi mengimpornya. Tidak ada salinan di `app.py` atau notebook | FR-FEA-005, AC-F07.3, NFR-VAL-003 |
| AP-02 | **Training dan inference terpisah secara dependensi** | Bidang online tidak mengimpor `train`, `evaluate`, `preprocessing`, `estimators` (tuning), atau `splits` | FR-MOD-006, CON-009 |
| AP-03 | **Inti murni, tepi berefek samping** | Logika inti (fitur, forecasting, metrik, validasi) adalah fungsi murni tanpa I/O; I/O hanya di `data_loader`, `history`, `artifacts`, `train`, `app` | NFR-MNT-004, ketertelusuran tes |
| AP-04 | **Gagal dengan jelas, bukan menebak** | Semua kondisi tak valid melempar eksepsi bertipe; tidak ada prediksi "diam-diam" ketika data/artefak bermasalah | NFR-REL-002, FR-ERR-006 |
| AP-05 | **Artefak berisi bukti dirinya sendiri** | UI mengambil info model, sumber, metrik dari metadata artefak, bukan teks tetap | AC-F12.4, NFR-ACC-001 |
| AP-06 | **Gerbang sebagai kode, bukan kebiasaan** | Gerbang 0–4 diimplementasikan sebagai pemeriksaan yang membuat proses berhenti | ml-spec §12 |
| AP-07 | **Konfigurasi terpusat** | Ambang, horizon, seed, daftar fitur di berkas YAML; modul membaca lewat `config.py` | NFR-MNT-002 |
| AP-08 | **Deterministik** | Seed tunggal, urutan data tetap, tanpa shuffle; input + artefak sama → output sama | NFR-REP-001, NFR-REL-003 |
| AP-09 | **Bukan layanan produksi** | Satu proses, lokal, tanpa autentikasi, tanpa basis data, tanpa penjadwal | OOS-004 – OOS-006 |

### 1.4 Gaya arsitektur

Arsitektur **berlapis (layered) dengan dependensi satu arah**, dalam satu repositori Python dan satu proses per bidang. Tidak ada layanan terpisah, antrean, atau basis data: skala (tiga komoditas, ribuan baris, satu pengguna interaktif) tidak membenarkannya. Berkas (CSV, JSON, `.joblib`) adalah media integrasi.

```text
 Lapisan 4  Entrypoint        app.py · train.py (CLI) · evaluate.py (CLI)
 Lapisan 3  Orkestrasi        service.py · pipeline tahap di train.py
 Lapisan 2  Infrastruktur I/O data_loader · history · artifacts · registry · presentation
 Lapisan 1  Inti murni        feature_engineering · forecasting · estimators · splits ·
                              metrics (dalam evaluate) · quality (aturan) · preprocessing (fungsi murni)
 Lapisan 0  Fondasi           config · errors · schemas
```

Aturan: modul hanya boleh mengimpor dari **lapisan yang sama atau lebih rendah**, dengan pengecualian yang diatur di Bagian 4.

---

## 2. Struktur Direktori

Berdasarkan `project-overview.md` §14, diperluas agar memuat konfigurasi, laporan, uji, dan modul pendukung. Penambahan relatif terhadap rancangan awal ditandai `(+)`.

```text
food-price-prediction/
├── config/                                  (+)
│   ├── ml_config.yaml                       # ml-spec §13
│   └── app_config.yaml                      # ambang aplikasi, path, logging, UI
├── data/
│   ├── raw/                                 # berkas aktual apa adanya (immutable)
│   │   ├── kementan_panel_sumut_*.csv       # Sumber A (3 komoditas target)
│   │   ├── pihps_bi_sumut_*.csv             # Sumber B (4 seri pembanding deskriptif)
│   │   └── MANIFEST.csv                     # metadata + sha256 seluruh berkas raw
│   ├── reports/                             (+)
│   │   ├── dataset-audit.csv
│   │   └── eda/
│   │       ├── figures/                     # VIZ-01 s.d. VIZ-07
│   │       └── metrics/                     # tabel statistik & proyeksi EDA
│   ├── processed/
│   │   ├── prices_long_clean.csv            # Lapisan 1  — kontrak K-A
│   │   ├── features_<series_id>.csv         # Lapisan 2
│   │   └── quality_report_<series_id>.json
│   ├── commodity_mapping.csv
│   ├── region_mapping.csv
│   ├── data_spec_config.yaml                # data-spec §11
│   └── DECISIONS.md
├── notebooks/
│   └── exploratory_analysis.ipynb           # eksplorasi saja; tidak berisi logika produksi
├── scripts/                                 (+) skrip akuisisi, audit, & verifikasi manifest
│   ├── fetch_datasets.py                    # akuisisi dengan proteksi anti-timpa
│   ├── audit_dataset.py                     # audit kualitas awal -> data/reports/dataset-audit.csv
│   └── verify_raw_manifest.py               # verifikasi sha256 MANIFEST.csv (V01)
├── models/                                  # kontrak K-B; satu-satunya direktori yang boleh dimuat pickle-nya
│   ├── model_<series_id>.joblib
│   └── model_<series_id>.meta.json          (+) sidecar ringan + sha256
├── reports/                                 (+)
│   ├── tuning_<series_id>.csv
│   ├── model_selection_<series_id>.json
│   ├── evaluation_report.md
│   └── figures/
├── logs/                                    (+) (di-.gitignore)
│   └── app.log
├── src/
│   ├── __init__.py
│   ├── config.py                            (+) pemuat & validator konfigurasi
│   ├── errors.py                            (+) hierarki eksepsi + kode galat
│   ├── schemas.py                           (+) dataclass: ForecastSpec, ForecastResult, PredictionResponse, ...
│   ├── data_loader.py                       # pengambilan/pemuatan RAW (offline)
│   ├── preprocessing.py                     # langkah 1–15 data-spec §9
│   ├── quality.py                           (+) pemeriksaan V01–V18 + Gerbang 0/1
│   ├── history.py                           (+) pembacaan Lapisan 1 untuk inferensi (read-only)
│   ├── feature_engineering.py               # build_feature_frame (satu implementasi)
│   ├── estimators.py                        (+) pabrik model + Naive/SeasonalNaive + Pipeline linear
│   ├── splits.py                            (+) pembagian kronologis, origin, expanding-window CV
│   ├── train.py                             # CLI orkestrasi tahap offline
│   ├── evaluate.py                          # evaluasi rolling-origin rekursif + metrik
│   ├── forecasting.py                       # recursive_forecast (satu implementasi)
│   ├── artifacts.py                         (+) simpan/muat/validasi ModelBundle
│   ├── registry.py                          (+) menemukan seri yang valid untuk UI
│   ├── service.py                           (+) orkestrasi inferensi tanpa Gradio
│   └── presentation.py                      (+) format Rp/tanggal, tabel, grafik, teks peringatan
├── tests/                                   (+)
│   ├── unit/                                # T01–T16 (ml-spec §14), uji data & artefak
│   ├── integration/                         # alur service, setiap kondisi gagal F-13
│   └── fixtures/                            # deret sintetis, artefak mini, CSV kecil
├── app.py                                   # entrypoint Gradio (tipis)
├── requirements.txt                         # versi dipin
├── README.md
├── CHANGELOG.md                             (+) log perubahan model/data (AC-F14.4)
└── docs/                                    (+) ditempatkan di sini agar akar repo ringkas
    ├── project-overview.md
    ├── requirements.md
    ├── data-specification.md
    ├── data-sources.md
    ├── dataset-audit.md
    ├── eda-plan.md
    ├── eda-report.md
    ├── gate-0-readiness-report.md
    ├── pre-eda-readiness-report.md
    ├── ml-specification.md
    ├── architecture.md
    ├── ui-ux-specification.md
    ├── implementation-plan.md
    └── task-breakdown.md
```

Catatan:

- `project-overview.md` §14 menempatkan dokumen induk di akar repo dan menyebutnya rekomendasi awal. Memindahkannya ke `docs/` adalah **[USULAN]**; jika dipindah, referensi di `README.md` diperbarui (FR-DOC-005).
- Nama artefak memakai `series_id` lengkap (`{commodity_id}__{region_id}__{price_level}`), mis. `model_beras_medium__sumut__konsumen_eceran.joblib`. Nama pendek pada `project-overview.md` (`model_beras_medium.joblib`) bersifat ilustrasi; `series_id` dipilih agar identitas komoditas **dan** wilayah **dan** tingkat harga unik (FR-ART-003).
- `data/raw/*.csv`, `data/processed/`, `models/`, `logs/` tidak di-commit atau didistribusikan ulang secara publik karena lisensi tertulis sumber belum terkonfirmasi (`OA-06`, `data-spec` §12); `MANIFEST.csv`, mapping, dan `DECISIONS.md` tetap di-commit.

---

## 3. Tanggung Jawab Setiap Modul

Kolom **Dilarang** sama pentingnya dengan **Tanggung jawab**: itulah yang menjaga batas arsitektur.

### 3.1 Lapisan 0 — Fondasi

| Modul | Tanggung jawab | API publik utama | Dilarang |
|---|---|---|---|
| `config.py` | Memuat `data_spec_config.yaml`, `ml_config.yaml`, `app_config.yaml`; validasi skema dan rentang nilai; menyediakan objek konfigurasi *immutable*; menghitung `config_hash` untuk dicatat di metadata dan penguncian | `load_config() -> Config`, `Config.hash()` | Membaca data harga; menyimpan keadaan global yang dapat diubah |
| `errors.py` | Hierarki eksepsi bertipe dengan `code`, `user_message`, `hint`, `log_detail`; peta kode → pesan | `FoodPriceError` dan turunannya (Bagian 10) | Logika bisnis; memformat HTML |
| `schemas.py` | Dataclass *frozen* untuk objek yang melintasi modul: `ForecastSpec`, `ForecastResult`, `ModelBundle`, `PredictionResponse`, `ErrorInfo`, `Warning` | tipe data saja | Perilaku di luar validasi invarian sederhana |

### 3.2 Lapisan 1 — Inti murni (tanpa I/O berkas)

| Modul | Tanggung jawab | API publik utama | Dilarang |
|---|---|---|---|
| `feature_engineering.py` | **Satu-satunya** pembentuk fitur: `FEATURE_NAMES`, `build_feature_frame(price)`, `make_supervised(price, target_mode)` (menggabungkan fitur dan target, membuang baris tak layak sambil menghitung jumlahnya) | `build_feature_frame`, `make_supervised`, `FEATURE_NAMES`, `MAX_LOOKBACK` | Membaca berkas; mengetahui model/algoritma; melakukan penskalaan; menghitung statistik global |
| `forecasting.py` | **Satu-satunya** implementasi prediksi rekursif 7 hari; validasi kecukupan riwayat (ml-spec §6.3); pagar keluaran (§6.4); pengembalian `target_mode` ke Rupiah | `recursive_forecast(history, spec, horizon=7, *, cfg) -> ForecastResult` | Memuat artefak/konfigurasi dari berkas; mengetahui "hari ini" (staleness bukan urusan fungsi ini); mengubah `history` asli; mengakses harga setelah `T` |
| `estimators.py` | Pabrik estimator per algoritma dari konfigurasi; `Pipeline` Linear Regression (one-hot + scaler); `NaiveEstimator` dan `SeasonalNaive7Estimator` dengan antarmuka `predict(X)` yang sama | `make_estimator(name, params, seed)`, `NaiveEstimator`, `SeasonalNaive7Estimator` | Membaca data; menghitung metrik; early stopping/OOB (ml-spec K8) |
| `splits.py` | Menghitung ukuran blok (ml-spec §7.2), tanggal batas, daftar origin validasi/uji, lipatan expanding-window; memverifikasi Gerbang 2 | `make_split(index, cfg) -> SplitPlan`, `origins(plan, block)`, `expanding_folds(...)` | Mengacak; membaca target model; memakai metrik |
| `quality.py` | Pemeriksaan V01–V18, diagnosis pola celah (data-spec §7.1), pembuatan `quality_report`, penentuan `gate_status` | `run_checks(df, cfg) -> QualityReport`, `gate_status(report)` | Mengubah data (hanya melaporkan; perbaikan ada di `preprocessing`) |
| `preprocessing.py` | Fungsi murni berurutan langkah 2–13 data-spec §9: normalisasi, parse tanggal/harga, pemetaan, deduplikasi, nilai tidak valid, reindex kalender harian, imputasi `ffill` terbatas, segmentasi | `clean_raw(raw_df, mapping, cfg) -> (clean_df, step_log)` | Membaca/menulis berkas; interpolasi/`bfill`/mean global; normalisasi dari seluruh data |
| `evaluate.py` (inti) | Evaluasi rolling-origin yang memanggil `recursive_forecast` dengan `history.loc[:T]`; perhitungan MAE/RMSE/MAPE/ME per horizon, macro, pooled; skill vs naive; klasifikasi lebih baik/setara/lebih buruk; bootstrap blok | `rolling_origin_eval(price, spec, origins, cfg) -> pd.DataFrame (long)`, `compute_metrics(df, cfg)`, `classify_vs_naive(...)` | Menulis berkas dari fungsi inti; menyentuh uji akhir sebelum kunci (K7); menulis ulang logika rekursif |

### 3.3 Lapisan 2 — Infrastruktur I/O

| Modul | Bidang | Tanggung jawab | Dilarang |
|---|---|---|---|
| `data_loader.py` | Offline | Membaca berkas mentah (CSV/XLSX), menulis ke `data/raw/` apa adanya, memperbarui `MANIFEST.csv` (sha256, row_count, dll.), pengambilan otomatis hanya bila diizinkan (data-spec §2.2–2.3); mendeteksi format lebar/panjang dan menolak format tak dikenal | Mengubah isi berkas mentah; menimpa berkas lama; dipakai oleh `app.py`/`service.py` |
| `history.py` | Online | Membaca `prices_long_clean.csv` untuk satu `series_id`, menyusun `pd.Series` harian kontinu sampai `T` (tanggal valid terakhir), mengembalikan juga `unit`, `source_name`, `retrieved_at`; cache berbasis `(path, mtime)` | Menulis berkas; membersihkan atau memperbaiki data; memanggil `preprocessing` |
| `artifacts.py` | Dua bidang | `save_bundle` (offline; atomik + sidecar + verifikasi muat ulang); `load_bundle` (online; validasi metadata, sha256, versi pustaka); `validate_metadata` | Memuat dari jalur di luar `models/`; menerima nama berkas dari pengguna; melatih |
| `registry.py` | Online | Memindai `models/`, memvalidasi tiap artefak, dan menyusun daftar pilihan komoditas/wilayah yang **valid**; menyimpan alasan penolakan untuk log | Menampilkan seri tanpa artefak valid; membuat model |
| `presentation.py` | Online | Format Rupiah (`Rp 15.000/kg`), tanggal (`DD MMM YYYY`, bulan Indonesia), tabel 7 hari, grafik Matplotlib (OO API), teks panel info dan peringatan, pesan galat | Logika bisnis forecasting; membaca berkas; mengubah angka estimasi selain memformat |

### 3.4 Lapisan 3 — Orkestrasi

| Modul | Tanggung jawab | Dilarang |
|---|---|---|
| `service.py` | **Satu-satunya pintu inferensi** untuk UI: memvalidasi pilihan terhadap registry, memuat riwayat dan artefak (cache), memeriksa kecocokan dan staleness, memanggil `recursive_forecast`, mengumpulkan peringatan, mengubah semua eksepsi menjadi `ErrorInfo`, mengembalikan `PredictionResponse` (objek data murni, tanpa komponen Gradio) | Mengimpor `gradio`; memformat HTML; melatih; memanggil `preprocessing`/`data_loader` |
| tahap di `train.py` | Orkestrasi pipeline offline (Bagian 5.2): memanggil modul inti dan I/O sesuai urutan ml-spec §12, menegakkan Gerbang 2 dan 4 | Berisi logika fitur/rekursif/metrik sendiri |

### 3.5 Lapisan 4 — Entrypoint

| Modul | Tanggung jawab | Dilarang |
|---|---|---|
| `app.py` | Membangun UI Gradio (komponen, tata letak, event), memanggil `service.predict(...)`, meneruskan `PredictionResponse` ke `presentation`, mengatur *clear-on-error*, konfigurasi peluncuran | Logika rekursif, fitur, validasi artefak, pemuatan joblib langsung, pelatihan |
| `train.py` | CLI offline: `prepare`, `features`, `select`, `lock`, `final`, `all` (Bagian 5.2) | Dipanggil dari `app.py` |
| `evaluate.py` (CLI) | `python -m src.evaluate` membuat laporan dari hasil evaluasi tersimpan | Menjalankan uji akhir jika seleksi belum terkunci |

---

## 4. Aturan Dependensi Antarmodul

### 4.1 Graf dependensi yang diizinkan

```text
                       app.py
                          │
                          ▼
                    service.py ─────────────► presentation.py (hanya via app.py; lihat catatan)
                          │
      ┌───────────┬───────┼────────────┬──────────────┐
      ▼           ▼       ▼            ▼              ▼
  registry     history  artifacts   forecasting   config/errors/schemas
      │           │       │            │
      └───────────┴───────┴────────────┴──► feature_engineering ──► config/errors/schemas


 train.py ──► data_loader, preprocessing, quality, feature_engineering, splits,
              estimators, evaluate, forecasting, artifacts, config, errors, schemas

 evaluate.py ──► forecasting, feature_engineering, splits(types), config, errors, schemas
 forecasting.py ──► feature_engineering, errors, schemas, config
```

Catatan: `service.py` mengembalikan objek data; **`app.py`** yang memanggil `presentation` untuk merender. Dengan begitu `service` dapat diuji tanpa Gradio dan Matplotlib.

### 4.2 Aturan yang ditegakkan **[WAJIB]**

| ID | Aturan | Cara penegakan |
|---|---|---|
| DR-01 | `app.py`, `service.py`, `registry.py`, `history.py`, `presentation.py` **tidak boleh** mengimpor `train`, `evaluate`, `preprocessing`, `quality`, `data_loader`, `splits`, `estimators` | Uji impor otomatis (`tests/unit/test_import_boundaries.py`) menggunakan `ast`/`importlib` pada modul-modul tersebut |
| DR-02 | `train.py`, `evaluate.py`, `preprocessing.py` tidak boleh mengimpor `gradio`, `app`, `service`, `presentation` | idem |
| DR-03 | `feature_engineering.py` dan `forecasting.py` tidak melakukan I/O berkas dan tidak mengimpor `joblib`, `gradio`, `matplotlib` | idem + tinjauan kode |
| DR-04 | `forecasting.py` menerima `ForecastSpec` (estimator + metadata ringkas), **bukan** `ModelBundle` atau jalur berkas | Tanda tangan fungsi; uji tipe |
| DR-05 | Tidak ada impor melingkar; lapisan tidak boleh mengimpor lapisan di atasnya | `import-linter` **[SEBAIKNYA]** atau uji `ast` |
| DR-06 | Notebook **tidak** menjadi dependensi modul mana pun | Tidak ada impor dari `notebooks/` |

### 4.3 Antarmuka `ForecastSpec` (pemisah forecasting dari artefak)

Spesifikasi ML (§6.2) menulis `recursive_forecast(history, bundle: ModelBundle, ...)`. Agar evaluasi dapat memakai model **di memori** (tanpa menyimpan ke disk pada tiap origin/lipatan) dan agar `forecasting.py` tidak bergantung pada format artefak, fungsi menerima tipe yang lebih sempit:

```python
@dataclass(frozen=True)
class ForecastSpec:
    series_id: str
    estimator: Any                 # objek dengan predict(DataFrame) -> ndarray
    feature_names: tuple[str, ...]
    target_mode: str               # "level" | "diff_lag1"
    unit: str
    algorithm: str
    model_version: str
    train_price_min: float | None  # min harga AKTUAL (Rp/unit) pada label latih yang diamati, apa pun target_mode
    train_price_max: float | None  # max harga AKTUAL (Rp/unit) pada label latih yang diamati, apa pun target_mode

def recursive_forecast(history: pd.Series, spec: ForecastSpec, horizon: int = 7, *, cfg: Config) -> ForecastResult: ...
```

Pemanggil menginjeksi `Config` efektif. Dengan demikian forecasting tetap tanpa I/O konfigurasi, dan evaluasi serta aplikasi dapat memakai kebijakan konfigurasi yang sama.

`ModelBundle.to_spec()` menghasilkan `ForecastSpec` (memetakan `metadata["train_price_min"]` dan `metadata["train_price_max"]`). Ini hanya penyempitan tipe argumen; perilaku tetap sesuai ml-spec §6. Perubahan tanda tangan ini dicatat sebagai OA-01 (**disetujui**; diterapkan di ml-spec v0.2/v0.2.1 §6.2; status di Bagian 14 dan `data/DECISIONS.md`).

Ketentuan `train_price_min/max` (acuan: ml-spec v0.2.1 §6.2, §6.4, §11):

- Keduanya menyimpan **rentang harga aktual dalam Rupiah per unit** (`y(t)` berstatus `observed`) dari **label latih** estimator tersebut, **terlepas dari `target_mode`**. Pada `diff_lag1`, keduanya **bukan** min/max label selisih `y(t) − lag_1(t)`. Nama lama `train_target_min/max` tidak lagi dipakai karena ambigu terhadap label `diff_lag1`.
- Validasi rentang (`out_of_train_range`, `W-OUT-OF-RANGE`) dilakukan terhadap **harga hasil rekonstruksi** `ŷ(t)` pada setiap langkah (pada `diff_lag1`: `lag_1 + f̂(x)`), **bukan** terhadap keluaran mentah estimator berupa delta. Nilai tidak diubah dan tidak dipotong.
- Invarian: keduanya `None` atau keduanya ada dengan `0 < train_price_min ≤ train_price_max`. Nilai `None` berpasangan hanya sah pada spec yang tidak memiliki informasi rentang (mis. baseline naive atau *dummy* uji). **Artefak model hasil training wajib** menyimpan kedua nilai aktual yang positif dengan `min ≤ max`; `null`, tidak berpasangan, `≤ 0`, atau `min > max` ditolak saat validasi metadata (ml-spec §11, T12).

---

## 5. Alur Data dan Alur Training

### 5.1 Alur data end-to-end

```text
 Sumber ──► [data_loader] ──► data/raw/*.csv + MANIFEST.csv (datar; KK-04)      Lapisan 0 (immutable)
                                    │
                                    ▼
                           [preprocessing]  langkah 1–13
                                    │         (parse, mapping, dedup, invalid, reindex harian, ffill≤3, segmentasi)
                                    ▼
                              [quality]  V01–V18  ──► quality_report_<id>.json
                                    │                      │
                                    │                      └─► Gerbang 0/1: PASS? ──tidak──► STOP (exit 2)
                                    ▼
                    data/processed/prices_long_clean.csv                          Lapisan 1  ═══ K-A ═══► aplikasi
                                    │
                                    ▼
                [feature_engineering.build_feature_frame]
                                    │
                                    ▼
                    data/processed/features_<id>.csv                              Lapisan 2 (hanya untuk pelatihan)
                                    │
                         [splits]  tanggal batas ─► DECISIONS.md  (sebelum model apa pun)
                                    │
                 ┌──────────────────┼──────────────────────┐
                 ▼                  ▼                      ▼
             latih (≤train_end)  validasi              uji akhir (tertutup sampai kunci)
                 │                  │
                 └──► [estimators] fit ──► [evaluate] rolling-origin rekursif ──► tuning/seleksi
                                                                                      │
                                       reports/model_selection_<id>.json  ◄───────────┘  (KUNCI)
                                                                                      │
                          latih ulang (latih+val) ──► uji akhir SEKALI ──► metrics_test, beats_naive
                                                                                      │
                          latih ulang (kebijakan 7.5) ──► [artifacts.save_bundle]
                                                                                      ▼
                                                     models/model_<id>.joblib + .meta.json   ═══ K-B ═══► aplikasi
```

### 5.2 Orkestrasi training: tahap CLI dan gerbang

Satu titik masuk `python -m src.train` (NFR-REP-002) dengan sub-perintah yang memetakan langkah ml-spec §12:

| Sub-perintah | Langkah ml-spec | Keluaran | Gerbang yang ditegakkan |
|---|---|---|---|
| `prepare` | 0 (+ data-spec §9) | `prices_long_clean.csv`, `quality_report_<id>.json` | **Gerbang 0/1**: berhenti (exit 2) jika `gate_status = FAIL` atau ada pemeriksaan BLOCK |
| `features` | 1–2 | `features_<id>.csv`, tanggal batas split ditulis ke `DECISIONS.md` | **Gerbang 2**: ukuran blok memenuhi ml-spec §7.2; jika tidak, seri ditolak |
| `check` | 3 | menjalankan `pytest -m leakage` | **Gerbang 3**: seluruh tes T01–T16 relevan harus lulus; tanpa itu `select` menolak berjalan |
| `select` | 4–7 (baseline) | `baseline_validation.csv`, `model_validation.csv`, alarm validasi | Menghasilkan baseline awal sebelum ablasi/tuning; hanya validasi |
| `select-models` | 7 | `model_selection_<id>.json` (`locked: false`) | Terapkan K1–K6 memakai baseline, B*, tuning, dan CV yang cocok; hanya latih+validasi |
| `lock` | 8 | menandai `model_selection_<id>.json` dengan `locked: true`, `config_hash`, `data_spec_version`, hash komit | **Gerbang 4**: mengunci sebelum uji |
| `final` | 9–10 | metrik uji akhir semua kandidat, `models/model_<id>.joblib` + sidecar, verifikasi muat ulang | Menolak jalan jika seleksi belum terkunci **atau** `config_hash` berubah sejak kunci (ml-spec K7, K10) |
| `report` | 11 | `reports/evaluation_report.md`, grafik | — |
| `all` | 0–11 | menjalankan berurutan, **berhenti di `lock`** menunggu konfirmasi eksplisit pengembang (`--confirm-lock`) | semua di atas |

Setiap tahap menerima `RunContext` yang berisi konfigurasi, `seed`, `run_id`, logger, dan jalur keluaran. Setiap tahap bersifat **idempoten**: menjalankan ulang dengan masukan dan seed sama menghasilkan keluaran identik (AC-F02.1, AC-F04.3).

Pemisahan tanggung jawab di dalam `train.py`:

```text
train.py (orkestrasi, ± tipis)
  ├─ stage_prepare()   → data_loader, preprocessing, quality
  ├─ stage_features()  → feature_engineering, splits
  ├─ stage_select()    → estimators, evaluate (rekursif), splits (CV)
  ├─ stage_lock()      → menulis berkas kunci
  ├─ stage_final()     → estimators, evaluate, artifacts
  └─ stage_report()    → evaluate (agregasi), figures
```

### 5.3 Pemetaan keluaran offline ke konsumen

| Keluaran offline | Konsumen online | Dipakai untuk |
|---|---|---|
| `prices_long_clean.csv` | `history.py` | Riwayat harga, tanggal & harga terakhir, grafik |
| `model_<id>.joblib` | `artifacts.py` | Estimator, metadata, metrik |
| `model_<id>.meta.json` | `registry.py` | Daftar pilihan UI tanpa membuka pickle |
| `quality_report_<id>.json` | tidak dibaca aplikasi (**[USULAN]**) | Ringkasan kualitas yang relevan disalin ke metadata artefak saat `final` |
| `reports/*` | tidak dibaca aplikasi | Dokumentasi, ketertelusuran peninjau (A-03) |

---

## 6. Alur Prediksi (Inferensi)

### 6.1 Diagram urutan

```text
Pengguna        app.py             service.py        registry  history  artifacts  forecasting   presentation
   │ pilih+klik    │                    │                │         │         │          │             │
   ├──────────────►│ on_predict(c, w)   │                │         │         │          │             │
   │               ├───────────────────►│ predict(c, w)  │                                            │
   │               │                    ├─ resolve(c,w) ►│  → series_id valid?   (tidak → InvalidSelection)
   │               │                    ├────────────── load(series_id) ►│  → ada? cukup? (HistoryNotFound / Insufficient)
   │               │                    ├────────────────────────── get_bundle(series_id) ►│ → valid? cocok? (Artifact*)
   │               │                    ├─ cek kecocokan: metadata.series_id, unit, feature_names, data_end ≤ T
   │               │                    ├─ cek staleness (today − T): warn ≥7 hari, block >30 hari
   │               │                    ├────────────────────────────────────────► recursive_forecast(history, spec)
   │               │                    │                                         │  7× {fitur → predict → append}
   │               │                    │◄────────────────────────────────────────┤  ForecastResult / eksepsi
   │               │                    ├─ pagar: negatif → tolak; lonjakan → warning
   │               │                    ├─ kumpulkan Warning[], bangun PredictionResponse
   │               │◄───────────────────┤ PredictionOutcome (ok | refused(ErrorInfo))
   │               ├──────────────────────────────────────────────────────────────────────► render(table, figure, info)
   │◄──────────────┤ banner + ringkasan + tabel + grafik + info + peringatan
```

### 6.2 Langkah rinci dan penanggung jawab

| # | Langkah | Modul | Gagal → | Acuan |
|---|---|---|---|---|
| 1 | Tombol ditekan; nilai input dari dropdown | `app.py` | — | FR-APP-003 |
| 2 | Validasi pilihan **ulang di sisi Python** terhadap registry (bukan hanya dropdown); tolak nilai kosong/tak dikenal | `service` + `registry` | `InvalidSelectionError` (E-SEL-001/002) | FR-APP-004, AC-F08.4–08.5 |
| 3 | Petakan `(komoditas, wilayah)` → `series_id` dari registry (tidak pernah menyusun jalur dari input pengguna) | `registry` | — | NFR-SEC-002 |
| 4 | Muat riwayat Lapisan 1 untuk `series_id`; tentukan `T` (tanggal valid terakhir); potong di `T` | `history` | `HistoryNotFoundError` (E-DATA-001) | AC-F13.1 |
| 5 | Ambil `ModelBundle` dari cache (atau muat + validasi saat pertama) | `artifacts` | `ArtifactMissingError`, `ArtifactCorruptError`, `ArtifactMetadataError` (E-ART-*) | AC-F13.6, AC-F06.4 |
| 6 | Cek kecocokan artefak–pilihan–data: `metadata.series_id` = pilihan; `unit` sama dengan riwayat; `feature_names` = `FEATURE_NAMES` kode saat ini; `T` ≥ `metadata.data_end` | `service` | `ArtifactMismatchError` (E-ART-004/005) | AC-F13.5, FR-ART-005 |
| 7 | Cek kecukupan riwayat (≥ 30 hari, `y(T−29…T)` tanpa `NaN`) | `forecasting` (dipanggil `service`) | `InsufficientHistoryError` (E-DATA-002), `FeatureUnavailableError` (E-DATA-004) | AC-F07.6, AC-F13.2, AC-F13.4 |
| 8 | Cek staleness: `today (Asia/Jakarta) − T` | `service` (bukan `forecasting`) | `StaleDataError` bila > `max_staleness_days_block` (30); `Warning W-STALE` bila > `…_warn` (7) | AC-F13.3, data-spec §10 |
| 9 | `recursive_forecast(history.loc[:T], spec, cfg=cfg)` | `forecasting` | `FeatureUnavailableError`, `ForecastGuardError` | ml-spec §6 |
| 10 | Pagar keluaran: `ŷ ≤ 0` → tolak seluruh hasil; lonjakan harian > 50% → `W-JUMP`; harga hasil rekonstruksi di luar `[train_price_min, train_price_max]` → `W-OUT-OF-RANGE` | `forecasting` (flag) + `service` (keputusan) | `ForecastGuardError` (E-FOR-001) | FR-FOR-008, ml-spec §6.4 |
| 11 | Tambahkan peringatan dari metadata: `beats_naive = false` → `W-NOT-BEAT-NAIVE`; versi pustaka berbeda → `W-LIB-VERSION`; riwayat lebih baru dari data latih → `W-MODEL-OLDER-THAN-DATA` | `service` | — | OML-04, AC-F06.5, OD-09 |
| 12 | Susun `PredictionResponse` (ringkasan, 7 estimasi, histori jendela grafik, info model dari metadata, metrik per horizon, peringatan) | `service` | — | FR-APP-005–013 |
| 13 | Render tabel, grafik, panel info, banner peringatan | `presentation` via `app.py` | galat render → E-UNEXPECTED | F-10 – F-12 |

### 6.3 Perilaku rekursif di dalam `recursive_forecast`

Mengikuti ml-spec §6.1 tanpa deviasi:

```text
hist ← salinan history (indeks harian kontinu sampai T); dipotong ke MAX_LOOKBACK + 15 hari terakhir
untuk h = 1..7:
    t ← T + h
    tambah baris (t, NaN) ke hist
    x ← build_feature_frame(hist).iloc[-1][feature_names]      # fungsi yang sama dengan pelatihan
    jika x ada NaN → FeatureUnavailableError
    ŷ ← estimator.predict(x[None, :]); jika target_mode == "diff_lag1": ŷ ← x.lag_1 + ŷ
    hist[t] ← ŷ
kembalikan ForecastResult(dates, values, flags, ...)
```

Invarian yang dijaga struktur kode (bukan hanya disiplin):

- `history` masuk sebagai argumen **tanpa dimodifikasi**; salinan dibuat di awal (AC-F07.4).
- Fungsi tidak memiliki akses ke "hari ini" maupun ke harga setelah `T` (K6 ml-spec).
- Evaluasi memanggil **fungsi yang sama** dengan `history = price.loc[:T]` dan membandingkan hasilnya dengan aktual **di luar fungsi** (ml-spec §7.3, aturan 2).

---

## 7. Pemisahan Training dan Inference

### 7.1 Matriks pemisahan

| Aspek | Training (offline) | Inference (online) |
|---|---|---|
| Pemicu | Pengembang via CLI | Pengguna menekan tombol di Gradio |
| Entrypoint | `python -m src.train …` | `python app.py` |
| Membaca | `data/raw/`, `data/processed/*`, `config/*`, `data/*.csv|yaml` | `prices_long_clean.csv`, `models/*` (+ sidecar), `config/app_config.yaml` |
| Menulis | `data/raw` (append-only), `data/processed`, `models/`, `reports/`, `DECISIONS.md`, `CHANGELOG.md` | **Hanya `logs/app.log`** |
| Mengubah model | Ya (fit, tuning, seleksi) | **Tidak pernah**; `fit` tidak dipanggil di jalur ini |
| Modul yang dipakai | semua modul inti + `train`, `evaluate`, `preprocessing`, `quality`, `data_loader`, `splits`, `estimators`, `artifacts.save_bundle` | `service`, `registry`, `history`, `artifacts.load_bundle`, `forecasting`, `feature_engineering`, `presentation`, `config`, `errors`, `schemas` |
| Dependensi berat | scikit-learn (fit), pandas, numpy, pytest | scikit-learn (hanya `predict`), pandas, numpy, matplotlib, gradio, joblib |
| Gerbang | 0–4 | Validasi per permintaan (Bagian 6.2) |
| Kegagalan | Proses berhenti dengan kode keluar; tidak ada artefak setengah jadi | Pesan galat di UI; aplikasi tetap hidup |
| Waktu | Menit (NFR-PERF-004) | ≤ 5 detik per permintaan setelah artefak termuat (NFR-PERF-001) |

### 7.2 Mekanisme penegakan

1. **Batas impor** (DR-01–DR-03) diuji otomatis; pelanggaran menggagalkan CI/tes lokal.
2. **`app.py` tidak memiliki jalur menuju `estimator.fit`**: modul `estimators` (pabrik pelatihan) tidak diimpor di bidang online. Estimator hasil `joblib.load` hanya dipakai lewat `predict`.
3. **Pengecekan runtime defensif** **[USULAN]**: `load_bundle` membungkus estimator hasil muat dalam adaptor `FrozenEstimator` yang hanya mengekspos `predict` sehingga pemanggilan `fit` tidak mungkin dilakukan dari kode aplikasi.
4. **Data mentah tidak dikirim bersama aplikasi.** Paket yang dibutuhkan untuk menjalankan bidang online: `src/` (modul online), `app.py`, `config/app_config.yaml`, `models/`, `data/processed/prices_long_clean.csv`.
5. **Konsistensi lintas bidang** dijaga oleh metadata: `ml_spec_version`, `data_spec_version`, `feature_names`, `library_versions` dibandingkan saat memuat (Bagian 9.4).

### 7.3 Pembaruan data tanpa melatih ulang

Pengembang dapat memperbarui `prices_long_clean.csv` (jalankan `prepare` dengan data baru) tanpa melatih ulang; aplikasi akan memakai riwayat baru dengan model lama. Ini sah selama definisi data tidak berubah. Perilakunya:

- `T_riwayat > metadata.data_end` → **diperbolehkan** dengan `W-MODEL-OLDER-THAN-DATA` (model dilatih sampai tanggal X).
- `T_riwayat < metadata.data_end` → **ditolak** sebagai ketidakcocokan data–model (E-ART-005); riwayat lebih lama daripada yang dilihat model saat dilatih menandakan berkas salah.
- `data_spec_version` pada Lapisan 1 berbeda dari metadata → **ditolak** (definisi fitur/data mungkin berubah) **[USULAN]**.

---

## 8. Interaksi Gradio dengan Model

### 8.1 Prinsip

`app.py` adalah **lapisan presentasi tipis**. Ia tidak mengetahui scikit-learn, tidak memuat joblib, dan tidak menghitung fitur. Seluruh interaksi dengan model terjadi lewat `service.predict`, yang mengembalikan data murni.

### 8.2 Siklus hidup aplikasi

```text
 Startup (sekali)
   1. load_config()                        → gagal: proses berhenti dengan pesan konfigurasi
   2. setup_logging()
   3. registry.scan(models/)               → untuk tiap *.joblib:
        • baca sidecar .meta.json; cek sha256 berkas
        • load_bundle() + validate_metadata()          (fail-fast; hasil disimpan di ModelStore)
        • valid  → masuk registry;  tidak valid → dikecualikan + log WARN (alasan)
   4. history.check(prices_long_clean.csv) → ada & terbaca? (status disimpan untuk banner)
   5. bangun UI dengan pilihan dari registry
   6. launch()

 Per permintaan
   handler → service.predict → (cache hit model & riwayat) → recursive_forecast → render

 Shutdown
   tidak ada keadaan yang perlu dipersistenkan
```

**Fail-fast di startup** menjamin dropdown hanya berisi seri valid (AC-F08.1). Jika registry kosong, UI tetap muncul dengan banner "Tidak ada model yang tersedia" dan tombol prediksi dinonaktifkan; aplikasi tidak crash (NFR-REL-001).

### 8.3 Komponen UI dan sumber datanya

| Komponen Gradio | Sumber data | Perilaku |
|---|---|---|
| `Dropdown` komoditas | `registry.commodities()` | Hanya komoditas dengan artefak valid; nilai awal kosong/pertama sesuai kebijakan UI |
| `Dropdown` wilayah | `registry.regions(commodity)` | Muncul **hanya jika > 1 wilayah valid**; jika satu, ditampilkan sebagai `Markdown` informasi tetap, bukan opsi palsu (AC-F08.2, FR-APP-002). Diperbarui via `commodity.change` (AC-F08.3) |
| `Button` "Prediksi" | — | `click(on_predict, inputs=[komoditas, wilayah], outputs=[...])`; dinonaktifkan jika registry kosong |
| `Markdown` banner | `PredictionResponse.banner` | **Selalu di posisi paling atas panel hasil**, memuat peringatan estimasi + peringatan lain, terlihat tanpa scroll (AC-F12.2, AC-F12.3) |
| `Markdown` ringkasan | `history` + metadata | Komoditas, wilayah, tingkat harga, tanggal & harga terakhir + satuan (FR-APP-005) |
| `Dataframe` tabel 7 hari | `ForecastResult` | Kolom `Hari ke-`, `Tanggal`, `Estimasi harga`, `Satuan`; nilai diformat Rp dan diberi label "estimasi" (FR-APP-006–007). `interactive=False` |
| `Plot` grafik | `history[-N:]` + `ForecastResult` | Garis aktual vs estimasi dengan gaya garis berbeda (NFR-USA-006); judul, sumbu, legenda (FR-APP-009); `N` dari konfigurasi (60–90 hari) |
| `Markdown` info model | `bundle.metadata` | Algoritma, versi model, tanggal latih, sumber data, tanggal data terakhir & tanggal pengambilan (AC-F12.1, AC-F12.4) |
| `Dataframe` metrik per horizon (opsional) | `metadata.metrics_test` | MAE/MAPE h=1…7 berlabel "periode uji" + catatan "bukan jaminan" (F-15) |

### 8.4 Kontrak handler

```python
def on_predict(commodity: str | None, region: str | None) -> tuple[...]:
    outcome = service.predict(commodity, region)           # tidak pernah melempar eksepsi ke atas
    if outcome.ok:
        r = outcome.response
        return (render_banner(r), render_summary(r), render_table(r),
                render_figure(r), render_model_info(r), render_horizon_metrics(r))
    return cleared_outputs(banner=render_error(outcome.error))      # AC-F13.8, FR-ERR-008
```

Aturan handler **[WAJIB]**:

1. **Jumlah dan urutan output tetap.** Fungsi `cleared_outputs(banner)` mengembalikan tuple berstruktur sama dengan keluaran sukses: banner berisi galat, komponen lain dikosongkan (`None`/DataFrame kosong/`""`). Dengan begitu tidak ada prediksi lama yang tersisa ketika permintaan baru gagal.
2. **Handler membungkus seluruh isinya dalam `try/except Exception`** sebagai jaring terakhir (Bagian 10.4); pengecualian tak terduga tidak boleh tampil sebagai *stack trace* Gradio.
3. **Tidak ada keadaan di sisi server per sesi** (`gr.State` tidak dipakai untuk menyimpan hasil). Setiap klik menghitung ulang dari input → determinisme (NFR-REL-003).
4. **Validasi ulang di Python** walau dropdown membatasi pilihan: klien API Gradio dapat mengirim nilai apa pun (AC-F08.4).

### 8.5 Cache dan konkurensi

| Objek | Strategi | Alasan |
|---|---|---|
| `ModelBundle` | `ModelStore`: dict `series_id → bundle` dimuat saat startup/pertama dipakai; hanya-baca setelahnya | NFR-PERF-002; objek tidak dimutasi sehingga aman dibagi antar thread |
| Estimator | Setelah dimuat, `n_jobs` diset 1 untuk RF (`set_params`), karena prediksi satu baris berulang 7× lebih cepat tanpa overhead paralel dan menghindari oversubscription antar permintaan. Uji memastikan prediksi identik **[USULAN]** | NFR-PERF-001 |
| Riwayat | Cache `(path, mtime)`; berkas yang berubah otomatis dibaca ulang tanpa restart | Pembaruan data sederhana (Bagian 7.3) |
| "Hari ini" | Diambil lewat `Clock` yang dapat disuntik; zona `Asia/Jakarta` | Pengujian staleness deterministik |
| Antrean Gradio | `demo.queue(default_concurrency_limit=…)` kecil **[USULAN]**; satu laptop, tanpa GPU | NFR-POR-002 |

### 8.6 Grafik: menghindari kebocoran memori

Grafik dibuat dengan **Matplotlib OO API** (`matplotlib.figure.Figure()`), bukan `pyplot`, dan backend `Agg`. Objek `Figure` tidak terdaftar di keadaan global `pyplot`, sehingga tidak menumpuk saat dipakai lama dan aman pada multi-thread (AC-F11.4). Jika suatu saat `pyplot` dipakai, `plt.close(fig)` wajib dipanggil di blok `finally`.

### 8.7 Konfigurasi peluncuran

`demo.launch(server_name="127.0.0.1", share=False)` sebagai default **[USULAN]**: aplikasi bersifat lokal/demonstrasi dan tanpa autentikasi (OOS-006). Mengubah ke `0.0.0.0` atau `share=True` adalah keputusan sadar yang dicatat di `DECISIONS.md` karena membuka aplikasi tanpa autentikasi.

### 8.8 Format tampilan (diturunkan dari NFR-USA)

| Elemen | Format |
|---|---|
| Harga | `Rp 15.000/kg` (pemisah ribuan titik, tanpa desimal untuk Rp/kg) |
| Tanggal | `14 Mar 2026` (bulan Indonesia: Jan, Feb, Mar, Apr, Mei, Jun, Jul, Agu, Sep, Okt, Nov, Des) |
| Estimasi | Selalu berlabel "estimasi" di tabel, grafik, dan banner |
| Bahasa | Seluruh teks antarmuka berbahasa Indonesia, non-teknis (NFR-USA-001) |

---

## 9. Penyimpanan Model `.joblib`

### 9.1 Prinsip

Satu berkas per `series_id`. Berkas harus **mandiri**: dari satu artefak saja, peninjau dapat menelusuri sumber data, periode, versi model, dan metrik (NFR-ACC-001). Penyimpanan sengaja memakai **struktur dict berisi tipe standar** + objek scikit-learn, **bukan** instans kelas buatan sendiri, agar `joblib.load` tidak bergantung pada jalur modul `src.*` yang bisa berubah (menghindari artefak "yatim" setelah refactor).

### 9.2 Isi berkas `.joblib`

```python
payload = {
    "bundle_format_version": 1,
    "model": fitted_estimator_or_pipeline,   # RF/GB/LinearPipeline/Naive (Naive hanya untuk pengujian internal)
    "metadata": {...}                        # skema: data-spec §4.4 + ml-spec §11 (gabungan)
}
# joblib.dump(payload, tmp_path, compress=3)   # [USULAN] kompresi ringan
```

Metadata minimal (gabungan data-spec §4.4 dan ml-spec §11; AC-F06.3): `series_id`, `commodity_id`, `region_id`, `price_level`, `unit`, `source_name`, `source_retrieved_at`, `data_start`, `data_end`, `n_observed`, `pct_missing`, `n_imputed`, `imputation_rule`, `feature_names` (berurutan), `algorithm`, `hyperparameters`, `model_version`, `trained_at`, `split`, `target_mode`, `strategy`, `horizon`, `max_lookback_days`, `train_price_min/max` (harga aktual Rp/unit pada label latih; wajib positif, `min ≤ max` pada artefak model), `random_state`, `library_versions`, `selection`, `beats_naive`, `refit_scope`, `metrics_source`, `eval` (jumlah origin, rentang), `metrics_test` (MAE/RMSE/MAPE/ME per horizon + macro + pooled), `baseline_naive_metrics`, `data_spec_version`, `ml_spec_version`, `min_history_days`, `max_staleness_days`, `config_hash`.

### 9.3 Sidecar `model_<series_id>.meta.json`

| Isi | Tujuan |
|---|---|
| Subset metadata untuk daftar pilihan: `series_id`, `commodity_id`, `region_id`, `price_level`, `unit`, `model_version`, `algorithm`, `data_end`, `trained_at`, `beats_naive` | `registry` dapat menyusun UI **tanpa membuka pickle** |
| `joblib_sha256`, `joblib_size_bytes`, `bundle_format_version` | Mendeteksi berkas rusak/terpotong atau tidak sinkron dengan sidecar |

Sidecar bersifat turunan: sumber kebenaran tetap `metadata` di dalam `.joblib`. `load_bundle` membandingkan keduanya dan menolak jika berbeda. **Batas klaim:** `sha256` mendeteksi kerusakan/ketidaksinkronan yang tidak disengaja; ia **tidak** melindungi dari pihak yang punya akses tulis ke `models/` (mereka dapat mengubah sidecar juga). Batas kepercayaan keamanan adalah hak akses direktori `models/` dan aturan FR-ART-007 (hanya muat berkas buatan sendiri).

### 9.4 Siklus simpan dan muat

**Simpan (`save_bundle`, offline):**

```text
1. validate_metadata(metadata)                       → semua kunci wajib ada, tipe benar
2. joblib.dump(payload) ke models/.tmp_<id>.<pid>    (berkas sementara di direktori yang sama)
3. hitung sha256; tulis sidecar ke berkas sementara
4. os.replace(tmp, final) untuk .joblib lalu sidecar (atomik per berkas)
5. verifikasi pasca-simpan: muat ulang di PROSES BARU (subprocess), bandingkan prediksi
   7 hari pada riwayat uji dengan model sebelum disimpan → harus identik (AC-F06.2, T13)
6. gagal di langkah mana pun → hapus berkas sementara; artefak lama tidak tersentuh
7. catat entri di CHANGELOG.md (versi model, tanggal, alasan, ringkasan metrik)
```

**Muat (`load_bundle`, online):**

```text
1. jalur dibangun dari series_id TERVALIDASI + direktori models/ dari konfigurasi
   (tidak ada jalur/nama berkas dari input pengguna; cek resolve() masih di dalam models/)  — NFR-SEC-002/003
2. berkas ada? (tidak → ArtifactMissingError)
3. sha256 & ukuran sama dengan sidecar? (tidak → ArtifactCorruptError)
4. joblib.load; gagal/eksepsi → ArtifactCorruptError (detail ke log, bukan ke UI)
5. bundle_format_version didukung?
6. validate_metadata: kunci wajib lengkap; train_price_min/max ada, berpasangan, > 0, min <= max
   (tidak → ArtifactMetadataError, AC-F06.4; ml-spec §11, T12)
7. metadata.series_id == series_id diminta; feature_names = subset terurut dari katalog FEATURE_NAMES kode saat ini
   (ml-spec v0.2.1 §6.2/§11) (tidak → ArtifactMismatchError, AC-F13.5)
8. library_versions vs lingkungan: beda → Warning W-LIB-VERSION (kebijakan OD-09: peringatan)
9. bungkus estimator (FrozenEstimator), set n_jobs=1 bila berlaku → ModelBundle
```

### 9.5 Penamaan, versi, dan retensi

| Hal | Aturan |
|---|---|
| Nama | `model_{series_id}.joblib`, `series_id = {commodity_id}__{region_id}__{price_level}`; karakter hanya `[a-z0-9_]` |
| Versi model | Semver `vMAJOR.MINOR.PATCH`: MAJOR = perubahan daftar fitur/format artefak; MINOR = pelatihan ulang/data baru; PATCH = perbaikan metadata tanpa mengubah model. Disimpan di metadata dan `CHANGELOG.md` |
| Pengganti | Artefak baru menimpa yang lama secara atomik; artefak lama **[USULAN]** dipindah ke `models/archive/<id>__<versi>.joblib` untuk ketertelusuran. `registry` mengabaikan `archive/` |
| Ukuran | `n_estimators` dan `max_depth` dijaga wajar (NFR-PERF-003); ukuran dicatat di sidecar |
| Git | `.joblib` besar sebaiknya tidak di-commit biasa; gunakan Git LFS atau rilis artefak **[USULAN]** (OA-06) |

### 9.6 Sumber riwayat harga untuk inferensi (OD-10)

Rancangan **[USULAN]**: aplikasi membaca riwayat dari `prices_long_clean.csv` (bukan dari dalam artefak), karena (a) artefak mencatat metadata dan model, bukan data mentah penuh, (b) riwayat dapat diperbarui tanpa melatih ulang (Bagian 7.3). Konsekuensi yang ditangani: pemeriksaan `T` vs `metadata.data_end`, `unit`, dan `data_spec_version`. Alternatif (menyimpan 60–90 hari terakhir di artefak) lebih mandiri tetapi membuat data basi sampai model dilatih ulang; dicatat sebagai OA-02.

---

## 10. Penanganan Kesalahan

### 10.1 Prinsip

1. **Eksepsi bertipe, bukan string.** Setiap kondisi gagal F-13 memiliki kelas eksepsi dan kode stabil.
2. **Tiga tingkat keparahan:** `BLOCK` (tolak, tanpa angka), `WARN` (tampilkan hasil dengan peringatan menonjol), `INFO` (catatan biasa).
3. **Satu batas konversi:** hanya `service.predict` (dan handler `app.py` sebagai jaring terakhir) yang mengubah eksepsi menjadi pesan pengguna. Modul inti hanya melempar.
4. **Pesan pengguna ≠ detail teknis.** UI menerima `user_message` + `hint` non-teknis; jalur berkas, *stack trace*, dan nama kelas hanya masuk log (FR-ERR-007, NFR-USA-005).
5. **Gagal tertutup:** pada `BLOCK`, tabel, grafik, ringkasan, dan info dikosongkan (FR-ERR-006, FR-ERR-008).
6. **Aplikasi tetap hidup** setelah galat apa pun pada satu permintaan (NFR-REL-001).

### 10.2 Hierarki eksepsi

```text
FoodPriceError                                  (dasar; membawa code, user_message, hint, log_detail)
├── OfflineError                                (bidang offline; berakhir sebagai kode keluar proses)
│   ├── ConfigError                             exit 4
│   ├── DataValidationError  (V01–V18 BLOCK)    exit 2
│   ├── GateFailedError      (Gerbang 0/1/2)    exit 2
│   ├── LeakageTestFailedError (Gerbang 3)      exit 3
│   └── SelectionNotLockedError / LockViolationError (Gerbang 4)   exit 3
└── PredictionRefused                           (bidang online; menjadi pesan UI)
    ├── InvalidSelectionError                   E-SEL-001 tidak dipilih · E-SEL-002 tak didukung
    ├── HistoryNotFoundError                    E-DATA-001
    ├── InsufficientHistoryError                E-DATA-002
    ├── StaleDataError                          E-DATA-003
    ├── FeatureUnavailableError                 E-DATA-004
    ├── ArtifactMissingError                    E-ART-001
    ├── ArtifactCorruptError                    E-ART-002
    ├── ArtifactMetadataError                   E-ART-003
    ├── ArtifactMismatchError                   E-ART-004 (seri/fitur) · E-ART-005 (data–model)
    ├── ForecastGuardError                      E-FOR-001 (estimasi tak masuk akal)
    └── (di luar hierarki) Exception            → E-UNEXPECTED (jaring terakhir)
```

### 10.3 Tabel pemetaan kondisi → respons (bidang online)

| Kode | Kondisi | Keparahan | Pesan pengguna (contoh, bahasa non-teknis) | Log | Acuan |
|---|---|---|---|---|---|
| E-SEL-001 | Komoditas/wilayah belum dipilih | BLOCK | "Pilih komoditas terlebih dahulu, lalu tekan Prediksi." | INFO | AC-F08.5 |
| E-SEL-002 | Pilihan tidak ada di registry (mis. dikirim lewat API) | BLOCK | "Pilihan tidak dikenali. Pilih dari daftar yang tersedia." | WARN | AC-F08.4 |
| E-DATA-001 | Berkas riwayat tidak ditemukan/tak terbaca | BLOCK | "Data harga untuk pilihan ini tidak ditemukan. Hubungi pengelola aplikasi." | ERROR | AC-F13.1 |
| E-DATA-002 | Riwayat < 30 hari valid | BLOCK | "Data terlalu sedikit: dibutuhkan minimal 30 hari berurutan, tersedia N hari." | WARN | AC-F13.2 |
| E-DATA-003 | Data terakhir > 30 hari dari hari ini | BLOCK | "Data harga terakhir tertanggal 12 Okt 2026 sehingga terlalu lama untuk diprediksi. Data perlu diperbarui." | WARN | AC-F13.3 |
| W-STALE | Data terakhir 8–30 hari dari hari ini | WARN | Banner menonjol: "Data terakhir tertanggal … (N hari lalu). Estimasi berbasis data yang sudah usang." | INFO | AC-F13.3 |
| E-DATA-004 | `NaN` pada jendela fitur melebihi toleransi (0) | BLOCK | "Prediksi tidak dapat dibuat karena ada hari tanpa data harga dalam 30 hari terakhir (mis. 3–5 Des 2026)." | WARN | AC-F13.4 |
| E-ART-001 | Berkas `.joblib` tidak ada | BLOCK | "Model untuk pilihan ini belum tersedia." | ERROR | AC-F13.6 |
| E-ART-002 | Berkas rusak / sha256 tak cocok / gagal dimuat | BLOCK | "Model tidak dapat dimuat. Hubungi pengelola aplikasi." | ERROR (+ traceback) | AC-F13.6 |
| E-ART-003 | Metadata tak lengkap | BLOCK | "Informasi model tidak lengkap sehingga model tidak dipakai." | ERROR | AC-F06.4 |
| E-ART-004 | `series_id`/`feature_names`/`unit` tidak cocok | BLOCK | "Model tidak sesuai dengan komoditas/wilayah yang dipilih." | ERROR | AC-F13.5 |
| E-ART-005 | Riwayat berakhir sebelum `data_end` model, atau `data_spec_version` beda | BLOCK | "Data dan model tidak sinkron. Hubungi pengelola aplikasi." | ERROR | Bagian 7.3 |
| E-FOR-001 | Estimasi ≤ 0 | BLOCK | "Model menghasilkan nilai yang tidak masuk akal sehingga hasilnya tidak ditampilkan." | ERROR | FR-FOR-008 |
| W-JUMP | Lonjakan harian estimasi > 50% | WARN | "Ada perubahan harga harian yang sangat besar pada estimasi (hari ke-h). Tafsirkan dengan hati-hati." | INFO | ml-spec §6.4 |
| W-OUT-OF-RANGE | Estimasi (harga hasil rekonstruksi, Rp) di luar rentang harga aktual latih (`train_price_min/max`) | WARN | "Estimasi berada di luar rentang harga yang pernah dipelajari model." | INFO | ml-spec §6.4 |
| W-NOT-BEAT-NAIVE | `metadata.beats_naive = false` | WARN | "Pada pengujian, model ini tidak terbukti lebih baik daripada tebakan sederhana (harga hari ini = harga besok)." | INFO | OML-04, ml-spec §9.4 |
| W-LIB-VERSION | Versi pustaka berbeda dari saat pelatihan | WARN | Dicatat di panel info (kecil) | WARN | AC-F06.5, OD-09 |
| W-MODEL-OLDER-THAN-DATA | Riwayat lebih baru dari `data_end` model | INFO | "Model dilatih dengan data sampai … ; data terbaru dipakai sebagai masukan." | INFO | Bagian 7.3 |
| E-UNEXPECTED | Eksepsi lain | BLOCK | "Terjadi kesalahan tak terduga. Silakan coba lagi. Kode referensi: `a1b2c3`." | ERROR (+ traceback + kode referensi) | AC-F13.7 |

Setiap pesan BLOCK memuat **apa yang salah** dan **apa yang bisa dilakukan** (NFR-USA-005). Pesan ditempatkan di `errors.py` (satu tempat) sehingga seragam dan mudah diuji.

### 10.4 Lapisan penanganan di bidang online

```text
   [modul inti]   melempar PredictionRefused bertipe
        │
        ▼
   service.predict:   try ... except PredictionRefused as e → PredictionOutcome.refused(ErrorInfo.from(e))
                      except Exception as e →  incident_id = uuid4().hex[:6]
                                               log.exception(..., incident_id)       # traceback hanya ke log
                                               PredictionOutcome.refused(E-UNEXPECTED, incident_id)
        │
        ▼
   app.on_predict:    try: outcome = service.predict(...)
                      except Exception:   # jaring terakhir untuk bug di service/presentation
                          log.exception(...); return cleared_outputs(banner=E-UNEXPECTED)
        │
        ▼
   render:            galat saat render (presentation) ditangkap di on_predict → E-UNEXPECTED, output dibersihkan
```

Kasus khusus:

- **Warning tidak boleh menyembunyikan hasil,** tetapi harus **menonjol** (banner di atas hasil) dan ikut tercatat di `PredictionResponse.warnings`.
- **Gagal sebagian dilarang:** jika tabel berhasil dibuat tetapi grafik gagal, seluruh keluaran diperlakukan sebagai gagal render (E-UNEXPECTED) — tabel tidak ditampilkan sendirian agar konsistensi tabel–grafik (AC-F11.3) terjaga.
- **Startup:** artefak invalid dikecualikan dan dicatat, bukan menghentikan aplikasi; konfigurasi tidak valid menghentikan proses dengan pesan jelas di terminal.

### 10.5 Penanganan kesalahan di bidang offline

| Situasi | Respons | Kode keluar |
|---|---|---|
| Pemeriksaan V01–V09, V11 gagal (BLOCK) | Hentikan; tulis `quality_report` dengan `gate_status = FAIL` dan daftar pemeriksaan gagal; tidak ada `prices_long_clean.csv` baru | 2 |
| `parse` tanggal/harga gagal, nama tak terpetakan | Hentikan; tampilkan nama/baris contoh; tidak ada `NaT` yang dibuang diam-diam (data-spec §5.1, V04) | 2 |
| Gerbang 1 gagal untuk sebagian seri | Lanjutkan seri yang lolos; seri gagal dilaporkan; **pengembang wajib merevisi ruang lingkup** di `project-overview.md` | 0 (dengan peringatan menonjol) atau 2 bila tak ada seri lolos |
| Ukuran split tak memenuhi (Gerbang 2) | Seri ditolak sebagai kegagalan gerbang | 2 |
| Tes leakage gagal (Gerbang 3) | `select` menolak berjalan | 3 |
| Mencoba `final` tanpa kunci / `config_hash` berubah | Menolak; menjelaskan alasan | 3 |
| Konfigurasi tak valid (kunci hilang, nilai di luar rentang) | Hentikan sebelum pekerjaan apa pun | 4 |
| Alarm "terlalu bagus" (ml-spec §10.2) terdeteksi otomatis, mis. skill vs naive > 50% pada h=1 | **Peringatan keras** di log/laporan dan `final` meminta `--acknowledge-suspicious` sebelum menyimpan artefak | — |
| Galat tak terduga | Log lengkap, hentikan tahap; keluaran parsial dibersihkan; tidak ada artefak setengah jadi (penulisan atomik) | 1 |

### 10.6 Logging

| Hal | Aturan |
|---|---|
| Pustaka | `logging` standar; `RotatingFileHandler` ke `logs/app.log` (mis. 1 MB × 5) + konsol |
| Format | `waktu | level | modul | kode | series_id | incident_id | pesan` |
| Isi | Kode galat, `series_id`, rincian teknis, traceback untuk ERROR |
| Dilarang | Menulis data pribadi (tidak ada yang dikumpulkan; NFR-SEC-001), kredensial, atau menampilkan jalur berkas/traceback ke UI |
| Offline | Log per `run_id` juga disimpan di `reports/runs/<run_id>.log` **[USULAN]** untuk ketertelusuran |

---

## 11. Konfigurasi

Ambang tidak tersebar di kode (NFR-MNT-002). Tiga berkas, dimuat oleh `config.py` dan divalidasi saat startup:

| Berkas | Isi | Dipakai oleh |
|---|---|---|
| `data/data_spec_config.yaml` | Ambang data (data-spec §11): `ffill_limit_days`, `max_gap_days_before_segment`, gerbang, `inference.min_history_days`, `max_staleness_days_warn/block`, ambang lonjakan | offline; `service` (hanya bagian `inference` dan `outlier`) |
| `config/ml_config.yaml` | Seed, horizon, fitur, split, evaluasi, seleksi, grid model, pagar forecast (ml-spec §13) | offline; `forecasting` (pagar) |
| `config/app_config.yaml` **[USULAN]** | Jalur (`models_dir`, `history_path`, `log_dir`), jendela grafik (`plot_history_days: 90`), mode peluncuran, batas konkurensi, zona waktu, teks sumber & atribusi data | `app`, `service`, `registry`, `presentation` |

```yaml
# config/app_config.yaml  [USULAN]
paths:
  models_dir: models
  history_csv: data/processed/prices_long_clean.csv
  log_dir: logs
ui:
  language: id
  plot_history_days: 90
  show_horizon_metrics: true
  launch: {server_name: 127.0.0.1, server_port: 7860, share: false}
  queue: {default_concurrency_limit: 2}
runtime:
  timezone: Asia/Jakarta
  rf_predict_n_jobs: 1
attribution:
  source_text: "Data: Database Non Komoditas Kementerian Pertanian RI (Sumber tercantum: Badan Pangan Nasional — Panel Harga Pangan)"
```

`Config.hash()` menghitung hash dari ketiga berkas efektif; disimpan di metadata artefak dan berkas kunci seleksi (Bagian 5.2). Perubahan ambang **setelah** `lock` mengubah hash dan memblokir `final` (ml-spec K10).

---

## 12. Strategi Pengujian Arsitektur

Selain tes T01–T16 pada ml-spec §14, arsitektur menambahkan pengujian yang melindungi batas modul:

| ID | Uji | Tujuan | Acuan |
|---|---|---|---|
| TA-01 | **Batas impor** (DR-01 – DR-03): menganalisis AST modul online/offline | Memastikan pemisahan training–inference | AP-02, CON-009 |
| TA-02 | **Satu implementasi**: tes bahwa `evaluate.py` dan `service.py` sama-sama memanggil `forecasting.recursive_forecast` (patch/spy), dan tidak ada definisi fungsi rekursif lain | AP-01 | NFR-VAL-003 |
| TA-03 | **Kesetaraan evaluasi–aplikasi**: untuk origin `T` yang sama, `service.predict` (dengan jam disuntik) dan `rolling_origin_eval` menghasilkan 7 nilai identik | Bukti kesetaraan jalur | AC-F07.3 |
| TA-04 | **Tidak ada `fit` online**: monkeypatch `fit` agar melempar; seluruh alur `service.predict` harus lulus | Inference tidak melatih | FR-APP-012 |
| TA-05 | **Aplikasi hanya menulis log**: jalankan alur dalam direktori hanya-baca (kecuali `logs/`) | Pemisahan efek samping | AP-02 |
| TA-06 | **Setiap kondisi gagal F-13** (AC-F13.1–13.8) lewat `service` dengan fixture rusak: berkas hilang, data < 30 hari, data usang 8 dan 31 hari, `NaN` di jendela, artefak tak cocok, artefak hilang/rusak, eksepsi tak terduga | Penanganan kesalahan menyeluruh | NFR-TST-003 |
| TA-07 | **Clear-on-error** di `app.on_predict`: sukses → gagal → semua komponen kosong kecuali banner | AC-F13.8 | FR-ERR-008 |
| TA-08 | **Tidak ada kebocoran jalur/traceback** ke UI: periksa string pesan galat tidak memuat `/`, `\`, `Traceback`, `.py` | FR-ERR-007 | NFR-USA-005 |
| TA-09 | **Path traversal**: `series_id` berisi `../` atau jalur absolut ditolak di `registry`/`artifacts` | NFR-SEC-002/003 | — |
| TA-10 | **Keselarasan UI–metadata**: nilai di panel info sama persis dengan metadata artefak uji | AC-F12.4 | — |
| TA-11 | **Atomisitas simpan**: simulasi kegagalan di tengah `save_bundle`; artefak lama utuh, tidak ada berkas sementara tersisa | Bagian 9.4 | — |
| TA-12 | **Determinisme**: dua pemanggilan `service.predict` dengan input dan artefak sama → keluaran identik | NFR-REL-003 | — |
| TA-13 | **Kecepatan**: `service.predict` setelah cache hangat ≤ 5 detik pada fixture RF ukuran realistis (ambang dikonfirmasi setelah ukuran model diketahui) | NFR-PERF-001 | — |

Pengelompokan: `pytest -m leakage` (Gerbang 3), `-m unit`, `-m integration`, `-m architecture` (TA-01, TA-02, TA-05).

---

## 13. Kinerja, Logging, dan Operasional

| Aspek | Rancangan |
|---|---|
| Biaya per prediksi | 7 pemanggilan `build_feature_frame` pada jendela ≤ 45 hari + 7 `predict` satu baris; dominan oleh overhead pandas, bukan model. Pemotongan riwayat ke `MAX_LOOKBACK + 15` hari menjaga biaya konstan (T05) |
| Pemuatan model | Sekali di startup (fail-fast) → permintaan pertama tidak membayar latensi disk |
| Ukuran artefak | Dikendalikan lewat grid kecil (`n_estimators=300`, `max_depth` terbatas); ukuran dicatat di sidecar |
| Pelatihan | Grid RF 18 + GB 12 kombinasi × 3 seri, evaluasi rekursif per origin → menit; `n_jobs=-1` hanya saat pelatihan |
| Reproduksibilitas | `requirements.txt` dipin; `SEED=42`; `library_versions` di metadata; `config_hash` |
| Portabilitas | Jalur dibangun dengan `pathlib`; CPU saja; Windows/macOS/Linux (NFR-POR) |
| Menjalankan | `pip install -r requirements.txt` → `python -m src.train all` → `python app.py` |
| Pemeliharaan | Menambah komoditas/wilayah: tambah baris di `commodity_mapping.csv`/`region_mapping.csv` + data → `prepare` → `train` → artefak baru muncul otomatis di registry (NFR-MNT-005, DN-06) |
| Backup | Tidak ada keadaan pengguna; yang bernilai: `data/raw` + `MANIFEST.csv`, `DECISIONS.md`, `models/` + sidecar, `reports/` |

---

## 14. Keputusan Arsitektur Terbuka

Tambahan terhadap OD-01…OD-10 (requirements) dan OML-01…OML-08 (ml-spec v0.2.1). Nilai di kolom "Usulan awal" belum disepakati, kecuali yang ditandai **DISETUJUI / FINAL**.

| ID | Keputusan | Bergantung pada | Usulan awal |
|---|---|---|---|
| OA-01 | Mengubah tanda tangan `recursive_forecast` menjadi `ForecastSpec` (Bagian 4.3) dan memperbarui ml-spec §6.2 | Persetujuan; tidak mengubah perilaku | **DISETUJUI / FINAL** — diterapkan di ml-spec v0.2 dan dikoreksi di v0.2.1 (`train_price_min/max`); lihat `data/DECISIONS.md` §4 (setara KK-03) |
| OA-02 | Sumber riwayat inferensi: berkas `prices_long_clean.csv` (default) vs ringkasan di dalam artefak (ini juga menjawab OD-10) | Seberapa sering data diperbarui tanpa pelatihan ulang | Berkas data terproses + pemeriksaan sinkronisasi |
| OA-03 | Kebijakan `data_end` model vs riwayat (Bagian 7.3): izinkan riwayat lebih baru dengan peringatan | OML-03 (kebijakan artefak akhir) | Izinkan + `W-MODEL-OLDER-THAN-DATA` |
| OA-04 | Penambahan sidecar `.meta.json` dan `FrozenEstimator` | Kebutuhan registry tanpa unpickling | Pakai keduanya |
| OA-05 | Bagaimana peringatan `beats_naive = false` ditampilkan (banner vs panel info) | OML-04 | Banner (menonjol) + panel info |
| OA-06 | Apakah `data/` dan `models/` di-commit ke repositori | Lisensi/ketentuan data sumber, ukuran berkas | Manifest, mapping, DECISIONS di-commit; data & model tidak (Git LFS/rilis bila perlu) |
| OA-07 | Lokasi dokumen spesifikasi: akar repo (sesuai overview) atau `docs/` | Preferensi tim | `docs/` |
| OA-08 | Penguncian seleksi: berkas `locked` + `config_hash` saja, atau juga komit git wajib bersih | Apakah repo memakai git | Berkas + hash; komit bersih sebagai peringatan |
| OA-09 | Kebijakan staleness (7/30 hari) sebagai konfigurasi aplikasi (sama dengan OD-05) | Frekuensi pembaruan data aktual | Ikuti data-spec §11 |

**Keputusan pemodelan terkait yang berdampak pada arsitektur: OML-08** (acuan: ml-spec v0.2.1 §0 butir 2, §12 Langkah 0, §17; `data/DECISIONS.md` §4).

| ID | Keputusan | Status | Ketentuan |
|---|---|---|---|
| OML-08 | Perluasan otorisasi terbatas pemilik proyek (11 Des 2026, `SIAP EDA DENGAN PEMBATASAN`) ke preprocessing, training, dan evaluasi model secara lokal | **DISETUJUI PEMILIK PROYEK** (12 Des 2026) — persetujuan pengelolaan risiko untuk **eksperimen akademik lokal**, termasuk preprocessing, training, dan evaluasi model | Tidak mengubah status Gerbang 0 formal menjadi `PASS`: lisensi tertulis dan sinkronisasi Kementan–Bapanas tetap `NOT VERIFIED`, dan Gerbang 1 tetap wajib `PASS` pada Langkah 0. Tidak mengizinkan publikasi atau redistribusi dataset mentah (`data/raw/`), data hasil pengolahan (`data/processed/`), maupun artefak model (`models/`, `*.joblib`); semuanya tidak boleh masuk repositori publik (selaras OA-06). Atribusi sumber wajib; tidak ada klaim sinkronisasi/kesetaraan Kementan–Bapanas |

---

## 15. Ketertelusuran terhadap Dokumen Lain

| Bagian dokumen ini | Mendukung / bersumber dari |
|---|---|
| 1 Arsitektur keseluruhan | project-overview §7.1–7.3; AP-01 ← FR-FEA-005, AC-F07.3, NFR-VAL-003; AP-02 ← FR-MOD-006, CON-009 |
| 2 Struktur direktori | project-overview §14; data-spec §11; NFR-MNT-001 |
| 3 Tanggung jawab modul | NFR-MNT-001, NFR-MNT-003; FR-DAT/PRE/FEA/MOD/EVA/ART/FOR/APP/ERR |
| 4 Aturan dependensi | FR-MOD-006, FR-APP-012, NFR-SEC-002–003 |
| 5 Alur data & training | data-spec §4, §9, §13; ml-spec §7, §12 |
| 6 Alur prediksi | ml-spec §6; data-spec §10; AC-F07.1–07.6, F-08 – F-13 |
| 7 Pemisahan training–inference | project-overview §7.3; CON-009; FR-MOD-006 |
| 8 Gradio ↔ model | F-08 – F-12, F-15; FR-APP-001–013; NFR-USA, NFR-PERF |
| 9 Penyimpanan `.joblib` | F-06; FR-ART-001–007; AC-F06.1–06.5; ml-spec §11; NFR-SEC-003 |
| 10 Penanganan kesalahan | F-13; FR-ERR-001–008; AC-F13.1–13.8; NFR-REL, NFR-USA-005 |
| 11 Konfigurasi | NFR-MNT-002; data-spec §11; ml-spec §13 |
| 12 Pengujian | NFR-TST-001–003; ml-spec §14 |

Pemeriksaan cakupan: setiap **fitur F-01 s.d. F-15** memiliki modul penanggung jawab —
F-01 `data_loader`+`quality` · F-02 `preprocessing` · F-03 `feature_engineering` · F-04 `estimators`+`train` · F-05 `evaluate`+`splits` · F-06 `artifacts` · F-07 `forecasting` · F-08 `registry`+`app` · F-09 `service`+`history` · F-10/F-11 `presentation` · F-12 `presentation`+`artifacts` (metadata) · F-13 `errors`+`service`+`app` · F-14 dokumen + `CHANGELOG.md`/`DECISIONS.md` · F-15 `presentation` (metrik dari metadata).

---

## 16. Riwayat Revisi

| Versi | Tanggal | Perubahan |
|---|---|---|
| 0.1 | 2026-12-11 | Draf awal berdasarkan `project-overview.md`, `requirements.md`, `data-specification.md` v0.1, dan `ml-specification.md` v0.1. Seluruh butir [USULAN] dan OA-xx menunggu konfirmasi dan validasi terhadap data aktual |
| 0.2 | 2026-12-11 | Rekonsiliasi struktur direktori aktual (`data/raw/`, `data/reports/eda/{figures,metrics}/`, `scripts/`, daftar `docs/`), diagram sumber eksternal, atribusi portal Kementan/Bapanas, serta kebijakan `OA-06` |
