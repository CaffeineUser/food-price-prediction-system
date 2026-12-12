# Project Documentation Reconciliation & Pre-EDA Readiness Report

> **Proyek:** Food Price Prediction System  
> **Tanggal pemeriksaan:** 2026-12-11  
> **Status akhir:** `BELUM SIAP EDA` (secara substansi data Sumber A memadai, namun prasyarat tata kelola Gerbang 0 & rekonsiliasi belum terpenuhi)

---

## 1. Hasil Pemeriksaan Setiap Dokumentasi

| Dokumen | Status Saat Ini | Ringkasan Hasil Pemeriksaan |
|---|---|---|
| [`docs/project-overview.md`](project-overview.md) | Rancangan awal (pra-dataset) | Tujuan, horizon 7 hari, algoritma (LR, RF, GB, naive), fitur, metrik, dan pemisahan training–inference konsisten secara metodologis. Namun bagian sumber data (§5), wilayah (§4.2), varian cabai (§4.1), struktur direktori (§14), dan catatan akhir (baris 539–556) masih mengasumsikan Bapanas langsung, `data.go.id`, serta wilayah belum dipilih. |
| [`docs/requirements.md`](requirements.md) | Draf awal | Kebutuhan fungsional (`FR-*`), non-fungsional (`NFR-*`), `F-01`–`F-15`, dan matriks ketertelusuran konsisten. Masih merujuk Bapanas & Satu Data Indonesia (`A-04`, `FR-DAT-010`, `ASM-005`), menyebut `CON-014` seolah audit belum dilakukan, serta seluruh `OD-01`–`OD-10` masih berstatus *Belum ditetapkan*. |
| [`docs/data-specification.md`](data-specification.md) | Draf v0.1 (belum divalidasi ke data aktual) | Kontrak Lapisan 0–2, aturan anti-leakage (`ffill` maks 3 hari, tanpa interpolasi), serta V01–V18 & Gerbang 0–1 konsisten. Namun kontrak lokasi/nama berkas raw (§2.3), format raw (§4.1), `MANIFEST.csv` (§2.4), dan pemeriksaan V18 (`data.go.id`) belum sesuai kondisi aktual repositori, serta seluruh checklist Gerbang 0–1 (§13) masih kosong. |
| [`docs/data-sources.md`](data-sources.md) | Aktual (`2026-12-11`) | Konsisten dengan [`scripts/fetch_datasets.py`](../scripts/fetch_datasets.py) dan berkas `data/raw/*.csv`. Mendokumentasikan 5 sumber (Kementan mirror Bapanas, Bapanas langsung, PIHPS BI, SiHarapanku Sumut, Satu Data Indonesia) dan kebijakan pemisahan sumber. Belum mencatat pemeriksaan `robots.txt`/ketentuan lisensi (`NFR-SEC-005`) maupun `MANIFEST.csv`. |
| [`docs/dataset-audit.md`](dataset-audit.md) & [`data/reports/dataset-audit.csv`](../data/reports/dataset-audit.csv) | Aktual (`2026-12-11`) | Angka metrik deskriptif, jumlah baris, rentang tanggal, duplikasi, dan missing rows sesuai dengan berkas aktual `data/raw/*.csv`. Namun menyimpulkan status `SIAP` dan `LAYAK DENGAN CATATAN` untuk seluruh 7 berkas tanpa menyelesaikan V01, V04, V13, V14, maupun evaluasi Gerbang 1 (`≤ 15%` hilang kalender gagal pada PIHPS BI). |
| [`docs/ml-specification.md`](ml-specification.md) | Draf v0.1 | Formulasi matematis, `FEATURE_NAMES`, `build_feature_frame`, `recursive_forecast`, split kronologis, metrik, dan T01–T16 konsisten. Terdapat ketidaksinkronan tanda tangan `recursive_forecast` dengan `architecture.md` (`ModelBundle` vs `ForecastSpec`), serta kekhawatiran data pendek (< 24 bulan / 365 hari) pada E2/§7.2 yang lebih longgar pada data aktual (35,3 bulan). |
| [`docs/architecture.md`](architecture.md) | Draf v0.1 | Pemisahan bidang offline/online, kontrak K-A/K-B, aturan dependensi `DR-01`–`DR-06`, dan hierarki error konsisten. Masih mencantumkan struktur `data/raw/bapanas/`, atribusi Bapanas langsung di `app_config.yaml`, daftar `docs/` yang belum lengkap, dan belum mencantumkan `scripts/` serta `data/reports/`. |
| [`docs/ui-ux-specification.md`](ui-ux-specification.md) | Draf v0.1 | Konsisten dengan `requirements.md` dan `architecture.md`. Contoh wireframe/teks masih memakai `"Nasional"`, `"01 Jan 2025 – 10 Des 2026"`, dan atribusi Bapanas langsung; parameter Gradio masih menunggu pin versi. |
| [`docs/implementation-plan.md`](implementation-plan.md) | Draf v0.1 | Menulis `"Belum ada tahap yang dikerjakan"`, padahal akuisisi & audit awal (`scripts/`) sudah dilakukan di luar urutan `T0 → T1 → T3`. Prasyarat `T0` dan sebagian `T1` (`MANIFEST.csv`, mapping CSV, `DECISIONS.md`) belum dibuat. |
| [`docs/task-breakdown.md`](task-breakdown.md) | Draf v0.1 | Seluruh checklist kosong padahal `T1.1`, `T1.3`, `T1.4`, `T1.6` sudah berjalan secara ad-hoc; mengacu ke `data/raw/bapanas/*`; memiliki tumpang-tindih kecil penugasan `render_summary` antara `T8.2` dan `T8.4`. |
| [`docs/eda-plan.md`](eda-plan.md) | **Baru dibuat** (v0.1) | Memuat tujuan, variabel, metode analisis, visualisasi (`VIZ-01`–`VIZ-07`), keluaran, aturan perlindungan raw data, dan prasyarat Gerbang 0 sebelum eksekusi EDA. |

---

## 2. Daftar Inkonsistensi dan Perbaikannya

1. **Sumber data utama & pendukung (`project-overview.md`, `requirements.md`, `data-specification.md`, `architecture.md` vs `data-sources.md`):**
   - *Inkonsistensi:* Dokumen awal merencanakan Bapanas (`panelharga.badanpangan.go.id`) sebagai sumber utama dan `data.go.id` sebagai cross-check (V18). Faktanya Bapanas terhalang reCAPTCHA/API key/login dan `data.go.id` gagal (`404` / non-harian); data yang diperoleh adalah **Panel Harga Pangan Harian Kementan (mirror Bapanas)** sebagai kandidat utama dan **PIHPS Bank Indonesia** sebagai pembanding.
   - *Perbaikan yang disarankan (setelah konfirmasi `OD-01`):* Perbarui daftar sumber dan teks atribusi (`app_config.yaml` di `architecture.md`, `A-04`/`FR-DAT-010` di `requirements.md`, §2.1 & V18 di `data-specification.md`) agar menyebut Kementan (sumber data Bapanas) dan PIHPS BI.

2. **Wilayah & nomenklatur komoditas (`project-overview.md`, `requirements.md`, `ui-ux-specification.md` vs `data-sources.md`):**
   - *Inkonsistensi:* Dokumen perencanaan masih menyebut wilayah belum dipilih (Nasional vs provinsi) dan `"Cabai merah"`, sedangkan data aktual terkumpul untuk **Sumatera Utara** dan varian **`Cabai Merah Keriting`**.
   - *Perbaikan yang disarankan:* Sahkan `OD-02`, `OD-03`, `OD-04` di `data/DECISIONS.md` (tidak diubah di dokumen sebelum disetujui manusia), lalu perbarui contoh/cakupan di `project-overview.md`, `requirements.md`, dan `ui-ux-specification.md`.

3. **Lokasi, penamaan, dan struktur Lapisan 0 `data/raw/` (`data-specification.md` §2.3, §4.1 & `architecture.md` §2 vs repositori aktual):**
   - *Inkonsistensi:* Spesifikasi mengharuskan `data/raw/<sumber>/{sumber}__{komoditas_slug}__{wilayah_slug}__{tgl_awal}_{tgl_akhir}__ambil-{YYYYMMDD}.{ext}` berisi format mentah asli, sedangkan `fetch_datasets.py` menulis langsung ke `data/raw/*.csv` dalam skema 11 kolom yang sudah mem-parse `tanggal` dan `harga_rp_kg` (dengan tetap menyimpan `tanggal_raw` dan `harga_raw`).
   - *Perbaikan yang disarankan:* Putuskan apakah berkas `data/raw/*.csv` dipertahankan dengan struktur saat ini atau dipindah/didaftarkan ulang sesuai konvensi §2.3, lalu selaraskan kontrak `preprocessing.py` (mem-parse ulang `tanggal_raw` & `harga_raw` sekaligus memverifikasi konsistensinya terhadap `tanggal` & `harga_rp_kg`) serta perbarui pohon direktori di `architecture.md` §2 (tambahkan `scripts/`, `data/reports/`, dan daftar lengkap `docs/`).

4. **Berkas tata kelola Gerbang 0 belum ada (`data-specification.md` §2.4, §3.1, §11):**
   - *Inkonsistensi:* `data/raw/MANIFEST.csv`, `data/commodity_mapping.csv`, `data/region_mapping.csv`, `data/DECISIONS.md`, dan `data/data_spec_config.yaml` wajib ada sebelum Gerbang 0/1, tetapi belum tersedia.
   - *Perbaikan:* Buat berkas-berkas tersebut pada fase fondasi/Gerbang 0 sebelum EDA & preprocessing.

5. **Kelayakan PIHPS BI & kriteria Gerbang 1 (`dataset-audit.md` vs `data-specification.md` §8.4):**
   - *Inkonsistensi:* `dataset-audit.md` memberi status `LAYAK DENGAN CATATAN` pada ke-4 berkas PIHPS BI, padahal kelengkapan kalendernya hanya `71,32%` (missing `28,68%` > batas maksimum `15%` Gerbang 1) dan `Beras Kualitas Medium II` memiliki harga konstan 35 hari berturut-turut (melebihi ambang peringatan V13 `≥ 30` hari). Selain itu `dataset-audit.md` menyebut "target ideal 36 bulan" yang tidak tercantum di `project-overview.md` maupun `data-specification.md` (target resmi: `≥ 12 bulan` / `365 hari`).
   - *Perbaikan:* Pertahankan temuan audit apa adanya; tambahkan catatan klarifikasi di `DECISIONS.md` / revisi `dataset-audit.md` bahwa PIHPS BI **tidak memenuhi Gerbang 1 untuk pemodelan 7 hari kalender** dan hanya dipakai sebagai referensi silang terpisah.

6. **Ambang lonjakan & definisi outlier (`audit_dataset.py` vs `data-specification.md` §7.3, §11 & `ml-specification.md` §13):**
   - *Inkonsistensi:* [`scripts/audit_dataset.py`](../scripts/audit_dataset.py) memakai ambang lonjakan `> 35%` pada baris `valid` non-NaN (mengabaikan celah hari kalender) dan batas statis `PLAUSIBLE_BOUNDS_IDR`, sedangkan `data_spec_config.yaml` & `ml_config.yaml` memakai `0.50` (`50%`) pada deret kalender penuh dan `[20%, 500%]` median.
   - *Perbaikan:* Terapkan ambang resmi dari `Config` (`0.50` untuk `V12`/pagar forecast) pada `src/quality.py` dan gunakan ambang `35%` di audit awal hanya sebagai temuan historis.

7. **Tanda tangan `recursive_forecast` (`ml-specification.md` §6.2 vs `architecture.md` §4.3 `OA-01`):**
   - *Inkonsistensi:* `ml-specification.md` memakai `bundle: ModelBundle`, sedangkan `architecture.md` memakai `spec: ForecastSpec`.
   - *Perbaikan:* Setujui `KK-03` (`OA-01`) dan perbarui `ml-specification.md` ke v0.2 saat implementasi inti dimulai.

8. **Asumsi panjang data & cakupan tes UI (`ml-specification.md` §4.5/§7.2, `implementation-plan.md`, `task-breakdown.md`, `ui-ux-specification.md`):**
   - *Inkonsistensi:* Dokumen ML/implementasi masih mengantisipasi data pendek (`365 hari` / `< 24 bulan`) pada `E2` dan `KK-05`, sedangkan data Kementan aktual adalah `1.075 hari kalender (~35,3 bulan)`. Selain itu `T8.9` / `implementation-plan.md` §12 menulis `UX-AC-01 – UX-AC-38`, melewatkan `UX-AC-39`–`UX-AC-40`, dan `T8.2`/`T8.4` sama-sama menyebut `render_summary`.
   - *Perbaikan:* Catat kecukupan data aktual (~3 tahun) saat meninjau `OML-05` & `KK-05`, serta rapikan cakupan `UX-AC-39`–`UX-AC-40` dan pembagian `render_summary` di `task-breakdown.md`.

---

## 3. Hasil Verifikasi Dataset (Inspeksi Langsung vs Spesifikasi)

Verifikasi langsung dilakukan terhadap 7 berkas di `data/raw/`:

| Aspek Pemeriksaan | Sumber A — Kementan/Bapanas (Kandidat Utama) | Sumber B — PIHPS BI (Pembanding) | Status Verifikasi |
|---|---|---|---|
| **Sumber & identitas instansi** | `Panel Harga Pangan Harian Kementan (sumber Bapanas)`, `url_sumber` & `tanggal_unduh = 2026-12-11` ada di setiap baris CSV. | `PIHPS Nasional Bank Indonesia`, `url_sumber` & `tanggal_unduh = 2026-12-11` ada di setiap baris CSV. | **PARSIAL / BELUM PASS** (`MANIFEST.csv` + `sha256` untuk **V01** & cek `robots.txt`/lisensi belum ada) |
| **Wilayah** | Seragam `Sumatera Utara` di 3 berkas. | Seragam `Sumatera Utara` di 4 berkas. | **PARSIAL** (`region_mapping.csv` & pengesahan `OD-02` belum ada — **V04** belum lulus) |
| **Ketiga komoditas** | `Beras Medium`, `Cabai Merah Keriting`, `Telur Ayam Ras`. | `Beras Kualitas Medium I`, `Beras Kualitas Medium II`, `Cabai Merah Keriting`, `Telur Ayam Ras Segar`. | **PARSIAL** (`commodity_mapping.csv` & pengesahan `OD-04` belum ada — **V04** belum lulus) |
| **Tingkat harga konsumen** | Seragam `Konsumen` di 3 berkas. | Seragam `Konsumen (Pasar Tradisional)` di 4 berkas. | **PASS** (konsisten per sumber; terpisah antar sumber) |
| **Konsistensi satuan** | Seragam `Rp/kg`; rentang nilai wajar (Beras `13.350–15.228`, Cabai `22.046–84.263`, Telur `26.311–32.437`). | Seragam `Rp/kg`; rentang nilai wajar (Med I `12.050–15.800`, Med II `12.150–16.000`, Cabai `18.450–135.600`, Telur `28.350–45.050`). | **PASS** |
| **Format & frekuensi tanggal** | `tanggal` ISO `YYYY-MM-DD` (0 invalid); `tanggal_raw` `DD-MM-YYYY`; frekuensi **harian 7 hari/minggu**. | `tanggal` ISO `YYYY-MM-DD` (0 invalid); `tanggal_raw` `DD/MM/YYYY`; frekuensi **hari kerja saja (Senin–Jumat)**. | **PASS** (Sumber A sesuai target harian; Sumber B tidak memenuhi target kalender 7 hari/minggu) |
| **Missing values & duplikasi** | 0 duplikat baris & tanggal; 0 harga `≤ 0`; 1 baris `harga_raw = '-'` (`2025-01-01`) + 3 tanggal tidak terbit (`2024-12-25`, `2024-12-26`, `2026-01-01`) = **4 hari hilang (0,37%)**, celah maks **2 hari**. | 0 duplikat baris & tanggal; 0 harga `≤ 0`; 3 baris `'-'` (`2023-12-25`, `2023-12-26`, `2026-12-11`) + 410 hari non-kerja = **413 hari kalender hilang (28,68%)**. | **PASS untuk Sumber A** / **GAGAL Gerbang 1 untuk Sumber B** (`28,68% > 15%`) |
| **Rentang & kelengkapan periode** | `2024-01-01` s.d. `2026-12-10` (**1.075 hari kalender / ~35,3 bulan**, `1.071` obs valid, `99,63%` lengkap). | `2023-01-02` s.d. `2026-12-11` (valid terakhir `2026-12-10`; **1.440 hari / ~47,3 bulan**, `1.027` obs valid, `71,32%` kalender). | **PASS untuk Sumber A** (≫ 365 hari) |
| **Kesesuaian struktur kolom & V12–V14 / cek manual** | 11 kolom long CSV seragam; belum memakai folder `data/raw/<sumber>/` & konvensi nama §2.3. Cek langsung: Sumber A maks streak harga konstan = 2 hari, lonjakan `> 50%` = 0. | 11 kolom long CSV seragam. Cek langsung: Sumber B `Beras Kualitas Medium II` memiliki harga konstan **35 hari** (≥ 30 hari, V13 WARN); lonjakan `> 35%` = 3 (Cabai), `> 50%` = 0. | **TIDAK SESUAI KONVENSI §2.3**; **V14 (breakpoint)** & **cek manual 20 titik (§8.2)** **BELUM DILAKUKAN** |

---

## 4. Dokumentasi yang Perlu Diperbarui

Setelah konfirmasi keputusan terbuka oleh pemilik proyek:

1. [`docs/project-overview.md`](project-overview.md) — perbarui §4.1 (varian `Cabai Merah Keriting`), §4.2 (Sumatera Utara, Konsumen Rp/kg), §5 (sumber aktual Kementan/Bapanas & PIHPS BI), §14 (struktur aktual + `docs/` + `scripts/`), dan status catatan akhir.
2. [`docs/requirements.md`](requirements.md) — perbarui `A-04`, `FR-DAT-010`, `CON-001`, `CON-014`, `ASM-005`, konfirmasi status `OD-01`–`OD-04`, dan serap `OML-01`–`OML-07` ke §9.
3. [`docs/data-specification.md`](data-specification.md) — selaraskan §2.1–§2.4, §3.1–§3.2, §4.1 (struktur raw 11 kolom aktual / lokasi berkas), §8.1 (`V18` pakai PIHPS BI), dan lengkapi checklist Gerbang 0 (§13) setelah berkas manifest & mapping dibuat.
4. [`docs/data-sources.md`](data-sources.md) — tambahkan hasil pemeriksaan `robots.txt` / ketentuan penggunaan dan teks atribusi resmi (`NFR-SEC-005`), serta tautan ke `MANIFEST.csv`.
5. [`docs/dataset-audit.md`](dataset-audit.md) — tambahkan catatan eksplisit status **TIDAK LULUS Gerbang 1 (7 hari kalender)** untuk PIHPS BI (`28,68% > 15%`, plus streak konstan 35 hari pada Medium II), hasil cek V13/V14/V12 (50%), dan klarifikasi bahwa syarat proyek adalah `≥ 12 bulan` (bukan 36 bulan).
6. [`docs/ml-specification.md`](ml-specification.md) — sinkronkan `ForecastSpec` (§6.2 → v0.2 sesuai `OA-01`) dan sesuaikan catatan data pendek (~35,3 bulan tersedia).
7. [`docs/architecture.md`](architecture.md) — perbarui diagram §1.2, struktur direktori §2 (`data/raw/`, `scripts/`, `data/reports/`, daftar lengkap `docs/`), dan `attribution.source_text` di §11.
8. [`docs/ui-ux-specification.md`](ui-ux-specification.md) — sesuaikan contoh wireframe/data (Sumatera Utara, `01 Jan 2024 – 10 Des 2026`, atribusi Kementan/Bapanas) setelah `OD-02` dikonfirmasi.
9. [`docs/implementation-plan.md`](implementation-plan.md) & [`docs/task-breakdown.md`](task-breakdown.md) — sinkronkan status aktual (akuisisi & audit awal sudah berjalan, `T0` & sebagian `T1` masih tertunda), rujuk [`docs/eda-plan.md`](eda-plan.md) pada `T3.10`, dan rapikan referensi `UX-AC-39`–`UX-AC-40` serta `render_summary`.

---

## 5. Masalah yang Masih Belum Terselesaikan

1. **Perlindungan & integritas raw data belum aktif (`V01` BLOCK):** `data/raw/MANIFEST.csv` dengan checksum `sha256` belum dibuat, dan menjalankan ulang [`scripts/fetch_datasets.py`](../scripts/fetch_datasets.py) akan menimpa berkas mentah secara langsung (melanggar aturan append-only `data-specification.md` §2.4).
2. **Pemetaan resmi komoditas & wilayah belum tersedia (`V04` BLOCK):** `data/commodity_mapping.csv`, `data/region_mapping.csv`, `data/data_spec_config.yaml`, dan `data/DECISIONS.md` belum dibuat.
3. **Keputusan terbuka belum disahkan:** `OD-01` s.d. `OD-10` (terutama konfirmasi resmi Sumatera Utara, `Cabai Merah Keriting`, dan sumber Kementan/Bapanas), `OML-01`–`OML-07`, `OA-01`–`OA-09`, serta `KK-01`–`KK-07`.
4. **Kepatuhan akses & atribusi sumber (`NFR-SEC-005`):** Pemeriksaan `robots.txt` dan ketentuan penggunaan/lisensi situs Kementan & Bank Indonesia belum terdokumentasi di `data-sources.md`.
5. **Pemeriksaan kualitas lanjutan belum dijalankan:** `V14` (deteksi breakpoint struktural 90 hari), `V12` pada kalender penuh dengan ambang `50%`, proyeksi baris layak latih pasca-`lag_30`, dan verifikasi manual ≥ 20 titik acak ke portal sumber (`data-specification.md` §8.2).
6. **Fondasi repositori (`T0`) belum ada:** Belum ada `venv`, `requirements.txt` terpin, `src/`, `config/`, `.gitignore`, `README.md`, `CHANGELOG.md`, maupun smoke test Gradio.

---

## 6. Status Akhir

**Status akhir: `BELUM SIAP EDA`**

Secara substansi data, kandidat dataset utama Sumber A (`kementan_panel_sumut_*.csv`) sangat memadai untuk pemodelan harian 7 hari ke depan (35,3 bulan, 99,63% kelengkapan kalender, 0 duplikasi, 0 nilai `≤ 0`). Namun sesuai aturan tata kelola proyek dan gerbang kesiapan, proyek berstatus **`BELUM SIAP EDA`** sampai prasyarat berikut diselesaikan:

1. Konfirmasi formal keputusan `OD-01` s.d. `OD-04` dan pencatatan ke `data/DECISIONS.md`.
2. Pembuatan `data/raw/MANIFEST.csv` (berisi `sha256` seluruh 7 berkas mentah) agar data mentah terlindungi dari perubahan tak terlacak (`V01`).
3. Pembuatan `data/commodity_mapping.csv` dan `data/region_mapping.csv` (`V04`), serta klarifikasi struktur `data/raw/` dan pemisahan Sumber A vs Sumber B.
4. Pencatatan pemeriksaan ketentuan penggunaan / `robots.txt` situs sumber (`NFR-SEC-005`).
