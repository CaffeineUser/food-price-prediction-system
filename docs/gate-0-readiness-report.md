# Laporan Verifikasi Gerbang 0 (Gate 0 Readiness Report)

> **Proyek:** Food Price Prediction System  
> **Tanggal pemeriksaan awal:** 2026-12-11 · **Tanggal keputusan pemilik proyek:** 11 Desember 2026 (`2026-12-11`)  
> **Dokumen acuan:** [`docs/data-specification.md`](data-specification.md) §2, §3, §12, §13 · [`docs/data-sources.md`](data-sources.md) · [`data/DECISIONS.md`](../data/DECISIONS.md)  
> **Status Gerbang 0 Formal:** **PARTIAL / PENDING (BELUM PASS PENUH — butir lisensi formal & sinkronisasi Kementan–Bapanas tetap `NOT VERIFIED`)**  
> **Otorisasi Penggunaan Terbatas:** **`APPROVED BY PROJECT OWNER` (11 Desember 2026 — persetujuan pengelolaan risiko untuk eksperimen akademik lokal, bukan izin formal penyedia data)**  
> **Status Akhir Kesiapan EDA:** **`SIAP EDA DENGAN PEMBATASAN`**

---

## 1. Ringkasan Eksekutif

Seluruh prasyarat teknis Gerbang 0 untuk tujuh berkas dataset mentah di `data/raw/` telah diselesaikan dan diverifikasi: keputusan `OD-01`–`OD-04` di [`data/DECISIONS.md`](../data/DECISIONS.md), manifest checksum SHA-256 di [`data/raw/MANIFEST.csv`](../data/raw/MANIFEST.csv), verifikasi integritas melalui [`scripts/verify_raw_manifest.py`](../scripts/verify_raw_manifest.py), proteksi anti-timpa pada [`scripts/fetch_datasets.py`](../scripts/fetch_datasets.py), tabel pemetaan [`data/commodity_mapping.csv`](../data/commodity_mapping.csv) & [`data/region_mapping.csv`](../data/region_mapping.csv), konfigurasi [`data/data_spec_config.yaml`](../data/data_spec_config.yaml), pemeriksaan kepatuhan sumber di [`docs/data-sources.md`](data-sources.md), serta proteksi repositori publik di [`.gitignore`](../.gitignore).

Pada **11 Desember 2026**, **pemilik proyek memberikan persetujuan penggunaan terbatas** dataset Panel Harga Pangan Harian Kementan **khusus untuk eksperimen akademik lokal** pada proyek Food Price Prediction System. Keputusan ini merupakan **persetujuan pengelolaan risiko oleh pemilik proyek**, dan **bukan** izin formal dari penyedia data. Oleh karena itu:
1. Status **lisensi formal & izin redistribusi** serta **hubungan dan sinkronisasi Kementan–Bapanas** tetap dipertahankan sebagai **`NOT VERIFIED`** (`PENDING`).
2. Gerbang 0 formal **tidak diklaim lulus penuh**. Pengecualian penggunaan terbatas yang disetujui pemilik proyek didokumentasikan secara eksplisit sehingga tahap EDA diizinkan **hanya dalam ruang lingkup eksperimen akademik lokal** dengan status **`SIAP EDA DENGAN PEMBATASAN`**.

---

## 2. Pemisahan Status Verifikasi Gerbang 0

| Komponen Pemeriksaan | Status | Penjelasan & Bukti |
|---|---|---|
| **Pemilihan sumber** | **`APPROVED`** | Sumber utama eksperimen lokal: Panel Harga Pangan Harian Kementan (`https://datanonkom.pertanian.go.id/master/harga/panel?periode=harian`). Sumber pembanding deskriptif terpisah: PIHPS Bank Indonesia (`https://www.bi.go.id/hargapangan`). Tercatat di [`data/DECISIONS.md`](../data/DECISIONS.md) (`OD-01`). |
| **Ketersediaan unduhan dataset** | **`PASS`** | 7 berkas mentah (`3` Kementan 7 hari/minggu `2024-01-01` s.d. `2026-12-10` dengan kelengkapan kalender 99,63%; `4` PIHPS BI hari kerja `2023-01-02` s.d. `2026-12-11`) tersimpan di `data/raw/` dan lulus verifikasi SHA-256 [`scripts/verify_raw_manifest.py`](../scripts/verify_raw_manifest.py) (`PASS`, 7 berkas, exit code `0`). |
| **Persetujuan penggunaan internal proyek** | **`APPROVED BY PROJECT OWNER`** | Disetujui oleh pemilik proyek pada **11 Desember 2026** khusus untuk eksperimen akademik lokal. Merupakan persetujuan pengelolaan risiko oleh pemilik proyek, **bukan** izin formal atau lisensi dari penyedia data. |
| **Lisensi formal dan izin redistribusi** | **`NOT VERIFIED`** | Portal Kementan tidak menyediakan *Terms of Use* / lisensi terbuka tertulis; portal PIHPS BI mencantumkan `"Hak Cipta © 2022 PIHPS Nasional - Semua Hak Dilindungi"` tanpa dokumen izin terbuka (`404` pada URL ketentuan umum yang diuji). Tidak ada bukti izin redistribusi. |
| **Hubungan dan sinkronisasi Kementan–Bapanas** | **`NOT VERIFIED`** | Halaman Kementan mencantumkan *"Sumber: Badan Pangan Nasional (Panel Harga Pangan)"*, tetapi tidak tersedia dokumentasi/SLA/uji silang langsung dengan `panelharga.badanpangan.go.id` (terhalang reCAPTCHA dan API `401 Unauthorized`). Dilarang mengklaim sinkronisasi atau kesetaraan data tanpa bukti. |

---

## 3. Matriks Pemeriksaan Kriteria Gerbang 0 (`data-specification.md` §13)

### 3.1 Lima Kriteria Wajib Gerbang 0

| # | Kriteria Gerbang 0 (`data-specification.md` §13) | Status | Bukti Pemeriksaan |
|---|---|---|---|
| **G0-1** | **Sumber final dipilih dan akses data (unduhan/API/izin formal) terkonfirmasi** (`OD-01`, `NFR-SEC-005`) | **PENDING / PARTIAL** *(Pengecualian Terbatas: `APPROVED BY PROJECT OWNER`)* | • Pemilihan sumber: **`APPROVED`**. Ketersediaan unduhan: **`PASS`**. Persetujuan penggunaan internal lokal: **`APPROVED BY PROJECT OWNER`** (11 Desember 2026).<br>• Pemeriksaan `robots.txt`: Kementan (`Allow: /`, tidak mengakses `Disallow: /*/export` & `/api/`) dan BI (`Allow: /`, `/hargapangan` tidak diblokir) terdokumentasi di [`docs/data-sources.md`](data-sources.md) §4.<br>• **Butir tetap `NOT VERIFIED` (`PENDING`):** (a) lisensi formal & izin redistribusi tertulis; (b) hubungan kelembagaan & sinkronisasi Kementan–Bapanas. Karena itu kriteria formal ini **tidak** ditandai PASS penuh, melainkan didokumentasikan dengan pengecualian penggunaan terbatas lokal dari pemilik proyek. |
| **G0-2** | **Data benar-benar harian, bukan bulanan/triwulanan** (`FR-DAT-005`) | **PASS** | • Sumber A (`kementan_panel_sumut_*.csv`): harian **7 hari/minggu** (`2024-01-01` s.d. `2026-12-10`, 1.075 hari kalender / 1.072 baris / 1.071 observasi valid, kelengkapan 99,63%).<br>• Sumber B (`pihps_bi_sumut_*.csv`): harian hari kerja Senin–Jumat (`2023-01-02` s.d. `2026-12-11`, 1.030 baris / 1.027 observasi valid; kelengkapan kalender 71,32% → tidak dipakai sebagai data latih kalender 7 hari, hanya pembanding deskriptif). |
| **G0-3** | **Komoditas dipetakan; varian cabai dan definisi beras/telur dipilih dan dicatat** (`OD-04`, `V04`) | **PASS** | • [`data/commodity_mapping.csv`](../data/commodity_mapping.csv) & [`data/DECISIONS.md`](../data/DECISIONS.md) (`OD-04`): `Beras Medium` (`beras_medium`), `Cabai Merah Keriting` (`cabai_merah_keriting`, bukan `Cabai Merah Besar`), dan `Telur Ayam Ras` (`telur_ayam_ras`, `Rp/kg`) untuk Sumber A.<br>• 4 seri PIHPS BI (`Beras Kualitas Medium I`, `Beras Kualitas Medium II`, `Cabai Merah Keriting`, `Telur Ayam Ras Segar`) dipetakan ke ID terpisah (`is_modeling_target=false`) dan tidak dianggap identik. |
| **G0-4** | **Wilayah dan tingkat harga dipilih dan dicatat** (`OD-02`, `OD-03`) | **PASS** | • [`data/region_mapping.csv`](../data/region_mapping.csv) & [`data/DECISIONS.md`](../data/DECISIONS.md) (`OD-02`, `OD-03`): **Sumatera Utara** (`sumut`: `wilayah=12` Kementan; `province_id=2` PIHPS BI), tingkat **Konsumen** (`konsumen_eceran`), satuan **Rp/kg** (`kg`). |
| **G0-5** | **Semua file raw tercatat di `MANIFEST.csv` dengan hash** (`V01`, `FR-DAT-002`, `FR-DAT-003`) | **PASS** | • [`data/raw/MANIFEST.csv`](../data/raw/MANIFEST.csv) mencatat seluruh 7 berkas aktual dengan ukuran byte dan `sha256` yang dihitung langsung dari disk.<br>• Verifikasi [`scripts/verify_raw_manifest.py`](../scripts/verify_raw_manifest.py) mengembalikan **`MANIFEST VERIFICATION: PASS (7 file(s) verified)`** (exit code `0`).<br>• [`scripts/fetch_datasets.py`](../scripts/fetch_datasets.py) memblokir penimpaan otomatis (exit code `1` tanpa `--versioned`, dan mode eksklusif `open("x")` pada `--versioned`). |

### 3.2 Pemeriksaan Proteksi Repositori & Prasyarat Pendukung

| Pemeriksaan | Status | Bukti |
|---|---|---|
| Proteksi repositori publik (`.gitignore`) | **PASS** | [`.gitignore`](../.gitignore) dibuat dan mengecualikan `data/raw/`, `data/processed/`, `models/`, dan `*.joblib` (serta `logs/`, `.venv/`, `venv/`, `__pycache__/`). Tidak ada konfigurasi Git lama yang dihapus. |
| Konfigurasi spesifikasi data terpusat | **PASS** | [`data/data_spec_config.yaml`](../data/data_spec_config.yaml) diselaraskan dengan `docs/data-specification.md` v0.2.1 (konfigurasi skema v0.2). |
| Keutuhan berkas mentah (immutable) | **PASS** | Ke-7 berkas di `data/raw/*.csv` tetap utuh tanpa perubahan isi atau timestamp (`2026-12-11T21:39:29+07:00` dan `21:39:48+07:00`), terverifikasi `verify_raw_manifest.py`. |
| Pemisahan Sumber A dan Sumber B | **PASS** | Sumber A dan Sumber B dipisahkan di mapping, dokumentasi, dan rencana EDA; PIHPS BI ditegaskan hanya sebagai pembanding deskriptif dan bukan *ground truth*. |
| Konsistensi dokumentasi & tidak ada klaim berlebih | **PASS** | `data/DECISIONS.md`, `docs/data-sources.md`, `docs/data-specification.md`, `docs/dataset-audit.md`, `docs/eda-plan.md`, dan laporan ini konsisten menandai lisensi formal serta sinkronisasi Kementan–Bapanas sebagai `NOT VERIFIED`. |

---

## 4. Masalah yang Belum Terselesaikan (Tercatat Secara Terbuka)

1. **Lisensi formal dan izin redistribusi (`NOT VERIFIED`):** Tidak ditemukan dokumen lisensi terbuka atau *Terms of Use* tertulis pada kedua portal; tidak ada izin formal dari penyedia data untuk redistribusi ulang maupun publikasi ke repositori publik.
2. **Hubungan dan sinkronisasi Kementan–Bapanas (`NOT VERIFIED`):** Kesetaraan teknis dan mekanisme sinkronisasi antara `datanonkom.pertanian.go.id` dan `panelharga.badanpangan.go.id` belum dapat diverifikasi langsung karena portal Bapanas dilindungi reCAPTCHA dan endpoint API-nya mengembalikan `401 Unauthorized`.
3. **Tahap teknis lanjutan (di luar Gerbang 0):** Tahap 0 (`venv`, `requirements.txt` terpin, `src/`, `config/`), serta pemeriksaan lanjutan tahap EDA/Tahap 3 (`V14` *breakpoint* 90 hari dan verifikasi manual ≥ 20 titik acak ke portal sumber) belum dijalankan.

---

## 5. Batasan yang Harus Dipertahankan Selama EDA dan Tahap Selanjutnya

Berdasarkan keputusan pemilik proyek pada **11 Desember 2026**, EDA diizinkan **hanya dalam ruang lingkup eksperimen akademik lokal** (`SIAP EDA DENGAN PEMBATASAN`) dengan ketentuan wajib:

1. **Lingkungan lokal saja:** Dataset mentah hanya digunakan dalam lingkungan pengembangan dan analisis lokal; dilarang mempublikasikan atau mendistribusikan ulang data mentah.
2. **Proteksi repositori publik:** `data/raw/`, `data/processed/`, dan `models/` (`*.joblib`) tetap dikecualikan melalui `.gitignore` dan tidak boleh dimasukkan ke repositori publik.
3. **Read-only terhadap `data/raw/`:** EDA tidak boleh mengubah, menimpa, atau menghapus berkas di `data/raw/`, dan wajib menjalankan `python scripts/verify_raw_manifest.py` sebelum serta sesudah EDA.
4. **Pemisahan mutlak sumber:** Sumber A (Kementan) dan Sumber B (PIHPS BI) tidak boleh digabungkan; PIHPS BI hanya diperlakukan sebagai pembanding deskriptif dan bukan *ground truth*.
5. **Atribusi wajib & larangan klaim tanpa bukti:** Setiap laporan, notebook, dan antarmuka wajib mencantumkan atribusi sumber yang akurat, **tidak boleh** mengklaim lisensi formal dari penyedia data, dan **tidak boleh** mengklaim sinkronisasi atau kesetaraan data Kementan dan Bapanas tanpa bukti.
6. **Batasan metodologis EDA:** Tidak ada preprocessing permanen ke `data/processed/`, tidak ada pelatihan model atau *data snooping* tanggal split saat EDA, dan Desember 2026 (`2026-12-01` s.d. `2026-12-10`) wajib ditandai sebagai periode parsial.

---

## 6. Rekomendasi Tindakan Berikutnya

1. **Eksekusi EDA terkendali (`docs/eda-plan.md`):** Pemilik proyek / tim dapat menjalankan EDA *read-only* dalam ruang lingkup lokal dengan menghasilkan keluaran di lokasi baku (`notebooks/exploratory_analysis.ipynb`, `docs/eda-report.md`, `data/reports/eda/figures/`, `data/reports/eda/metrics/`) sambil mematuhi seluruh batasan Bagian 5.
2. **Pelaksanaan Tahap 0 secara paralel/berurutan:** Menyiapkan lingkungan `venv`, `requirements.txt` terpin, `config/`, serta fondasi `src/config.py`, `src/errors.py`, `src/schemas.py` sebelum Tahap 2/3.
3. **Pemeliharaan status `NOT VERIFIED`:** Jangan mengubah status `Lisensi formal dan izin redistribusi` maupun `Hubungan dan sinkronisasi Kementan–Bapanas` menjadi `PASS` kecuali jika di kemudian hari diperoleh bukti tertulis resmi atau verifikasi langsung terhadap `panelharga.badanpangan.go.id`.
