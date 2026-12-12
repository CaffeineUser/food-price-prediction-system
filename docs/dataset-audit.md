# Laporan Audit Kualitas Dataset Harga Pangan

> **Proyek:** Food Price Prediction System  
> **Tanggal audit:** 2026-12-11 · **Tanggal keputusan pemilik proyek:** 11 Desember 2026 (`2026-12-11`)  
> **Status otorisasi pra-EDA:** **`APPROVED BY PROJECT OWNER`** (eksperimen akademik lokal) · Lisensi formal & sinkronisasi Kementan–Bapanas: **`NOT VERIFIED`** · Kesiapan EDA: **`SIAP EDA DENGAN PEMBATASAN`**  
> **Skrip reproducible:** [`scripts/audit_dataset.py`](../scripts/audit_dataset.py) · **Verifikasi manifest (V01):** [`scripts/verify_raw_manifest.py`](../scripts/verify_raw_manifest.py)  
> **Ringkasan CSV:** [`data/reports/dataset-audit.csv`](../data/reports/dataset-audit.csv) · **Manifest raw:** [`data/raw/MANIFEST.csv`](../data/raw/MANIFEST.csv)

---

## 1. Tujuan dan Metodologi Audit

Audit dilakukan pada seluruh file mentah di direktori `data/raw/` menggunakan Python dan Pandas (`scripts/audit_dataset.py`) untuk memverifikasi:

1. **Struktur kolom dan tipe data** (`tanggal`, `komoditas`, `wilayah`, `tingkat_harga`, `satuan`, `harga_raw`, `harga_rp_kg`, serta metadata sumber).
2. **Rentang tanggal historis** (`tanggal_awal`, `tanggal_akhir`, rentang hari kalender, perkiraan bulan).
3. **Jumlah observasi, duplikasi, dan missing values** (baik nilai kosong `harga_rp_kg` pada baris yang ada maupun tanggal kalender yang tidak muncul pada tabel sumber).
4. **Persentase kelengkapan**:
   - `kelengkapan_baris_pct`: observasi valid / jumlah baris mentah.
   - `kelengkapan_kalender_pct`: tanggal unik valid / seluruh hari kalender pada rentang data.
   - `kelengkapan_hari_kerja_pct`: tanggal hari kerja (Senin–Jumat) valid / total hari kerja pada rentang data.
5. **Validasi satuan dan kewajaran harga** (pemeriksaan nilai `<= 0`, rentang batas wajar Rp/kg per komoditas, lonjakan harian `> 35%`, dan pencilan statistik `3 * IQR`).
6. **Pemeriksaan konsistensi silang antar sumber** pada tanggal tumpang-tindih (`2024-01-01` s.d. `2026-12-10`) tanpa menggabungkan data.

---

## 2. Struktur Kolom Dataset Mentah

Seluruh 7 file CSV di `data/raw/` memiliki skema seragam 11 kolom:

| Kolom | Tipe Data | Keterangan |
|---|---|---|
| `tanggal` | `string` (`YYYY-MM-DD`) | Tanggal observasi terstandar ISO |
| `tanggal_raw` | `string` | Format tanggal asli dari sumber (`DD-MM-YYYY` atau `DD/MM/YYYY`) |
| `komoditas` | `string` | Nama komoditas sesuai nomenklatur asli sumber |
| `wilayah` | `string` | `Sumatera Utara` |
| `tingkat_harga` | `string` | `Konsumen` atau `Konsumen (Pasar Tradisional)` |
| `satuan` | `string` | `Rp/kg` |
| `harga_raw` | `string` | Teks harga asli dari sumber (termasuk `'-'` bila kosong) |
| `harga_rp_kg` | `float64` / numerik (nullable) | Nilai harga numerik dalam Rp/kg |
| `sumber` | `string` | Nama instansi sumber |
| `url_sumber` | `string` | URL permintaan sumber |
| `tanggal_unduh` | `string` (`YYYY-MM-DD`) | `2026-12-11` |

---

## 3. Hasil Audit per File Dataset

### 3.1 Sumber A — Panel Harga Pangan Harian Kementan *(halaman portal mencantumkan sumber Bapanas; sinkronisasi `NOT VERIFIED`)*

Periode data aktual: **`2024-01-01` s.d. `2026-12-10`** (1.075 hari kalender / **~35,3 bulan**).

| File | Komoditas | Baris Mentah | Observasi Valid | Missing Baris | Hari Kalender Hilang | Duplikasi | Kelengkapan Baris | Kelengkapan Kalender | Min (Rp/kg) | Median (Rp/kg) | Mean (Rp/kg) | Max (Rp/kg) | Nilai `<= 0` / Tak Wajar | Status Kelayakan |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `kementan_panel_sumut_beras_medium.csv` | Beras Medium | 1.072 | 1.071 | 1 | 4 | 0 | 99,91% | 99,63% | 13.350 | 13.977 | 14.019,52 | 15.228 | 0 / 0 | **LAYAK DENGAN CATATAN** |
| `kementan_panel_sumut_cabai_merah_keriting.csv` | Cabai Merah Keriting | 1.072 | 1.071 | 1 | 4 | 0 | 99,91% | 99,63% | 22.046 | 40.868 | 44.445,53 | 84.263 | 0 / 0 | **LAYAK DENGAN CATATAN** |
| `kementan_panel_sumut_telur_ayam_ras.csv` | Telur Ayam Ras | 1.072 | 1.071 | 1 | 4 | 0 | 99,91% | 99,63% | 26.311 | 28.083 | 28.346,99 | 32.437 | 0 / 0 | **LAYAK DENGAN CATATAN** |

**Temuan kualitas Sumber A:**
- **Tanggal hilang/kosong (4 hari dari 1.075 hari kalender):**
  - `2024-12-25` dan `2024-12-26` (Hari Natal & Cuti Bersama — kolom tanggal tidak dibuat oleh portal).
  - `2025-01-01` (Tahun Baru — baris tersedia dengan nilai `harga_raw = '-'`).
  - `2026-01-01` (Tahun Baru — kolom tanggal tidak dibuat oleh portal).
- **Durasi & periode parsial:** ~35,3 bulan (`1.075` hari kalender), melampaui sasaran minimum resmi proyek (`≥ 12 bulan` / `≥ 365 hari` pada `project-overview.md` §4.3 dan `data-specification.md` §8.4). Catatan: **Desember 2026 (`2026-12-01` s.d. `2026-12-10`, 10 hari) merupakan periode bulan parsial** karena pengunduhan dilakukan pada `2026-12-11`.
- **Kewajaran harga, V12–V14, & outlier:** Tidak ada harga `<= 0`, tidak ada nilai di luar batas wajar Rp/kg, dan tidak ada lonjakan harian `> 35%` (maupun `> 50%` sesuai ambang resmi `data_spec_config.yaml`). Rentetan harga konstan maksimum tercatat 2 hari (di bawah ambang peringatan `V13 ≥ 30` hari). Pada `Beras Medium` terdeteksi 46 observasi di luar batas statistik `3 * IQR` karena rentang kuartil beras sangat sempit (std Rp 274,62/kg) sehingga kenaikan harga beras yang stabil pada pertengahan 2025 (puncak Rp 15.228/kg pada Agustus 2025) terbaca sebagai outlier IQR, bukan kesalahan data. Pemeriksaan `V14` (*breakpoint* 90 hari) dan verifikasi manual ≥ 20 titik acak (`data-specification.md` §8.2) dijadwalkan pada tahap EDA / Tahap 3.

---

### 3.2 Sumber B — PIHPS Nasional Bank Indonesia (Pasar Tradisional)

Periode data aktual: **`2023-01-02` s.d. `2026-12-11`** (1.440 hari kalender / **~47,3 bulan**, observasi valid terakhir `2026-12-10`).

| File | Komoditas | Baris Mentah | Observasi Valid | Missing Baris | Hari Kalender Hilang | Duplikasi | Kelengkapan Baris / Hari Kerja | Kelengkapan Kalender | Min (Rp/kg) | Median (Rp/kg) | Mean (Rp/kg) | Max (Rp/kg) | Nilai `<= 0` / Tak Wajar | Status Kelayakan |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `pihps_bi_sumut_beras_medium_1.csv` | Beras Kualitas Medium I | 1.030 | 1.027 | 3 | 413 | 0 | 99,71% | 71,32% | 12.050 | 14.000 | 14.099,81 | 15.800 | 0 / 0 | **TIDAK LULUS GERBANG 1 (Pembanding Saja)** |
| `pihps_bi_sumut_beras_medium_2.csv` | Beras Kualitas Medium II | 1.030 | 1.027 | 3 | 413 | 0 | 99,71% | 71,32% | 12.150 | 14.200 | 14.382,04 | 16.000 | 0 / 0 | **TIDAK LULUS GERBANG 1 (Pembanding Saja)** |
| `pihps_bi_sumut_cabai_merah_keriting.csv` | Cabai Merah Keriting | 1.030 | 1.027 | 3 | 413 | 0 | 99,71% | 71,32% | 18.450 | 40.850 | 43.657,25 | 135.600 | 0 / 0 | **TIDAK LULUS GERBANG 1 (Pembanding Saja)** |
| `pihps_bi_sumut_telur_ayam_ras_segar.csv` | Telur Ayam Ras Segar | 1.030 | 1.027 | 3 | 413 | 0 | 99,71% | 71,32% | 28.350 | 30.600 | 30.777,12 | 45.050 | 0 / 0 | **TIDAK LULUS GERBANG 1 (Pembanding Saja)** |

**Temuan kualitas Sumber B:**
- **Evaluasi terhadap Gerbang 1 (`data-specification.md` §8.4):** Sumber B **tidak memenuhi syarat Gerbang 1 untuk pemodelan kalender harian 7 hari** karena kehilangan hari kalender mencapai **28,68%** (`kelengkapan_kalender_pct = 71,32%`, melampaui batas maksimum `15%`), akibat tidak terbit pada akhir pekan dan hari libur nasional. Selain itu, pada `Beras Kualitas Medium II` terdapat rentetan harga konstan selama **35 hari** (melebihi ambang peringatan `V13 ≥ 30` hari). *(Catatan: label `LAYAK DENGAN CATATAN` pada keluaran historis `data/reports/dataset-audit.csv` hanya mencerminkan audit deskriptif awal untuk hari kerja Senin–Jumat, bukan kelulusan Gerbang 1.)*
- **Cakupan hari kerja saja:** PIHPS BI hanya memublikasikan harga pada hari kerja (Senin–Jumat non-libur), sehingga 413 hari kalender tidak tersedia secara struktural (`kelengkapan_hari_kerja_pct = 99,71%`).
- **Missing values pada baris yang terbit (3 tanggal):** `2023-12-25`, `2023-12-26` (Natal & Cuti Bersama), dan `2026-12-11` (data hari pengunduhan yang belum terbit).
- **Klasifikasi beras terpecah:** PIHPS BI tidak menyediakan satu kategori "Beras Medium", melainkan memisahkannya menjadi `Beras Kualitas Medium I` dan `Beras Kualitas Medium II`.
- **Lonjakan & nilai ekstrem valid:** Pada `Cabai Merah Keriting` terdapat 3 lonjakan harian `> 35%` pada deret hari kerja (`2025-09-01`, `2025-09-08`, `2026-08-18`; dan `0` lonjakan `> 50%`) serta puncak multi-hari hingga Rp 135.600/kg pada awal Desember 2025 (`2025-11-28` s.d. `2025-12-04`); pada `Telur Ayam Ras Segar` terdapat puncak hingga Rp 45.050/kg pada periode yang sama (`2025-12-02` s.d. `2025-12-09`). Pola multi-hari ini konsisten sebagai lonjakan pasar nyata, bukan anomali kesalahan ketik.
- **Peran dalam proyek:** Dibatasi **hanya sebagai pembanding deskriptif** dan **bukan *ground truth*** bagi Sumber A.

---

## 4. Pemeriksaan Konsistensi Silang Antar Sumber

Untuk memverifikasi larangan pencampuran sumber tanpa audit, dilakukan perbandingan pada **765 hari kerja yang tumpang-tindih** (`2024-01-01` s.d. `2026-12-10`):

| Pasangan Komoditas (Kementan vs PIHPS BI) | Jumlah Tanggal Sama | Korelasi Pearson | Selisih Rata-rata (Kementan − BI) | MAE Antar Sumber |
|---|---:|---:|---:|---:|
| Beras Medium vs Beras Kualitas Medium I | 765 | `0,1995` | -Rp 496,57/kg | Rp 551,21/kg |
| Beras Medium vs Beras Kualitas Medium II | 765 | `0,2198` | -Rp 781,53/kg | Rp 787,65/kg |
| Cabai Merah Keriting | 765 | `0,9577` | -Rp 830,35/kg | Rp 2.513,09/kg |
| Telur Ayam Ras vs Telur Ayam Ras Segar | 765 | `0,8347` | -Rp 2.649,71/kg | Rp 2.649,71/kg |

**Kesimpulan konsistensi:** Meskipun kedua sumber sama-sama valid pada tingkat konsumen Sumatera Utara, keduanya **tidak boleh digabungkan** karena terdapat perbedaan sistematis (terutama pada Beras Medium dengan korelasi hanya ~0,20–0,22 dan Telur Ayam Ras dengan selisih rata-rata Rp 2.649,71/kg akibat perbedaan komposisi pasar/sampel survei).

---

## 5. Rekomendasi Teknis untuk Tahap Berikutnya

1. **Kesiapan Gerbang 0 & Tahap EDA (`SIAP EDA DENGAN PEMBATASAN`):** Secara kualitas statistik awal, Sumber A memenuhi prasyarat teknis harian (`2024-01-01` s.d. `2026-12-10`, kelengkapan kalender 99,63%, 0 duplikasi, 0 harga `≤ 0`). Pada **11 Desember 2026**, pemilik proyek menyetujui penggunaan terbatas dataset Kementan untuk **eksperimen akademik lokal** (`APPROVED BY PROJECT OWNER` di [`data/DECISIONS.md`](../data/DECISIONS.md) — keputusan pengelolaan risiko, bukan izin formal penyedia data). Status pemeriksaan Gerbang 0 dipisahkan sebagai: pemilihan sumber **`APPROVED`**, ketersediaan unduhan **`PASS`**, persetujuan penggunaan internal proyek **`APPROVED BY PROJECT OWNER`**, lisensi formal & izin redistribusi **`NOT VERIFIED`**, dan hubungan/sinkronisasi Kementan–Bapanas **`NOT VERIFIED`**. Oleh karena itu, status kesiapan EDA adalah **`SIAP EDA DENGAN PEMBATASAN`** (hanya dalam ruang lingkup lokal, tanpa publikasi/redistribusi ulang, dengan atribusi wajib, tanpa klaim sinkronisasi/kesetaraan Bapanas tanpa bukti, serta `data/raw/`, `data/processed/`, dan `models/` dikecualikan melalui `.gitignore` — lihat [`docs/gate-0-readiness-report.md`](gate-0-readiness-report.md)).
2. **Pemilihan Dataset Utama untuk Pemodelan Eksperimen Lokal:** Gunakan **Sumber A (`kementan_panel_sumut_*.csv`)** sebagai dataset utama pemodelan karena:
   - Memenuhi frekuensi **harian 7 hari/minggu** (`kelengkapan_kalender_pct = 99,63%`), sesuai langsung dengan rancangan `lag_1`, `lag_7`, `lag_14`, `lag_30`, dan *recursive 7-calendar-day forecasting* pada `docs/project-overview.md`.
   - Memiliki nomenklatur yang persis sama dengan kebutuhan proyek (`Beras Medium`, `Cabai Merah Keriting`, `Telur Ayam Ras`).
   - Memiliki panjang historis **35,3 bulan** (1.071 observasi valid per komoditas, melampaui syarat minimum proyek `≥ 12 bulan` / `365 hari`).
   - Hanya membutuhkan penanganan missing data yang sangat minimal (4 hari libur nasional/tahun baru dengan celah maks 2 hari) yang harus didokumentasikan secara eksplisit saat preprocessing.
3. **Peran Sumber B (`pihps_bi_sumut_*.csv`):** Ditetapkan **hanya sebagai pembanding deskriptif** (bukan *ground truth* dan tidak memenuhi Gerbang 1 untuk pemodelan kalender 7 hari). Pertahankan terpisah di `data/raw/` dan jangan pernah digabungkan ke seri utama Sumber A.
