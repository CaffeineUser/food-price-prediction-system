# Log Keputusan Data dan Tata Kelola — Food Price Prediction System

> **Dokumen acuan:** `docs/data-specification.md`, `docs/requirements.md`, `docs/data-sources.md`  
> **Tanggal dibuat:** 2026-12-11 · **Diperbarui:** 2026-12-12 (Finalisasi ML Specification v0.2: OD-06, OD-07, OML-02, OA-01 dan keputusan terkait)  
> **Kebijakan perubahan:** Setiap keputusan atau perubahan ambang, definisi komoditas, wilayah, atau aturan pembersihan dicatat secara kronologis dengan alasan dan dampaknya sebelum melihat hasil evaluasi model.

---

## 1. Ringkasan Status Keputusan Terbuka (`OD-01` – `OD-10`) & Status Gerbang 0

### 1.1 Pemisahan Status Verifikasi Gerbang 0 (Per 2026-12-11)

| Aspek Pemeriksaan Gerbang 0 | Status | Keterangan |
|---|---|---|
| **Pemilihan sumber** | **`APPROVED`** | Kandidat sumber utama: Panel Harga Pangan Harian Kementan (`datanonkom.pertanian.go.id`). Pembanding deskriptif terpisah: PIHPS Bank Indonesia (`www.bi.go.id/hargapangan`). |
| **Ketersediaan unduhan dataset** | **`PASS`** | Seluruh 7 dataset (3 Kementan + 4 PIHPS BI) tersedia di `data/raw/`, harian/hari kerja sesuai sumber, terverifikasi SHA-256 pada `data/raw/MANIFEST.csv`. |
| **Persetujuan penggunaan internal proyek** | **`APPROVED BY PROJECT OWNER`** | Disetujui pemilik proyek pada **11 Desember 2026** khusus untuk **eksperimen akademik lokal** (keputusan pengelolaan risiko, **bukan** izin formal penyedia data). |
| **Lisensi formal dan izin redistribusi** | **`NOT VERIFIED`** | Tidak ditemukan *Terms of Use* / lisensi terbuka tertulis pada Kementan; PIHPS BI mencantumkan `"Hak Cipta © 2022 PIHPS Nasional - Semua Hak Dilindungi"`. Status formal tetap `PENDING` / belum terverifikasi. |
| **Hubungan dan sinkronisasi Kementan–Bapanas** | **`NOT VERIFIED`** | Tidak ada bukti dokumentasi atau uji silang langsung yang membuktikan sinkronisasi/kesetaraan data `datanonkom.pertanian.go.id` terhadap `panelharga.badanpangan.go.id`. |

**Status Gerbang 0 & Kesiapan EDA:** Gerbang 0 formal **belum PASS sepenuhnya** karena dua butir formal masih berstatus `NOT VERIFIED` (`PENDING`). Berdasarkan **pengecualian penggunaan terbatas** yang disetujui pemilik proyek pada **11 Desember 2026**, proyek berstatus **`SIAP EDA DENGAN PEMBATASAN`** — EDA **hanya diizinkan dalam ruang lingkup eksperimen akademik lokal**.

### 1.2 Ringkasan Keputusan Terbuka (`OD-01` – `OD-10`)

| ID | Topik Keputusan | Nilai Ditetapkan / Rujukan | Status | Catatan Verifikasi |
|---|---|---|---|---|
| **OD-01** | Sumber utama, sumber pembanding, metode akses, & otorisasi terbatas | **Sumber utama eksperimen:** Panel Harga Pangan Harian Kementan (`datanonkom.pertanian.go.id`).<br>**Pembanding deskriptif:** PIHPS Bank Indonesia (`www.bi.go.id/hargapangan`). | **Pemilihan: `APPROVED` · Penggunaan lokal: `APPROVED BY PROJECT OWNER` (2026-12-11) · Lisensi formal & sinkronisasi Kementan–Bapanas: `NOT VERIFIED` (`PENDING`)** | Pengelolaan risiko disetujui pemilik proyek untuk eksperimen akademik lokal. Atribusi wajib dicantumkan; dilarang redistribusi/komit publik; dilarang klaim sinkronisasi Bapanas tanpa bukti. |
| **OD-02** | Cakupan wilayah | **Provinsi Sumatera Utara** (`sumut`) | **DITETAPKAN** | Sesuai ketetapan proyek (`wilayah=12` di Kementan; `province_id=2` di PIHPS BI). Evaluasi kelayakan Gerbang 1 per seri diselesaikan di Tahap 3. |
| **OD-03** | Tingkat harga dan satuan | **Tingkat harga Konsumen** (`konsumen_eceran`), satuan **Rp/kg** (`kg`) | **DITETAPKAN** | Sumber A memakai `level=3` (`Konsumen`, `Rp/kg`). Sumber B (`Konsumen (Pasar Tradisional)`, `Rp/kg`) hanya untuk pembandingan deskriptif dan tidak digabung. |
| **OD-04** | Daftar komoditas & pemetaan nomenklatur | **Beras Medium**, **Cabai Merah Keriting**, **Telur Ayam Ras** (Sumber A) | **DITETAPKAN** | Varian cabai dikunci ke `Cabai Merah Keriting`. Dipetakan terpisah di `data/commodity_mapping.csv`; komoditas PIHPS BI (`Medium I/II`, `Telur Ayam Ras Segar`, `Cabai Merah Keriting` pasar tradisional) **tidak** dianggap identik. |
| **OD-05** | Ambang usia data (*staleness*) | PASS ≤ 7 hari; WARN > 7 sampai 30 hari; BLOCK > 30 hari. Untuk V16 umur dihitung dari observasi asli valid terakhir ke tanggal akuisisi WIB; untuk inference ke tanggal kini WIB | **DITETAPKAN** (2026-12-14) | Disetujui pemilik proyek; konfigurasi 7/30 yang sudah ada dipertahankan. |
| **OD-06** | Penanganan tanggal hilang & toleransi jendela fitur | `ffill(limit=3)` kausal per celah, `nan_tolerance_in_window=0` | **DITETAPKAN** (2026-12-12; `ml-specification.md` v0.2 §4.3) | Berdasarkan EDA atas 4 tanggal libur hilang (lihat catatan rinci di bawah). |
| **OD-07** | Tanggal batas split kronologis (`train_end`, `val_end`, `test_end`) | `2026-01-30` / `2026-07-06` / `2026-12-10` (731 / 157 / 157 hari) | **DITETAPKAN** (2026-12-12; `ml-specification.md` v0.2 §7.3) | Ditetapkan sebelum model pertama dilatih; diverifikasi ulang pada Langkah 2 (Gerbang 2). |
| **OD-08** | Unit model | Satu model terpisah per `series_id` (`komoditas × wilayah × tingkat_harga`); strategi algoritma dirujuk ke OML-06 (masih usulan) | **DITETAPKAN** (2026-12-14) | Disetujui pemilik proyek sebagai bagian T3.11. Tiga seri saat ini berarti tiga model/artifak terpisah setelah Gerbang 1 lulus. |
| **OD-09** | Kebijakan ketidakcocokan versi pustaka | Usulan awal: peringatan (`W-LIB-VERSION`) | **PENDING** (Tahap 6/7) | — |
| **OD-10** | Sumber riwayat inferensi | Usulan awal: `data/processed/prices_long_clean.csv` | **PENDING** (Tahap 7) | — |

---

## 2. Catatan Keputusan Rinci (Format `data-specification.md` §12)

### OD-01 — Sumber Data Utama, Sumber Pembanding, Identitas Portal, dan Status Verifikasi

```text
[2026-12-11] Keputusan: OD-01 — Menetapkan Panel Harga Pangan Harian Kementan (datanonkom.pertanian.go.id) sebagai kandidat sumber utama dan PIHPS Nasional Bank Indonesia (www.bi.go.id/hargapangan) sebagai sumber pembanding deskriptif, dengan status PENDING pada verifikasi kesetaraan resmi Bapanas serta ketentuan penggunaan/lisensi tertulis.
Alasan:
  1. Pemeriksaan langsung pada portal resmi Bapanas (https://panelharga.badanpangan.go.id/data/) menunjukkan antarmuka dilindungi Google reCAPTCHA dan API backend (api-panelhargav2.badanpangan.go.id) mengembalikan HTTP 401 Unauthorized (Invalid or missing API key) serta endpoint ekspor memerlukan token login. Portal data.badanpangan.go.id hanya menyajikan agregasi bulanan dan juga dilindungi reCAPTCHA. Portal data.go.id mengembalikan 404 pada API CKAN dan tidak memiliki arsip harian Sumatera Utara. Portal daerah hargapangan.sumutprov.go.id (siharapanku gagal DNS) mengembalikan nilai 0 pada agregat provinsi.
  2. Verifikasi faktual Sumber A (Kementan):
     - Nama portal: Database Non Komoditas — Halaman "Panel Harga Pangan Harian (Badan Pangan Nasional)" (menu Data Ekonomi > Data Harga > Panel Harga — BAPANAS).
     - Pemilik portal: Kementerian Pertanian Republik Indonesia (tertera pada header beranda dan footer "© 2026 Database Non Komoditas").
     - Asal data yang tercantum di halaman: "Harga pangan strategis tingkat produsen, grosir, dan konsumen per provinsi dari panel harga Badan Pangan Nasional" dan "Sumber: Badan Pangan Nasional (Panel Harga Pangan)."
     - URL sebenarnya: https://datanonkom.pertanian.go.id/master/harga/panel?periode=harian (portal beranda: https://datanonkom.pertanian.go.id/).
     - Metode akses aktual: pengunduhan tabel HTML publik pada URL tersebut (hanya mengakses jalur yang diizinkan oleh robots.txt `Allow: /`; jalur `/export` yang memerlukan login dan dilarang `Disallow: /*/export` tidak diakses).
  3. Verifikasi faktual Sumber B (PIHPS BI — hanya pembanding deskriptif):
     - Nama portal: PIHPS — Pusat Informasi Harga Pangan Strategis Nasional.
     - Pemilik portal & asal data: Bank Indonesia (terverifikasi pada domain www.bi.go.id/hargapangan dan halaman FAQ yang menyatakan Survei Harga Pangan Harian Pasar Tradisional diselenggarakan oleh Bank Indonesia pada 82 kota/kabupaten sampel IHK BPS).
     - URL sebenarnya: https://www.bi.go.id/hargapangan/TabelHarga/PasarTradisionalDaerah, endpoint JSON https://www.bi.go.id/hargapangan/WebSite/TabelHarga/GetGridDataDaerah, dan FAQ https://www.bi.go.id/hargapangan/Informasi/FAQ.
     - Keterbatasan struktural: hanya terbit pada hari kerja (Senin–Jumat), sehingga kehilangan kalender 28,68% (> batas 15% Gerbang 1). PIHPS hanya dipakai sebagai pembanding deskriptif dan bukan ground truth bagi Sumber A.
  4. Hal yang BELUM dapat diverifikasi dan ditandai PENDING:
     - Hubungan kelembagaan resmi & mekanisme sinkronisasi (apakah datanonkom.pertanian.go.id merupakan mirror resmi real-time dari panelharga.badanpangan.go.id atau salinan periodik dengan potensi jeda pembaruan) belum dapat dibuktikan karena tidak ada dokumen SLA/MoU/metodologi di portal Kementan dan portal Bapanas asli tidak dapat diuji silang secara otomatis akibat reCAPTCHA/API 401.
     - Ketentuan penggunaan / lisensi tertulis: portal Kementan tidak menyediakan halaman Terms of Use atau lisensi data terbuka (hanya teks "Akses Terbuka" dan "© 2026 Database Non Komoditas"), sedangkan portal PIHPS BI mencantumkan "Hak Cipta © 2022 PIHPS Nasional - Semua Hak Dilindungi" tanpa dokumen syarat penggunaan/lisensi terbuka (URL ketentuan umum bi.go.id yang diuji mengembalikan 404). Oleh karena itu, izin redistribusi ulang data mentah dan izin resmi pengambilan otomatis belum terkonfirmasi.
Dampak (baris/seri terdampak): Seluruh 3 seri target (kementan_panel_sumut_*.csv) dan 4 seri pembanding (pihps_bi_sumut_*.csv). Status formal lisensi dan sinkronisasi Kementan-Bapanas tetap NOT VERIFIED (PENDING).
Versi spesifikasi: data-specification.md 0.1 -> 0.2
```

### T3.5 corrective — status harga sumber kosong (2026-12-13)

Menambahkan `source_missing` untuk baris sumber yang token harganya merupakan token missing resmi T3.3. Baris mempertahankan provenance, `price_idr=NaN`, dan `is_imputed=False`; hanya tanggal yang tidak memiliki baris sumber setelah reindex berstatus `missing`. `source_missing` dan `invalid_removed` tidak termasuk gap kalender dan tidak boleh menjadi sumber atau target imputasi. `source_file` dan `retrieved_at` boleh null hanya pada baris sintetis `missing`. Tidak mengubah OD-06.

---

### Keputusan Pemilik Proyek (2026-12-11) — Otorisasi Penggunaan Terbatas & Pengelolaan Risiko

```text
[2026-12-11] Keputusan: Otorisasi Pemilik Proyek (Pengecualian Penggunaan Terbatas Pra-EDA) — Menyetujui penggunaan dataset Panel Harga Pangan Harian Kementan secara terbatas untuk eksperimen akademik lokal pada proyek Food Price Prediction System, tanpa mengubah status NOT VERIFIED pada lisensi formal dan hubungan sinkronisasi Kementan-Bapanas.
Alasan:
  1. Pemilik proyek telah meninjau hasil pemeriksaan Gerbang 0 (termasuk ketiadaan Terms of Use/lisensi tertulis dan ketidakmungkinan verifikasi otomatis terhadap panelharga.badanpangan.go.id akibat reCAPTCHA & HTTP 401) dan memberikan persetujuan pengelolaan risiko agar tahap EDA dapat berjalan dalam ruang lingkup akademik lokal yang terkendali.
  2. Keputusan ini secara tegas merupakan persetujuan pengelolaan risiko oleh pemilik proyek (`APPROVED BY PROJECT OWNER`), BUKAN izin formal maupun lisensi redistribusi dari penyedia data.
Ketentuan mengikat yang ditetapkan pemilik proyek:
  - Dataset mentah hanya digunakan dalam lingkungan pengembangan dan analisis lokal.
  - Dataset mentah tidak boleh dipublikasikan atau didistribusikan ulang.
  - Dataset mentah (`data/raw/`), data hasil preprocessing (`data/processed/`), dan model artifacts (`models/`, `*.joblib`) tidak boleh dimasukkan ke repositori publik (diterapkan di `.gitignore`).
  - Atribusi sumber wajib dicantumkan pada dokumentasi dan aplikasi.
  - PIHPS Bank Indonesia tetap menjadi sumber pembanding deskriptif yang terpisah (bukan ground truth, tidak digabung dengan Sumber A).
  - Tidak boleh ada klaim sinkronisasi atau kesetaraan data Kementan dan Bapanas tanpa bukti.
  - Lisensi formal dan ketentuan penggunaan sumber tetap berstatus BELUM TERVERIFIKASI (`NOT VERIFIED`).
Dampak (baris/seri terdampak): Seluruh 7 dataset pada `data/raw/` dan seluruh keluaran tahap EDA/preprocessing/pemodelan berikutnya. Gerbang 0 tetap mencatat butir formal `NOT VERIFIED` sebagai pengecualian terdokumentasi, sehingga status kesiapan menjadi `SIAP EDA DENGAN PEMBATASAN` (hanya dalam ruang lingkup lokal).
Versi spesifikasi: data-specification.md 0.2 -> 0.2.1
```

---

### OD-02 — Cakupan Wilayah Target

```text
[2026-12-11] Keputusan: OD-02 — Menetapkan Provinsi Sumatera Utara (`region_id = sumut`) sebagai satu-satunya wilayah target proyek.
Alasan: Ditetapkan sesuai ruang lingkup proyek. Pada Sumber A tersedia data harian untuk `wilayah=12` (`Sumatera Utara`) sejak 2024-01-01 s.d. 2026-12-10 (~35,3 bulan, 99,63% kelengkapan kalender). Pada Sumber B pembanding tersedia `province_id=2` (`Sumatera Utara`). Pemilihan satu provinsi menjaga konsistensi geografis dan menghindari distorsi agregat rata-rata nasional akibat perubahan jumlah pasar/provinsi pelapor.
Dampak (baris/seri terdampak): Seluruh dataset pada `data/raw/` dan pemetaan pada `data/region_mapping.csv`. Antarmuka Gradio kelak hanya menampilkan wilayah tetap "Sumatera Utara" (AC-F08.2, tanpa dropdown wilayah palsu).
Versi spesifikasi: data-specification.md 0.1 -> 0.2
```

---

### OD-03 — Tingkat Harga dan Satuan Baku

```text
[2026-12-11] Keputusan: OD-03 — Menetapkan tingkat harga Konsumen (`price_level = konsumen_eceran`) dalam satuan Rupiah per kilogram (`Rp/kg`, kode internal `unit = kg`).
Alasan: Sesuai kebutuhan aplikasi bagi pengguna akhir dan ketersediaan data seragam pada Sumber A (`level=3`, kolom `tingkat_harga = Konsumen`, kolom `satuan = Rp/kg`). Pada Sumber B pembanding digunakan `price_type_id=1` (`Konsumen (Pasar Tradisional)`, terverifikasi `denomination: "kg"` pada `GetRefCommodityAndCategory`). Kedua tingkat harga dari kedua sumber tidak dicampur ke dalam satu seri waktu karena berbeda definisi survei dan cakupan pasar.
Dampak (baris/seri terdampak): Seluruh 3 seri target Sumber A dan 4 seri pembanding Sumber B. Tidak diperlukan konversi satuan (mis. butir ke kg pada telur) karena seluruh seri sudah berunit Rp/kg.
Versi spesifikasi: data-specification.md 0.1 -> 0.2
```

---

### OD-04 — Daftar Komoditas dan Pemetaan Nomenklatur Sumber

```text
[2026-12-11] Keputusan: OD-04 — Menetapkan 3 komoditas target pemodelan pada Sumber A: `Beras Medium` (`beras_medium`), `Cabai Merah Keriting` (`cabai_merah_keriting`), dan `Telur Ayam Ras` (`telur_ayam_ras`), serta melarang penggabungan atau penyamaan definisi dengan varian lain maupun dengan komoditas PIHPS BI.
Alasan:
  1. Pada tabel HTML portal Kementan terdapat varian berbeda seperti `Beras Medium`, `Beras Medium Non SPHP`, `Beras SPHP`, `Beras Premium`, serta `Cabai Merah Besar` dan `Cabai Merah Keriting`. Proyek menetapkan persis `Beras Medium`, `Cabai Merah Keriting`, dan `Telur Ayam Ras`.
  2. Pada sumber pembanding PIHPS BI, beras kualitas sedang terpecah menjadi `Beras Kualitas Medium I` (korelasi dengan Beras Medium Kementan hanya 0,1995) dan `Beras Kualitas Medium II` (korelasi 0,2198); telur tercatat sebagai `Telur Ayam Ras Segar` (selisih rata-rata -Rp 2.649,71/kg terhadap Kementan); dan `Cabai Merah Keriting` PIHPS hanya mencakup pasar tradisional hari kerja (MAE antar sumber Rp 2.513,09/kg). Karena perbedaan definisi, mutu, dan metodologi pencacahan tersebut, seluruh komoditas PIHPS BI dipetakan ke ID terpisah (`is_modeling_target = false`) dalam `data/commodity_mapping.csv`.
Dampak (baris/seri terdampak): Pemetaan eksplisit 7 komoditas (3 target pemodelan Sumber A + 4 pembanding Sumber B) pada `data/commodity_mapping.csv`. Pemeriksaan V04 akan memblokir jika muncul nama komoditas di luar tabel pemetaan.
Versi spesifikasi: data-specification.md 0.1 -> 0.2
```

---

### Tata Kelola Raw Data, Integritas Manifest, dan Kebijakan Komit (`OA-06`)

```text
[2026-12-11] Keputusan: Tata Kelola Raw Data & OA-06 — Mempertahankan ke-7 berkas aktual di `data/raw/*.csv` tanpa memindahkan atau memodifikasi isinya, melindunginya dengan `data/raw/MANIFEST.csv` (SHA-256) serta `scripts/verify_raw_manifest.py`, mewajibkan mode `--versioned` pada `scripts/fetch_datasets.py`, dan mengecualikan `data/raw/`, `data/processed/`, serta `models/` (`*.joblib`) dari repositori publik melalui `.gitignore`.
Alasan:
  1. Ketujuh berkas di `data/raw/` sudah diakuisisi pada 2026-12-11 dengan skema seragam 11 kolom yang tetap menyimpan `tanggal_raw` dan `harga_raw` asli sumber. Memindahkan/mengubah berkas tersebut berisiko melanggar prinsip immutability.
  2. Sebelumnya `scripts/fetch_datasets.py` menimpa berkas saat dijalankan ulang; kini diubah menggunakan penciptaan file eksklusif (`open("x")`) dan menolak berjalan tanpa flag `--versioned` apabila berkas target sudah ada.
  3. Sesuai keputusan pemilik proyek pada 11 Desember 2026 dan fakta bahwa lisensi formal kedua sumber berstatus NOT VERIFIED (dan PIHPS BI mencantumkan "Semua Hak Dilindungi"), `data/raw/`, data hasil preprocessing (`data/processed/`), dan model artifacts (`models/`, `*.joblib`) tidak boleh masuk ke repositori publik maupun didistribusikan ulang.
Dampak (baris/seri terdampak): `.gitignore`, `data/raw/MANIFEST.csv`, `scripts/verify_raw_manifest.py`, `scripts/fetch_datasets.py`, dan `docs/data-specification.md`.
Versi spesifikasi: data-specification.md 0.2 -> 0.2.1
```

---

## 3. Keputusan Pemodelan (Finalisasi `ml-specification.md` v0.1 → v0.2, 2026-12-12)

> Dasar: `docs/eda-report.md` (EDA 2026-12-11). Belum ada model yang dilatih dan belum ada metrik model yang dihitung pada saat keputusan-keputusan ini dicatat. Angka naive dari EDA hanya tolok ukur kewajaran.

### OD-06 — Kebijakan Data Hilang dan Toleransi Jendela Fitur

```text
[2026-12-12] Keputusan: OD-06 — Menetapkan imputasi `ffill(limit=3)` kausal yang diterapkan PER CELAH (celah > 3 hari tidak diisi sama sekali, selaras data-specification §7.2 pola C) dan `nan_tolerance_in_window = 0`.
Alasan:
  1. EDA: Sumber A hanya memiliki 3 celah (4 hari, 0,3721% dari 1.075 hari): 2024-12-25..26, 2025-01-01, 2026-01-01; identik pada ketiga komoditas; celah maksimum 2 hari; 0 hari Sabtu/Minggu hilang.
  2. Tanpa imputasi, 4 hari tersebut membuang 41 baris pasca-warmup tambahan (baris layak 1.004). Dengan ffill(limit=3), baris layak = 1.045 (tanggal layak pertama 2024-01-31), imputasi 0,37% (< batas 10%).
  3. pandas `ffill(limit=3)` mengisi 3 sel pertama dari celah yang lebih panjang; ini bertentangan dengan pola C data-spec. Implementasi wajib per celah (tes T18). Pada data aktual tidak ada perbedaan, tetapi kode harus benar untuk data yang diperbarui.
  4. `nan_tolerance_in_window = 0` ditegakkan oleh `min_periods` = ukuran jendela; baris dengan NaN pada fitur/target dibuang, tidak diisi.
Dampak (baris/seri terdampak): 3 seri target; 4 baris tanggal imputasi per seri; 1.045 baris layak per seri.
Versi spesifikasi: ml-specification.md 0.1 -> 0.2 (§4.3); data_spec_config.yaml sudah konsisten (ffill_limit_days: 3, nan_tolerance_in_window: 0).
```

### OML-02 — Target Imputasi Tidak Dipakai sebagai Label maupun Evaluasi

```text
[2026-12-12] Keputusan: OML-02 — `exclude_imputed_targets = true`: tanggal berstatus imputed_ffill tidak dipakai sebagai label latih dan tidak dipakai sebagai aktual pada pasangan evaluasi (per pasangan (T,h)). Nilai imputasi tetap boleh menjadi nilai riwayat pada fitur lag/rolling baris lain. Analisis sensitivitas dengan target imputasi tetap dilaporkan.
Alasan: Target hasil ffill mudah ditebak naive dan menggelembungkan kualitas semu. EDA: hanya 4 hari imputasi (bukan pola akhir pekan sistematis), sehingga pengecualian tidak mengurangi jumlah pasangan evaluasi secara berarti.
Dampak (baris/seri terdampak): Seluruh 4 tanggal imputasi jatuh pada blok latih -> label latih 731 - 4 = 727 baris; validasi dan uji tidak terpengaruh (n_h = 151 per horizon; hasil dengan/tanpa pengecualian harus identik, selisih = alarm bug/data berubah). Hanya lipatan CV 1 terpengaruh (target 2026-01-01, maks 7 pasangan).
Versi spesifikasi: ml-specification.md 0.1 -> 0.2 (§4.3, §8.2 butir 4).
```

### OD-07 — Tanggal Batas Split Kronologis

```text
[2026-12-12] Keputusan: OD-07 — Menetapkan batas absolut: train_end = 2026-01-30, val_end = 2026-07-06, test_end = 2026-12-10. Blok target: latih 2024-01-31..2026-01-30 (731 hari), validasi 2026-01-31..2026-07-06 (157 hari), uji 2026-07-07..2026-12-10 (157 hari). Origin: 151 per blok validasi dan uji (validasi T 2026-01-30..2026-06-29; uji T 2026-07-06..2026-12-03). CV kronologis: 4 lipatan expanding-window, blok evaluasi 60 hari (54 origin), lipatan terakhir berakhir pada val_end.
Alasan: n_cal = 1.045 hari target layak; aturan ml-spec §7.2: uji = max(ceil(0,15*1045)=157, 66), validasi = max(157, 36), latih = 731 (>= 200, Gerbang 1). Origin uji 151 >= 60. Tanggal dihitung dari aritmetika kalender atas ukuran blok, tanpa melihat metrik apa pun. Tanggal absolut menjaga set uji tetap stabil jika data diperbarui kelak (data baru tidak masuk evaluasi v0.2; perubahan batas butuh entri keputusan baru dan dilarang setelah melihat metrik uji).
Dampak (baris/seri terdampak): 3 seri target (identik). Blok uji berakhir pada Desember 2026 parsial (1-10 Des); dinyatakan di laporan.
Versi spesifikasi: ml-specification.md 0.1 -> 0.2 (§7.2-7.4). Proyeksi ini wajib diverifikasi ulang pada Langkah 2 (tes T20).
```

### Fitur dan Ablasi — Finalisasi Rancangan

```text
[2026-12-12] Keputusan: Mengunci katalog 9 fitur (lag_1, lag_7, lag_14, lag_30, rolling_mean_7, rolling_mean_14, rolling_std_7, day_of_week, month); fitur dihitung penuh oleh satu fungsi, model memakai subset terurut (spec.feature_names). Mempertahankan ablasi E1 (diff_lag1, RF/GB), E2 (tanpa month), E3 (tanpa day_of_week; LR/RF/GB). Protokol berurutan pada validasi dengan hiperparameter awal: E1 dulu (adopsi bila MAE_macro <= 0,98 x B0), lalu E2/E3 terhadap B1 (fitur dibuang bila MAE_macro <= 1,02 x B1), varian gabungan E2+E3 dievaluasi sekali; hasil B* dikunci sebelum tuning. Kandidat lag_2/lag_3, rolling_std_14, rolling_mean_30, dan selisih turunan DITUNDA (tidak di v0.2).
Alasan: EDA mendukung penyertaan fitur (ACF level lag 1/7/14/30 tinggi; ACF delta_1d lag 1 = -0,35 Beras, +0,21 Cabai, -0,35 Telur; day_of_week signifikan hanya pada delta_1d Beras dan Cabai; pola bulanan tidak konsisten antartahun), tetapi itu bukan bukti manfaat — manfaat hanya dibuktikan pada validasi. Kekhawatiran v0.1 bahwa day_of_week adalah artefak imputasi akhir pekan tidak berlaku (0 hari akhir pekan hilang). Kriteria 2% mengikuti tie_band_rel (K6) agar model lebih sederhana menang pada seri statistik. Kombinasi lain tidak dijalankan untuk membatasi jumlah perbandingan pada validasi pendek (~22 minggu independen).
Dampak (baris/seri terdampak): 3 seri x (LR, RF, GB). Menentukan OML-01 dan OML-05 pada Langkah 6 (hasil BELUM ada).
Versi spesifikasi: ml-specification.md 0.1 -> 0.2 (§4.1, §4.5, §5.5).
```

### OA-01 — Kontrak `ForecastSpec` — `SUPERSEDED` (entri historis, jangan dipakai sebagai kontrak aktif)

> **STATUS: SUPERSEDED (2026-12-12)** oleh entri **"OA-01 (koreksi kontrak) — `train_target_min/max` → `train_price_min/max`"** di Bagian 4. Keputusan inti (`recursive_forecast` menerima `ForecastSpec`) **tetap berlaku**; yang digantikan hanya nama dan semantik field rentang (`train_target_min/max` → `train_price_min/max`). Teks di bawah dipertahankan apa adanya sebagai riwayat.

```text
[2026-12-12] Keputusan: OA-01 — recursive_forecast(history, spec: ForecastSpec, horizon=7) menggantikan parameter bundle: ModelBundle pada ml-spec §6.2. ForecastSpec memuat series_id, estimator, feature_names (subset terurut katalog), target_mode, unit, algorithm, model_version, train_target_min, train_target_max (sesuai architecture.md §4.3). ModelBundle.to_spec() menghasilkan spec. Pemeriksaan kecocokan artefak-dengan-seri dipindah ke registry/service (sebelum to_spec()); forecasting memeriksa invarian spec.
Alasan: Evaluasi memakai model di memori pada setiap origin/lipatan tanpa menyimpan ke disk, dan forecasting.py tidak bergantung pada format artefak (DR-03, DR-04). Hanya penyempitan tipe argumen; perilaku rekursif tidak berubah. Dilakukan atas instruksi finalisasi ML Specification v0.2 (2026-12-12), selaras rekomendasi architecture.md §4.3 / implementation-plan (KK-03: setuju).
Dampak (baris/seri terdampak): src/forecasting.py, src/schemas.py, evaluate.py, tes T19. Tabel OA/KK pada architecture.md, implementation-plan.md, dan task-breakdown.md BELUM diperbarui (di luar cakupan keputusan ini) dan masih menampilkan status menunggu persetujuan.
Versi spesifikasi: ml-specification.md 0.1 -> 0.2 (§6.2, §11).
```

### Perubahan Kecil Lain pada ML Specification v0.2

```text
[2026-12-12] Keputusan: (a) Alarm leakage skill MAE_1 vs naive diperketat dari > 50% menjadi > 25% (alarm, bukan kriteria pemilihan). (b) Aturan tie-break tuning: bila dua konfigurasi teratas berselisih <= 2% MAE_macro validasi, pilih yang MAE_macro rata-rata CV terendah. (c) Urutan kerja: ablasi -> kunci B* -> tuning. (d) Tolok ukur naive EDA dimasukkan (ml-spec §8.4) hanya untuk uji kewajaran, bukan target.
Alasan: (a) autokorelasi delta_1d lag 1 hanya -0,35/+0,21/-0,35 sehingga ruang perbaikan satu langkah terhadap naive kecil; (b)-(c) mengendalikan jumlah perbandingan dan komputasi.
Dampak (baris/seri terdampak): Seluruh seri. Tidak ada metrik model yang dilihat sebelum keputusan ini.
Versi spesifikasi: ml-specification.md 0.1 -> 0.2.
```

### OML-08 — DITUTUP (disetujui)

```text
[2026-12-12] OML-08 yang semula dicatat TERBUKA pada entri ini telah DISETUJUI pemilik proyek dan ditutup. Keputusan lengkap, alasan, dan ketentuan yang tetap berlaku ada di Bagian 4 ("OML-08 — Persetujuan Pemilik Proyek untuk Pemodelan Lokal"); tidak diduplikasi di sini.
```

### Status OML-01 … OML-07 setelah v0.2

| ID | Status | Catatan |
|---|---|---|
| OML-01 | Terbuka (eksperimen) | Aturan adopsi E1 final; hasil menunggu validasi |
| OML-02 | **DITETAPKAN** | `exclude_imputed_targets = true` |
| OML-03 | Terbuka | Kebijakan artefak akhir (`refit_scope`) |
| OML-04 | Terbuka | Bergantung hasil validasi |
| OML-05 | Aturan keputusan ditetapkan, hasil terbuka | E2: buang `month` bila `MAE_macro` <= 1,02 x B1 |
| OML-06 | Dipertahankan (usulan) | Dipilih per seri |
| OML-07 | Dikunci pra-validasi | 5%, 75%, 1,10, 2% (+ alarm 25%); ubah hanya sebelum Langkah 8 |

---

## 4. Revisi Terarah ML Specification v0.2 → v0.2.1 (2026-12-12)

> Tidak mengubah algoritma, fitur, tanggal split, hasil EDA, maupun dataset. Belum ada preprocessing, training, atau tuning yang dijalankan; belum ada metrik model. Entri ini melengkapi/mengoreksi Bagian 3 (entri Bagian 3 tidak ditulis ulang; bila bertentangan, entri ini yang berlaku).

### OML-08 — Persetujuan Pemilik Proyek untuk Pemodelan Lokal (menggantikan status "TERBUKA" pada Bagian 3)

```text
[2026-12-12] Keputusan: OML-08 — Pemilik proyek MENYETUJUI preprocessing, training, dan evaluasi model secara lokal dalam ruang lingkup eksperimen akademik. Status lisensi formal dan sinkronisasi Kementan-Bapanas TETAP `NOT VERIFIED`; Gerbang 0 formal TETAP belum lulus.
Alasan: Memperluas otorisasi terbatas 2026-12-11 (`SIAP EDA DENGAN PEMBATASAN`) dari tahap EDA ke tahap pemodelan lokal agar implementasi dapat berjalan. Ini persetujuan pengelolaan risiko oleh pemilik proyek (`APPROVED BY PROJECT OWNER`), BUKAN kelulusan Gerbang 0 formal, BUKAN lisensi, dan BUKAN izin penyedia data. Kedua hal dicatat terpisah agar persetujuan tidak dibaca sebagai verifikasi.
Ketentuan yang tetap berlaku: data/raw/, data/processed/, models/ dan *.joblib tidak boleh dipublikasikan, didistribusikan ulang, atau masuk repositori publik; atribusi sumber wajib; dilarang klaim sinkronisasi/kesetaraan Kementan-Bapanas tanpa bukti; PIHPS BI hanya pembanding deskriptif terpisah. Gerbang 1 (kualitas data) tetap harus PASS pada Langkah 0.
Dampak (baris/seri terdampak): Langkah 0-1 alur pengembangan tidak lagi tertahan OML-08; Langkah 0 mencatat pengecualian ini dan tetap menjalankan Gerbang 1. Seluruh 3 seri target.
Versi spesifikasi: ml-specification.md 0.2 -> 0.2.1 (§0 butir 2, §12 Langkah 0, §17).
```

### OA-01 (koreksi kontrak) — `train_target_min/max` → `train_price_min/max`

```text
[2026-12-12] Keputusan: Mengganti nama dan mempertegas semantik field ForecastSpec/metadata: `train_target_min`/`train_target_max` -> `train_price_min`/`train_price_max`. Keduanya = min/max HARGA AKTUAL (Rp/unit, status observed) pada baris label latih estimator tersebut, selalu dalam skala harga, termasuk saat `target_mode = diff_lag1`. Flag `out_of_train_range` diperiksa terhadap harga hasil rekonstruksi (lag_1 + perubahan prediksi) pada setiap langkah, bukan terhadap keluaran mentah estimator. `ModelBundle.to_spec()` memetakan metadata["train_price_min"/"train_price_max"]. Invarian: keduanya None atau keduanya ada dengan 0 < min <= max; horizon 1..7.
Alasan: Nama lama ambigu — pada `diff_lag1` label latih adalah perubahan harga (y(t) - lag_1(t)); jika "target" ditafsirkan sebagai label, rentangnya berupa selisih harga dan membandingkannya dengan harga rekonstruksi akan salah (flag palsu/terlewat). Kontrak harus tetap benar untuk kedua `target_mode`.
Dampak (baris/seri terdampak): schemas.py, forecasting.py, metadata artefak, tes T19. Dokumen turunan (architecture.md §4.3, implementation-plan.md, task-breakdown.md) telah disinkronkan pada 2026-12-12 (lihat entri "Sinkronisasi OA-01 / KK-03" di bawah); entri OA-01 pada Bagian 3 menyebut nama lama dan berstatus SUPERSEDED oleh entri ini.
Versi spesifikasi: ml-specification.md 0.2 -> 0.2.1 (§6.2, §6.4, §11, §14 T19).
```

### Definisi `MAE_macro` dan arah selisih bootstrap

```text
[2026-12-12] Keputusan: (a) MAE_macro = rata-rata sederhana MAE_h untuk h = 1..7, untuk SATU seri, SATU model/konfigurasi, dan SATU blok evaluasi (validasi/uji/lipatan CV); RMSE_macro dan MAPE_macro sama. Tidak ada pencampuran antarkomoditas, antarmodel, atau antarblok; rata-rata lintas lipatan CV (tie-break tuning) adalah rata-rata MAE_macro per lipatan untuk seri dan model yang sama. (b) Selisih bootstrap: dMAE = MAE_model - MAE_naive (pada MAE_macro, bootstrap berpasangan pada origin, moving block). Batas atas CI 95% dMAE < 0 = penurunan error terhadap naive; skill = -dMAE / MAE_naive.
Alasan: v0.1/v0.2 menyebut "selisih MAE terhadap naive" tanpa arah sehingga syarat "batas atas CI < 0" ambigu (bisa terbaca terbalik), dan "macro" belum menegaskan unit agregasinya. Dengan 3 komoditas berskala Rp sangat berbeda, rata-rata lintas komoditas tidak bermakna untuk pemilihan.
Dampak (baris/seri terdampak): Aturan K2-K6, adopsi E1-E3, tuning, kategori "lebih baik/setara/lebih buruk" (§9.2). Ambang numerik (5%, 2%, dst.) tidak berubah.
Versi spesifikasi: ml-specification.md 0.2 -> 0.2.1 (§8.1, §8.2 butir 3 dan 6, §9.2).
```

### Tes T06 disesuaikan dengan batas horizon 7

```text
[2026-12-12] Keputusan: T06 diganti: seluruh pemeriksaan lewat kontrak publik recursive_forecast dengan horizon <= 7 — (a) dummy lag_1+1, (b) dummy rolling_mean_7 terhadap hitungan manual independen, (c) dummy konstanta +1 pada diff_lag1, (d) dummy lag_7 (selalu bersumber dari aktual untuk h <= 7), (e) horizon=1 = elemen pertama horizon=7, (f) horizon 0 dan 8 ditolak tanpa angka. Pemeriksaan "langkah ke-8+ memakai nilai prediksi sebagai sumber lag_7" dihapus.
Alasan: Kontrak membatasi horizon maksimum 7, sehingga langkah ke-8 tidak dapat dijalankan lewat antarmuka publik; selain itu lag_7 pada h <= 7 tidak pernah bersumber dari prediksi. Propagasi prediksi tetap teruji lewat lag_1 dan rolling_mean_7 di dalam horizon yang didukung.
Dampak (baris/seri terdampak): tests (T06). Perilaku forecasting tidak berubah.
Versi spesifikasi: ml-specification.md 0.2 -> 0.2.1 (§14 T06).
```

### Alarm leakage 25% — dipertahankan sebagai heuristik (menggantikan alasan pada Bagian 3, "Perubahan Kecil Lain" butir a)

```text
[2026-12-12] Keputusan: Ambang 25% skill MAE_1 vs naive dipertahankan sebagai heuristik pemicu investigasi. Klaim bahwa ACF delta_1d lag 1 menunjukkan "ruang perbaikan kecil" sebagai batas peningkatan model DIHAPUS dari dokumen. Alarm bukan bukti otomatis leakage, bukan batas teoretis, dan bukan kriteria pemilihan; melewatinya hanya mewajibkan pemeriksaan kode/tes (T01-T05, K1-K15); skill di bawah 25% tidak membuktikan ketiadaan leakage.
Alasan: ACF delta_1d (-0,35/+0,21/-0,35) hanya statistik deskriptif atas struktur linear jangka pendek; ia tidak membatasi akurasi model multi-fitur/non-linear. Ambang tetap berguna sebagai pemicu karena lebih sensitif daripada 50% (v0.1) dan ditetapkan sebelum melihat metrik apa pun.
Dampak (baris/seri terdampak): ml-spec §10.2, komentar `leakage_alarm` di §13. Nilai ambang tidak berubah.
Versi spesifikasi: ml-specification.md 0.2 -> 0.2.1.
```

### Status keputusan terbuka setelah v0.2.1

| ID | Status |
|---|---|
| OML-08 | **DISETUJUI PEMILIK PROYEK** (bukan kelulusan Gerbang 0 formal; lisensi/sinkronisasi `NOT VERIFIED`) |
| OML-01, OML-03, OML-04 | Terbuka (tidak berubah) |
| OML-02, OD-06, OD-07 | Ditetapkan (tidak berubah) |
| OA-01 / KK-03 | **DISETUJUI / FINAL** dengan koreksi nama field (`train_price_min/max`); entri OA-01 lama (Bagian 3) = SUPERSEDED; dokumen turunan sudah disinkronkan |

### Perbaikan konsistensi v0.2.1 (tanpa perubahan keputusan teknis)

```text
[2026-12-12] Keputusan: (a) Pembuka ml-spec §0 butir 2 diselaraskan dengan OML-08: Gerbang 1 wajib PASS; Gerbang 0 formal boleh tetap NOT VERIFIED hanya dengan persetujuan pemilik proyek untuk eksperimen akademik lokal, dan pengecualian itu tidak berarti Gerbang 0 formal PASS. (b) Seluruh `ml_spec_version` pada contoh metadata dan ml_config.yaml menjadi "0.2.1". (c) Contoh `train_price_min/max` memakai placeholder null berpasangan (bukan 0.0); artefak model hasil training wajib menyimpan harga aktual positif (min <= max) dan ditolak jika null, tidak berpasangan, <= 0, atau min > max (ml-spec §11, T12). (d) Entri OML-08 "TERBUKA" di Bagian 3 ditutup dengan penunjuk ke Bagian 4 agar tidak ada status ganda.
Alasan: 0.0 pada contoh dapat disalin sebagai nilai nyata dan melanggar invarian 0 < min; penyebutan Gerbang 0/1 "lulus" pada pembuka bertentangan dengan OML-08; versi metadata harus mengikuti versi dokumen agar pemeriksaan konsistensi artefak (architecture §9.4) tidak salah.
Dampak (baris/seri terdampak): ml-specification.md §0, §11, §13, §14 (T12), §19. Tidak ada perubahan algoritma, fitur, split, atau ambang.
Versi spesifikasi: ml-specification.md 0.2.1.
```

### Sinkronisasi OA-01 / KK-03 ke dokumen turunan (2026-12-12)

```text
[2026-12-12] Keputusan: Menyinkronkan kontrak ForecastSpec OA-01 dan status KK-03 pada architecture.md (§4.3, alur pemuatan artefak/validate_metadata, metadata minimal, W-OUT-OF-RANGE, tabel Keputusan Arsitektur OA-01), implementation-plan.md (tahap 2.3, catatan OA-01, tabel KK-03, sinkronisasi dokumen), dan task-breakdown.md (T0.3, T2.5, T2.6/DoD, T2.x verifikasi KK-03, sinkronisasi dokumen, tabel KK-03) dengan ml-specification.md v0.2.1. OA-01 dan KK-03 = DISETUJUI. Field aktif: train_price_min/train_price_max = min/max harga aktual (Rp/unit) pada label latih yang diamati, terlepas dari target_mode. out_of_train_range diperiksa terhadap harga hasil rekonstruksi, bukan delta. Artefak model hasil training wajib memiliki kedua nilai positif dengan min <= max; null berpasangan hanya sah pada spec tanpa informasi rentang (mis. naive/dummy uji). Entri OA-01 lama di Bagian 3 ditandai SUPERSEDED dan dipertahankan sebagai riwayat.
Alasan: Menghilangkan ketidaksinkronan kontrak antar dokumen sebelum implementasi (schemas.py, forecasting.py) agar tidak ada dua nama/semantik field. ml-specification.md v0.2.1 menjadi acuan utama.
Dampak (baris/seri terdampak): Hanya dokumentasi; tidak ada perubahan algoritma, fitur, evaluasi, konfigurasi eksperimen, atau data. Di architecture.md, validasi loading metadata kini menyatakan feature_names = subset terurut katalog (selaras ml-spec v0.2 §6.2/§11) dan memeriksa train_price_min/max.
Versi spesifikasi: architecture.md (revisi dokumen, tanpa penomoran versi baru), ml-specification.md 0.2.1 (acuan, tidak diubah).
Verifikasi T2.13 (2026-12-14; tanpa perubahan keputusan): implementasi aktif menggunakan `ForecastSpec.train_price_min/max` untuk menandai harga hasil rekonstruksi di luar rentang, dan tes kontrak memverifikasi semantik tersebut. Status OA-01/KK-03 tetap DISETUJUI/FINAL; pemeriksaan ini bukan keputusan model atau klaim performa.
```

---

## 5. Perbaikan Persiapan Sebelum Implementasi Pipeline (2026-12-12)

```text
[2026-12-12] Keputusan: (a) Memperbaiki format CSV: kolom `notes` terakhir pada `data/commodity_mapping.csv` baris 7 dan `data/region_mapping.csv` baris 3 diberi tanda kutip karena memuat koma. Nilai dan makna mapping tidak berubah (dibandingkan dengan salinan asli: identik). (b) `.gitignore`: `data/raw/` diganti `data/raw/*` + pengecualian `!data/raw/MANIFEST.csv` agar manifest dapat dilacak Git sesuai architecture.md, sementara seluruh dataset mentah tetap diabaikan; ditambah `data/reports/` agar keluaran turunan (EDA, audit, laporan kualitas) tidak terpublikasi; `data/processed/`, `models/`, `*.joblib` tetap diabaikan.
Alasan: (a) Parser CSV ketat membaca baris itu sebagai 12/8 kolom sehingga pemeriksaan V04 akan gagal. (b) Pola `data/raw/` mengabaikan direktori secara utuh sehingga pengecualian berkas di dalamnya tidak mungkin; manifest (hash, metadata sumber) perlu terlacak untuk reproduksibilitas, sedangkan data turunan berasal dari sumber yang lisensi redistribusinya NOT VERIFIED.
Dampak (baris/seri terdampak): 2 berkas mapping, `.gitignore`. Tidak ada perubahan dataset raw (verify_raw_manifest.py: PASS 7 berkas), kriteria Gerbang 1, atau keputusan teknis lain. Direktori proyek belum berupa repositori Git; aturan diuji di repositori sementara.
Versi spesifikasi: tidak ada perubahan (ml-specification.md 0.2.1, data-specification.md 0.2.1).
```

---

## 6. T0.1 — Fondasi Repositori dan Lingkungan (2026-12-12)

```text
[2026-12-12] Keputusan: (a) Lingkungan: Python 3.12.4 dengan venv lokal `.venv/` (tidak di Git). Dependensi langsung dipin di requirements.txt: pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, joblib 1.6.0, gradio 6.33.0, matplotlib 3.11.2, PyYAML 6.0.4, pytest 9.2.0. (b) pytest.ini mendaftarkan penanda leakage, unit, integration, architecture dengan --strict-markers. (c) Direktori fondasi dibuat sesuai architecture.md §2 (config/, data/processed/, models/, reports/figures/, logs/, src/ dengan __init__.py saja, tests/{unit,integration,fixtures}/); modul src/*.py lain dibuat saat dibutuhkan. (d) OA-07: dokumen spesifikasi ditempatkan di docs/ (sudah demikian; tidak ada pemindahan berkas). (e) README.md dan CHANGELOG.md dibuat sebagai kerangka.
Alasan: Python 3.14/3.15 terpasang di mesin tetapi belum tentu memiliki wheel stabil untuk seluruh dependensi (terutama Gradio, scikit-learn); 3.12 adalah versi minor stabil yang tersedia dan seluruh pustaka terpasang tanpa konflik (pip check bersih). Pin langsung (bukan lockfile transitif) mengikuti T0.1 "tanpa pustaka lain"; versi transitif dapat dibekukan kemudian bila dibutuhkan.
Dampak (baris/seri terdampak): Struktur repositori dan lingkungan saja. Tidak ada perubahan data/raw/ (verify_raw_manifest.py PASS 7 berkas), berkas mapping, kriteria Gerbang 1, atau spesifikasi. KK-01 (versi Python dan Gradio) baru terkonfirmasi penuh setelah smoke test T0.4; sementara dicatat sebagai pilihan awal.
Versi spesifikasi: tidak ada perubahan (ml-specification.md 0.2.1).
```

### T0.2 — `config.py` dan tiga berkas konfigurasi (2026-12-12)

```text
[2026-12-12] Keputusan: (a) config/ml_config.yaml (ml-spec v0.2.1 §13) dan config/app_config.yaml (architecture.md §11) dibuat dengan menyalin nilai [USULAN] apa adanya; data/data_spec_config.yaml yang sudah ada tidak diubah (memuat seluruh nilai data-spec §11 plus plausible_bounds_median_ratio). (b) src/config.py: load_config() -> Config immutable (pemetaan baca-saja, daftar menjadi tuple); validasi kunci wajib, tipe, dan batas struktural; konsistensi lintas-berkas (nilai yang sama pada data_spec dan ml: ffill_limit_days, nan_tolerance, min_history_days, ambang lonjakan harian, cv folds, exclude_imputed_targets; urutan tanggal split). Config.hash() = SHA-256 atas JSON kanonik ketiga konfigurasi efektif (tidak bergantung urutan kunci/komentar). (c) ConfigError sementara didefinisikan di src/config.py; dipindahkan ke hierarki errors.py pada T0.3.
Alasan: Memusatkan ambang (NFR-MNT-002, AP-07). Batas yang ada di kode hanya aturan bentuk (>= 0, pecahan dalam (0,1], rentang port TCP, himpunan nilai target_mode); tidak ada nilai ambang proyek di kode (dijaga tes). Konsistensi lintas-berkas mencegah dua sumber kebenaran yang menyimpang.
Dampak (baris/seri terdampak): Tidak ada perubahan nilai ambang, keputusan eksperimen, data raw, atau spesifikasi. Perubahan satu nilai konfigurasi mengubah hash (relevan untuk penguncian seleksi, ml-spec K10).
Versi spesifikasi: tidak ada perubahan (ml-specification.md 0.2.1).
```

### T0.3 — `errors.py` dan `schemas.py` (2026-12-12)

```text
[2026-12-12] Keputusan: (a) src/errors.py: FoodPriceError(code, user_message, hint, log_detail); OfflineError (ConfigError exit 4; DataValidationError, GateFailedError exit 2; LeakageTestFailedError, SelectionNotLockedError, LockViolationError exit 3) dan PredictionRefused (10 kelas online untuk E-SEL-001/002, E-DATA-001..004, E-ART-001..005, E-FOR-001); katalog pesan tunggal (CATALOG) untuk 13 kode E-* dan 6 kode W-*; E-UNEXPECTED hanya sebagai kode/ErrorInfo (tanpa kelas). ConfigError dipindah dari config.py ke errors.py dan diekspor ulang di config.py (perilaku T0.2 tidak berubah; 52 tes T0.2 tetap lulus). (b) src/schemas.py: dataclass frozen ForecastSpec (train_price_min/max; invarian ml-spec v0.2.1 §6.2), ForecastResult, ModelBundle (+to_spec()), PredictionResponse, PredictionOutcome, ErrorInfo, Warning. Katalog fitur untuk validasi ForecastSpec dibaca dari ml_config.yaml (bukan ditulis di kode).
Alasan: Satu tempat untuk teks pesan (architecture §10.3) dan kontrak tipe lintas modul. Pesan E-ART-004 ditulis "komoditas dan wilayah" (bukan "komoditas/wilayah") agar memenuhi DoD "tanpa karakter /". Kode teks kelas offline (E-CONFIG, E-GATE, dst.) adalah penamaan tambahan T0.3 karena architecture hanya menetapkan kode keluar. PredictionResponse tidak memuat field `banner` (HTML disusun presentation.render_banner dari warnings/ErrorInfo; service dilarang memformat HTML). ForecastSpec melempar ValueError; ModelBundle.to_spec() membungkusnya menjadi ArtifactMetadataError (E-ART-003) dan menolak train_price_min/max null pada artefak model.
Dampak (baris/seri terdampak): Hanya kode fondasi dan tes (58 tes baru; total 110 lulus). Tidak ada perubahan konfigurasi, ambang, keputusan eksperimen, data raw, atau spesifikasi.
Versi spesifikasi: tidak ada perubahan (ml-specification.md 0.2.1).
```

### T0.4 — Smoke test Gradio 6.33.0 (2026-12-12)

```text
[2026-12-12] Keputusan: Memverifikasi parameter Gradio yang diasumsikan UI spec §4 pada Gradio 6.33.0 (versi terpin; Python 3.12.4, Chrome headless). Metode: (1) introspeksi signature; (2) halaman sementara di luar repo dijalankan sebagai server; (3) fungsi dipanggil lewat gradio_client; (4) halaman dirender di Chrome headless dan dioperasikan oleh JS di dalam halaman (klik nyata, DOM, gaya terhitung), hasil dikirim ke server. Berkas smoke test sudah DIBUANG (tidak ada di repo).
HASIL — TERSEDIA (diverifikasi dirender dan berjalan):
  - Blocks(title), Row, Column(scale, min_width): dapat dirender.
  - Markdown berisi <div class="fp-callout fp-warn|fp-error|fp-info"> + <b>: HTML bertahan (sanitize_html bawaan), class ada di DOM; CSS kustom terpasang (border kiri 6 px terhitung); elem_id dan elem_classes tersedia.
  - Dropdown(label, info, value, allow_custom_value=False): label/info tampil; visible dapat diubah lewat event (wilayah tampil/sembunyi saat komoditas diganti). Nilai di luar daftar ditolak server (AppError "not in the list of choices").
  - Button(variant="primary"): kelas primary; interactive=False -> atribut disabled dan klik tidak memanggil server (0 panggilan); visible=False -> tidak ada di DOM.
  - click(..., trigger_mode="once"): dua klik berjarak 300 ms saat permintaan berjalan -> 1 panggilan server; trigger_mode="multiple" -> 2 panggilan. (Dua klik SINKRON dalam satu tick JS lolos dua kali; tidak relevan untuk pengguna manusia.) Nilai bawaan trigger_mode pada click sudah "once"; pada change "always_last".
  - Dataframe(interactive=False, headers, show_row_numbers): dirender dengan 7 baris; dobel-klik sel tidak memunculkan editor (tidak dapat diedit); tombol "Copy table data" tersedia. Input file tersembunyi bawaan Gradio ada di DOM tabel (tidak memengaruhi penyuntingan).
  - Plot menerima matplotlib.figure.Figure (OO API, tanpa pyplot): dirender sebagai gambar (lebar asli 900 px untuk figsize 9 in); API mengembalikan bentuk gambar webp (base64).
  - Accordion(label, open=False): tertutup di awal, isi tampil setelah label diklik.
  - Handler 6-tuple tetap: pada jalur gagal banner galat tampil, tabel kosong (DataFrame berkolom tetap, 0 baris), plot None -> kosong, info/metrik "" -> kosong.
  - queue(default_concurrency_limit=2), launch(server_name, server_port, share) dan mount_gradio_app(css, js): diterima dan berjalan.
HASIL — TIDAK TERSEDIA / DIGANTI:
  - Markdown(show_copy_button) dan Dataframe(show_copy_button): TypeError di 6.33.0 -> diganti buttons=["copy"] (Dataframe juga menerima "fullscreen"); keduanya diterima dan tombol salin muncul pada Dataframe.
  - Blocks(css=...) dan Blocks(theme=...): tidak error tetapi DIABAIKAN diam-diam (atribut css tidak tersimpan) -> css, theme, js, head diberikan ke launch(css=..., ...) atau gr.mount_gradio_app(css=...). CSS callout UI-07 harus lewat jalur ini.
  - trigger_mode bukan parameter Button; ia parameter event listener (Button.click(..., trigger_mode="once")) -> UI spec §3.5/§4.2 dibaca "pada click listener tombol Prediksi".
  - launch(show_api=...): TypeError di 6.33.0 (tidak dipakai UI spec §4; dicatat agar tidak dipakai di app.py).
DAMPAK untuk implementasi: (a) app.py memakai buttons=["copy"], launch(css=...), click(trigger_mode="once"). (b) Dengan allow_custom_value=False, nilai pilihan yang tidak ada ditolak OLEH Gradio sebelum handler berjalan; jalur E-SEL-002 (AC-F08.4) tetap harus diuji pada service.predict secara langsung, bukan lewat Gradio. (c) Tidak ada perubahan versi dependensi.
Batas bukti: pemeriksaan visual berupa DOM/gaya terhitung pada Chrome headless, bukan penilaian tata letak responsif di perangkat nyata; fokus pada kompatibilitas parameter dan kemampuan render/jalan. Tidak ada klaim tentang tampilan akhir.
Versi spesifikasi: tidak ada perubahan (ui-ux-specification.md 0.1 tetap; pengganti parameter dicatat di sini sesuai UI spec §4).
```

### KK-01 dan penutupan fase P0 — T0.5 (2026-12-12)

```text
[2026-12-12] Keputusan: KK-01 (versi Python dan Gradio yang dipin) DIPUTUSKAN: Python 3.12 (runtime yang diuji: 3.12.4) dan Gradio 6.33.0, dengan dependensi langsung terpin persis di requirements.txt: pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, joblib 1.6.0, gradio 6.33.0, matplotlib 3.11.2, PyYAML 6.0.4, pytest 9.2.0. Fase P0 (T0.1-T0.5) ditutup.
Alasan: Seluruh pustaka terpasang tanpa konflik (pip check bersih) pada Python 3.12.4, 110 tes lulus, dan smoke test T0.4 membuktikan komponen/parameter Gradio yang dibutuhkan UI spec §4 dapat dirender dan berjalan (pengganti parameter yang tidak tersedia dicatat pada entri T0.4). Keputusan diambil atas instruksi pemilik proyek pada penutupan P0.
Bukti penutupan: (1) pytest: 110 lulus (52 config, 12 errors, 46 schemas), nol gagal. (2) Config.hash() = 4cfbea65bc29948969d68818a4cfbf282f739e2df246d09dfbff61c6e70a73cb pada dua panggilan dalam satu proses, satu pemuatan ulang, dan satu proses terpisah (identik). (3) Delapan dependensi langsung berbentuk `nama==versi`; versi terpasang sama dengan pin. (4) Penanda leakage, unit, integration, architecture terdaftar (pytest --markers) dan --strict-markers aktif. (5) data/raw/ tidak berubah (verify_raw_manifest.py PASS 7 berkas). Batasan yang tidak berubah: Gerbang 1 per komoditas belum dijalankan secara resmi (T3); OML-08 bukan kelulusan Gerbang 0 formal.
Dampak (baris/seri terdampak): Dokumentasi dan status saja (task-breakdown, implementation-plan, README, CHANGELOG). Tidak ada perubahan versi dependensi, konfigurasi, kontrak, data, atau spesifikasi.
Versi spesifikasi: tidak ada perubahan.
```

### KK-04 — Pendaftaran berkas mentah dan lokasi `data/raw/` — T3.1 (2026-12-12)

```text
[2026-12-12] Keputusan: KK-04 DIPUTUSKAN pemilik proyek. (1) Berkas raw tetap DATAR di data/raw/ (tanpa subfolder per sumber). (2) `train prepare` read-only secara bawaan; hanya membaca lewat load_raw_manifest()/load_raw_dataset() (sha256 diverifikasi). (3) Berkas baru hanya didaftarkan lewat tindakan eksplisit register_raw_file(). (4) Manifest tetap 22 kolom data-spec §2.4. (5) "Periode sama" = identitas sumber + komoditas + wilayah + tingkat harga + tanggal awal dan akhir aktual. (6) Periode sama dengan sha256 berbeda didaftarkan sebagai `registered_variant` (berkas `{stem}__ambil-{YYYYMMDD_HHMMSS}.csv`, catatan di kolom notes); versi aktif TIDAK dipilih otomatis dan dicatat manusia di DECISIONS.md.
Menggantikan: task-breakdown T3.1 langkah 1 dan architecture.md §5.1 yang menulis `data/raw/<sumber>/` (sesuai kondisi aktual dan data-spec §2.3 yang berlaku untuk lokasi); frasa KK-04 "dipanggil `train prepare`" pada task-breakdown §13 dan implementation-plan.md diganti oleh butir (2)-(3).
Alasan: Tujuh berkas dan manifest sudah datar; pendaftaran otomatis di `prepare` berisiko menulis ulang pada setiap jalan ulang (T3.12 menuntut hasil identik). Varian sengaja tidak dipilih mesin karena memilih versi data adalah keputusan manusia (data-spec §2.4).
Dampak (baris/seri terdampak): Tidak ada perubahan pada 7 berkas raw maupun MANIFEST.csv (diverifikasi: verify_raw_manifest.py PASS 7 berkas; hash manifest sebelum/sesudah sama). Implementasi: src/data_loader.py, tests/unit/test_data_loader.py.
Catatan: pemilik implementation-plan.md (baris T3.1 dan KK-04) belum diselaraskan; task-breakdown dan architecture sudah. Format lebar hanya terdeteksi; pendaftarannya belum didukung (ditolak dengan pesan jelas) karena tidak ada berkas lebar saat ini. Hanya CSV (bukan XLSX).
Versi spesifikasi: tidak ada perubahan pada data-specification.md; task-breakdown 0.2.2 -> 0.2.3.
```

### KK-04 (perluasan) — snapshot beririsan, validasi metadata, dan integritas pendaftaran — T3.1 koreksi (2026-12-12)

```text
[2026-12-12] Keputusan: KK-04 DIPERLUAS pemilik proyek setelah review independen T3.1. (1) Perbandingan snapshot hanya pada identitas seri yang sama (source_name, commodity, region, price_level). (2) Rentang tanggal aktual identik + sha256 berbeda -> `registered_variant`; rentang berbeda tetapi beririsan -> `registered_overlap`; tidak beririsan (termasuk bersebelahan) -> `registered`. (3) Tidak ada snapshot yang dipilih atau digabung otomatis; `unresolved_variants()` mengelompokkan varian dan overlap (berantai) dan `load_raw_dataset()` menolak anggotanya kecuali `allow_undecided_variant=True`. (4) Registrasi ulang berkas yang sama hanya `already_registered` bila berkas di raw_dir masih ada dan sha256-nya cocok; hilang/berbeda -> DataValidationError tanpa pemulihan atau penimpaan otomatis. (5) Metadata pendaftaran wajib cocok dengan isi CSV (komoditas, wilayah, tingkat_harga, satuan, sumber; seragam satu nilai) dan dengan data/commodity_mapping.csv serta data/region_mapping.csv. (6) Baris manifest divalidasi penuh (22 kolom terisi kecuali notes, sha256 64 heksadesimal, angka bulat, tanggal ISO, method, nama berkas tanpa path); nama berkas tidak boleh memuat pemisah path dan hasil resolve() harus tetap di dalam raw_dir.
Menggantikan: butir (5) dan (6) pada entri "KK-04 — Pendaftaran berkas mentah dan lokasi data/raw/" (2026-12-12) hanya sejauh butir (5) kini juga mencakup rentang beririsan dan butir (6) kini dua status (variant/overlap); butir (1)-(4) entri itu tetap berlaku. Melengkapi data-specification.md §2.4 (kalimat "Pengambilan ulang"), yang ditambah paragraf snapshot beririsan (data-spec 0.2.1 -> 0.2.2).
Alasan: Review menunjukkan pengambilan ulang normal (tanggal akhir lebih baru) tidak memenuhi syarat "periode sama" sehingga lolos tanpa tanda dan berisiko menghitung ganda pada penggabungan; metadata yang diketik pemanggil bisa salah label tanpa terdeteksi; registrasi ulang melaporkan "sudah terdaftar" walau berkas raw hilang/rusak; manifest tidak divalidasi per baris sehingga galat mentah bisa muncul.
Dampak (baris/seri terdampak): Tidak ada perubahan pada 7 berkas raw maupun MANIFEST.csv (7 baris riil tetap lolos validasi baru dan verify_raw_manifest.py PASS; tidak ada overlap pada 7 berkas). Implementasi: src/data_loader.py, tests/unit/test_data_loader.py.
Catatan: temuan m-3 (hash dan parse dua kali baca), m-4 (retrieved_at tanpa zona waktu, requested start > end), m-5 (pesan BOM), serta observasi O-1..O-7 belum ditangani dan dicatat sebagai pekerjaan tertunda.
Versi spesifikasi: data-specification.md 0.2.1 -> 0.2.2; task-breakdown 0.2.3 -> 0.2.4.
```

### T3.2 — Preprocessing A: catatan keputusan implementasi (2026-12-12)

```text
[2026-12-12] Keputusan: T3.2 (data-spec §9 langkah 2-4) diimplementasikan di src/preprocessing.py dengan tiga fungsi murni terpisah. Pilihan implementasi yang dicatat: (1) Format tanggal diberikan PEMANGGIL secara eksplisit per sumber (contoh dari struktur berkas: Kementan `%d-%m-%Y`, PIHPS BI `%d/%m/%Y`); belum ada kunci format di konfigurasi, sehingga penetapan per sumber diserahkan ke orkestrasi (T3.8). Format wajib memuat %d, bulan (%m/%b/%B), dan %Y. (2) Nama bulan Indonesia mengikuti tabel data-spec §5.1; tabel itu menulis "Okt/Nov" sebagai satu butir (diduga salah ketik), maka Okt dan Nov diperlakukan sebagai dua bulan (10 dan 11). (3) Tanggal dibandingkan dengan tanggal retrieved_at dalam WIB (UTC+7); tanggal yang sama dengan retrieved_at sah, tanggal setelahnya BLOCK. (4) Kolom tanggal mentah dipertahankan; hasil parse masuk kolom baru `date` (datetime64[ns], nama sesuai Lapisan 1 data-spec §4.2).
Alasan: Format eksplisit menutup tebakan dayfirst; kegagalan parse dan tanggal masa depan harus menghentikan pipeline (V03), bukan menjadi NaT yang dibuang. Pemisahan tiga fungsi membuat setiap mekanisme dapat diuji sendiri.
Butuh keputusan pemilik proyek (tidak diputuskan sendiri): data-spec §9 langkah 3 meminta "samakan huruf besar/kecil untuk nama komoditas/wilayah". normalize_text menyediakan opsi `casefold` per kolom tetapi TIDAK menerapkannya secara bawaan, karena commodity_mapping.csv memakai huruf asli (mis. "Beras Medium") dan penyamaan hanya aman bila pemetaan T3.3 membandingkan tanpa membedakan huruf. Usulan: putuskan di T3.3 (casefold kedua sisi, atau pertahankan huruf asli).
Dampak (baris/seri terdampak): Tidak ada perubahan pada data/raw/ maupun skema. Tidak ada preprocessing dijalankan terhadap data riil.
Versi spesifikasi: tidak ada perubahan; task-breakdown 0.2.4 -> 0.2.5.
```

### T3.2 koreksi — keputusan pemilik proyek C-1..C-4 dan perbaikan review (2026-12-12)

```text
[2026-12-12] Keputusan: Pemilik proyek memutuskan setelah independent review T3.2. C-1: pencocokan nama komoditas dan wilayah TANPA membedakan huruf besar/kecil memakai `casefold()` sebagai KUNCI pencocokan; label kanonis dari mapping dipertahankan (pencocokan dilakukan di T3.3; normalize_text tidak menimpa huruf nilai secara bawaan dan opsinya memakai str.casefold()). C-2: tanggal hasil parse dinormalisasi ke tengah malam (setara .dt.normalize()) sebelum validasi masa depan; kolom mentah dipertahankan. C-3: retrieved_at `YYYY-MM-DD` diterima sebagai tanggal kalender Asia/Jakarta; datetime ISO ber-offset dikonversi ke Asia/Jakarta; datetime memuat waktu tanpa zona waktu DITOLAK; None/NaN/NaT/nilai tak valid ditolak; semua kegagalan DataValidationError berkode E-PRE-DATE. C-4: T3.2 memetakan nama kolom sumber ke field Lapisan 1 (data-spec §4.2); mapping NILAI komoditas/wilayah tetap T3.3.
Menggantikan: catatan "Butuh keputusan pemilik proyek" tentang casefold pada entri "T3.2 — Preprocessing A: catatan keputusan implementasi" (2026-12-12), dan frasa "samakan huruf besar/kecil untuk nama komoditas/wilayah" pada data-specification.md §9 langkah 3 (kini: pencocokan casefold, label asli tidak ditimpa). Butir (3) entri itu ("tanggal yang sama dengan retrieved_at sah, dibandingkan dalam WIB") tetap berlaku dan dilengkapi aturan C-3.
Implementasi: src/preprocessing.py (R-01 tahun di luar rentang 1677-09-21..2262-04-11 menjadi E-PRE-DATE dengan nomor baris dan nilai mentah, seluruh kategori masalah dilaporkan sekaligus; R-02 retrieved_at fail-closed; R-03 normalisasi tengah malam; R-04 karakter tak terlihat ditulis sebagai escape; R-05 max_examples bilangan bulat >= 1; R-06 columns/casefold berupa string tunggal ditolak; R-07 kolom duplikat ditolak di parse_date_column; R-08 str.casefold(); C-4 map_columns_to_layer1 dengan RAW_TO_LAYER1) dan tests/unit/test_preprocessing.py.
Cakupan C-4 (yang TIDAK dipetakan dan alasannya): hanya `komoditas`->`commodity_name_source` dan `wilayah`->`region_name_source` yang merupakan penggantian nama murni yang didukung spesifikasi (§4.1 dan §4.2: "Nama persis di sumber"). Tidak dipetakan karena nilainya turunan mapping/manifest atau tidak punya padanan eksplisit: `tingkat_harga` (-> price_level kanonis `konsumen_eceran` lewat mapping), `satuan` (-> unit `kg` lewat mapping), `harga_raw`/`harga_rp_kg` (-> price_idr, parse harga T3.3), `sumber` (label sumber, bukan source_name `kementan_panel`/`pihps_bi` dari manifest), `tanggal_unduh` dan `url_sumber` (retrieved_at berasal dari manifest; url_sumber tidak punya field Lapisan 1), serta `tanggal`/`tanggal_raw` (hasil parse menjadi `date`). Definisi pemetaan kolom ini belum cukup jelas untuk dipetakan lebih jauh; perlu konfirmasi pemilik proyek sebelum T3.3 memakainya.
Dampak (baris/seri terdampak): Tidak ada perubahan pada data/raw/ maupun skema manifest. Pemeriksaan baca-saja di memori terhadap 7 berkas riil (bukan preprocessing produksi): hasil parse tanggal sama dengan kolom `tanggal` pada semua berkas.
Tertunda: m-4 pada data_loader (retrieved_at tanpa zona di manifest, kini selaras dengan aturan C-3 di preprocessing tetapi belum diperketat di data_loader); R-09 (NFKD pada nama kolom non-Latin dan karakter U+00AD/U+200E/U+200F tidak dibuang).
Versi spesifikasi: data-specification.md 0.2.2 -> 0.2.3; task-breakdown 0.2.5 -> 0.2.6.
```

### T3.3 corrective — format angka ambigu (2026-12-13)

```text
[2026-12-13] Keputusan pemilik proyek: titik hanya sah sebagai pemisah ribuan dengan kelompok tiga digit; koma adalah pemisah desimal. Token bertitik dengan pengelompokan tidak valid (contoh 14.25) ditolak dengan DataValidationError; parser tidak menebak titik desimal. Menggantikan aturan parsing ambigu pada data-specification.md §5.2. Nilai mentah tetap dipertahankan.
Implementasi corrective: filter_scope juga menolak series_id yang tidak sama dengan gabungan commodity_id, region_id, dan price_level; tidak memperbaiki otomatis.
Dampak: tidak ada perubahan data/raw, mapping, atau konfigurasi.
Versi spesifikasi: data-specification.md 0.2.3 -> 0.2.4.
```

### T3.4 corrective — klasifikasi retrieved_at (2026-12-13)

```text
Klarifikasi pemilik proyek: tanggal-only ISO dibandingkan sebagai tanggal kalender Asia/Jakarta; timestamp ber-offset dibandingkan sebagai instant absolut. Jika kedua representasi tercampur, tanggal lokal Jakarta yang berbeda dapat diurutkan; pada tanggal lokal yang sama urutan provenance dianggap ambigu dan diblokir. Datetime dengan komponen jam tanpa zona waktu selalu ditolak, tidak diasumsikan UTC/lokal. Mengoperasionalkan keputusan T3.2 C-3 untuk pemilihan provenance T3.4 tanpa mengubah aturan parsing tanggal T3.2.
```

### T3.4 — Deduplikasi dan validasi nilai (keputusan pemilik proyek)

```text
Keputusan final: duplikat identik disimpan satu kali. Harga sama dengan perbedaan hanya provenance memakai retrieved_at terbaru dan seluruh provenance digabungkan ke step_log; timestamp tie/tidak valid atau metadata/identitas ambigu dihentikan untuk investigasi. Harga berbeda tidak dirata-rata atau dipilih otomatis.
Harga numerik <= 0 menjadi NaN dengan obs_status=invalid_removed. Token missing resmi T3.3 tetap NaN; teks nonnumerik tak dikenal tetap DataValidationError/fail-closed dari parser T3.3.
Outlier hanya ditandai jika observasi bersebelahan pada tanggal kalender, dengan outlier.daily_change_flag_pct dari konfigurasi. Harga tidak diubah; pasangan yang terpisah oleh gap dihitung di step_log.
Menggantikan ketentuan yang bertentangan pada data-specification.md §6 dan §7.3. Tidak mengubah T3.3, mapping/config, atau data raw.
```

### T3.6 — Quality checks dan QualityReport (2026-12-13)

```text
[2026-12-13] Keputusan pemilik proyek untuk spesifikasi T3.6: V07 memvalidasi konsistensi harga dan obs_status (observed/imputed_ffill wajib positif; missing/source_missing/invalid_removed wajib NaN; imputed_ffill wajib is_imputed=True; status sumber mempertahankan provenance). V09 raw availability per seri = tanggal unik berstatus missing, imputed_ffill, source_missing, atau invalid_removed / total hari kalender; <=15% PASS, >15% BLOCK. V10 memakai gap_length asli seluruh rentang seri: 0–7 PASS, 8–14 WARN, >14 BLOCK. V15 = hari imputed_ffill / total hari kalender per seri; <=10% PASS, >10% BLOCK. V14 sementara not_evaluated WARN sampai kriteria perubahan dan minimum observasi valid disetujui. V16 not_evaluated WARN sampai OD-05 final; tanggal dievaluasi dalam kalender Asia/Jakarta. V17 melaporkan irisan dan cakupan rentang tanpa threshold minimum. V03 memakai reference_date eksplisit pada QualityContext, tanpa jam sistem tersembunyi.
QualityReport CheckResult: check_id, status (pass/warn/block/not_evaluated), severity (WARN/BLOCK), message, details; block hanya severity BLOCK, warn hanya WARN, pass/not_evaluated mempertahankan severity pemeriksaan. V18 selalu WARN, not_evaluated bila PIHPS BI tidak tersedia/tidak sebanding, tidak pernah memblokir. QualityContext opsional menyediakan reference_date, info raw manifest/files, mapping, dan DataFrame PIHPS BI. run_checks(df,cfg,context=None) read-only dan deterministik; pemeriksaan BLOCK wajib yang tak dapat dievaluasi menghasilkan not_evaluated BLOCK (fail-closed); orchestrator yang menghentikan pipeline.
Menggantikan definisi/ketidakjelasan yang relevan pada data-specification.md §8.1, §8.3, §8.4 dan task-breakdown.md T3.6. OD-05 tetap pending; kriteria V14 tetap pending. Tidak mengubah konfigurasi atau data.
Dampak: kontrak laporan pemeriksaan kualitas untuk seri Layer 1.
Versi spesifikasi: data-specification.md 0.2.4 -> perubahan dokumentasi T3.6 (versi formal belum dinaikkan).
```

### OD-05 — Ambang Usia Data (2026-12-14)

```text
[2026-12-14] Keputusan pemilik proyek: OD-05 — menyetujui batas umur data: PASS bila umur <= 7 hari, WARN bila umur > 7 sampai dengan 30 hari, dan BLOCK bila umur > 30 hari. Ambang yang sama dipakai untuk V16 dan pemeriksaan staleness inference.
Definisi pengukuran: V16 membandingkan tanggal observasi asli valid terakhir dengan tanggal `retrieved_at` dalam kalender Asia/Jakarta (WIB); inference membandingkan tanggal observasi valid terakhir dengan tanggal kini dalam kalender Asia/Jakarta. Tanggal tepat pada batas 7 hari PASS; tepat 30 hari WARN.
Alasan: menyetujui usulan awal OD-05 yang telah tersimpan di `data/data_spec_config.yaml`, menjaga perilaku gerbang terhadap dataset yang tidak diperbarui, serta menyediakan peringatan sebelum data melewati batas blokir.
Implementasi: `quality.py` mengevaluasi V16 per seri dan memasukkan BLOCK V16 ke keputusan Gerbang 1. `inference.max_staleness_days_warn=7` dan `inference.max_staleness_days_block=30` sudah sesuai sehingga tidak diubah.
Menggantikan status PENDING dan usulan awal OD-05 pada Ringkasan Keputusan Terbuka; menggantikan pernyataan OD-05 pending pada entri keputusan T3.6 (2026-12-13), serta aturan [USULAN] staleness pada `data-specification.md` §8.1 dan §10.
Dampak: semua seri Kementan yang memakai V16 dan semua seri yang kelak diperiksa saat inference. Laporan quality terakhir memuat tiga seri target; tiap seri mempunyai tanggal observasi terakhir 2026-12-10 dan `retrieved_at` WIB 2026-12-11 (umur V16 = 1 hari). Laporan tersebut tetap FAIL karena kriteria V14 masih `not_evaluated`; tidak ada subset komoditas yang dinyatakan lolos.
Versi spesifikasi: data-specification.md 0.2.3 -> 0.2.4. Tidak ada perubahan data raw, manifest, skema Lapisan 1/2, atau nilai konfigurasi.
```

### OD-08 — Unit Model (2026-12-14)

```text
[2026-12-14] Keputusan pemilik proyek: OD-08 — menyetujui usulan satu model terpisah untuk setiap `series_id` (kombinasi komoditas, wilayah, dan tingkat harga). Setiap seri dilatih, dievaluasi, dipilih, dan direpresentasikan dengan artefak modelnya sendiri; data dari seri berbeda tidak digabung untuk melatih satu model bersama.
Keputusan ini menentukan unit model, bukan algoritma tertentu atau klaim performa. OML-06 tetap berstatus usulan di `ml-specification.md`; OD-08 tidak mengubah status keputusan tentang apakah algoritma harus sama atau boleh dipilih per seri.
Alasan: tiap `series_id` adalah target harga dan distribusi waktu yang berbeda, sehingga pelatihan dan evaluasi terpisah menjaga kecocokan model serta mencegah pencampuran seri.
Dampak: tiga seri cakupan saat ini menghasilkan tiga jalur pemodelan/artefak terpisah setelah masing-masing lulus Gerbang 1. Tidak ada model yang dilatih dan tidak ada metrik yang dihitung oleh keputusan ini.
Menggantikan status PENDING dan usulan awal OD-08 pada Ringkasan Keputusan Terbuka serta penanda [USULAN] OD-08 pada `ml-specification.md` §1. Tidak mengubah status OML-06.
Versi spesifikasi: `ml-specification.md` 0.2.1 -> 0.2.2; `ml_spec_version` pada konfigurasi dan metadata ikut diselaraskan. Tidak mengubah nilai parameter konfigurasi, data, split, fitur, atau protokol evaluasi.
```

### T3.12 — Kriteria V14 dan kelulusan Gerbang 1 (2026-12-14)

```text
[2026-12-14] Keputusan pemilik proyek: menetapkan kriteria V14 untuk menyelesaikan T3.12. V14 membandingkan median harga positif dalam 90 hari kalender sebelum dan 90 hari sesudah setiap tanggal kandidat. Harga `observed` dan `imputed_ffill` dapat menyumbang median; kecukupan data dihitung hanya dari observasi asli positif berstatus `observed`. Minimum tiap jendela = ceil(90 × (1 - gate.max_pct_missing_raw)) = 77 observasi, sehingga turunan minimum mengikuti batas kehilangan observasi Gerbang 1 yang sudah disetujui (15%), bukan threshold minimum baru yang tak berdasar. Kandidat muncul bila |median_sesudah - median_sebelum| / median_sebelum >= 15%; angka 15% berasal dari skrining 90-hari EDA T3.10 dan disimpan pada konfigurasi.
Perlakuan: tidak ada kandidat -> PASS/WARN; kandidat -> WARN/WARN dan ditinjau manual; cakupan atau observasi minimum tidak memadai -> not_evaluated/WARN. V14 tidak memblokir langsung, tetapi Gerbang 1 gagal-aman jika V14 not_evaluated. Setelah tinjauan manual T3.10, kandidat Cabai Merah Keriting ditafsirkan sebagai siklus harga/pasokan yang bergerak selaras dengan pembanding PIHPS (r=0,9577), bukan perubahan satuan/definisi/pelaporan yang belum terjelaskan. Kandidat V14 yang telah ditinjau tidak menggagalkan Gate; temuan pasar tetap dilaporkan.
Menggantikan pernyataan “kriteria V14 tetap pending” pada entri T3.6 (2026-12-13), keterangan V14 pending pada `docs/data-specification.md` v0.2.4 §8.1/§8.4, dan keterangan Gate 1 tertahan V14 pada `docs/task-breakdown.md` v0.2.12. Mengoperasionalkan Gate 1 tanpa mengubah definisi harga, data, threshold missing/gap/imputasi, atau cakupan seri.
Dampak: tiga seri saat ini dievaluasi per seri; laporan terakhir memberi Gate PASS untuk beras medium, cabai merah keriting, dan telur ayam ras. Cabai tetap memiliki WARN V14 yang sudah ditinjau; ketiganya memiliki V18 not_evaluated/WARN karena pembandingan otomatis tidak tersedia. Tidak ada model dilatih atau metrik model dihitung. Tidak ada perubahan data/raw atau manifest.
Versi spesifikasi: `docs/data-specification.md` 0.2.4 -> 0.2.5; `task-breakdown.md` 0.2.12 -> 0.2.13.
```

### DR-03 / Forecast configuration injection (2026-12-14)

```text
[2026-12-14] Keputusan pemilik proyek: forecasting menerima konfigurasi efektif melalui argumen keyword-only `cfg: Config`; `recursive_forecast(history, spec, horizon=7, *, cfg)` tidak membaca YAML atau memuat konfigurasi secara mandiri. Evaluator meneruskan objek konfigurasi yang sama yang dipakai menghitung horizon evaluasi.
Alasan: menjaga DR-03 (inti forecasting tanpa I/O) sekaligus memastikan inferensi memakai konfigurasi yang diberikan pemanggil, bukan membaca ulang konfigurasi saat prediksi. Keputusan dipilih pemilik proyek setelah konflik antara DR-03 dan implementasi load_config() ditemukan saat T2.12.
Menggantikan signature tanpa injeksi konfigurasi pada `docs/ml-specification.md` §6.2 dan `docs/architecture.md` §§3.2, 4.3; alur pemanggilan `docs/architecture.md` §6.2 juga diperbarui. Tidak mengubah aturan horizon, fitur, model, atau keluaran forecasting.
Dampak: `src/forecasting.py`, pemanggil evaluator, tes T2.5/T2.6/T2.9/T2.12, serta dokumentasi kontrak.
```

### T4.2 - Verifikasi split Gerbang 2 (2026-12-15T01:36:05+00:00)

```text
[2026-12-14] Verifikasi T4.2: config_hash=88ed4d217b02e1a5508b5be2a1a289672d70f913185b27fd55b763ee8dd6cb04; n_cal=1045; batas OD-07 dipertahankan.
Hasil per seri (calendar days / label Lapisan 2 layak / origin): {"beras_medium__sumut__konsumen_eceran": {"test": [157, 157, 151], "train": [731, 712], "validation": [157, 157, 151]}, "cabai_merah_keriting__sumut__konsumen_eceran": {"test": [157, 157, 151], "train": [731, 712], "validation": [157, 157, 151]}, "telur_ayam_ras__sumut__konsumen_eceran": {"test": [157, 157, 151], "train": [731, 712], "validation": [157, 157, 151]}}.
Keputusan pemilik proyek: T20 diperbarui dari estimasi 727 menjadi 712 baris label latih per seri, sesuai Lapisan 2 aktual; OD-07 (tanggal 2026-01-30 / 2026-07-06 / 2026-12-10) tidak berubah. Minimum latih, hari evaluasi, dan origin terpenuhi untuk semua seri.
Menggantikan angka proyeksi 727 pada ml-specification.md bagian 14 T20 dan aritmetika historis OD-06 untuk jumlah label aktual; kebijakan imputasi OD-06 tidak berubah. Entri dicatat sebelum pelatihan pertama.
Tidak ada model dilatih atau hasil evaluasi model dihitung.
```

### T4.4 - Bukti tinjauan Gerbang 2 (2026-12-14T14:57:59+00:00)

```text
[2026-12-14] Tinjauan Gerbang 2/H7 atas keluaran T4.2 dan T4.3; config_hash=89f57f4664f607aba3369e41cac8a4d9899f30d4517406e954915f92ed18c2d8.
Beras Medium, Cabai Merah Keriting, dan Telur Ayam Ras: Gerbang 1 PASS; masing-masing memiliki 712 label latih layak (minimum 200; margin +512), 157 hari validasi (minimum 36; margin +121) dengan 151 origin (minimum 30; margin +121), serta 157 hari uji (minimum 66; margin +91) dengan 151 origin (minimum 60; margin +91). Seluruhnya melampaui minimum; tidak ada seri yang perlu ditolak.
Batas OD-07 tetap train_end=2026-01-30, val_end=2026-07-06, test_end=2026-12-10. Bukti bertimestamp T4.2 (14:35:01 UTC) tercatat sebelum pemeriksaan CLI select pertama (14:50:21 UTC). T09 nyata tidak menemukan target lintas blok yang tumpang tindih.
[2026-12-14T15:03:26+00:00] Persetujuan pemilik proyek: hasil Gerbang 2 diterima dan P5 disetujui untuk dimulai.
Hasil tinjauan: lanjut ke P5. Tidak mengubah parameter, tanggal batas, cakupan seri, atau data.
Tidak ada parameter, tanggal batas, cakupan seri, atau data yang diubah; tidak ada model dilatih.
```

### T5.3 — Pemetaan parameter awal model ke konfigurasi (2026-12-15)

```text
[2026-12-15] Keputusan pemilik proyek: tambahkan bagian `initial` untuk Random Forest dan Gradient Boosting pada `config/ml_config.yaml`, dengan nilai persis dari `docs/ml-specification.md` §5.3–5.4. Random Forest: max_depth=None, min_samples_leaf=3, max_features=1.0; n_estimators=300, bootstrap=True, dan n_jobs=-1 tetap berasal dari `fixed`, seed dari `ml_config.seed`. Gradient Boosting: n_estimators=300, learning_rate=0.05, max_depth=3; loss=squared_error, subsample=0.8, min_samples_leaf=5 tetap berasal dari `fixed`, seed dari `ml_config.seed`.
Alasan: konfigurasi sebelumnya hanya menyimpan nilai fixed/grid dan tidak memiliki seluruh nilai awal pada spesifikasi; terutama GB 300 estimators tidak ada pada grid 200/400. Menambah pemetaan `initial` menjaga nilai model sesuai spesifikasi tanpa menulis parameter di kode dan tanpa mengubah ruang tuning.
Mengoperasionalkan `ml-specification.md` §5.3–5.4 pada konfigurasi; tidak mengganti atau mengubah nilai spesifikasi. Pemilik proyek memilih opsi ini setelah konflik konfigurasi teridentifikasi pada T5.3.
Dampak: model B0 untuk tiga seri memakai nilai awal spesifikasi; `config_hash` berubah, sehingga SplitPlan dan bukti Gerbang 3 harus diverifikasi ulang sebelum training.
Tidak mengubah data, fitur, tanggal split, ruang grid, seed, maupun kriteria seleksi.
Keputusan implementasi: Random Forest dilatih dengan `n_jobs` fixed dari konfigurasi ML, kemudian `n_jobs` prediksi validasinya diatur ke `app.runtime.rf_predict_n_jobs`. Ini hanya mengubah paralelisme saat recursive evaluation satu baris berulang, mengikuti pola performa pada `docs/architecture.md` §8.5; tidak mengubah estimator terlatih atau prediksi. Durasi `fit` tetap diukur sebelum pengaturan prediksi dan dicatat per seri/model/run.
```

---

### T5.4 — Kriteria alarm validasi (2026-12-15)

```text
[2026-12-15] Keputusan pemilik proyek: operasionalkan hanya kriteria alarm numerik yang sudah ditetapkan; jangan membuat ambang untuk “validasi jauh lebih baik daripada latih” atau “H1 hampir identik dengan aktual”.

Acuan: `ml-specification.md` §10.2 dan §13 menetapkan skill H1 vs naive >25% sebagai pemicu investigasi. Ini menggantikan angka >50% yang masih tertulis pada langkah T5.4 di `task-breakdown.md`. MAE tidak naik dari H1 ke H7 diartikan sebagai `MAE_h7 <= MAE_h1`. Kedua aturan adalah alarm investigasi, bukan bukti leakage atau kriteria seleksi.

Implementasi T5.4 menghasilkan `reports/leakage_alarm_validation.json` dari metrik validasi saja. Pemeriksaan menolak masukan split selain validation dan melaporkan skill H1, MAE H1/H7, threshold, serta alarm per seri/model. Dua pemeriksaan kualitatif dicatat `not_scored_without_approved_thresholds`.

Bukti data aktual (ml-spec v0.2.3): sembilan pasangan seri/model (tiga model awal × tiga seri), masing-masing 151 origin dan 1.057 pasangan validasi. Semua skill H1 di bawah atau sama dengan ambang 25% (rentang −25,69% sampai +8,78%); seluruh MAE H7 lebih tinggi daripada H1. Status sembilan kandidat dan laporan agregat: `clear`, tanpa alarm aktif. Karena tidak ada alarm, T01–T03 tidak memerlukan penelusuran insiden. Regresi 780 tes lulus; `train check` lulus 21 tes leakage/T09; `train select` selesai.

Dampak: task-breakdown T5.4 memakai ambang 25%, T5.4 dinyatakan selesai menurut DoD “tidak ada alarm aktif”. Tidak ada data uji yang digunakan dan tuning belum dijalankan.
```

---

### KK-05 — Konfigurasi CV expanding-window untuk T5.7 (2026-12-15)

```text
[2026-12-15] Keputusan: tetapkan CV K=4 lipatan expanding-window dengan blok evaluasi 60 hari (54 origin per lipatan), persis seperti `ml-specification.md` §7.4, OD-07, dan `config/ml_config.yaml` (`cv.folds=4`, `cv.block_days=60`). Tidak menurunkan K karena data aktual mencakup 1.045 hari kalender; keempat blok 60 hari dan seluruh prefix latih memenuhi minimum 200 label. Lipatan terakhir berakhir pada `val_end=2026-07-06`.
Alasan: ukuran empat fold dan blok 60 hari sudah ditetapkan di spesifikasi sebelum eksperimen; kondisi KK-05 yang mengizinkan K=3 hanya bila blok tidak muat tidak terjadi. Keputusan ini dicatat sebelum menjalankan evaluasi T5.7.
Dampak: metrik stabilitas dihitung hanya pada target latih+validasi dan tidak dipakai mengubah ambang; K4a/K4b tetap mengikuti OML-07 (win rate ≥0,75 dan batas MAE per horizon 1,10× naive).
```

---

### Hasil T5.8 — OML-01 dan OML-05 (2026-12-15)

```text
[2026-12-15] Eksperimen ablasi dijalankan sesuai keputusan §3 “Fitur dan Ablasi” dan `ml-specification.md` §4.5 dengan parameter awal, validasi saja, dan ambang yang tidak berubah. B0 memakai target level serta sembilan fitur; E1 dibandingkan dulu ke B0 untuk RF/GB, lalu E2/E3 dibandingkan ke B1; gabungan E2+E3 hanya diuji saat kedua ablasi individual memenuhi ambang.

Hasil keputusan B*:
| Seri | Linear Regression | Random Forest | Gradient Boosting |
|---|---|---|---|
| Beras medium | E23 (level) | E23 (level) | E2 (level) |
| Cabai merah keriting | E23 (level) | E2 (level) | E23 (diff_lag1) |
| Telur ayam ras | E23 (level) | E23 (level) | E23 (level) |

E1 diadopsi hanya untuk Cabai–Gradient Boosting (`MAE_macro(E1) ≤ 0,98 × MAE_macro(B0)`); lima varian E1 RF/GB lain ditolak. Hasil E1 per kandidat serta metrik dan alasan semua E2/E3/gabungan, termasuk yang tidak diadopsi, tersimpan pada `reports/tuning_<series_id>.csv`; ringkasan keputusan tersimpan pada `reports/ablation_summary.json`. Ketiga laporan berisi validasi saja, 151 origin (1.057 pasangan per varian), hash konfigurasi aktif, dan parameter awal terkonfigurasi. Prediksi E1 dikembalikan ke skala harga lewat evaluator rekursif bersama sebelum metrik dihitung.

Dampak: OML-01 dan OML-05 memperoleh hasil empiris per seri × algoritma; B* ditetapkan untuk menjadi dasar tuning berikutnya. Tidak ada target uji yang digunakan. Semua artefak laporan tetap lokal dan diabaikan Git.
```

### Rerun T5.5/T5.6 setelah B* (2026-12-15)

```text
[2026-12-15] Keputusan pemilik proyek: ulangi tuning T5.5 dan T5.6 dengan varian B* hasil T5.8 sebelum menjalankan T5.9.

Pelaksanaan: `python -m src.train tune-rf` (run `20261215T095601385845Z`) menguji seluruh 18 konfigurasi RF per seri; `python -m src.train tune-gb` (run `20261215T115152900753Z`) menguji seluruh 12 konfigurasi GB per seri. Setiap model/seri memakai target mode dan subset fitur B* dari `reports/ablation_summary.json`. Keenam laporan mencatat validation saja: 712 target latih, 151 origin dan 1.057 pasangan per kandidat, seed 42, hash config `88ed4d217b02e1a5508b5be2a1a289672d70f913185b27fd55b763ee8dd6cb04`, tanpa target uji.

Audit laporan lulus: setiap seri memiliki 18 RF × 9 baris metrik dan 12 GB × 9 baris metrik; mode target, fitur, varian B*, split, pasangan, seed, dan config hash cocok dengan keluaran ablasi. Laporan lama T5.5/T5.6 yang berbasis B0 bersifat historis; laporan rerun B* menjadi bukti tuning untuk tahapan seleksi berikutnya.

Dampak: laporan CV T5.7 yang sudah ada masih mengevaluasi B0 dan tidak membuktikan K4a/K4b bagi kandidat B* hasil tuning. Jalankan ulang CV expanding-window T5.7 untuk kandidat B* sebelum T5.9. Keputusan B* dan ambang ablasi tidak berubah; seluruh artefak data tetap lokal dan diabaikan Git.
```

### Rerun T5.7 dengan kandidat B* (2026-12-16)

```text
[2026-12-16] Keputusan pelaksanaan: menyelaraskan CV T5.7 dengan urutan ablasi → kunci B* → tuning yang telah disetujui. Konfigurasi CV tidak diubah: K=4, blok evaluasi 60 hari, 54 origin/fold, ambang K4a 0,75 dan K4b 1,10 dari konfigurasi.

Implementasi `cv-stability` memvalidasi laporan B* T5.8 dan grid T5.5/T5.6, lalu memakai `feature_names`, `target_mode`, dan `ablation_variant` B* pada setiap fold untuk seluruh kandidat tuning RF/GB. Baseline LR/RF/GB awal B0 tetap dicatat sebagai referensi. Untuk mode `diff_lag1`, target fold adalah `target - lag_1`; evaluator rekursif mengembalikan ramalan ke skala Rupiah sebelum metrik dihitung.

Run `20261215T122257796689Z` selesai untuk tiga seri. `reports/cv_stability.csv` memuat 396 baris: 33 kandidat ML × 4 fold × 3 seri. Tiap fold mempunyai 54 origin; pasangan valid berjumlah 371 pada fold 1 dan 378 pada fold 2–4. Semua akhir evaluasi berada pada atau sebelum `val_end=2026-07-06`, sehingga blok uji tidak terlibat. Audit mengonfirmasi hash konfigurasi, B* per seri/model, seed, batas tanggal, jumlah kandidat/fold, dan ambang.

Hasil pada 30 kandidat tuning B* per seri: K4a lulus 0 kandidat pada semua seri. K4b lulus untuk 22 kandidat Beras, 9 Cabai, dan 10 Telur. Tidak ada kandidat B* yang lulus K4a dan K4b sekaligus; ambang tidak dilonggarkan. Hasil harus dipakai apa adanya pada T5.9. Verifikasi: 16 tes fokus lulus; audit laporan `CV_BSTAR_AUDIT_PASS`; `python -m src.train check` lulus 21 tes leakage/T09 sebelum run.

Dampak: laporan K4 terdahulu yang berbasis B0 digantikan sebagai bukti stabilitas kandidat tuning. Laporan CV terbaru tetap lokal dan diabaikan Git. Keputusan KK-05 dan ambang OML-07 tidak berubah.
```

---

### Pelaksanaan T5.9 — fallback seleksi saat K4 gagal (2026-12-17)

```text
[2026-12-17] Keputusan pemilik proyek melalui instruksi sesi T5.9: bila kandidat B* mengalahkan naive pada K2 tetapi tidak lulus K4a/b, tetap pilih kandidat menggunakan K3 lalu K6 dan tandai status K4 gagal pada laporan. Jika tidak ada kandidat ML yang mengalahkan naive, pilih kandidat yang layak secara teknis menurut K3/K6 serta tulis `beats_naive: false` dan peringatannya. Ambang tidak dilonggarkan.

Keputusan ini melengkapi kasus tepi yang belum dirinci pada `ml-specification.md` §9.3–§9.4; aturan dan ambang K1–K6 yang sudah ditetapkan tidak diganti.

Pemeriksaan cakupan T5.7 menemukan laporan CV B* tidak memuat Linear Regression dengan subset fitur/target mode hasil ablasi (hanya LR B0). Karena itu CV expanding-window menambahkan kandidat `LinearRegression_Bstar` memakai fold, data latih, evaluator rekursif, dan baseline naive yang sama. Laporan CV harus dijalankan ulang sebelum T5.9.
```

### Hasil T5.9 — seleksi K1–K6 (2026-12-17)

```text
Run `20261217T082709636361Z` menghasilkan tiga `model_selection_<series_id>.json` setelah Gerbang 3 lulus 21 pemeriksaan leakage/T09. Seluruh laporan memakai validasi dan CV latih+validasi, 31 kandidat per seri (1 LR B* + 18 RF + 12 GB), config hash `88ed4d217b02e1a5508b5be2a1a289672d70f913185b27fd55b763ee8dd6cb04`, dan `locked: false`. Tidak ada target uji.

Hasil apa adanya: K2 lulus 0 kandidat; K4a lulus 0 dan K4b lulus 0 untuk tiap seri. Sesuai fallback yang disetujui pada entri di atas, K3/K6 meneruskan kandidat teknis terbaik dengan `beats_naive: false`: Beras `RandomForest_rf_18`, Cabai `LinearRegression_Bstar`, Telur `GradientBoosting_gb_03`. Pemilihan RF Beras hanya per seri menurut metrik utama dan tie-band; bukan klaim RF terbaik secara umum. Laporan menampilkan MAE, RMSE, MAPE, semua kriteria, dan kegagalan K2/K4.

Verifikasi: 8 tes unit fokus lulus; Gerbang 3 lulus 21 tes leakage/T09; audit tiga JSON mengonfirmasi jumlah kandidat, metadata split/hash, alasan K1–K6, model terpilih, `beats_naive`, dan status kunci. Artefak laporan data tetap lokal dan diabaikan Git.
```

### Pelaksanaan T5.10 — penguncian seleksi (2026-12-17)

Implementasi `python -m src.train lock` memeriksa keberadaan laporan untuk seluruh seri pada SplitPlan, identitas seri, struktur seleksi, dan kecocokan `config_hash` dengan konfigurasi efektif sebelum menulis perubahan atomik. Metadata lock mencatat `data_spec_version`, `git_commit_hash`, dan `git_worktree_dirty`. Worktree bersih mengikuti OA-08 sebagai peringatan, bukan syarat penguncian. Validasi lock bersama menolak seleksi yang belum terkunci atau `config_hash` yang berubah; ini menjadi pemeriksaan yang dapat dipakai tahap evaluasi akhir.

`python -m src.train all` menjalankan urutan tahap sampai laporan seleksi dan berhenti sebelum Gerbang 4 untuk ditinjau. Pengembang mengonfirmasi dalam pemanggilan terpisah dengan `python -m src.train all --confirm-lock`; pemanggilan konfirmasi hanya mengunci laporan yang ada agar hasil yang ditinjau tidak dihitung ulang.

Run lock berhasil untuk seri Beras, Cabai, dan Telur dengan config hash `88ed4d217b02e1a5508b5be2a1a289672d70f913185b27fd55b763ee8dd6cb04`, data-spec `0.2`, dan HEAD `246dcda0f7533db889740ad910a8da390d4b89a1`. Semua laporan menandai `locked: true`; status worktree kotor tercatat sebagai peringatan. Tiga tes lock dan empat tes seleksi lulus. Tidak ada target uji dibuka.

### Pelaksanaan T5.11 — penegakan Gerbang 4 (2026-12-17)

Tambahkan pemeriksaan `require_final_gate` sebelum tahap final. Kunci yang hilang memakai `SelectionNotLockedError` (`E-SELECTION-NOT-LOCKED`, exit 3); hash konfigurasi yang berbeda memakai `LockViolationError` (`E-LOCK-VIOLATION`, exit 3). CLI `final` saat ini hanya menegakkan gerbang dan berhenti dengan pesan bahwa evaluasi metrik belum tersedia; evaluasi final sendiri menunggu T6.1. Ini membuat jalur penolakan dapat diuji tanpa membuka data uji.

Tes integrasi menjalankan perintah `final` terhadap laporan belum terkunci dan terhadap laporan terkunci yang hash-nya menjadi basi setelah ambang konfigurasi berubah. Keduanya ditolak dengan exit 3. T11 reproduksibilitas dan T16 anti-shuffle dijalankan ulang dan lulus. Total verifikasi fokus: 7 tes lulus. Nilai konfigurasi proyek tidak diubah.


### Tinjauan T5.12 - persetujuan membuka split uji (2026-12-18)

Audit pada laporan lokal tiga seri mengonfirmasi 31 kandidat per seri terkunci dengan config hash `88ed4d217b02e1a5508b5be2a1a289672d70f913185b27fd55b763ee8dd6cb04`. Baseline, ablasi, dan tuning berlabel validation dan memakai 151 origin dari `2026-01-30` sampai `2026-06-29`; metrik MAE laporan seleksi cocok dengan laporan tuning untuk seluruh 93 kandidat. CV menggunakan train plus validation, empat fold dengan 54 origin per fold, sampai `2026-07-06`. Tidak ada tuning, seleksi, atau metrik evaluasi final pada split uji.

Temuan negatif yang disampaikan: Gerbang 3 lulus 21 tes leakage/T09 dengan fingerprint saat ini `21ed749dbf59e9c141cbeabc84c156e67212e33ec542ac3b96f2c5d02bac4c1`, sedangkan CV dan laporan seleksi masih menyimpan fingerprint sebelumnya `f1b02ff55505015a8b6da9241b5d0910f4c57cbf1c290ac3b96f2c5d02bac4c1`. Rerun `train all` terhenti saat tuning RF Cabai setelah kandidat `rf_05`; laporan RF Beras terbarui, tetapi tahap lintas-tahap belum dijalankan ulang penuh. Audit sesudahnya tetap mencocokkan MAE, hash konfigurasi, split, dan origin di semua 93 kandidat. Fingerprint lama dan rerun parsial dicatat sebagai keterbatasan keterlacakan.

Keputusan pemilik proyek melalui instruksi eksplisit "bukalah split uji" pada 2026-12-18: menyetujui pembukaan split uji untuk evaluasi T6.1 setelah temuan negatif di atas dilaporkan. Persetujuan ini dicatat untuk Gerbang 4. Evaluasi metrik/prediksi uji belum dijalankan; T09 hanya memeriksa kronologi dan jumlah baris seluruh split.

### Retry evaluasi final T6.1 karena bug implementasi (2026-12-18)

Eksekusi pertama `python -m src.train final` berhenti dengan `NameError` karena `classify_vs_naive` belum diimpor. Evaluator telah membaca target uji dan menyelesaikan sebagian perhitungan, tetapi gagal sebelum menulis keluaran metrik/summary; karena itu eksekusi tersebut mengonsumsi kesempatan evaluasi dan tidak menghasilkan tabel final yang dapat ditinjau. Bug diperbaiki dengan menambahkan import yang hilang. Sesuai langkah T6.1 yang secara eksplisit mengizinkan pengulangan bila bug ditemukan dengan alasan dicatat, retry tunggal diizinkan untuk menyelesaikan laporan; tidak ada tuning atau pemilihan ulang kandidat. Kunci, konfigurasi, dan ambang tidak berubah.

Retry pertama berhenti ketika parameter `max_depth` dari JSON dibaca sebagai `6.0`, yang tidak diterima scikit-learn sebagai integer. Tidak ada keluaran metrik yang ditulis. Implementasi kini mengonversi parameter grid ke tipe deklarasi grid aktif. Retry kedua diizinkan sesuai pengecualian bug T6.1; setelahnya tidak ada retry tanpa keputusan baru. Tidak ada tuning atau pemilihan ulang kandidat.

Retry kedua dihentikan karena peringatan kompatibilitas scikit-learn yang sama muncul pada setiap pemanggilan prediksi rekursif dan membanjiri keluaran; tidak ada keluaran metrik ditulis. Evaluator T6.1 kini membuat prediksi sekali untuk seluruh target, lalu menghitung sensitivitas tanpa imputasi dengan memfilter label `imputed_ffill`; hasil prediksi tidak berubah karena filter hanya memengaruhi agregasi. Peringatan identik dibatasi agar tampil sekali per proses. Retry ketiga diizinkan untuk menyelesaikan evaluasi dan menulis hasil; tidak ada perubahan model, split, atau ambang.

Worker joblib scikit-learn tidak mewarisi filter warning runtime, sehingga percobaan lanjutan kembali dihentikan karena warning berulang memenuhi keluaran sebelum evaluasi selesai. T6.1 kini meneruskan filter spesifik modul warning tersebut melalui `PYTHONWARNINGS` kepada worker. Marker single-use juga menghitung retry secara eksplisit. Satu retry lanjutan diizinkan; keluaran sebelumnya tetap tidak memiliki metrik. Alasan ini merupakan catatan bug operasional tambahan, bukan perubahan kriteria evaluasi.

Percobaan berikut menunjukkan filter environment saja tetap tidak membatasi warning worker. Evaluasi dihentikan tanpa menulis metrik. Untuk menghindari process worker yang mengulang warning pada setiap prediksi, T6.1 kini memakai backend threading lokal di sekitar fit/prediksi; parameter estimator yang tersimpan, termasuk `n_jobs=-1`, tetap sama. Satu retry tambahan diizinkan untuk penyelesaian. Ini hanya mengubah cara joblib menjadwalkan kerja, bukan model/hasil yang ditargetkan.

Backend threading juga tidak menghentikan warning kompatibilitas yang sama; percobaan dihentikan tanpa keluaran. Retry berikutnya memakai filter berdasarkan awalan pesan warning spesifik (pada proses utama dan worker), bukan menyembunyikan semua `UserWarning`. Hiperparameter, seed, algoritma, urutan evaluasi, serta perhitungan tetap sama. Satu retry berikutnya disetujui sebagai penyelesaian bug operasional ini.

Filter pesan spesifik maupun `PYTHONWARNINGS=ignore::UserWarning` tidak menghentikan warning berulang pada worker. Percobaan tersebut dihentikan tanpa laporan metrik. Kode tidak lagi mencoba menyaring warning; retry berikutnya akan mengarahkan stderr ke log lokal supaya warning tidak membanjiri terminal/tool, tanpa menyembunyikannya. Tidak ada perubahan pada algoritma, hiperparameter, split, atau metrik. Retry terakhir ini diizinkan untuk menghasilkan tabel T6.1; evaluasi masih tidak boleh dituning ulang.

Run dengan stderr tertangkap memperlihatkan biaya berasal dari `RandomForest.predict` yang mem-paralelkan ratusan pohon untuk satu baris pada setiap langkah rekursif. Retry berikutnya diizinkan setelah optimasi eksekusi: refit memakai konfigurasi terkunci (`n_jobs=-1`), kemudian `n_jobs=1` hanya selama prediksi final. Jumlah pohon, seed, parameter pembelajaran, dan keluaran prediksi tidak berubah; hanya penjadwalan pekerjaan kecil di inference yang berubah. Retry final tetap sekali dan hasilnya tidak akan dipakai untuk tuning.

### Hasil evaluasi akhir T6.1 (2026-12-18)

Run berhasil `20261217T222457003024Z` dengan config hash lock `88ed4d217b02e1a5508b5be2a1a289672d70f913185b27fd55b763ee8dd6cb04`; target uji `2026-07-07` sampai `2026-12-10`. Ketiga seri dievaluasi pada 151 origin dan 1.057 pasangan per model. Masing-masing memiliki 31 kandidat ML ditambah baseline naive. Output lokal: `reports/final_evaluation_metrics.csv` dan `reports/final_evaluation_summary.json`; keduanya tidak dipublikasikan dan diabaikan Git.

Pilihan yang sebelumnya dikunci menurut K3/K6 dibandingkan apa adanya terhadap naive: Beras `RandomForest_rf_18`, MAE macro Rp60,48 vs Rp68,61 (skill 11,86%, lebih baik); Cabai `LinearRegression_Bstar`, Rp2.759,92 vs Rp2.747,77 (skill −0,44%, setara); Telur `GradientBoosting_gb_03`, Rp175,90 vs Rp192,91 (skill 8,82%, lebih baik). Pada seluruh 93 kandidat, kategorinya adalah 48 lebih baik, 15 setara, dan 30 lebih buruk. Hasil buruk Cabai tidak dipakai untuk retuning. Semua 151 pasangan target per horizon berstatus observed, sehingga sensitivitas dengan/tanpa target imputasi identik.

Selama implementasi ditemukan bug import dan tipe parameter, kemudian overhead warning/joblib saat prediksi RF berulang; setiap retry sebelum laporan berhasil dihentikan tanpa metrik tersimpan dan alasannya dicatat oleh marker run serta entri di atas. Run akhir sukses setelah perbaikan. Parameter pembelajaran/seed/split tidak berubah; `n_jobs=1` hanya berlaku saat inference RF untuk menghindari dispatch ratusan pohon per satu baris prediksi. Ini perubahan jadwal eksekusi dan tidak mengubah rumus prediksi. Tidak ada seleksi ulang atau tuning memakai data uji.

### Pelaksanaan T6.3 — simpan bundle model (2026-12-18)

`src.artifacts.validate_metadata` memeriksa kontrak metadata lengkap dari data-spec §4.4, ml-spec §11, invarian `ForecastSpec`, dan kecocokan versi/hash/split dengan konfigurasi aktif. `save_bundle` menulis payload format 1 dengan joblib compression 3, membuat sidecar turunan berisi metadata registry dan hash/ukuran, lalu memuat payload dan membandingkan forecast tujuh hari di proses Python baru memakai konfigurasi dan riwayat verifikasi yang sama.

Field metadata `unit` memakai satuan fisik kanonis data-spec (`kg`), bukan skala tampilan metrik (`Rp/kg`); `max_staleness_days` mengikuti batas peringatan `inference.max_staleness_days_warn` seperti contoh data-spec §4.4. Batas tolak tetap `max_staleness_days_block` di konfigurasi layanan.

Publikasi menggunakan file sementara di volume/direktori models yang sama dan lock per `series_id`. Untuk penggantian, file aktif dicadangkan sebelum pasangan lama diarsipkan sebagai `<series_id>__<model_version>.joblib` beserta sidecar; collision arsip memakai suffix numerik agar tidak menimpa arsip. Kegagalan sebelum/dalam publikasi membersihkan file sementara/arsip parsial dan memulihkan pasangan aktif. Perilaku ini diuji dengan simulasi kegagalan penggantian sidecar aktif dan sidecar arsip.

Task infrastruktur ini tidak membuat artefak model produksi. Karena itu tidak ada versi/tanggal latih atau metrik model yang dibuat-buat; pada saat T6.3 dicatat, kebijakan `refit_scope` OML-03 masih menunggu T6.5. Keputusan tersebut kemudian ditetapkan pada entri OML-03/KK-06 di bawah. `CHANGELOG.md` mencatat implementasi penyimpanan, sedangkan metadata model menyediakan alasan seleksi dan ringkasan metrik aktual.

### OML-03 / KK-06 — kebijakan artefak model final disetujui (2026-12-18)

Atas persetujuan pemilik proyek melalui instruksi "saya mengikuti rekomendasimu", OML-03 ditetapkan menjadi `refit_scope="train+val"` untuk artefak aplikasi T6.5. Artefak memakai kandidat dan hiperparameter terkunci yang sama dengan refit evaluasi T6.1, dilatih hanya pada label sampai `val_end`. Metadata `metrics_source="train+val"` menyatakan bahwa `metrics_test` pada artefak adalah hasil protokol uji T6.1 untuk model refit train+validation tersebut; `selection` mencatat nama model terpilih dan `run_id` laporan final. `beats_naive` diambil dari kategori perbandingan model terpilih pada hasil uji final, sehingga cabai tetap `false` ketika hasilnya setara.

Keputusan ini **secara eksplisit menggantikan** usulan artefak `refit_scope="all"` dan status terbuka OML-03 pada `docs/ml-specification.md` §7.5 serta tabel status OML-03. Target uji tidak dibaca ulang atau dipakai untuk pemilihan; T6.5 hanya mengonsumsi laporan final T6.1 yang sudah dikunci. Model, metrik, dan data turunan tetap lokal sesuai OML-08.


### T6.6 - visualisasi laporan dan batas evaluasi satu kali (2026-12-18)

Atas keputusan pemilik proyek, batas evaluasi akhir T6.1 tetap berlaku: laporan T6.6 hanya memakai keluaran evaluasi yang sudah tersimpan dan tidak membaca ulang target uji atau menjalankan evaluator untuk merekonstruksi prediksi per origin. Karena T6.1 hanya menyimpan metrik agregat, grafik aktual-vs-prediksi H1/H7 serta contoh forecast pada kuartil MAE dinyatakan tidak tersedia. Grafik MAE per horizon tetap dibuat dari CSV metrik T6.1. Keputusan ini berlaku untuk T6.6 dan mempertahankan protokol evaluasi satu kali yang ditetapkan di `docs/task-breakdown.md` T6.1; tidak mengganti kontrak T6.1.


### T7.2 - sumber `data_spec_version` pada pembacaan riwayat (2026-12-18)

Atas instruksi pemilik proyek untuk mengikuti rekomendasi perubahan terkecil, `history.load_history` mengambil `data_spec_version` dari `Config` aktif. Skema Lapisan 1 pada `docs/data-specification.md` section 4.2 dan `src/train.py:LAYER1_COLUMNS` tidak menyimpan versi pembentukan CSV. Keputusan ini secara eksplisit menggantikan proposal `docs/architecture.md` section 7.3 dan 9.6 bahwa versi pada Lapisan 1 dibandingkan dengan metadata model: inferensi membandingkan versi kontrak aktif yang dikembalikan `history` dengan metadata artefak, dan tidak menyatakan bahwa versi pembuatan CSV dapat dibuktikan dari berkas itu sendiri. Skema Lapisan 1 tidak berubah.


### T7.6 - kontrak tes artifact invalid dan mismatch fitur (2026-12-18)

Atas keputusan pemilik proyek, mismatch `feature_names` saat service membandingkan bundle yang berhasil dimuat dengan `FEATURE_NAMES` menghasilkan E-ART-004 sesuai tabel error `docs/architecture.md` section 10.3; keputusan ini secara eksplisit menggantikan ekspektasi E-ART-005 untuk skenario feature mismatch di `tests/fixtures/inference_scenarios.json`.

Artefak hilang/rusak tetap diuji pada `artifacts.load_bundle` dengan E-ART-001/E-ART-002. Pada service, `registry` hanya mendaftarkan bundle valid; permintaan untuk seri yang tidak terdaftar ditolak sebagai E-SEL-002 sebelum artifact lookup. Tes service memverifikasi perilaku registry tersebut, bukan mengharapkan error loader yang tidak dapat dicapai melalui registry yang sudah dipindai. Ini mempertahankan kontrak pilihan valid-only pada `docs/architecture.md` sections 3.3 dan 6.2 serta T7.3.
