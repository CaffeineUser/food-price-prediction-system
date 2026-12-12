# Dokumentasi Sumber Data Harga Pangan

> **Proyek:** Food Price Prediction System  
> **Tanggal pemeriksaan & pengunduhan:** 2026-12-11  
> **Tanggal keputusan pemilik proyek:** 11 Desember 2026 (`2026-12-11` — `APPROVED BY PROJECT OWNER` untuk eksperimen akademik lokal; lisensi formal & sinkronisasi Kementan–Bapanas tetap `NOT VERIFIED`)  
> **Wilayah target:** Provinsi Sumatera Utara  
> **Tingkat harga target:** Konsumen / Eceran (Rp/kg, harian)

---

## 1. Ringkasan Pemeriksaan Lima Sumber Resmi

| No | Sumber Data | URL yang Diperiksa | Status Akses & Temuan | Keputusan |
|---|---|---|---|---|
| 1 | **Panel Harga Pangan Harian Kementerian Pertanian** *(halaman portal mencantumkan sumber Panel Harga Bapanas; sinkronisasi `NOT VERIFIED`)* | `https://datanonkom.pertanian.go.id/master/harga/panel?periode=harian` | Tabel HTML publik dapat diakses tanpa login/CAPTCHA untuk `wilayah=12` (Sumatera Utara) & `level=3` (Konsumen), frekuensi 7 hari/minggu mulai `2024-01-01` s.d. `2026-12-10` (~35,3 bulan). Jalur ekspor CSV (`/master/harga/panel/export`) memerlukan login dan dilarang oleh `robots.txt` (`Disallow: /*/export`). Hubungan dan sinkronisasi Kementan–Bapanas berstatus **`NOT VERIFIED`**. | **Diunduh — Sumber Utama Eksperimen Lokal (`APPROVED BY PROJECT OWNER`, 2026-12-11)** |
| 2 | **Panel Harga Pangan Bapanas** & Open Data Bapanas | `https://panelharga.badanpangan.go.id/data/` & `https://data.badanpangan.go.id/datasetpublications` | Web UI menggunakan Google reCAPTCHA (`recaptcha/api.js`), endpoint API backend (`api-panelhargav2.badanpangan.go.id/api/front/...`) mengembalikan `401 Unauthorized (Invalid or missing API key)`, dan endpoint ekspor mensyaratkan token `Bearer` (login). Portal `data.badanpangan.go.id` juga menggunakan reCAPTCHA dan hanya memuat agregasi bulanan. | **Tidak Diunduh Langsung (Hambatan CAPTCHA & API Key/Login)** |
| 3 | **PIHPS Nasional Bank Indonesia** | `https://www.bi.go.id/hargapangan` (`GetGridDataDaerah`) | Endpoint JSON publik terbuka tanpa login dan tanpa CAPTCHA untuk `province_id=2` (Sumatera Utara) dan `price_type_id=1` (Pasar Tradisional / Konsumen). Data tersedia >3 tahun (`2023-01-02` s.d. `2026-12-11`, ~47,3 bulan), tetapi hanya hari kerja (Senin–Jumat) dan beras medium terpecah menjadi Kualitas Medium I & II. | **Diunduh (Hanya Pembanding Deskriptif)** |
| 4 | **SiHarapanku Sumatera Utara** | `https://siharapanku.sumutprov.go.id/` (domain aktif: `https://hargapangan.sumutprov.go.id/`) | Subdomain `siharapanku.sumutprov.go.id` gagal resolusi DNS. Pada `hargapangan.sumutprov.go.id`, `/panel` memerlukan login, sedangkan API publik `/api/commoditys_month?districts=all` mengembalikan angka `0` untuk agregat provinsi (2024–2026) dan memiliki kekosongan data multi-bulan pada level kabupaten/kota (mis. Kota Medan `2024-06` dan `2025-06` bernilai `0`). | **Tidak Layak / Tidak Digunakan** |
| 5 | **Satu Data Indonesia** | `https://data.go.id/` | Endpoint CKAN `/api/3/action/package_search` mengembalikan `404`. Dataset `perkembangan-harga-pangan` hanya berisi agregasi tahunan/triwulanan, sedangkan `harga-rata-rata-bahan-pangan` merujuk ke `satudata.jakarta.go.id` (khusus DKI Jakarta). | **Tidak Layak / Tidak Digunakan** |

*(Catatan tambahan: `https://datanonkom.pertanian.go.id/master/harga/konsumen-bi` juga menyediakan ekspor `.xlsx` bulanan per komoditas tanpa login yang berlabel data PIHPS Bank Indonesia, namun tidak digunakan karena data PIHPS BI pada proyek ini diambil langsung dari sumber primernya di `www.bi.go.id/hargapangan`.)*

---

## 2. Detail Sumber yang Berhasil Diunduh

### 2.1 Sumber A — Panel Harga Pangan Harian Kementan (Sumber Utama Eksperimen Lokal — `APPROVED BY PROJECT OWNER`)

- **Nama portal:** Database Non Komoditas — Halaman *Panel Harga Pangan Harian (Badan Pangan Nasional)* (menu `Data Ekonomi › Data Harga › Panel Harga — BAPANAS`)
- **Pemilik / pengelola portal:** Kementerian Pertanian Republik Indonesia (tertera pada header beranda `https://datanonkom.pertanian.go.id/` dan footer `© 2026 Database Non Komoditas`)
- **Asal data yang tercantum di halaman:** Pada halaman panel tertulis: *"Harga pangan strategis tingkat produsen, grosir, dan konsumen per provinsi dari panel harga Badan Pangan Nasional"* dan *"Sumber: Badan Pangan Nasional (Panel Harga Pangan)."*
- **Status verifikasi kelembagaan & sinkronisasi:** **`NOT VERIFIED`** (`PENDING`) — Hubungan kelembagaan resmi serta mekanisme/jeda sinkronisasi antara portal Kementan (`datanonkom.pertanian.go.id`) dan portal Bapanas asli (`panelharga.badanpangan.go.id`) belum dapat diverifikasi karena portal Bapanas dilindungi reCAPTCHA dan endpoint API-nya mengembalikan `401 Unauthorized`. Tidak boleh ada klaim sinkronisasi atau kesetaraan data Kementan dan Bapanas tanpa bukti.
- **URL sebenarnya:**
  - Portal utama: `https://datanonkom.pertanian.go.id/`
  - Halaman panel harian: `https://datanonkom.pertanian.go.id/master/harga/panel?periode=harian`
  - Endpoint ekspor (memerlukan login & dilarang `robots.txt`): `https://datanonkom.pertanian.go.id/master/harga/panel/export`
- **Tanggal pengunduhan:** `2026-12-11` (`2026-12-11T21:39:29+07:00`)
- **Skrip pengunduhan:** [`scripts/fetch_datasets.py`](../scripts/fetch_datasets.py)
- **Parameter filter:**
  - `periode=harian` (frekuensi harian, Senin–Minggu)
  - `level=3` (tingkat harga **Konsumen**)
  - `wilayah=12` (**Provinsi Sumatera Utara**)
  - `dari` & `sampai`: kueri per bulan kalender dari `2024-01-01` s.d. `2026-12-11` (observasi terakhir yang terbit pada portal: `2026-12-10`; Desember 2026 adalah periode parsial)
- **Komoditas & file mentah tersimpan:**
  - `Beras Medium` → `data/raw/kementan_panel_sumut_beras_medium.csv`
  - `Cabai Merah Keriting` → `data/raw/kementan_panel_sumut_cabai_merah_keriting.csv`
  - `Telur Ayam Ras` → `data/raw/kementan_panel_sumut_telur_ayam_ras.csv`
- **Satuan:** Rp/kg (pada HTML mentah ditulis dengan pemisah ribuan titik, misalnya `13.604` = `13604` Rp/kg; nilai asli dipertahankan pada kolom `harga_raw`).
- **Catatan akses:** Tombol `Unduh CSV` (`/master/harga/panel/export`) meminta autentikasi pengguna dan diblokir di `robots.txt` (`Disallow: /*/export`), sehingga data diambil dari tabel HTML publik `/master/harga/panel` (`Allow: /`) tanpa melewati login maupun CAPTCHA.

### 2.2 Sumber B — PIHPS Nasional Bank Indonesia (Pembanding Deskriptif)

- **Nama portal:** Pusat Informasi Harga Pangan Strategis (PIHPS) Nasional
- **Pemilik portal & penyelenggara survei:** Bank Indonesia (`https://www.bi.go.id/hargapangan`)
- **Asal data yang tercantum di portal:** Survei Harga Pangan Harian Pasar Tradisional yang diselenggarakan oleh Bank Indonesia pada 82 kota/kabupaten sampel IHK BPS (2 pasar tradisional per kota/kabupaten, 2 pedagang per komoditas setiap hari kerja Senin–Jumat pukul 09.00–11.00 WIB), sebagaimana tercantum pada [`Informasi/FAQ`](https://www.bi.go.id/hargapangan/Informasi/FAQ).
- **URL sebenarnya:**
  - Portal utama: `https://www.bi.go.id/hargapangan`
  - Halaman tabel UI: `https://www.bi.go.id/hargapangan/TabelHarga/PasarTradisionalDaerah`
  - Endpoint JSON: `https://www.bi.go.id/hargapangan/WebSite/TabelHarga/GetGridDataDaerah`
  - Endpoint referensi komoditas & satuan: `https://www.bi.go.id/hargapangan/WebSite/TabelHarga/GetRefCommodityAndCategory`
  - Endpoint referensi provinsi: `https://www.bi.go.id/hargapangan/WebSite/TabelHarga/GetRefProvince`
  - FAQ & metodologi: `https://www.bi.go.id/hargapangan/Informasi/FAQ`
- **Tanggal pengunduhan:** `2026-12-11` (`2026-12-11T21:39:48+07:00`)
- **Skrip pengunduhan:** [`scripts/fetch_datasets.py`](../scripts/fetch_datasets.py)
- **Parameter filter:**
  - `price_type_id=1` (**Pasar Tradisional** — tingkat konsumen/eceran)
  - `province_id=2` (**Sumatera Utara**)
  - `regency_id=""`, `market_id=""` (agregat tingkat provinsi)
  - `tipe_laporan=1` (harian)
  - `comcat_id=com_3,com_4,com_10,com_14`
  - Rentang tanggal (4 kueri tahunan): `2023-01-01` s.d. `2026-12-11` (observasi valid pertama `2023-01-02`, terakhir `2026-12-10`; baris `2026-12-11` bernilai `-` saat pengunduhan)
- **Komoditas & file mentah tersimpan:**
  - `Beras Kualitas Medium I` (`com_3`) → `data/raw/pihps_bi_sumut_beras_medium_1.csv`
  - `Beras Kualitas Medium II` (`com_4`) → `data/raw/pihps_bi_sumut_beras_medium_2.csv`
  - `Cabai Merah Keriting` (`com_14`) → `data/raw/pihps_bi_sumut_cabai_merah_keriting.csv`
  - `Telur Ayam Ras Segar` (`com_10`) → `data/raw/pihps_bi_sumut_telur_ayam_ras_segar.csv`
- **Satuan:** Rp/kg (terverifikasi `denomination: "kg"` pada `GetRefCommodityAndCategory`; pada JSON mentah ditulis dengan pemisah ribuan koma, misalnya `"15,550"`, dipertahankan pada kolom `harga_raw`).

---

## 3. Kebijakan Pemisahan Sumber

Sesuai prinsip integritas data proyek, **file mentah dari Sumber A (Kementan) dan Sumber B (PIHPS BI) disimpan terpisah dan tidak digabungkan**. Kedua sumber memiliki metode sampling pasar, cakupan hari (7 hari/minggu vs hari kerja Senin–Jumat), serta definisi komoditas yang berbeda (khususnya Beras Medium vs Kualitas Medium I/II, serta perbedaan tingkat harga rata-rata pada Telur Ayam Ras sebesar ~Rp 2.650/kg). **PIHPS BI hanya digunakan sebagai pembanding deskriptif dan bukan *ground truth* bagi Sumber A.**

---

## 4. Pemeriksaan Kepatuhan Sumber (`NFR-SEC-005`)

Pemeriksaan langsung dilakukan pada `2026-12-11` untuk `robots.txt`, ketentuan penggunaan/lisensi, aturan akses dan atribusi, serta keterbatasan akses pada masing-masing sumber secara terpisah. **Tidak ada klaim kepatuhan lisensi atau izin redistribusi yang dibuat tanpa bukti tertulis yang terverifikasi.**

### 4.1 Kementan (`datanonkom.pertanian.go.id`)

- **`robots.txt`** (`https://datanonkom.pertanian.go.id/robots.txt`, HTTP 200):
  - `User-agent: *` dengan `Allow: /` dan `Disallow` untuk `/login`, `/logout`, `/api/`, `/admin`, `/*/export`, dan `/cari/`.
  - Mencantumkan `Sitemap: https://datanonkom.pertanian.go.id/sitemap.xml` (memuat `/master/harga/panel`).
  - Pengambilan tabel HTML publik `/master/harga/panel` tidak melanggar aturan `Disallow` pada `robots.txt`; jalur `/export` dan `/api/` tidak diakses.
- **Ketentuan penggunaan / lisensi:**
  - **Tidak ditemukan** halaman Syarat & Ketentuan (*Terms of Use*) ataupun pernyataan lisensi terbuka eksplisit (seperti CC-BY atau Lisensi Data Terbuka Indonesia) di portal.
  - Halaman beranda hanya menampilkan teks deskriptif *"Akses Terbuka — Lihat data publik tanpa perlu membuat akun"*, *"Sumber Resmi — Data dari BPS dan instansi terkait, tersimpan terpusat"*, dan footer *"© 2026 Database Non Komoditas"*.
  - **Status lisensi formal & izin redistribusi:** **`NOT VERIFIED`** (**BELUM TERVERIFIKASI** / `PENDING`). Proyek tidak mengklaim memiliki izin formal maupun lisensi redistribusi dari penyedia data. Pada **11 Desember 2026**, pemilik proyek memberikan persetujuan pengelolaan risiko (**`APPROVED BY PROJECT OWNER`**) untuk penggunaan terbatas hanya pada eksperimen akademik lokal, dengan larangan publikasi/redistribusi ulang dan pengecualian dari repositori publik via `.gitignore`.
- **Aturan akses & atribusi:**
  - Setiap tampilan dan dokumentasi wajib mencantumkan portal asal dan sumber data sebagaimana tertulis pada halaman: *"Database Non Komoditas Kementerian Pertanian RI (`datanonkom.pertanian.go.id/master/harga/panel`) — Sumber tercantum: Badan Pangan Nasional (Panel Harga Pangan)"*, beserta tanggal akses (`2026-12-11`).
- **Keterbatasan akses:**
  - Fitur unduhan CSV (`/master/harga/panel/export`) terkunci login dan dilarang `robots.txt`.
  - Tidak tersedia API publik yang diizinkan (`Disallow: /api/`).
  - Pengambilan HTML harus dipecah per rentang tanggal (bulanan) dan tidak ada jaminan ketersediaan/SLA untuk pembaruan otomatis (*real-time*).
  - Hubungan sinkronisasi resmi terhadap `panelharga.badanpangan.go.id` belum terverifikasi karena portal Bapanas dilindungi reCAPTCHA dan API-nya mengembalikan `401 Unauthorized` (serta `/robots.txt` pada `panelharga.badanpangan.go.id` mengembalikan HTML SPA, bukan berkas `robots.txt` standar).

### 4.2 PIHPS Nasional Bank Indonesia (`www.bi.go.id/hargapangan`)

- **`robots.txt`** (`https://www.bi.go.id/robots.txt`, HTTP 200):
  - `User-agent: *`, `Allow: /`, melarang jalur internal SharePoint (`/_layouts/`, `/_vti_bin/`, `/_catalogs/`, `/?PageView=`, dll.).
  - Jalur `/hargapangan` dan `/hargapangan/WebSite/TabelHarga/GetGridDataDaerah` tidak tercantum dalam `Disallow`.
- **Ketentuan penggunaan / lisensi:**
  - Footer halaman `/hargapangan` mencantumkan: *"Hak Cipta © 2022 PIHPS Nasional - Semua Hak Dilindungi"*.
  - **Tidak ditemukan** halaman Ketentuan Penggunaan / Lisensi Terbuka khusus pada `/hargapangan` (tautan umum `disclaimer.aspx`, `ketentuan-penggunaan/default.aspx`, `syarat-dan-ketentuan/default.aspx` pada `www.bi.go.id` mengembalikan halaman `404`).
  - **Status lisensi formal & izin redistribusi:** **`NOT VERIFIED`** (**BELUM TERVERIFIKASI** / `PENDING`; pernyataan hak cipta menyatakan *"Semua Hak Dilindungi"*). Data mentah PIHPS tidak boleh didistribusikan ulang maupun dimasukkan ke repositori publik.
- **Aturan akses & atribusi:**
  - Setiap referensi wajib mencantumkan: *"PIHPS Nasional — Bank Indonesia (`https://www.bi.go.id/hargapangan`)"*, tanggal akses (`2026-12-11`), dan keterangan bahwa data merupakan harga pasar tradisional hari kerja.
- **Keterbatasan akses:**
  - Tidak ada data pada Sabtu, Minggu, dan hari libur nasional (kehilangan kalender ~28,68%, sehingga gagal kriteria Gerbang 1 untuk pemodelan kalender 7 hari).
  - Tidak terdapat dokumen kebijakan *rate limit* API JSON publik secara tertulis; kueri dibatasi per tahun seperlunya.

---

## 5. Tata Kelola, Perlindungan Data Mentah, dan Otorisasi Terbatas (2026-12-11)

- Seluruh 7 berkas mentah di `data/raw/` didaftarkan beserta ukuran byte, jumlah baris, jumlah observasi valid, rentang tanggal, dan checksum `sha256` aktual pada [`data/raw/MANIFEST.csv`](../data/raw/MANIFEST.csv).
- Integritas berkas mentah diverifikasi menggunakan [`scripts/verify_raw_manifest.py`](../scripts/verify_raw_manifest.py) (pemeriksaan `V01`).
- [`scripts/fetch_datasets.py`](../scripts/fetch_datasets.py) dilengkapi proteksi anti-timpa (*overwrite protection*): secara bawaan menolak berjalan jika berkas target sudah ada, dan hanya menulis berkas baru bertanda waktu (`*__ambil-<YYYYMMDD_HHMMSS>.csv`) dengan mode pembuatan eksklusif (`open("x")`) apabila dipanggil dengan flag `--versioned`.
- Sesuai keputusan pemilik proyek tanggal **11 Desember 2026** (lihat [`data/DECISIONS.md`](../data/DECISIONS.md)), [`.gitignore`](../.gitignore) mengecualikan `data/raw/`, `data/processed/`, `models/`, dan `*.joblib` agar dataset mentah, hasil preprocessing, dan artefak model tidak masuk ke repositori publik. Keputusan ini merupakan persetujuan pengelolaan risiko untuk eksperimen akademik lokal, **bukan** izin formal dari penyedia data.
- Ringkasan status Gerbang 0 (rincian pada [`docs/gate-0-readiness-report.md`](gate-0-readiness-report.md)): pemilihan sumber **`APPROVED`**, ketersediaan unduhan **`PASS`**, persetujuan penggunaan internal proyek **`APPROVED BY PROJECT OWNER`**, lisensi formal dan izin redistribusi **`NOT VERIFIED`**, serta hubungan dan sinkronisasi Kementan–Bapanas **`NOT VERIFIED`** — status kesiapan akhir: **`SIAP EDA DENGAN PEMBATASAN`** (hanya untuk eksperimen akademik lokal).
