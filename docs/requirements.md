# Requirements — Food Price Prediction System

> **Dokumen:** Spesifikasi Kebutuhan (*Software Requirements Specification*)
> **Sumber acuan:** `project-overview.md`
> **Status:** Draf awal — menunggu konfirmasi keputusan terbuka (lihat Bagian 9)
> **Bahasa dokumen:** Indonesia

---

## Daftar Isi

1. Pendahuluan
2. Aktor dan Kebutuhan Pengguna
3. Fitur Aplikasi dan Acceptance Criteria
4. Functional Requirements
5. Non-Functional Requirements
6. Batasan Sistem
7. Asumsi dan Ketergantungan
8. Matriks Ketertelusuran
9. Keputusan Terbuka yang Harus Dikonfirmasi
10. Definition of Done

---

## 1. Pendahuluan

### 1.1 Tujuan dokumen

Dokumen ini menetapkan secara eksplisit apa yang **harus** dikerjakan oleh Food Price Prediction System. Dokumen ini menjadi dasar implementasi, pengujian, dan penilaian apakah proyek telah memenuhi sasaran minimum yang tertulis di `project-overview.md`.

### 1.2 Deskripsi singkat sistem

Sistem adalah aplikasi Machine Learning untuk peramalan regresi deret waktu yang memprediksi harga komoditas pangan harian selama **tujuh hari kalender** setelah tanggal observasi terakhir. Sistem terdiri dari dua bagian yang dipisahkan secara tegas:

- **Pipeline pelatihan (offline):** pengambilan data, audit, preprocessing, feature engineering, pelatihan, evaluasi, dan penyimpanan artefak.
- **Aplikasi inferensi (online/lokal):** antarmuka Gradio yang memuat artefak terlatih dan menjalankan prediksi rekursif tanpa melatih ulang model.

### 1.3 Posisi proyek

Proyek ini adalah **eksperimen** penerapan Machine Learning pada data harga pangan. Sistem bukan penentu harga, bukan alat intervensi pasar, dan bukan jaminan harga masa depan. Seluruh keluaran harus diperlakukan sebagai estimasi yang memiliki tingkat kesalahan.

### 1.4 Konvensi penulisan

| Kata | Makna |
|---|---|
| **HARUS** | Wajib dipenuhi; tidak dipenuhi berarti sasaran minimum gagal |
| **SEBAIKNYA** | Sangat dianjurkan; boleh dikesampingkan dengan alasan terdokumentasi |
| **BOLEH** | Opsional |

ID kebutuhan: `FR-xxx` (fungsional), `NFR-xxx` (non-fungsional), `CON-xxx` (batasan), `F-xx` (fitur), `AC-F xx.y` (acceptance criteria fitur).

### 1.5 Istilah

| Istilah | Definisi |
|---|---|
| Observasi terakhir | Tanggal terakhir yang memiliki harga aktual valid pada data historis |
| Horizon | Jumlah hari ke depan yang diprediksi (h = 1 sampai 7) |
| Recursive one-step forecasting | Model satu langkah dipakai berulang; hasil prediksi hari ke-*t* menjadi bagian riwayat untuk fitur hari ke-*t+1* |
| Naive forecast | Baseline: harga hari berikutnya = harga terakhir yang diketahui |
| Data leakage | Informasi dari masa depan relatif terhadap waktu prediksi ikut masuk ke fitur atau pelatihan |
| Artefak model | File `.joblib` berisi model terlatih beserta metadata |
| Forecast origin | Tanggal terakhir yang diketahui saat prediksi dibuat |

---

## 2. Aktor dan Kebutuhan Pengguna

### 2.1 Daftar aktor

| ID | Aktor | Deskripsi |
|---|---|---|
| A-01 | **Pengguna akhir** | Orang yang membuka aplikasi Gradio untuk melihat estimasi harga tujuh hari ke depan |
| A-02 | **Pengembang / Data Scientist** | Menyiapkan data, melatih dan mengevaluasi model, menyimpan artefak, serta memelihara kode |
| A-03 | **Peninjau / Evaluator** | Menilai kelayakan metode, kejujuran pelaporan hasil, dan kepatuhan terhadap kriteria keberhasilan |
| A-04 | **Sumber data eksternal** (aktor sistem) | Panel Harga Pangan Bapanas, serta portal Satu Data Indonesia sebagai pendukung/pemeriksaan silang |

### 2.2 Kebutuhan pengguna (*user needs*)

**A-01 Pengguna akhir**

| ID | Sebagai … | Saya ingin … | Agar … | Prioritas |
|---|---|---|---|---|
| UN-01 | Pengguna akhir | memilih komoditas yang didukung | melihat estimasi untuk komoditas yang saya minati | HARUS |
| UN-02 | Pengguna akhir | memilih wilayah (jika tersedia lebih dari satu) | estimasi sesuai wilayah saya | HARUS (bersyarat) |
| UN-03 | Pengguna akhir | melihat harga dan tanggal observasi terakhir | tahu titik awal yang dipakai model | HARUS |
| UN-04 | Pengguna akhir | melihat tabel estimasi harga tujuh hari ke depan | membaca angka estimasi per tanggal | HARUS |
| UN-05 | Pengguna akhir | melihat grafik riwayat dan prediksi | memahami tren secara visual | HARUS |
| UN-06 | Pengguna akhir | mengetahui model, sumber data, dan tanggal data | menilai seberapa mutakhir dan layak hasilnya | HARUS |
| UN-07 | Pengguna akhir | diperingatkan bahwa hasil hanya estimasi | tidak salah menganggapnya harga resmi atau pasti | HARUS |
| UN-08 | Pengguna akhir | mendapat pesan jelas saat prediksi tidak bisa dibuat | tidak disesatkan oleh angka yang tidak valid | HARUS |
| UN-09 | Pengguna akhir | melihat tingkat kesalahan historis model (MAE/MAPE, per horizon) | memahami seberapa jauh estimasi dapat dipercaya | SEBAIKNYA |

**A-02 Pengembang / Data Scientist**

| ID | Kebutuhan | Prioritas |
|---|---|---|
| DN-01 | Mengaudit dan mendokumentasikan kualitas data sebelum pemodelan | HARUS |
| DN-02 | Menjalankan ulang preprocessing dan feature engineering secara konsisten (hasil identik) | HARUS |
| DN-03 | Melatih tiga algoritma pada pembagian kronologis yang sama | HARUS |
| DN-04 | Mengevaluasi dengan meniru proses prediksi rekursif | HARUS |
| DN-05 | Menyimpan model dan metadata, serta memuatnya kembali dengan aman | HARUS |
| DN-06 | Menambah komoditas/wilayah baru tanpa mengubah logika inti | SEBAIKNYA |

**A-03 Peninjau / Evaluator**

| ID | Kebutuhan | Prioritas |
|---|---|---|
| RN-01 | Menelusuri setiap prediksi ke sumber data, periode data, versi model, dan metrik | HARUS |
| RN-02 | Memeriksa bukti tidak adanya data leakage | HARUS |
| RN-03 | Membandingkan setiap model terhadap baseline naive | HARUS |
| RN-04 | Membaca laporan keterbatasan data, metode, dan model | HARUS |

---

## 3. Fitur Aplikasi dan Acceptance Criteria

Setiap fitur berikut dilengkapi acceptance criteria (AC) yang dapat diuji secara objektif. Format: *Given* (kondisi awal) – *When* (aksi) – *Then* (hasil yang diharapkan). Kebutuhan fungsional rinci dirujuk pada kolom **FR terkait**.

### 3.1 Ringkasan fitur

| ID | Fitur | Aktor | Prioritas | FR terkait |
|---|---|---|---|---|
| F-01 | Akuisisi dan audit data | A-02, A-04 | HARUS | FR-DAT-001 – 010 |
| F-02 | Preprocessing data | A-02 | HARUS | FR-PRE-001 – 006 |
| F-03 | Feature engineering | A-02 | HARUS | FR-FEA-001 – 008 |
| F-04 | Pelatihan dan pembandingan model | A-02 | HARUS | FR-MOD-001 – 007 |
| F-05 | Evaluasi model | A-02, A-03 | HARUS | FR-EVA-001 – 010 |
| F-06 | Penyimpanan dan pemuatan artefak model | A-02 | HARUS | FR-ART-001 – 007 |
| F-07 | Forecasting rekursif 7 hari | A-01 | HARUS | FR-FOR-001 – 008 |
| F-08 | Pemilihan komoditas dan wilayah | A-01 | HARUS | FR-APP-001 – 004 |
| F-09 | Ringkasan data terakhir | A-01 | HARUS | FR-APP-005 |
| F-10 | Tabel estimasi 7 hari | A-01 | HARUS | FR-APP-006 – 007 |
| F-11 | Grafik riwayat dan prediksi | A-01 | HARUS | FR-APP-008 – 009 |
| F-12 | Informasi model, sumber, dan peringatan | A-01, A-03 | HARUS | FR-APP-010 – 012 |
| F-13 | Penanganan kondisi gagal | A-01 | HARUS | FR-ERR-001 – 008 |
| F-14 | Dokumentasi dan ketertelusuran | A-02, A-03 | HARUS | FR-DOC-001 – 005 |
| F-15 | Tampilan metrik evaluasi per horizon di aplikasi | A-01 | SEBAIKNYA | FR-APP-013 |

---

### F-01 — Akuisisi dan audit data

**Deskripsi:** Mengambil data harga harian dari sumber yang ditetapkan, menyimpannya sebagai data mentah, dan mengaudit kualitas serta kelayakannya sebelum pemodelan.

| ID | Acceptance Criteria |
|---|---|
| AC-F01.1 | **Given** sumber data telah ditetapkan, **when** data diambil, **then** berkas mentah tersimpan di `data/raw/` tanpa dimodifikasi, bersama catatan sumber (URL/nama dataset) dan tanggal pengambilan. |
| AC-F01.2 | **Given** data mentah tersedia, **when** audit dijalankan, **then** laporan audit memuat: nama komoditas, wilayah, tingkat harga, satuan, tanggal awal, tanggal akhir, jumlah observasi, persentase tanggal hilang, jumlah duplikasi tanggal, jumlah nilai tidak valid, dan catatan perubahan definisi/satuan (jika ada). |
| AC-F01.3 | **Given** audit selesai, **when** frekuensi diperiksa, **then** laporan menyatakan eksplisit apakah data adalah observasi harian atau agregasi; data bulanan/triwulanan **tidak** diterima sebagai data harian. |
| AC-F01.4 | **Given** hasil audit, **when** cakupan data kurang dari sasaran (12 bulan harian), **then** keputusan penyempitan komoditas/wilayah atau perubahan horizon/frekuensi dicatat eksplisit beserta alasannya. |
| AC-F01.5 | **Given** komoditas dari sumber, **when** nama dipetakan ke tiga komoditas rencana, **then** pemetaan memakai nomenklatur sumber yang sebenarnya dan tidak menggabungkan kategori berbeda hanya karena namanya mirip. |

---

### F-02 — Preprocessing data

**Deskripsi:** Membersihkan dan menstandarkan data menjadi deret harian per komoditas–wilayah.

| ID | Acceptance Criteria |
|---|---|
| AC-F02.1 | **Given** data mentah, **when** preprocessing dijalankan dua kali pada data yang sama, **then** kedua keluaran identik (deterministik). |
| AC-F02.2 | **Given** data memiliki tanggal hilang, **when** preprocessing berjalan, **then** tanggal hilang **tidak** diisi interpolasi otomatis; penanganan dipilih berdasarkan pola kehilangan dan keputusan didokumentasikan. |
| AC-F02.3 | **Given** ada tanggal duplikat atau harga tidak valid (nol, negatif, non-numerik), **when** preprocessing berjalan, **then** kasus tersebut ditangani sesuai aturan terdokumentasi dan jumlah baris terdampak dilaporkan. |
| AC-F02.4 | **Given** data dari satu seri, **when** preprocessing selesai, **then** data terurut menaik berdasarkan tanggal, satuan seragam, dan tingkat harga konsisten, serta tersimpan di `data/processed/`. |
| AC-F02.5 | **Given** data dari tingkat harga atau satuan berbeda, **when** akan digabung, **then** penggabungan hanya dilakukan dengan transformasi dan justifikasi tertulis; jika tidak, data dipisah. |

---

### F-03 — Feature engineering

**Deskripsi:** Membentuk fitur prediktif dari riwayat harga dan informasi kalender secara bebas kebocoran.

| ID | Acceptance Criteria |
|---|---|
| AC-F03.1 | **Given** deret harga harian, **when** fitur dibuat, **then** tersedia kolom `lag_1`, `lag_7`, `lag_14`, `lag_30`, `rolling_mean_7`, `rolling_mean_14`, `rolling_std_7`, `day_of_week`, `month`. |
| AC-F03.2 | **Given** baris untuk tanggal *t*, **when** fitur historis dihitung, **then** tidak ada fitur yang memakai harga pada tanggal ≥ *t* (rolling dihitung pada data yang sudah digeser). Terbukti lewat uji unit pada contoh sintetis yang nilai harinya diketahui. |
| AC-F03.3 | **Given** fungsi feature engineering yang sama, **when** dipanggil dari pipeline pelatihan dan dari modul inferensi, **then** untuk riwayat yang sama keduanya menghasilkan nilai fitur identik. |
| AC-F03.4 | **Given** baris awal tanpa riwayat cukup (mis. kurang dari 30 hari), **when** fitur dibuat, **then** baris tersebut dikeluarkan dari pelatihan atau ditandai, dan jumlah baris yang dibuang dilaporkan. |
| AC-F03.5 | **Given** fitur dengan nilai kosong akibat tanggal hilang, **when** dilatih, **then** baris tersebut tidak masuk pelatihan diam-diam; perlakuan terdokumentasi. |

---

### F-04 — Pelatihan dan pembandingan model

**Deskripsi:** Melatih Linear Regression (baseline), Random Forest Regressor (utama), dan Gradient Boosting Regressor (pembanding), serta membandingkannya dengan naive forecast.

| ID | Acceptance Criteria |
|---|---|
| AC-F04.1 | **Given** data fitur terpisah kronologis, **when** pelatihan dijalankan, **then** ketiga algoritma dilatih pada pembagian data **yang sama** untuk setiap komoditas–wilayah. |
| AC-F04.2 | **Given** pelatihan selesai, **when** hasil dilaporkan, **then** tersedia tabel perbandingan keempat pendekatan (tiga algoritma + naive) pada periode uji dan horizon yang sama. |
| AC-F04.3 | **Given** parameter acak (mis. `random_state`), **when** pelatihan diulang dengan konfigurasi sama, **then** hasil dapat direproduksi. |
| AC-F04.4 | **Given** tuning hiperparameter dilakukan, **when** nilai dipilih, **then** pemilihan hanya memakai data pelatihan/validasi; data uji akhir tidak digunakan untuk tuning. |
| AC-F04.5 | **Given** hasil perbandingan, **when** model final dipilih, **then** alasan pemilihan (metrik dan kestabilan) tertulis; Random Forest **tidak** dinyatakan terbaik tanpa bukti evaluasi. |

---

### F-05 — Evaluasi model

**Deskripsi:** Mengukur kinerja model pada data masa depan yang tidak dipakai pelatihan, meniru proses rekursif aplikasi.

| ID | Acceptance Criteria |
|---|---|
| AC-F05.1 | **Given** data terurut, **when** dibagi, **then** pembagian bersifat kronologis (latih → validasi → uji akhir) dan/atau memakai `TimeSeriesSplit`/*rolling forecasting origin*; **tidak ada** random train-test split sebagai evaluasi utama. |
| AC-F05.2 | **Given** periode uji, **when** evaluasi tujuh hari dijalankan, **then** untuk setiap forecast origin, prediksi hari ke-2 hingga ke-7 memakai hasil prediksi sebelumnya (bukan harga aktual hari-hari yang belum diketahui saat origin). |
| AC-F05.3 | **Given** hasil prediksi, **when** metrik dihitung, **then** MAE, RMSE, dan MAPE dilaporkan pada data uji, per komoditas, dan per horizon h = 1…7. |
| AC-F05.4 | **Given** nilai aktual nol atau mendekati nol, **when** MAPE dihitung, **then** kasus tersebut ditangani secara terdokumentasi dan keterbatasan MAPE dijelaskan. |
| AC-F05.5 | **Given** evaluasi selesai, **when** laporan dibuat, **then** memuat tabel metrik dan grafik harga aktual vs prediksi pada periode uji; klaim "akurat" tidak didasarkan pada kemiripan grafik atau skor data pelatihan. |
| AC-F05.6 | **Given** hasil model ML, **when** dibandingkan dengan naive forecast, **then** laporan menyatakan secara eksplisit apakah model lebih baik, setara, atau lebih buruk dari baseline. |
| AC-F05.7 | **Given** jumlah forecast origin pada periode uji, **when** dilaporkan, **then** jumlah origin dan rentang tanggalnya tercatat agar ketidakpastian estimasi metrik dapat dinilai. |

---

### F-06 — Penyimpanan dan pemuatan artefak model

**Deskripsi:** Menyimpan model terpilih dan metadata sebagai `.joblib`, lalu memuatnya kembali di aplikasi.

| ID | Acceptance Criteria |
|---|---|
| AC-F06.1 | **Given** model terpilih, **when** disimpan, **then** artefak `.joblib` dibuat di `models/` dengan nama memuat identitas komoditas (dan wilayah jika model per wilayah). |
| AC-F06.2 | **Given** artefak tersimpan, **when** dimuat ulang di proses baru, **then** model menghasilkan prediksi identik dengan model sebelum disimpan untuk input yang sama. |
| AC-F06.3 | **Given** artefak, **when** metadata dibaca, **then** memuat minimal: komoditas, wilayah, satuan, tingkat harga, sumber data, tanggal data terakhir, daftar fitur (berurutan), algoritma, hiperparameter, versi model, tanggal pelatihan, versi pustaka utama, dan hasil evaluasi (MAE, RMSE, MAPE per horizon). |
| AC-F06.4 | **Given** artefak dengan metadata tidak lengkap, **when** dimuat oleh aplikasi, **then** aplikasi menolak memakainya dan menampilkan pesan yang sesuai. |
| AC-F06.5 | **Given** perbedaan versi pustaka antara pelatihan dan inferensi, **when** artefak dimuat, **then** sistem menampilkan peringatan (atau menolak) sesuai kebijakan terdokumentasi. |

---

### F-07 — Forecasting rekursif 7 hari

**Deskripsi:** Modul inferensi yang menghasilkan tujuh estimasi harian dari riwayat harga terakhir.

| ID | Acceptance Criteria |
|---|---|
| AC-F07.1 | **Given** riwayat harga memadai, **when** prediksi dijalankan, **then** keluaran berupa tepat tujuh nilai untuk tanggal observasi terakhir + 1 hingga + 7 hari kalender. |
| AC-F07.2 | **Given** proses rekursif, **when** setiap langkah selesai, **then** nilai prediksi ditambahkan ke riwayat sementara dan fitur langkah berikutnya dihitung ulang dari riwayat tersebut, memakai fungsi feature engineering yang sama dengan pelatihan. |
| AC-F07.3 | **Given** modul forecasting yang sama, **when** dipakai oleh evaluasi dan oleh aplikasi, **then** keduanya memanggil implementasi yang sama (bukan dua implementasi terpisah). |
| AC-F07.4 | **Given** riwayat asli, **when** prediksi selesai, **then** riwayat asli tidak berubah (riwayat sementara dipisah dari data sumber). |
| AC-F07.5 | **Given** input yang sama dan artefak yang sama, **when** prediksi diulang, **then** hasil identik. |
| AC-F07.6 | **Given** riwayat kurang dari yang dibutuhkan fitur terpanjang (lag 30 hari), **when** prediksi diminta, **then** sistem menolak dengan pesan jelas dan tidak mengeluarkan angka. |

---

### F-08 — Pemilihan komoditas dan wilayah

**Deskripsi:** Kontrol input pada antarmuka untuk memilih komoditas dan, bila relevan, wilayah.

| ID | Acceptance Criteria |
|---|---|
| AC-F08.1 | **Given** aplikasi dibuka, **when** halaman dimuat, **then** pilihan komoditas hanya berisi komoditas yang memiliki artefak model tervalidasi. |
| AC-F08.2 | **Given** hanya satu wilayah tervalidasi, **when** halaman dimuat, **then** pilihan wilayah tidak ditampilkan sebagai opsi palsu (wilayah ditampilkan sebagai informasi tetap). |
| AC-F08.3 | **Given** lebih dari satu wilayah tervalidasi, **when** pengguna memilih komoditas, **then** daftar wilayah hanya memuat wilayah yang memiliki data **dan** model tervalidasi untuk komoditas tersebut. |
| AC-F08.4 | **Given** komoditas atau wilayah yang tidak didukung, **when** dikirim (mis. lewat API Gradio), **then** sistem menolak dengan pesan validasi. |
| AC-F08.5 | **Given** tidak ada pilihan yang dipilih, **when** tombol prediksi ditekan, **then** tampil pesan meminta pemilihan; tidak ada prediksi dijalankan. |

---

### F-09 — Ringkasan data terakhir

| ID | Acceptance Criteria |
|---|---|
| AC-F09.1 | **Given** prediksi berhasil, **when** hasil ditampilkan, **then** tampil tanggal observasi terakhir dan harga aktual terakhir beserta satuannya. |
| AC-F09.2 | **Given** data historis, **when** ringkasan dibuat, **then** nilai tanggal dan harga identik dengan baris terakhir valid pada data terproses. |
| AC-F09.3 | **Given** ringkasan tampil, **when** dibaca pengguna, **then** juga tercantum komoditas, wilayah, dan tingkat harga (mis. eceran/konsumen). |

---

### F-10 — Tabel estimasi 7 hari

| ID | Acceptance Criteria |
|---|---|
| AC-F10.1 | **Given** prediksi berhasil, **when** tabel ditampilkan, **then** memuat tujuh baris dengan kolom minimal: hari ke-*h*, tanggal, estimasi harga, dan satuan. |
| AC-F10.2 | **Given** tabel tampil, **when** diperiksa, **then** tanggal berurutan harian tanpa celah, dimulai sehari setelah tanggal observasi terakhir. |
| AC-F10.3 | **Given** estimasi harga, **when** ditampilkan, **then** diformat konsisten (pemisah ribuan sesuai lokal Indonesia, pembulatan sesuai satuan) dan diberi label "estimasi". |
| AC-F10.4 | **Given** tabel tampil, **when** pengguna membutuhkan, **then** tabel dapat disalin (BOLEH: diunduh sebagai CSV). |

---

### F-11 — Grafik riwayat dan prediksi

| ID | Acceptance Criteria |
|---|---|
| AC-F11.1 | **Given** prediksi berhasil, **when** grafik ditampilkan, **then** memuat garis riwayat harga aktual (jendela waktu terakhir yang ditentukan, mis. 60–90 hari) dan garis estimasi 7 hari yang berbeda secara visual. |
| AC-F11.2 | **Given** grafik tampil, **when** dibaca, **then** memiliki judul, label sumbu (tanggal, harga dengan satuan), legenda, dan penanda jelas antara data aktual dan estimasi. |
| AC-F11.3 | **Given** data dan estimasi yang sama, **when** dibandingkan dengan tabel, **then** nilai pada grafik konsisten dengan tabel. |
| AC-F11.4 | **Given** grafik dihasilkan berulang kali, **when** halaman dipakai lama, **then** tidak terjadi kebocoran memori yang nyata (figur Matplotlib ditutup setelah dirender). |

---

### F-12 — Informasi model, sumber, dan peringatan

| ID | Acceptance Criteria |
|---|---|
| AC-F12.1 | **Given** hasil ditampilkan, **when** pengguna melihat panel informasi, **then** terlihat: algoritma, versi model, tanggal pelatihan, sumber data, tanggal data terakhir, dan tanggal pengambilan data. |
| AC-F12.2 | **Given** hasil ditampilkan, **when** dibaca, **then** peringatan bahwa hasil adalah estimasi, bukan harga aktual/resmi dan bukan jaminan harga mendatang, terlihat tanpa perlu *scroll* ke bawah panel hasil atau interaksi tambahan. |
| AC-F12.3 | **Given** peringatan, **when** diperiksa, **then** juga menyebut bahwa kesalahan dapat membesar pada hari-hari akhir horizon akibat prediksi rekursif. |
| AC-F12.4 | **Given** informasi model, **when** dibandingkan dengan metadata artefak, **then** seluruh nilai bersumber dari metadata, bukan teks yang ditulis tetap (*hard-coded*). |

---

### F-13 — Penanganan kondisi gagal

| ID | Kondisi | Acceptance Criteria |
|---|---|---|
| AC-F13.1 | Dataset tidak ditemukan | **Given** berkas data hilang, **when** prediksi diminta, **then** tampil pesan "data tidak ditemukan" yang spesifik; tidak ada tabel/grafik prediksi. |
| AC-F13.2 | Data terlalu sedikit | **Given** riwayat < minimum yang dibutuhkan fitur, **when** prediksi diminta, **then** tampil pesan jumlah data tidak cukup beserta kebutuhan minimum. |
| AC-F13.3 | Data terlalu lama (*stale*) | **Given** selisih antara tanggal hari ini dan observasi terakhir melebihi ambang yang dikonfigurasi, **when** prediksi diminta, **then** aplikasi menolak atau menampilkan peringatan menonjol sesuai kebijakan yang ditetapkan, tanpa menampilkan prediksi seolah valid. |
| AC-F13.4 | Fitur tak dapat dibentuk | **Given** riwayat memiliki celah/NaN pada jendela fitur melebihi toleransi, **when** prediksi diminta, **then** tampil pesan yang menyebut penyebab, bukan galat teknis mentah. |
| AC-F13.5 | Artefak tidak cocok | **Given** metadata artefak tidak sesuai dengan komoditas/wilayah terpilih atau daftar fitur tidak cocok, **when** prediksi diminta, **then** aplikasi menolak dan menampilkan pesan ketidakcocokan. |
| AC-F13.6 | Artefak tidak ada/rusak | **Given** berkas `.joblib` hilang atau gagal dimuat, **when** prediksi diminta, **then** tampil pesan kegagalan pemuatan model. |
| AC-F13.7 | Galat tak terduga | **Given** pengecualian yang tidak ditangani, **when** terjadi, **then** pengguna melihat pesan umum yang ramah, detail teknis dicatat ke log, dan aplikasi tetap berjalan. |
| AC-F13.8 | Konsistensi | **Given** salah satu kondisi di atas, **when** pesan galat tampil, **then** tabel, grafik, dan ringkasan hasil sebelumnya dikosongkan agar tidak menyisakan prediksi lama. |

---

### F-14 — Dokumentasi dan ketertelusuran

| ID | Acceptance Criteria |
|---|---|
| AC-F14.1 | **Given** repositori, **when** pengembang baru membaca `README.md`, **then** ia dapat memasang dependensi, menjalankan pipeline pelatihan, dan menjalankan aplikasi dengan langkah-langkah tertulis. |
| AC-F14.2 | **Given** setiap model terlatih, **when** ditelusuri, **then** terdapat hubungan terdokumentasi ke sumber data, periode data, versi model, dan metrik evaluasi. |
| AC-F14.3 | **Given** laporan proyek, **when** diperiksa, **then** memuat bagian keterbatasan data, metode, dan model. |
| AC-F14.4 | **Given** perubahan model atau koreksi data, **when** dilakukan, **then** tercatat dalam log perubahan (*changelog*) dengan tanggal dan alasan. |
| AC-F14.5 | **Given** keputusan teknis penting (wilayah, definisi harga, penanganan missing values, pemilihan model), **when** diperiksa, **then** setiap keputusan terdokumentasi beserta alasannya. |

---

### F-15 — Tampilan metrik evaluasi per horizon di aplikasi (SEBAIKNYA)

| ID | Acceptance Criteria |
|---|---|
| AC-F15.1 | **Given** metadata artefak memuat metrik per horizon, **when** hasil ditampilkan, **then** panel dapat menunjukkan MAE/MAPE hari ke-1 hingga ke-7 dari periode uji, diberi label periode uji. |
| AC-F15.2 | **Given** metrik tampil, **when** dibaca, **then** disertai catatan bahwa metrik berasal dari data historis dan bukan jaminan performa mendatang. |

---

## 4. Functional Requirements

### 4.1 Akuisisi dan audit data (F-01)

| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-DAT-001 | Sistem HARUS menyediakan modul pengambilan/pemuatan data (`data_loader.py`) yang membaca data harga dari sumber yang ditetapkan. | HARUS |
| FR-DAT-002 | Sistem HARUS menyimpan data mentah apa adanya di `data/raw/` dan tidak menimpanya oleh proses selanjutnya. | HARUS |
| FR-DAT-003 | Sistem HARUS mencatat sumber, URL/identitas dataset, dan tanggal pengambilan untuk setiap berkas mentah. | HARUS |
| FR-DAT-004 | Sistem HARUS menghasilkan laporan audit kualitas data sesuai AC-F01.2. | HARUS |
| FR-DAT-005 | Sistem HARUS memverifikasi bahwa frekuensi data adalah harian dan menolak data agregat (bulanan/triwulanan/tahunan) sebagai masukan pemodelan harian. | HARUS |
| FR-DAT-006 | Sistem HARUS memverifikasi bahwa satu seri memakai satu tingkat harga dan satu satuan yang konsisten. | HARUS |
| FR-DAT-007 | Sistem HARUS memverifikasi nama komoditas terhadap nomenklatur sumber dan tidak menggabungkan kategori berbeda secara otomatis. | HARUS |
| FR-DAT-008 | Sistem HARUS memverifikasi bahwa setiap pilihan wilayah memiliki cakupan konsisten sepanjang periode data. | HARUS |
| FR-DAT-009 | Sistem SEBAIKNYA menyediakan mekanisme alternatif impor manual (berkas CSV/Excel yang diunduh pengembang) apabila API/unduhan otomatis tidak tersedia. | SEBAIKNYA |
| FR-DAT-010 | Dataset pendukung dari Satu Data Indonesia BOLEH dipakai untuk konteks atau pemeriksaan silang, tetapi TIDAK BOLEH menjadi target pemodelan harian. | HARUS |

### 4.2 Preprocessing (F-02)

| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-PRE-001 | Sistem HARUS mengurutkan data berdasarkan tanggal, menormalkan format tanggal, dan mengonversi harga ke tipe numerik. | HARUS |
| FR-PRE-002 | Sistem HARUS mendeteksi dan menangani tanggal duplikat dengan aturan yang terdokumentasi. | HARUS |
| FR-PRE-003 | Sistem HARUS mendeteksi nilai tidak valid (nol, negatif, non-numerik, pencilan ekstrem yang dicurigai salah input) dan menandai/menangani sesuai aturan terdokumentasi. | HARUS |
| FR-PRE-004 | Sistem TIDAK BOLEH mengisi tanggal hilang dengan interpolasi otomatis; strategi penanganan ditentukan setelah analisis pola kehilangan dan dicatat. | HARUS |
| FR-PRE-005 | Sistem HARUS membangun indeks tanggal harian per seri sehingga tanggal hilang tampak eksplisit (bukan tersembunyi akibat baris yang hilang). | HARUS |
| FR-PRE-006 | Sistem HARUS menyimpan hasil preprocessing di `data/processed/` dan mencatat jumlah baris sebelum/sesudah setiap langkah. | HARUS |

### 4.3 Feature engineering (F-03)

| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-FEA-001 | Sistem HARUS menghasilkan fitur `lag_1`, `lag_7`, `lag_14`, `lag_30`. | HARUS |
| FR-FEA-002 | Sistem HARUS menghasilkan `rolling_mean_7`, `rolling_mean_14`, dan `rolling_std_7` dari data yang sudah digeser (*shift*) minimal satu hari. | HARUS |
| FR-FEA-003 | Sistem HARUS menghasilkan fitur kalender `day_of_week` dan `month` dari tanggal target yang diprediksi. | HARUS |
| FR-FEA-004 | Target pelatihan HARUS berupa harga pada hari *t*, dengan seluruh fitur hanya memakai informasi sampai hari *t−1*. | HARUS |
| FR-FEA-005 | Satu implementasi fungsi pembentukan fitur HARUS dipakai bersama oleh pelatihan, evaluasi, dan inferensi. | HARUS |
| FR-FEA-006 | Urutan dan nama kolom fitur HARUS tetap dan tersimpan di metadata artefak. | HARUS |
| FR-FEA-007 | Sistem HARUS menangani baris dengan fitur tidak lengkap sesuai aturan terdokumentasi (lihat AC-F03.4 dan AC-F03.5). | HARUS |
| FR-FEA-008 | Fitur tambahan di luar daftar awal (mis. fitur hari libur) BOLEH diuji sebagai eksperimen tetapi HANYA dimasukkan ke model final jika terbukti bermanfaat pada validasi dan dapat dihitung pada saat inferensi. | BOLEH |

### 4.4 Pelatihan model (F-04)

| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-MOD-001 | Sistem HARUS melatih `LinearRegression` sebagai baseline. | HARUS |
| FR-MOD-002 | Sistem HARUS melatih `RandomForestRegressor` sebagai algoritma utama. | HARUS |
| FR-MOD-003 | Sistem HARUS melatih `GradientBoostingRegressor` sebagai algoritma pembanding. | HARUS |
| FR-MOD-004 | Sistem HARUS menghitung naive forecast sebagai baseline non-ML tambahan. | HARUS |
| FR-MOD-005 | Ketiga algoritma HARUS dilatih dan diuji pada pembagian kronologis yang identik. | HARUS |
| FR-MOD-006 | Pelatihan HARUS dijalankan lewat skrip/notebook (`train.py`) yang terpisah dari `app.py`; aplikasi TIDAK BOLEH melatih model saat melayani permintaan. | HARUS |
| FR-MOD-007 | Seluruh `random_state` dan konfigurasi pelatihan HARUS dicatat agar hasil dapat direproduksi. | HARUS |

### 4.5 Evaluasi (F-05)

| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-EVA-001 | Sistem HARUS membagi data secara kronologis menjadi latih, validasi, dan uji akhir; proporsi disesuaikan dengan panjang data dan dicatat. | HARUS |
| FR-EVA-002 | Sistem SEBAIKNYA memakai `TimeSeriesSplit` atau *rolling forecasting origin* untuk evaluasi yang lebih kuat. | SEBAIKNYA |
| FR-EVA-003 | Sistem TIDAK BOLEH memakai random train-test split sebagai evaluasi utama. | HARUS |
| FR-EVA-004 | Evaluasi tujuh hari HARUS meniru prediksi rekursif (modul forecasting yang sama dengan aplikasi). | HARUS |
| FR-EVA-005 | Sistem HARUS menghitung MAE, RMSE, dan MAPE. | HARUS |
| FR-EVA-006 | Sistem HARUS melaporkan metrik per komoditas, dan per horizon h = 1…7. | HARUS |
| FR-EVA-007 | Sistem HARUS menangani MAPE pada nilai aktual nol/mendekati nol dan mendokumentasikan caranya. | HARUS |
| FR-EVA-008 | Sistem HARUS membandingkan seluruh model terhadap naive forecast pada periode dan horizon yang sama. | HARUS |
| FR-EVA-009 | Sistem HARUS menghasilkan tabel metrik dan grafik aktual vs prediksi pada periode uji. | HARUS |
| FR-EVA-010 | Data uji akhir HANYA boleh dipakai untuk pelaporan final setelah model dan hiperparameter dikunci. | HARUS |

### 4.6 Artefak model (F-06)

| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-ART-001 | Sistem HARUS menyimpan model terpilih per komoditas (dan per wilayah bila dilatih per wilayah) ke `models/` dalam format `.joblib`. | HARUS |
| FR-ART-002 | Artefak HARUS menyertakan metadata sesuai AC-F06.3. | HARUS |
| FR-ART-003 | Nama berkas HARUS memuat identitas komoditas (dan wilayah) secara unik, mis. `model_beras_medium.joblib`. | HARUS |
| FR-ART-004 | Sistem HARUS menyediakan fungsi pemuatan artefak yang memvalidasi kelengkapan metadata. | HARUS |
| FR-ART-005 | Sistem HARUS membandingkan komoditas/wilayah pada metadata dengan pilihan pengguna sebelum inferensi. | HARUS |
| FR-ART-006 | Sistem SEBAIKNYA menyimpan ringkasan riwayat harga terbaru yang diperlukan inferensi (atau referensi ke berkas data terproses) beserta tanggal pembaruannya. | SEBAIKNYA |
| FR-ART-007 | Artefak `.joblib` HANYA boleh dimuat dari sumber tepercaya (berkas yang dibuat pengembang sendiri). | HARUS |

### 4.7 Forecasting rekursif (F-07)

| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-FOR-001 | Sistem HARUS menyediakan modul `forecasting.py` dengan fungsi yang menerima riwayat harga dan artefak, lalu mengembalikan tujuh estimasi harian. | HARUS |
| FR-FOR-002 | Horizon HARUS tujuh hari kalender setelah tanggal observasi terakhir. | HARUS |
| FR-FOR-003 | Setiap langkah HARUS: membentuk fitur dari riwayat sementara → memprediksi → menambahkan hasil ke riwayat sementara. | HARUS |
| FR-FOR-004 | Fungsi HARUS memvalidasi kecukupan riwayat (≥ jendela fitur terpanjang) sebelum prediksi. | HARUS |
| FR-FOR-005 | Fungsi HARUS memvalidasi bahwa jendela fitur tidak memiliki nilai kosong melebihi toleransi. | HARUS |
| FR-FOR-006 | Fungsi TIDAK BOLEH menggunakan harga aktual setelah tanggal observasi terakhir. | HARUS |
| FR-FOR-007 | Fungsi HARUS mengembalikan struktur data berisi tanggal, nilai estimasi, dan metadata ringkas (komoditas, versi model). | HARUS |
| FR-FOR-008 | Fungsi SEBAIKNYA memastikan estimasi tidak bernilai tidak masuk akal (mis. negatif) dan menandai atau menolak hasil tersebut. | SEBAIKNYA |

### 4.8 Aplikasi Gradio (F-08 hingga F-12, F-15)

| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-APP-001 | Aplikasi (`app.py`) HARUS menyediakan kontrol pemilihan komoditas dari daftar yang tervalidasi. | HARUS |
| FR-APP-002 | Aplikasi HARUS menyediakan kontrol pemilihan wilayah hanya jika terdapat lebih dari satu wilayah tervalidasi. | HARUS |
| FR-APP-003 | Aplikasi HARUS menyediakan tombol "Prediksi" yang memicu proses validasi → pemuatan model → forecasting. | HARUS |
| FR-APP-004 | Aplikasi HARUS memvalidasi ulang pilihan di sisi fungsi Python (bukan hanya mengandalkan dropdown). | HARUS |
| FR-APP-005 | Aplikasi HARUS menampilkan tanggal observasi terakhir, harga terakhir, satuan, komoditas, wilayah, dan tingkat harga. | HARUS |
| FR-APP-006 | Aplikasi HARUS menampilkan tabel estimasi 7 hari (kolom: hari ke-*h*, tanggal, estimasi harga, satuan). | HARUS |
| FR-APP-007 | Tabel HARUS menandai nilai sebagai estimasi. | HARUS |
| FR-APP-008 | Aplikasi HARUS menampilkan grafik riwayat harga dan estimasi 7 hari (Matplotlib). | HARUS |
| FR-APP-009 | Grafik HARUS membedakan data aktual dan estimasi serta memuat judul, label sumbu, dan legenda. | HARUS |
| FR-APP-010 | Aplikasi HARUS menampilkan informasi algoritma, versi model, tanggal pelatihan, sumber data, dan tanggal pembaruan data. | HARUS |
| FR-APP-011 | Aplikasi HARUS menampilkan peringatan bahwa hasil adalah estimasi dan bukan harga aktual/resmi. | HARUS |
| FR-APP-012 | Aplikasi HARUS memuat model sesuai pilihan dan TIDAK BOLEH melatih ulang model pada setiap permintaan. | HARUS |
| FR-APP-013 | Aplikasi SEBAIKNYA menampilkan metrik evaluasi per horizon dari metadata artefak. | SEBAIKNYA |

### 4.9 Penanganan kondisi gagal (F-13)

| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-ERR-001 | Aplikasi HARUS menampilkan pesan jelas jika dataset tidak ditemukan. | HARUS |
| FR-ERR-002 | Aplikasi HARUS menampilkan pesan jelas jika data historis terlalu sedikit. | HARUS |
| FR-ERR-003 | Aplikasi HARUS menampilkan pesan atau menolak prediksi jika data terakhir melebihi ambang usia yang dikonfigurasi. | HARUS |
| FR-ERR-004 | Aplikasi HARUS menampilkan pesan jelas jika fitur tidak dapat dibentuk. | HARUS |
| FR-ERR-005 | Aplikasi HARUS menampilkan pesan jelas jika artefak tidak cocok dengan pilihan pengguna, hilang, atau rusak. | HARUS |
| FR-ERR-006 | Aplikasi TIDAK BOLEH menampilkan tabel/grafik prediksi sebagai valid ketika salah satu kondisi gagal di atas terjadi. | HARUS |
| FR-ERR-007 | Aplikasi HARUS mencatat galat teknis ke log dan menampilkan pesan yang tidak membocorkan jalur berkas internal atau *stack trace* kepada pengguna. | HARUS |
| FR-ERR-008 | Aplikasi HARUS membersihkan keluaran sebelumnya ketika terjadi kegagalan pada permintaan baru. | HARUS |

### 4.10 Dokumentasi dan akuntabilitas (F-14)

| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-DOC-001 | Repositori HARUS memiliki `README.md` berisi cara instalasi, pelatihan, dan menjalankan aplikasi. | HARUS |
| FR-DOC-002 | Repositori HARUS memiliki `requirements.txt` dengan versi pustaka yang dipin. | HARUS |
| FR-DOC-003 | Proyek HARUS mendokumentasikan keputusan teknis, laporan audit data, laporan evaluasi, dan keterbatasan. | HARUS |
| FR-DOC-004 | Proyek HARUS memelihara log perubahan model/data. | HARUS |
| FR-DOC-005 | Proyek HARUS menjaga `project-overview.md` dan `requirements.md` tetap konsisten bila terjadi perubahan ruang lingkup. | HARUS |

---

## 5. Non-Functional Requirements

### 5.1 Integritas ilmiah dan validitas model

| ID | Kebutuhan | Cara verifikasi |
|---|---|---|
| NFR-VAL-001 | Sistem HARUS bebas data leakage: tidak ada fitur yang memakai informasi pada atau setelah tanggal target. | Uji unit pada deret sintetis; tinjauan kode |
| NFR-VAL-002 | Evaluasi HARUS kronologis dan tidak memakai pembagian acak sebagai evaluasi utama. | Tinjauan skrip evaluasi |
| NFR-VAL-003 | Prosedur prediksi pada evaluasi dan aplikasi HARUS identik (modul yang sama). | Uji: output evaluasi = output aplikasi untuk origin yang sama |
| NFR-VAL-004 | Klaim performa HARUS didasarkan pada metrik data uji dan perbandingan dengan baseline, bukan skor data pelatihan atau kemiripan grafik. | Tinjauan laporan |
| NFR-VAL-005 | Tidak ada ambang akurasi numerik yang ditetapkan sebelum karakteristik data diketahui; kelayakan ditentukan dari perbandingan terhadap baseline. | Tinjauan laporan |

### 5.2 Reproduksibilitas

| ID | Kebutuhan |
|---|---|
| NFR-REP-001 | Pipeline dari data mentah hingga artefak HARUS dapat dijalankan ulang dengan hasil identik pada lingkungan yang sama (seed tetap, versi pustaka dipin). |
| NFR-REP-002 | Perintah untuk menjalankan seluruh pipeline pelatihan SEBAIKNYA dapat dipanggil lewat satu titik masuk (mis. `python -m src.train`). |
| NFR-REP-003 | Versi Python dan pustaka utama (Pandas, NumPy, Scikit-learn, Joblib, Gradio, Matplotlib) HARUS tercatat. |

### 5.3 Kinerja

| ID | Kebutuhan | Catatan |
|---|---|---|
| NFR-PERF-001 | Setelah artefak dimuat, satu permintaan prediksi (7 hari) HARUS selesai dalam waktu yang wajar untuk penggunaan interaktif. Target awal: ≤ 5 detik pada laptop standar tanpa GPU. | Target awal; dikonfirmasi setelah ukuran model diketahui |
| NFR-PERF-002 | Model SEBAIKNYA dimuat sekali (cache) dan dipakai ulang antarpermintaan, bukan dimuat dari disk setiap klik. | |
| NFR-PERF-003 | Ukuran total artefak SEBAIKNYA tetap praktis untuk dijalankan di mesin pengembangan standar (mis. mengatur `n_estimators` dan `max_depth` secara wajar). | |
| NFR-PERF-004 | Pelatihan seluruh model SEBAIKNYA selesai dalam waktu yang dapat diulang berkali-kali selama masa pengerjaan (target indikatif: menit, bukan jam, untuk data harian beberapa ribu baris). | |

### 5.4 Keandalan dan ketahanan

| ID | Kebutuhan |
|---|---|
| NFR-REL-001 | Aplikasi HARUS tetap berjalan setelah terjadi kegagalan pada satu permintaan. |
| NFR-REL-002 | Aplikasi HARUS menolak input tidak valid, bukan menghasilkan keluaran keliru secara diam-diam. |
| NFR-REL-003 | Aplikasi HARUS deterministik: input dan artefak yang sama menghasilkan keluaran yang sama. |

### 5.5 Kegunaan (*usability*)

| ID | Kebutuhan |
|---|---|
| NFR-USA-001 | Antarmuka HARUS berbahasa Indonesia, jelas, dan dapat digunakan tanpa pengetahuan Machine Learning. |
| NFR-USA-002 | Alur utama (pilih → prediksi → baca hasil) HARUS dapat diselesaikan pengguna baru tanpa petunjuk tambahan. |
| NFR-USA-003 | Tampilan HARUS terbaca pada layar laptop dan layar ponsel (responsif bawaan Gradio). |
| NFR-USA-004 | Format angka dan tanggal HARUS konsisten dan sesuai konvensi Indonesia (mis. Rp 15.000/kg, tanggal `DD MMM YYYY`). |
| NFR-USA-005 | Pesan galat HARUS menyebut apa yang salah dan apa yang dapat dilakukan pengguna, dalam bahasa non-teknis. |
| NFR-USA-006 | Grafik SEBAIKNYA tidak mengandalkan warna semata untuk membedakan aktual dan estimasi (mis. gaya garis berbeda). |

### 5.6 Akuntabilitas dan ketertelusuran

| ID | Kebutuhan |
|---|---|
| NFR-ACC-001 | Setiap hasil prediksi HARUS dapat ditelusuri ke: sumber data, periode data, versi model, dan metrik evaluasi. |
| NFR-ACC-002 | Aplikasi TIDAK BOLEH menyajikan estimasi sebagai harga resmi atau kepastian harga masa depan. |
| NFR-ACC-003 | Keterbatasan model dan kemungkinan kesalahan HARUS disampaikan secara terbuka di antarmuka dan laporan. |
| NFR-ACC-004 | Perubahan model dan koreksi data HARUS tercatat. |

### 5.7 Keterpeliharaan (*maintainability*)

| ID | Kebutuhan |
|---|---|
| NFR-MNT-001 | Kode HARUS dimodularisasi sesuai struktur: `data_loader`, `preprocessing`, `feature_engineering`, `train`, `evaluate`, `forecasting`, dan `app`. |
| NFR-MNT-002 | Parameter yang dapat berubah (daftar komoditas, horizon, ambang usia data, jumlah minimum data, jendela fitur) SEBAIKNYA berada di satu konfigurasi, bukan tersebar di kode. |
| NFR-MNT-003 | Kode SEBAIKNYA mengikuti PEP 8, memakai *type hints* dan *docstring* pada fungsi publik. |
| NFR-MNT-004 | Fungsi inti (feature engineering, forecasting rekursif, perhitungan metrik) HARUS memiliki uji otomatis. |
| NFR-MNT-005 | Penambahan komoditas/wilayah baru SEBAIKNYA hanya memerlukan data baru, pelatihan, dan artefak baru tanpa mengubah logika inti. |

### 5.8 Keamanan dan privasi

| ID | Kebutuhan |
|---|---|
| NFR-SEC-001 | Sistem TIDAK BOLEH mengumpulkan atau menyimpan data pribadi pengguna. |
| NFR-SEC-002 | Input pengguna HARUS divalidasi terhadap daftar pilihan yang diizinkan; sistem tidak boleh menerima jalur berkas atau nama model sembarang dari pengguna (mencegah *path traversal*). |
| NFR-SEC-003 | Berkas `.joblib` (berbasis *pickle*) HANYA dimuat dari direktori `models/` milik proyek dan tidak dari unggahan pengguna. |
| NFR-SEC-004 | Kredensial/kunci (jika suatu saat ada) TIDAK BOLEH ditulis di dalam kode atau repositori. |
| NFR-SEC-005 | Data dari sumber publik HARUS digunakan sesuai ketentuan lisensi/penggunaan sumber, dan sumber dikreditkan di antarmuka dan dokumentasi. |

### 5.9 Portabilitas dan lingkungan

| ID | Kebutuhan |
|---|---|
| NFR-POR-001 | Sistem HARUS dapat berjalan secara lokal pada Windows, macOS, atau Linux dengan Python 3.x yang didukung pustaka terpilih. |
| NFR-POR-002 | Sistem HARUS berjalan pada CPU saja, tanpa GPU. |
| NFR-POR-003 | Seluruh dependensi HARUS terdaftar di `requirements.txt`. |

### 5.10 Pengujian

| ID | Kebutuhan |
|---|---|
| NFR-TST-001 | Setiap acceptance criteria pada Bagian 3 HARUS dapat diverifikasi lewat uji otomatis, uji manual terdokumentasi, atau inspeksi artefak. |
| NFR-TST-002 | Uji unit HARUS mencakup: pembentukan fitur (tanpa leakage), perhitungan metrik (termasuk kasus MAPE nol), forecasting rekursif (7 langkah, riwayat tidak berubah), dan validasi metadata artefak. |
| NFR-TST-003 | Uji integrasi HARUS mencakup alur utuh dari pilihan pengguna hingga tabel dan grafik, serta setiap kondisi gagal pada F-13. |

---

## 6. Batasan Sistem

### 6.1 Batasan ruang lingkup

| ID | Batasan |
|---|---|
| CON-001 | Komoditas awal terbatas pada beras medium, cabai merah, dan telur ayam ras (disesuaikan dengan nomenklatur sumber). |
| CON-002 | Cakupan wilayah terbatas pada satu tingkat nasional atau satu provinsi, ditentukan setelah audit data. Pilihan wilayah tambahan hanya ada jika data dan model tervalidasi. |
| CON-003 | Hanya satu tingkat harga (konsumen/eceran) dan satu satuan per seri. |
| CON-004 | Frekuensi data target adalah harian; horizon prediksi tetap tujuh hari kalender. |
| CON-005 | Strategi prediksi awal adalah recursive one-step forecasting. Strategi multi-horizon langsung hanya dipertimbangkan setelah versi dasar selesai. |
| CON-006 | Algoritma terbatas pada Linear Regression, Random Forest Regressor, dan Gradient Boosting Regressor. |

### 6.2 Di luar ruang lingkup (*out of scope*)

| ID | Tidak dikerjakan |
|---|---|
| OOS-001 | Prediksi seluruh komoditas dan seluruh wilayah Indonesia. |
| OOS-002 | Analisis sebab-akibat atau penjelasan kausal faktor ekonomi. |
| OOS-003 | Rekomendasi pembelian, penjualan, atau intervensi pasar. |
| OOS-004 | Integrasi *real-time* yang menjamin data selalu mutakhir (termasuk *scraping* otomatis terjadwal). |
| OOS-005 | Sistem produksi berskala nasional, atau layanan dengan jaminan akurasi/SLA tertentu. |
| OOS-006 | Autentikasi pengguna, akun, dan penyimpanan riwayat pengguna. |
| OOS-007 | Interval prediksi/kuantil (dapat dipertimbangkan sebagai pengembangan lanjutan). |

### 6.3 Batasan teknis dan sumber daya

| ID | Batasan |
|---|---|
| CON-007 | Teknologi utama: Python, Pandas, NumPy, Scikit-learn, Joblib, Gradio, Matplotlib; Jupyter Notebook opsional. |
| CON-008 | Waktu pengerjaan 2–3 minggu; jika hanya 2 minggu, integrasi Gradio dan dokumentasi dikerjakan setelah pipeline data dan model dasar selesai. Validasi data dan evaluasi TIDAK BOLEH dikorbankan demi fitur antarmuka. |
| CON-009 | Pelatihan model dipisah dari aplikasi; aplikasi hanya melakukan inferensi dari artefak `.joblib`. |
| CON-010 | Aplikasi tidak menjamin data selalu mutakhir; kemutakhiran bergantung pada tanggal data terakhir yang tersedia. |

### 6.4 Batasan metodologis (keterbatasan yang diakui)

| ID | Keterbatasan |
|---|---|
| CON-011 | Kesalahan prediksi dapat terakumulasi pada hari-hari akhir horizon akibat strategi rekursif. |
| CON-012 | Model hanya belajar dari pola harga historis dan fitur kalender; guncangan eksternal (cuaca ekstrem, gagal panen, kebijakan, kejadian tak terduga) tidak ditangkap secara eksplisit. |
| CON-013 | Performa model dapat menurun jika pola harga berubah; tidak ada klaim akurasi permanen. |
| CON-014 | Sebelum audit selesai, belum diketahui apakah arsip harian yang memadai tersedia untuk ketiga komoditas dan wilayah terpilih. |

---

## 7. Asumsi dan Ketergantungan

| ID | Asumsi / Ketergantungan | Risiko bila tidak terpenuhi | Tindakan |
|---|---|---|---|
| ASM-001 | Data harian historis dapat diakses atau diunduh dari Panel Harga Pangan Bapanas (atau sumber setara). | Pemodelan tidak dapat dilakukan sesuai rancangan | Validasi sebelum implementasi; persempit cakupan atau revisi frekuensi secara eksplisit |
| ASM-002 | Terdapat ≥ 12 bulan data harian yang cukup konsisten. | Model kurang andal, terutama untuk pola musiman bulanan | Dokumentasikan keterbatasan; pertimbangkan pengurangan fitur `month` |
| ASM-003 | Ketiga komoditas memiliki satuan dan periode yang dapat dibandingkan. | Perbandingan antarkomoditas tidak adil | Sesuaikan komoditas atau laporkan per komoditas secara terpisah |
| ASM-004 | Pengguna aplikasi menjalankan aplikasi di lingkungan yang memiliki berkas model dan data terproses. | Aplikasi tidak dapat memprediksi | Penanganan kondisi gagal (F-13) |
| ASM-005 | Panel Harga Pangan dan portal data.go.id dapat berubah struktur atau tautan sewaktu-waktu. | Pengambilan data gagal | Simpan data mentah secara lokal; catat tanggal pengambilan |
| ASM-006 | Pengembang bertanggung jawab atas keputusan data, model, dan penyajian hasil (prinsip akuntabilitas). | Hasil tidak dapat dipertanggungjawabkan | Dokumentasi keputusan dan log perubahan |

---

## 8. Matriks Ketertelusuran

### 8.1 Tujuan proyek → fitur → kebutuhan

| Tujuan (project-overview §3) | Fitur | Kebutuhan utama |
|---|---|---|
| 1. Mengumpulkan dan memahami data historis | F-01 | FR-DAT-001 – 010 |
| 2. Preprocessing dan eksplorasi data deret waktu | F-02 | FR-PRE-001 – 006 |
| 3. Membangun fitur prediktif | F-03 | FR-FEA-001 – 008 |
| 4. Melatih dan membandingkan algoritma regresi | F-04 | FR-MOD-001 – 007 |
| 5. Evaluasi yang mempertahankan urutan waktu | F-05 | FR-EVA-001 – 010 |
| 6. Integrasi model ke aplikasi Gradio | F-06, F-08, F-09, F-12 | FR-ART-001 – 007, FR-APP-001 – 013 |
| 7. Prediksi 7 hari dalam angka dan grafik | F-07, F-10, F-11 | FR-FOR-001 – 008, FR-APP-006 – 009 |

### 8.2 Kriteria keberhasilan (project-overview §13) → verifikasi

| Kriteria keberhasilan | Kebutuhan / AC terkait |
|---|---|
| Dataset terdokumentasi (sumber, komoditas, wilayah, satuan, rentang tanggal) | FR-DAT-003, FR-DAT-004; AC-F01.1, AC-F01.2 |
| Preprocessing & feature engineering dapat dijalankan ulang secara konsisten | NFR-REP-001; AC-F02.1; AC-F03.3 |
| Tiga algoritma diuji pada pembagian kronologis yang sama | FR-MOD-005; AC-F04.1 |
| MAE, RMSE, MAPE dilaporkan pada data uji, keterbatasan MAPE dijelaskan | FR-EVA-005 – 007; AC-F05.3, AC-F05.4 |
| Model terpilih disimpan dan dapat dimuat ulang dengan Joblib | FR-ART-001 – 004; AC-F06.2 |
| Aplikasi menerima pilihan valid dan menampilkan estimasi 7 hari beserta visualisasi | FR-APP-001 – 009; AC-F08 – AC-F11 |
| Prediksi aplikasi memakai proses rekursif yang sama dengan evaluasi | NFR-VAL-003; AC-F07.3 |
| Aplikasi menampilkan sumber/tanggal data dan peringatan estimasi | FR-APP-010, FR-APP-011; AC-F12.1, AC-F12.2 |
| Keterbatasan data, metode, dan model didokumentasikan | FR-DOC-003; AC-F14.3 |

### 8.3 Risiko (project-overview §11) → mitigasi dalam kebutuhan

| Risiko | Kebutuhan mitigasi |
|---|---|
| Arsip harian tidak tersedia/tidak lengkap | FR-DAT-004 – 005; AC-F01.3, AC-F01.4 |
| Data hilang/tidak konsisten | FR-PRE-004, FR-PRE-005; AC-F02.2 |
| Data leakage | FR-FEA-002, FR-FEA-004, FR-EVA-004; NFR-VAL-001 |
| Kesalahan terakumulasi pada multi-hari | FR-EVA-006; AC-F12.3; AC-F15.1 |
| Perubahan pola harga | NFR-ACC-003; CON-013; FR-ERR-003 |
| Model/fitur tidak cocok dengan pilihan aplikasi | FR-ART-005; AC-F13.5 |

---

## 9. Keputusan Terbuka yang Harus Dikonfirmasi

Keputusan berikut tidak dapat ditetapkan dari dokumen rancangan karena bergantung pada hasil audit data. Nilai pada kolom "Usulan awal" bersifat sementara dan **belum disepakati**.

| ID | Keputusan | Bergantung pada | Usulan awal | Status |
|---|---|---|---|---|
| OD-01 | Sumber final dan metode akses data harian (unduhan, API, atau impor manual) | Hasil pemeriksaan langsung Panel Harga Pangan | Bapanas sebagai sumber utama; impor manual bila perlu | Belum ditetapkan |
| OD-02 | Cakupan wilayah (nasional atau satu provinsi) | Ketersediaan dan konsistensi data | Nasional bila konsisten; bila tidak, satu provinsi | Belum ditetapkan |
| OD-03 | Definisi harga dan satuan | Metadata sumber | Harga konsumen/eceran | Belum ditetapkan |
| OD-04 | Ketersediaan tiga komoditas | Audit per komoditas | Ketiganya; kurangi jika data tidak memadai | Belum ditetapkan |
| OD-05 | Ambang usia data (*staleness*) untuk menolak/memperingatkan | Frekuensi pembaruan data aktual | Mis. 7 hari: peringatan; 30 hari: penolakan | Belum ditetapkan |
| OD-06 | Penanganan tanggal hilang dan toleransi jendela fitur | Pola kehilangan data | Ditentukan setelah EDA | Belum ditetapkan |
| OD-07 | Proporsi pembagian data (latih/validasi/uji) dan jumlah forecast origin | Panjang data | Ditentukan setelah audit | Belum ditetapkan |
| OD-08 | Model per komoditas atau per komoditas–wilayah | OD-02 | Satu model per komoditas–wilayah | Belum ditetapkan |
| OD-09 | Kebijakan versi pustaka tak cocok: peringatan atau penolakan | Preferensi tim | Peringatan | Belum ditetapkan |
| OD-10 | Apakah `app.py` membaca riwayat harga dari berkas data terproses statis atau dari artefak | Desain implementasi | Berkas data terproses + tanggal pembaruan | Belum ditetapkan |

---

## 10. Definition of Done

Proyek dianggap **selesai pada sasaran minimum** apabila seluruh butir berikut terpenuhi:

- [ ] Semua keputusan terbuka OD-01 s.d. OD-08 telah ditetapkan dan didokumentasikan.
- [ ] Laporan audit data tersedia (AC-F01.2) dan menyatakan kelayakan data harian.
- [ ] Pipeline preprocessing dan feature engineering dapat dijalankan ulang dengan hasil identik, tanpa data leakage (AC-F02.1, AC-F03.2, NFR-VAL-001).
- [ ] Linear Regression, Random Forest, Gradient Boosting, dan naive forecast dievaluasi pada pembagian kronologis yang sama (AC-F04.1, AC-F04.2).
- [ ] MAE, RMSE, MAPE per komoditas dan per horizon dilaporkan pada data uji, disertai tabel dan grafik (AC-F05.3, AC-F05.5).
- [ ] Perbandingan terhadap baseline naive dinyatakan secara eksplisit (AC-F05.6).
- [ ] Artefak `.joblib` dan metadata lengkap tersimpan dan dapat dimuat ulang (AC-F06.1 – 06.3).
- [ ] Aplikasi Gradio menampilkan ringkasan data terakhir, tabel 7 hari, grafik, info model/sumber, dan peringatan estimasi (AC-F09 – AC-F12).
- [ ] Prediksi aplikasi dan evaluasi memakai implementasi rekursif yang sama (AC-F07.3, NFR-VAL-003).
- [ ] Seluruh kondisi gagal pada F-13 teruji dan tidak menampilkan prediksi seolah valid.
- [ ] Uji unit dan integrasi pada NFR-TST-002 dan NFR-TST-003 lulus.
- [ ] `README.md`, `requirements.txt`, dokumentasi keputusan, dan laporan keterbatasan tersedia (AC-F14.1 – 14.5).
- [ ] Peninjau (A-03) dapat menelusuri setiap prediksi ke sumber data, periode data, versi model, dan metrik evaluasi (NFR-ACC-001).

**Catatan:** Tidak ada ambang akurasi numerik yang ditetapkan sebelum karakteristik dataset diketahui. Kelayakan model ditentukan oleh hasil pengujian dan perbandingan terhadap baseline, bukan oleh target angka yang dibuat tanpa dasar.
