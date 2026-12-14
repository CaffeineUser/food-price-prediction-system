# Project Overview --- Food Price Prediction System

> **Status:** Rancangan awal proyek\
> **Jenis proyek:** Pengembangan aplikasi Machine Learning untuk
> peramalan (*forecasting*) regresi\
> **Estimasi pengerjaan:** 2--3 minggu\
> **Bahasa dan teknologi utama:** Python, Pandas, NumPy, Scikit-learn,
> Joblib, Gradio

## 1. Ringkasan Proyek

**Food Price Prediction System** adalah proyek pengembangan aplikasi
berbasis Machine Learning untuk memprediksi harga komoditas pangan
berdasarkan pola pada data historis harga harian. Sistem dirancang untuk
menghasilkan estimasi harga selama tujuh hari ke depan dan menampilkan
hasilnya melalui antarmuka interaktif berbasis Gradio.

Proyek berfokus pada penerapan tahapan pengembangan model prediktif,
mulai dari pengumpulan dan pemahaman dataset, preprocessing, eksplorasi
data, feature engineering, pelatihan algoritma regresi, evaluasi,
pemilihan model, hingga integrasi model ke aplikasi.

Algoritma utama yang diuji adalah **Random Forest Regressor**. Linear
Regression digunakan sebagai baseline, sedangkan Gradient Boosting
Regressor menjadi algoritma pembanding. Model terbaik ditentukan
berdasarkan hasil pengujian pada data masa depan yang tidak digunakan
selama pelatihan.

## 2. Latar Belakang dan Konteks

Harga komoditas pangan dapat berubah dari waktu ke waktu. Data historis
harga membentuk deret waktu yang dapat dianalisis untuk mempelajari pola
perubahan dan menguji kemampuan algoritma Machine Learning dalam
memperkirakan nilai pada periode berikutnya.

Proyek ini diposisikan sebagai eksperimen penerapan Machine Learning
pada data harga pangan, bukan sebagai sistem penentu harga, alat
intervensi pasar, atau jaminan kondisi harga mendatang. Hasilnya
merupakan estimasi model yang memiliki tingkat kesalahan dan
keterbatasan.

## 3. Tujuan Proyek

1.  Mengumpulkan dan memahami data historis harga komoditas pangan.
2.  Melakukan preprocessing dan eksplorasi data deret waktu.
3.  Membangun fitur prediktif dari riwayat harga dan informasi kalender.
4.  Melatih dan membandingkan beberapa algoritma regresi.
5.  Mengevaluasi performa model menggunakan metode yang mempertahankan
    urutan waktu.
6.  Mengintegrasikan model terpilih ke aplikasi Gradio.
7.  Menampilkan hasil prediksi tujuh hari ke depan dalam bentuk angka
    dan grafik.

## 4. Ruang Lingkup

### 4.1 Komoditas awal

Komoditas dalam ruang lingkup final data (`OD-04`):

-   Beras Medium
-   Cabai Merah Keriting
-   Telur Ayam Ras

Nama komoditas harus disesuaikan dengan nomenklatur yang benar-benar
tersedia pada sumber data. Jangan menggabungkan kategori yang berbeda
hanya karena namanya mirip.

### 4.2 Wilayah dan tingkat harga

Ruang lingkup wilayah final adalah **Provinsi Sumatera Utara** (`sumut`,
`OD-02`) dan tingkat harga Konsumen/eceran dalam Rp/kg (`OD-03`). Proyek
tidak menyediakan pilihan wilayah lain. Sesuai keputusan `OD-08`, setiap
`series_id` memiliki model terpisah. Strategi pemilihan algoritma tetap
mengikuti status OML-06 pada spesifikasi ML. Dengan tiga seri yang saat ini
dicakup, sistem akan mengelola tiga model terpisah setelah seri terkait lulus
Gerbang 1.

Ketiga komoditas final tetap menjadi cakupan proyek. Setelah kriteria V14
ditetapkan pada T3.12 dan hasil 90-hari ditinjau terhadap EDA T3.10, ketiga
seri lulus Gerbang 1. Skrining V14 menandai siklus harga cabai sebagai WARN;
tinjauan manual mengaitkannya dengan siklus pasar/pasokan, bukan perubahan
definisi atau pelaporan yang belum terjelaskan. V18 tetap
`not_evaluated/WARN` karena pasangan otomatis PIHPS belum dapat dibentuk;
cross-check deskriptif EDA tidak menggabungkan kedua sumber dan bukan
ground truth. Gerbang 1 tetap wajib lulus per seri sebelum data riil dipakai
untuk pemodelan lokal akademik.

### 4.3 Periode dan frekuensi data

-   Frekuensi target: harian.
-   Sasaran awal: sekurang-kurangnya 12 bulan data harian yang cukup
    konsisten, apabila tersedia.
-   Horizon prediksi: tujuh hari kalender setelah tanggal observasi
    terakhir.
-   Satuan harga dan definisi komoditas harus konsisten.

**Batasan kelayakan data:** Panel Harga Pangan Bapanas menyediakan
pemantauan harga dengan periode harian, tetapi ketersediaan arsip
historis yang dapat diakses atau diunduh untuk setiap komoditas dan
wilayah harus diperiksa secara langsung. Dataset bulanan atau triwulanan
tidak dapat diperlakukan sebagai data harian untuk memenuhi rancangan
ini. Jika data harian yang memadai tidak ditemukan, kurangi cakupan
komoditas/wilayah atau ubah horizon dan frekuensi proyek secara
eksplisit.

### 4.4 Di luar ruang lingkup

-   Prediksi harga seluruh komoditas dan seluruh wilayah Indonesia.
-   Prediksi sebab-akibat atau penjelasan faktor ekonomi secara kausal.
-   Rekomendasi pembelian, penjualan, atau intervensi pasar.
-   Integrasi real-time yang menjamin data selalu mutakhir.
-   Sistem produksi berskala nasional atau layanan dengan jaminan
    akurasi tertentu.

## 5. Sumber dan Strategi Data

### Sumber utama yang direncanakan

**Panel Harga Pangan --- Badan Pangan Nasional (Bapanas)**\
https://panelharga.badanpangan.go.id/data/

Situs tersebut menyediakan tampilan data harga pangan berdasarkan jenis
data, komoditas, wilayah, dan periode tanggal. Laporan tahunan Bapanas
juga menjelaskan kegiatan pemantauan dan pelaporan harga pangan secara
harian. Namun, keberadaan tampilan harian tidak dengan sendirinya
menjamin bahwa seluruh arsip historis tersedia sebagai unduhan terbuka
atau API publik.

### Sumber pendukung untuk pemeriksaan

**Portal Satu Data Indonesia --- Perkembangan Harga Pangan**\
https://data.go.id/dataset/dataset/perkembangan-harga-pangan

Dataset yang ditemukan pada portal ini memuat agregasi tahunan dan
diterbitkan per triwulan untuk wilayah tertentu. Dataset tersebut dapat
membantu konteks atau pemeriksaan silang, tetapi bukan pengganti data
harian untuk target prediksi harian.

**Portal Satu Data Indonesia --- Harga Rata-rata Bahan Pangan**\
https://data.go.id/dataset/dataset/harga-rata-rata-bahan-pangan

Dataset ini memuat komoditas pangan strategis di tingkat eceran untuk
DKI Jakarta. Periksa kembali status tautan unduhan, frekuensi, dan
periode datanya sebelum digunakan.

### Prosedur validasi dataset

Sebelum pemodelan, catat:

-   sumber dan tanggal pengambilan data;
-   nama komoditas, wilayah, tingkat harga, dan satuan;
-   tanggal awal dan akhir data;
-   jumlah observasi dan persentase tanggal yang hilang;
-   duplikasi tanggal dan nilai yang tidak valid;
-   perubahan definisi, satuan, atau metode pencatatan;
-   apakah data merupakan observasi harian atau agregasi.

Jangan mengisi tanggal yang hilang dengan interpolasi secara otomatis.
Tentukan penanganan berdasarkan pola kehilangan data dan dokumentasikan
keputusan tersebut. Jangan mencampur harga produsen dengan harga
konsumen, atau satuan yang berbeda, tanpa transformasi dan justifikasi
yang jelas.

## 6. Pendekatan Machine Learning

### 6.1 Jenis masalah

Masalah dirumuskan sebagai **supervised learning untuk regresi deret
waktu**. Target model adalah nilai harga komoditas pada hari berikutnya
berdasarkan informasi yang tersedia sampai hari sebelumnya.

### 6.2 Algoritma

  -----------------------------------------------------------------------
  Algoritma               Peran                   Tujuan
  ----------------------- ----------------------- -----------------------
  Linear Regression       Baseline                Menjadi pembanding
                                                  sederhana untuk melihat
                                                  apakah model yang lebih
                                                  kompleks memberi
                                                  peningkatan

  Random Forest Regressor Algoritma utama         Mempelajari hubungan
                                                  nonlinier melalui
                                                  gabungan banyak pohon
                                                  keputusan

  Gradient Boosting       Pembanding              Menguji pendekatan
  Regressor                                       boosting berbasis pohon
                                                  keputusan
  -----------------------------------------------------------------------

Random Forest Regressor merupakan fokus utama proyek, tetapi tidak boleh
dinyatakan sebagai model paling akurat sebelum evaluasi dilakukan. Model
final dipilih berdasarkan performa pengujian dan kestabilan hasil.

### 6.3 Feature engineering

Fitur awal yang dapat diuji:

-   `lag_1`: harga satu hari sebelumnya;
-   `lag_7`: harga tujuh hari sebelumnya;
-   `lag_14`: harga empat belas hari sebelumnya;
-   `lag_30`: harga tiga puluh hari sebelumnya;
-   `rolling_mean_7`: rata-rata tujuh hari sebelumnya;
-   `rolling_mean_14`: rata-rata empat belas hari sebelumnya;
-   `rolling_std_7`: variasi harga pada tujuh hari sebelumnya;
-   `day_of_week`: hari dalam minggu;
-   `month`: bulan kalender.

Semua fitur historis harus dihitung hanya dari informasi yang sudah
tersedia pada waktu prediksi. Fitur rolling wajib menggunakan data yang
digeser (*shift*) terlebih dahulu agar nilai target hari yang sedang
diprediksi tidak ikut masuk ke dalam fitur. Proses pembuatan fitur untuk
data pelatihan dan inferensi harus konsisten.

### 6.4 Strategi prediksi tujuh hari

Rancangan awal menggunakan **recursive one-step forecasting**:

1.  Model memprediksi harga untuk hari berikutnya berdasarkan data
    historis yang tersedia.
2.  Hasil prediksi tersebut ditambahkan ke riwayat sementara.
3.  Fitur untuk hari berikutnya dihitung kembali menggunakan riwayat
    sementara tersebut.
4.  Proses diulang sampai menghasilkan tujuh estimasi harian.

Dengan strategi ini, model satu langkah dapat digunakan berulang kali.
Konsekuensinya, kesalahan prediksi dapat terakumulasi pada hari-hari
berikutnya. Evaluasi harus meniru proses rekursif ini; jangan
mengevaluasi tujuh hari ke depan dengan memasukkan harga aktual dari
hari-hari yang sebenarnya belum diketahui saat prediksi dibuat.

Jika pendekatan recursive menunjukkan hasil yang buruk, strategi
multi-horizon langsung dapat dipertimbangkan sebagai pengembangan
lanjutan, bukan ditambahkan sebelum versi dasar selesai.

## 7. Alur Pengembangan dan Arsitektur Sistem

### 7.1 Alur pengembangan model

1.  Mengambil dan menyimpan dataset mentah.
2.  Memeriksa kualitas, cakupan, dan konsistensi data.
3.  Melakukan preprocessing dan eksplorasi data.
4.  Membuat fitur lag, rolling statistics, dan fitur kalender.
5.  Membagi data berdasarkan urutan waktu.
6.  Melatih Linear Regression, Random Forest Regressor, dan Gradient
    Boosting Regressor.
7.  Melakukan evaluasi dan membandingkan hasil.
8.  Menentukan model yang layak berdasarkan hasil pengujian.
9.  Menyimpan model dan metadata menggunakan Joblib.

### 7.2 Alur penggunaan aplikasi

``` text
Pengguna
   |
   v
Memilih komoditas dan wilayah
   |
   v
Gradio menerima input
   |
   v
Fungsi Python memvalidasi pilihan dan memuat riwayat harga
   |
   v
Memuat model terlatih (.joblib)
   |
   v
Membentuk fitur historis dan menjalankan prediksi rekursif
   |
   v
Menghasilkan estimasi harga untuk 7 hari
   |
   v
Gradio menampilkan tabel, grafik, dan informasi keterbatasan
```

### 7.3 Pemisahan training dan inference

Pelatihan model dilakukan melalui skrip atau notebook terpisah dari
aplikasi. Model yang telah dilatih disimpan sebagai artefak `.joblib`.
Ketika aplikasi dijalankan, Gradio memuat artefak tersebut dan
menjalankan inferensi tanpa melatih ulang model pada setiap permintaan
pengguna.

Artefak model harus disertai metadata yang menjelaskan komoditas,
wilayah, satuan, tanggal data terakhir, fitur, algoritma, versi model,
dan hasil evaluasi. Aplikasi harus menolak atau memberi peringatan jika
model tidak sesuai dengan komoditas/wilayah yang dipilih atau data
historis tidak cukup.

### 7.4 Teknologi

  Teknologi          Penggunaan
  ------------------ -------------------------------------------
  Python             Bahasa pemrograman utama
  Pandas             Pengolahan dan manipulasi data
  NumPy              Operasi numerik
  Scikit-learn       Pembuatan, pelatihan, dan evaluasi model
  Joblib             Penyimpanan dan pemuatan model
  Gradio             Antarmuka interaktif aplikasi
  Matplotlib         Visualisasi historis dan hasil prediksi
  Jupyter Notebook   Eksplorasi dan eksperimen awal (opsional)

## 8. Evaluasi Model

### 8.1 Pembagian data

Data harus diurutkan berdasarkan tanggal. Gunakan pembagian kronologis,
misalnya data awal untuk pelatihan, periode setelahnya untuk validasi,
dan periode paling akhir sebagai pengujian akhir. Proporsi dapat
disesuaikan dengan panjang data.

Untuk eksperimen yang lebih kuat, gunakan `TimeSeriesSplit` atau
evaluasi *rolling forecasting origin*. Jangan menggunakan random
train-test split sebagai evaluasi utama karena dapat membuat model
belajar dari periode yang lebih baru lalu diuji pada periode yang lebih
lama.

### 8.2 Metrik evaluasi

-   **MAE (Mean Absolute Error):** rata-rata besar kesalahan absolut
    dalam satuan harga.
-   **RMSE (Root Mean Squared Error):** memberi penalti lebih besar pada
    kesalahan yang besar.
-   **MAPE (Mean Absolute Percentage Error):** menunjukkan kesalahan
    relatif dalam persentase; perlu ditangani dengan hati-hati jika
    nilai aktual nol atau mendekati nol.

Nilai MAE, RMSE, dan MAPE yang lebih rendah umumnya menunjukkan
kesalahan prediksi yang lebih kecil. Bandingkan model pada periode
pengujian dan horizon yang sama. Laporkan hasil per komoditas, dan jika
memungkinkan per hari horizon (hari ke-1 sampai ke-7), bukan hanya satu
angka agregat.

### 8.3 Baseline dan interpretasi

Selain membandingkan tiga algoritma, pertimbangkan baseline sederhana
seperti *naive forecast* (harga besok sama dengan harga terakhir yang
diketahui). Model Machine Learning sebaiknya menunjukkan peningkatan
terhadap baseline tersebut agar kompleksitasnya memiliki alasan empiris.

Hasil evaluasi harus menyertakan tabel metrik dan grafik harga aktual
versus prediksi. Jangan mengklaim model "akurat" hanya berdasarkan
grafik yang terlihat mirip atau skor pada data pelatihan.

## 9. Fitur Aplikasi

### Fitur minimum

1.  Pilihan komoditas yang didukung.
2.  Pilihan wilayah yang datanya telah divalidasi, jika lebih dari satu
    wilayah tersedia.
3.  Tombol untuk menjalankan prediksi.
4.  Ringkasan tanggal observasi terakhir dan harga terakhir yang
    tersedia.
5.  Tabel estimasi harga untuk tujuh hari berikutnya.
6.  Grafik riwayat harga dan estimasi prediksi.
7.  Informasi algoritma/model dan tanggal pembaruan data.
8.  Peringatan bahwa hasil adalah estimasi dan bukan harga aktual.

### Penanganan kondisi gagal

Aplikasi harus menampilkan pesan yang jelas jika dataset tidak
ditemukan, data terlalu sedikit, tanggal terakhir terlalu lama, fitur
tidak dapat dibentuk, atau artefak model tidak cocok dengan pilihan
pengguna. Jangan menampilkan prediksi seolah-olah valid ketika input
atau data sumber tidak memenuhi syarat.

## 10. Etika dan Akuntabilitas Penggunaan AI

Prinsip etika utama proyek adalah **akuntabilitas**. Pengembang
bertanggung jawab atas pemilihan sumber data, pemeriksaan kualitas data,
proses preprocessing, pemilihan algoritma, evaluasi, dan cara hasil
prediksi disajikan.

Setiap hasil prediksi harus dapat ditelusuri ke sumber data, periode
data, versi model, dan metrik evaluasinya. Keterbatasan model serta
kemungkinan kesalahan harus disampaikan secara terbuka. Sistem tidak
boleh menyajikan estimasi sebagai harga resmi atau kepastian harga masa
depan. Pengguna tetap bertanggung jawab untuk mempertimbangkan informasi
lain sebelum mengambil keputusan.

Akuntabilitas juga mencakup dokumentasi keputusan teknis, pencatatan
perubahan model, serta koreksi apabila ditemukan kesalahan pada data
atau hasil sistem.

## 11. Risiko dan Mitigasi

  -----------------------------------------------------------------------
  Risiko                  Dampak                  Mitigasi
  ----------------------- ----------------------- -----------------------
  Arsip harian tidak      Model tidak dapat       Validasi data sebelum
  tersedia atau tidak     dibangun sesuai         implementasi; persempit
  lengkap                 rancangan               komoditas/wilayah atau
                                                  revisi frekuensi secara
                                                  eksplisit

  Data hilang atau tidak  Fitur dan target        Audit data,
  konsisten               menjadi bias            dokumentasikan
                                                  penanganan missing
                                                  values, dan jangan
                                                  mengisi data secara
                                                  sembarang

  Kebocoran data (*data   Skor evaluasi tampak    Split kronologis;
  leakage*)               lebih baik dari         hitung fitur hanya dari
                          kemampuan sebenarnya    masa lalu; evaluasi
                                                  prediksi rekursif

  Kesalahan terakumulasi  Prediksi hari akhir     Laporkan metrik per
  pada prediksi           lebih meleset           horizon dan jelaskan
  multi-hari                                      sifat recursive
                                                  forecasting

  Perubahan pola harga    Performa model menurun  Catat tanggal data,
                                                  evaluasi ulang secara
                                                  berkala, dan hindari
                                                  klaim akurasi permanen

  Model/fitur tidak cocok Hasil prediksi tidak    Gunakan metadata
  dengan pilihan aplikasi valid                   artefak dan validasi
                                                  input sebelum inferensi
  -----------------------------------------------------------------------

## 12. Rencana Pengerjaan 2--3 Minggu

  -----------------------------------------------------------------------
  Tahap                   Aktivitas               Luaran
  ----------------------- ----------------------- -----------------------
  Minggu 1 --- Data dan   Menentukan              Dataset bersih, laporan
  eksplorasi              komoditas/wilayah,      EDA, dan fitur awal
                          memperoleh data, audit  
                          kualitas,               
                          preprocessing, EDA, dan 
                          feature engineering     

  Minggu 2 --- Pemodelan  Membuat baseline,       Model terpilih, tabel
                          melatih tiga algoritma, metrik, grafik
                          validasi kronologis,    evaluasi, artefak model
                          evaluasi recursive      
                          forecast, dan memilih   
                          model                   

  Minggu 3 --- Integrasi  Membangun antarmuka     Aplikasi yang dapat
  dan finalisasi          Gradio, menghubungkan   didemonstrasikan dan
                          model, menguji alur     laporan proyek
                          aplikasi, menyusun      
                          dokumentasi dan         
                          demonstrasi             
  -----------------------------------------------------------------------

Jika waktu hanya dua minggu, integrasi Gradio dan dokumentasi dikerjakan
setelah pipeline data serta model dasar selesai. Jangan mengorbankan
validasi data dan evaluasi hanya demi menambah fitur antarmuka.

## 13. Kriteria Keberhasilan

Proyek dinyatakan memenuhi sasaran minimum apabila:

-   Dataset yang digunakan memiliki sumber, komoditas, wilayah, satuan,
    dan rentang tanggal yang terdokumentasi.
-   Preprocessing dan feature engineering dapat dijalankan ulang secara
    konsisten.
-   Tiga algoritma yang direncanakan berhasil diuji pada pembagian data
    kronologis yang sama.
-   Hasil evaluasi MAE, RMSE, dan MAPE dilaporkan pada data pengujian,
    dengan keterbatasan MAPE dijelaskan bila relevan.
-   Model terpilih disimpan dan dapat dimuat kembali menggunakan Joblib.
-   Aplikasi Gradio menerima pilihan yang valid dan menampilkan estimasi
    tujuh hari beserta visualisasinya.
-   Prediksi aplikasi menggunakan proses recursive yang sama dengan
    proses evaluasi.
-   Aplikasi menampilkan sumber/tanggal data dan peringatan bahwa hasil
    merupakan estimasi.
-   Keterbatasan data, metode, dan model didokumentasikan.

**Catatan:** Tidak ditetapkan ambang akurasi numerik sebelum
karakteristik dataset diketahui. Kelayakan model harus ditentukan
berdasarkan hasil pengujian dan perbandingan dengan baseline, bukan
target angka yang dibuat tanpa dasar.

## 14. Struktur Direktori yang Disarankan

``` text
food-price-prediction/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── exploratory_analysis.ipynb
├── models/
│   ├── model_beras_medium.joblib
│   ├── model_cabai_merah.joblib
│   └── model_telur_ayam_ras.joblib
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── forecasting.py
├── app.py
├── requirements.txt
├── README.md
└── project-overview.md
```

Struktur ini merupakan rekomendasi awal. Nama dan pemisahan modul dapat
disesuaikan dengan implementasi aktual. Jika model dilatih terpisah
untuk setiap wilayah dan komoditas, nama artefak perlu memuat identitas
keduanya.

## 15. Referensi

1.  Badan Pangan Nasional. **Panel Harga Pangan --- Data.**
    https://panelharga.badanpangan.go.id/data/
2.  Badan Pangan Nasional. **Laporan Tahunan Badan Pangan Nasional Tahun
    2023**, bagian pemantauan harga di tingkat produsen dan konsumen.
    https://badanpangan.go.id/storage/app/media/2024/LAPORAN%20TAHUNAN%202024/LAPORAN%20TAHUNAN%20NFA%202023.pdf
3.  Satu Data Indonesia. **Perkembangan Harga Pangan.**
    https://data.go.id/dataset/dataset/perkembangan-harga-pangan
4.  Satu Data Indonesia. **Harga Rata-rata Bahan Pangan.**
    https://data.go.id/dataset/dataset/harga-rata-rata-bahan-pangan
5.  Scikit-learn. **TimeSeriesSplit.**
    https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
6.  Scikit-learn. **Lagged features for time series forecasting.**
    https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html
7.  Scikit-learn. **RandomForestRegressor.**
    https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
8.  Scikit-learn. **GradientBoostingRegressor.**
    https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html
9.  Gradio. **Introduction and Components.**
    https://gradio.app/docs/gradio/introduction
10. Hyndman, R. J., & Athanasopoulos, G. **Forecasting: Principles and
    Practice --- Time series cross-validation.**
    https://otexts.robjhyndman.com/fpp3/toolbox.html
11. Cerqueira, V., Torgo, L., & Mozetič, I. **Evaluating time series
    forecasting models: an empirical study on performance estimation
    methods.** *Machine Learning*, 2020.
    https://doi.org/10.1007/s10994-020-05910-7

------------------------------------------------------------------------

## Catatan Keputusan yang Harus Dikonfirmasi Sebelum Implementasi

Dokumen ini merupakan rancangan proyek, bukan bukti bahwa dataset sudah
berhasil diperoleh. Sebelum masuk ke tahap pelatihan model, tetapkan:

1.  **Sumber final dan akses data:** pastikan data historis harian
    benar-benar dapat diambil dan digunakan.
2.  **Cakupan wilayah:** pilih nasional atau satu provinsi berdasarkan
    ketersediaan data yang konsisten.
3.  **Definisi harga:** tetapkan tingkat konsumen/eceran atau tingkat
    lain dan pertahankan konsistensinya.
4.  **Ketersediaan komoditas:** pastikan ketiga komoditas memiliki
    periode dan satuan yang dapat dibandingkan.
5.  **Strategi model:** mulai dari recursive one-step forecasting dan
    pertahankan strategi evaluasi yang sama dengan inferensi aplikasi.

Keputusan-keputusan tersebut mencegah proyek menghasilkan aplikasi yang
berjalan, tetapi modelnya tidak didukung data dan evaluasi yang valid.
