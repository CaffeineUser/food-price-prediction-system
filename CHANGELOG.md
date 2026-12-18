# CHANGELOG — Food Price Prediction System

Log perubahan **data, spesifikasi, model, dan lingkungan** (AC-F14.4). Keputusan teknis dan tata kelola dicatat terpisah di [`data/DECISIONS.md`](data/DECISIONS.md); berkas ini merangkum perubahan yang terlihat pada keluaran proyek.

Format: tanggal ISO, terbaru di atas. Setiap entri model/data wajib menyebut versi spesifikasi (`ml-spec`, `data-spec`) dan, bila ada, `series_id`.

## [Belum dirilis]

### 2026-12-18
- **T7.8 penutupan fase backend inferensi:** seluruh suite bertanda `unit`, `integration`, dan `architecture` lulus (907 passed, 40 deselected). Jalur service mengembalikan hasil dan galat sebagai `PredictionOutcome`; pengukuran TA-13 dengan artefak realistis dijadwalkan pada T9.2.

### 2026-12-18
- **T7.7 tes arsitektur inferensi:** perluas TA-01/02 agar mencakup `app.py`; verifikasi kesetaraan evaluator-service pada origin yang sama, larangan pemanggilan `fit` saat inferensi, pembatasan tulis ke direktori log, dan prediksi RF identik dengan `n_jobs=1`. Seluruh 10 tes arsitektur terarah lulus.

### 2026-12-18
- **T8.7 verifikasi UI otomatis:** tambahkan integrasi alur Gradio dengan fixture sintetis untuk UX-AC berstatus O, mencakup seleksi, format hasil, error/clear/recovery, kesetaraan grafik-tabel, performa, dan 100 render grafik tanpa akumulasi figure global. Panel info juga menampilkan tanggal observasi terakhir. 90 tes terarah lulus.

### 2026-12-18
- **T8.6 aplikasi Gradio:** tambahkan aplikasi satu halaman dengan input pilihan tervalidasi, hasil enam komponen, clear-on-error, panel informasi/metrik/keterbatasan, logging berotasi, dan startup aman tanpa model atau riwayat. Callback prediksi hanya mendelegasikan inferensi ke service dan render ke presentation. 74 tes terarah lulus.

### 2026-12-18
- **T8.5 metrik evaluasi di UI:** tambahkan tabel MAE/MAPE per horizon dan macro dengan MAE naive, rentang/periode uji, penjelasan istilah, serta catatan refit bila model aplikasi memakai data lebih banyak. Service meneruskan metadata evaluasi terkait; panel metrik tetap kosong saat fitur dinonaktifkan. 70 tes presentasi dan service terarah lulus bersama T8.1–T8.4.

### 2026-12-18
- **T8.4 informasi model/data:** tambahkan renderer UI-11 berbasis metadata model, tanggal lokal Indonesia, atribusi sumber dari konfigurasi, pembanding naive dalam bahasa awam, catatan versi/peringatan, serta baris imputasi kondisional. Metadata wajib yang hilang ditolak tanpa nilai pengganti. 49 tes presentasi terarah lulus bersama T8.1–T8.3.

### 2026-12-18
- **T8.3 grafik presentasi:** tambahkan grafik Matplotlib OO dengan backend Agg, jendela riwayat dari konfigurasi, garis aktual dan estimasi yang dibedakan, penanda tanggal data terakhir, format angka/tanggal Indonesia, dan keterangan aksesibilitas. Celah riwayat dipertahankan dan nilai estimasi mengikuti pembulatan tabel. 44 tes presentasi terarah lulus bersama T8.1–T8.2.

### 2026-12-18
- **T8.2 renderer presentasi:** tambahkan banner estimasi dan peringatan, ringkasan data terakhir, tabel estimasi tujuh hari, daftar keterbatasan bersyarat, pesan galat dari katalog, serta CSS callout berlabel. Renderer tetap bebas Gradio; 37 tes unit terarah lulus bersama T8.1.

### 2026-12-18
- **T8.1 formatter presentasi:** tambahkan format Rupiah bertitik ribuan, tanggal dengan singkatan bulan Indonesia tetap, persen berkoma satu desimal, dan umur data dalam hari. Semua formatter murni; pembulatan hanya mengubah teks tampilan. Verifikasi: 27 tes terarah lulus.

### 2026-12-18
- **T7.6 tes kegagalan dan keamanan inferensi:** tambahkan tes integrasi AC-F13.1–13.7 dan unit TA-08/09/10/12 serta T14/T15. Uji menggunakan fixture sintetis; manifest kini membedakan error loader artefak dari penolakan service oleh registry. Keputusan kode mismatch fitur dan perilaku artifact invalid dicatat di `data/DECISIONS.md`. Verifikasi: 43 tes lulus.

### 2026-12-18
- **T7.5 layanan inferensi:** lengkapi `service.predict` dengan pemeriksaan staleness OD-05, forecasting rekursif bersama, pagar output, peringatan, dan `PredictionResponse`. Nilai positif di luar rentang/berlonjakan dipertahankan dan diberi flag; error tak terduga dikembalikan sebagai `E-UNEXPECTED` dengan ID insiden, sementara traceback hanya dicatat ke log. Verifikasi terarah: 63 tes lulus.

### 2026-12-18
- **T7.4 validasi awal inferensi:** tambahkan `service.prepare_prediction` untuk validasi pilihan terhadap registry, pemakaian bundle cache, pemuatan riwayat, pemeriksaan kesesuaian metadata model-data, dan penyediaan tanggal lokal melalui clock yang dapat diinjeksi. Jalur service tetap terpisah dari UI/training dan bundle inferensi tidak membuka API `fit`. Verifikasi terarah: 21 tes lulus.

### 2026-12-18
- **T7.3 registry artefak inferensi:** pindai bundle model root-level, validasi melalui loader artefak, dan simpan hanya bundle yang lolos di `ModelStore`. Bundle invalid dicatat lalu dilewati, direktori arsip diabaikan, dan pilihan UI dipetakan dari indeks memori tanpa membangun path dari input pengguna. Verifikasi terarah: 6 tes lulus.

### 2026-12-18
- **T7.2 pembaca riwayat inferensi:** tambahkan `history.load_history` dengan cache lokal berbasis path/mtime, pembentukan seri harian read-only, pemeliharaan gap sebagai NaN, pemotongan sampai tanggal valid terakhir, dan metadata sumber. File/seri hilang atau CSV tidak terbaca menghasilkan `HistoryNotFoundError` (E-DATA-001). `data_spec_version` berasal dari Config aktif sesuai keputusan pemilik; skema Layer 1 tidak diubah dan versi asal CSV tidak diklaim.

### 2026-12-18
- **T7.1 fixture inferensi sintetis:** tambahkan generator yang membuat bundle Random Forest mini melalui `artifacts.save_bundle`, data riwayat Layer 1 sintetis, beberapa varian umur/celah data, serta artefak missing/corrupt/mismatch. Manifest memetakan kondisi AC-F13.1-F13.8 dan mencatat setup injeksi untuk exception tak terduga dan clear-on-error. Validasi fixture: 7 tes lulus. Tidak memakai atau mengubah data/model produksi.

### 2026-12-18
- **T6.8 penutupan P6:** verifikasi checklist keluar terhadap run uji T6.1, laporan evaluasi, dan tiga bundle final yang berhasil dimuat serta lolos validasi metadata/hash. Metrik 1.728 baris mencakup seluruh kandidat, seri, horizon/agregat, dan sensitivitas. Bukti load/round-trip ditautkan ke T6.5 dan T6.7; pengecualian grafik yang memerlukan prediksi per-origin tetap dinyatakan dalam laporan sesuai keputusan pemilik proyek.

### 2026-12-18
- **T6.7 tes kontrak artefak:** tambahkan pemeriksaan round-trip forecast sebelum/sesudah simpan dan muat, serta beri nama tes berdasarkan T12, T13, TA-09, TA-11, dan K13. Tes membuktikan metadata/fitur tidak valid dan traversal ID ditolak, kegagalan publikasi memulihkan pasangan artefak lama, serta metrik `diff_lag1` tetap pada skala harga Rupiah. Verifikasi terarah: 61 tes lulus.

### 2026-12-18
- **T6.6 laporan evaluasi:** tambahkan `train report` yang memvalidasi lock T6.1 dan menyusun laporan Markdown dari metrik, split, kualitas, seleksi, dan ablasi tersimpan; ekspor heatmap MAE H1-H7 per seri menggunakan Matplotlib Agg. Grafik aktual-vs-prediksi dan contoh forecast dinyatakan tidak tersedia sesuai keputusan pemilik proyek, tanpa membaca ulang target uji atau mengevaluasi ulang. Laporan dan gambar tetap lokal/diabaikan Git.

### 2026-12-18
- **T6.5 artefak model final:** setelah OML-03 disetujui untuk `refit_scope="train+val"`, tambahkan `train artifacts` untuk refit kandidat terkunci per seri sampai `val_end` dan menyimpan bundle v0.1.0 dengan metadata yang menautkan model serta metrik uji ke run T6.1. Run artefak `20261218T013129711329Z` menghasilkan tiga bundle lokal. Hasil T6.1 yang dirujuk: Beras `RandomForest_rf_18` MAE macro Rp60,48 vs naive Rp68,61 (lebih baik); Cabai `LinearRegression_Bstar` Rp2.759,92 vs Rp2.747,77 (setara, `beats_naive=false`); Telur `GradientBoosting_gb_03` Rp175,90 vs Rp192,91 (lebih baik). T6.5 tidak mengevaluasi ulang target uji.

### 2026-12-18
- **T6.4 pemuatan bundle artefak:** tambahkan pemuatan berdasarkan `series_id` dengan verifikasi containment path, sidecar, ukuran, checksum, versi format, dan metadata. Model dikembalikan melalui `FrozenEstimator` untuk membatasi API ke `predict`; Random Forest mengikuti `n_jobs` inference konfigurasi dan perbedaan versi pustaka menghasilkan warning. Tidak ada artefak model produksi yang dimuat atau dibuat.

### 2026-12-18
- **T6.3 penyimpanan bundle artefak:** tambahkan `validate_metadata` dan `save_bundle` untuk memeriksa kontrak data-spec/ml-spec, menulis payload joblib terkompresi beserta sidecar SHA-256/ukuran, dan mencocokkan prediksi tujuh hari melalui proses baru. Penggantian versi mengarsipkan pasangan artefak dan memulihkan versi aktif jika publikasi gagal. Tidak ada model produksi yang dibuat pada task infrastruktur ini; versi model, tanggal latih, alasan seleksi, serta ringkasan metrik tetap berasal dari metadata model saat bundle dipakai.

### 2026-12-18
- **T6.1 evaluasi akhir (ml-spec §9.5):** tambahkan `train final` sekali-per-lock untuk refit 31 kandidat terkunci per seri pada train+validation, lalu evaluasi rekursif pada 151 origin uji dan bandingkan dengan naive. Run `20261217T222457003024Z` menghasilkan 1.728 baris metrik lokal (per horizon, macro, pooled; sensitivitas imputasi; skill/kategori). Model pilihan K3/K6 unggul dari naive pada Beras (MAE macro Rp60,48 vs Rp68,61; skill 11,86%) dan Telur (Rp175,90 vs Rp192,91; 8,82%); Cabai setara (Rp2.759,92 vs Rp2.747,77; −0,44%). Keseluruhan 93 kandidat: 48 lebih baik, 15 setara, 30 lebih buruk. Tidak ada label imputasi pada pasangan uji sehingga hasil sensitivitas sama. Tidak ada tuning setelah melihat uji. Verifikasi: 6 tes fokus lulus, kompilasi dan audit keluaran berhasil.

### 2026-12-18
- **T5.12 Gerbang 4 disetujui:** audit melaporkan tiga seri, masing-masing 31 kandidat, split/origin konsisten, dan pencocokan MAE seluruh 93 kandidat dengan laporan tuning. Pemilik proyek secara eksplisit menyetujui pembukaan split uji untuk evaluasi T6.1. Fingerprint CV/seleksi lama dan rerun parsial dicatat sebagai keterbatasan keterlacakan; evaluasi metrik/prediksi uji belum dijalankan.

### 2026-12-17
- **T5.11 penegakan Gerbang 4 (ml-spec §10 K7/K10):** tambahkan pemeriksaan sebelum `final` untuk seluruh laporan seri. Lock hilang dan `config_hash` berubah menghasilkan error Gerbang 4 yang berbeda, keduanya exit 3. Evaluasi metrik final masih menunggu T6.1 dan tidak dijalankan. Verifikasi: 7 tes fokus lulus termasuk T11 dan T16; tidak ada data uji dibaca.

### 2026-12-17
- **T5.10 penguncian seleksi (ml-spec §9.3, §10 K7/K10):** tambahkan `train lock`, metadata versi data dan commit, pemeriksaan hash konfigurasi untuk kunci, serta batas tinjauan eksplisit `train all --confirm-lock`. Tiga laporan seleksi lokal dikunci untuk hash config `88ed4d217b02e1a5508b5be2a1a289672d70f913185b27fd55b763ee8dd6cb04`; data-spec `0.2`. Worktree kotor dicatat sebagai peringatan OA-08. Verifikasi: 7 tes unit fokus lulus; tidak membuka data uji.

### 2026-12-17
- **T5.9 seleksi K1–K6 (ml-spec §9.3):** tambah `train select-models`, alasan tiap kriteria, dan expanding CV untuk Linear Regression B*. Tiga laporan lokal memuat 31 kandidat/seri dan `locked: false`. Tidak ada kandidat yang lulus K2, K4a, atau K4b; kandidat teknis terbaik diteruskan dengan `beats_naive=false` tanpa mengubah ambang. Tes fokus: 8 lulus; Gerbang 3: 21 pemeriksaan leakage/T09 lulus. Laporan tetap lokal dan diabaikan Git.

### 2026-12-17
- **T5.7 CV selaras B*:** perbarui `cv-stability` untuk memvalidasi dan memakai metadata B* pada seluruh fold expanding-window; hasil tuning RF/GB kini dievaluasi dengan subset fitur dan mode target yang benar. Run 20261215T122257796689Z menghasilkan 396 baris bagi 33 kandidat ML × 4 fold × 3 seri. Audit memastikan batas latih+validasi, 54 origin/fold, 371/378 pasangan, config hash, seed, dan ambang. K4a lulus 0 kandidat B*; K4b lulus 22/9/10 kandidat untuk Beras/Cabai/Telur; tak ada kandidat yang lolos keduanya. Verifikasi: 16 tes fokus lulus, audit laporan lulus, dan Gate 3/T09 21 pemeriksaan lulus. Tidak ada target uji atau perubahan ambang.

### 2026-12-15
- **T5.8 validation ablations (ml-spec §4.5):** add `train ablate` for the ordered B0 → E1 → E2/E3 → conditional E2+E3 protocol using configured initial parameters. E1 predictions are reconstructed to price units by the shared recursive evaluator; all decisions use validation only. E1 was adopted only for Cabai–Gradient Boosting. Selected B* variants: Beras LR/RF E23 and GB E2; Cabai LR E23, RF E2, GB E23; Telur LR/RF/GB E23. Every evaluated and rejected candidate is recorded with its comparison, threshold, metrics, and selection reason in local per-series reports. Verification: 63 focused tests passed; Gate 3/T09 passed for all three series; report audit confirmed validation split, current config hash, 151 origins, and 1,057 pairs per candidate. No thresholds changed and no test-period targets were used.
- **T5.8 B* follow-up tuning:** rerun the complete RF (18 candidates/series) and GB (12 candidates/series) grids using the selected B* feature subset and target mode. Audited all six local reports for B* metadata, config hash, seed, 712 training targets, 151 validation origins, and 1,057 pairs per candidate. Focused verification: 63 passed; refreshed Gate 3/T09: 21 passed. T5.7 K4a/K4b reports remain based on B0 and must be rerun against the tuned B* candidates before T5.9.
- **T5.7 expanding-window stability (ml-spec §7.4):** add `train cv-stability` to evaluate the initial baselines and complete RF/GB tuning grids against same-fold naive on four chronological 60-day folds, using training plus validation only. The run completed for three series (33 ML candidates and four folds per series); 396 candidate-fold rows were audited, with 54 origins per fold and imputed targets excluded from metric pairs. No candidate passed K4a (≥0.75 fold win rate) or K4b (each horizon MAE ≤1.10× naive) for any series; thresholds were not changed, and this outcome is input to T5.9 selection. KK-05 records the fold configuration before the run. Verification: 6 focused unit/split tests passed, report/config/date-boundary audit passed, and refreshed `train check` passed 21 leakage tests plus T09 for all three series. CSV/JSON outputs remain local and ignored by Git; no test-period targets were used.
- **T5.6 Gradient Boosting tuning:** add `train tune-gb` for the configured 12-combination grid, evaluated by recursive validation `MAE_macro` and written to per-series local reports. All 36 candidate fits completed over three series with 712 training labels, 151 validation origins, and 1,057 origin-horizon pairs each. Early stopping and randomized validation are not used. Verification: focused training tests 3 passed; regression suite 780 passed; Gate 3 check 21 passed; validation selection and full `tune-gb` run completed. No test-block metrics used.
- **T5.4 validation leakage alarms:** add configured H1 skill and H1-to-H7 MAE checks to `train select`; emit a local per-series/model JSON report. Per ml-spec §10.2, threshold is >25% and is treated as an investigation heuristic, not proof or a selection criterion. All nine validation candidates had no active alarm (skill H1 −25.69% to +8.78%; H7 MAE exceeded H1). Two qualitative indicators remain unscored per the owner's decision because no threshold/procedure was specified. Verification: 9 focused tests, 780 regression tests, 21 leakage/T09 checks, and `train select` completed; no test-block metrics or tuning used.
- **T5.3 initial model comparison:** latih Linear Regression, Random Forest, dan Gradient Boosting B0 per seri memakai 712 label latih hingga `2026-01-30`; ketiganya dievaluasi lewat recursive rolling-origin pada 151 origin validasi/1.057 pasangan identik per seri. Tabel H1–H7, macro, dan pooled ditulis ke `reports/model_validation.csv` (lokal/diabaikan Git). Durasi fit per seri/model tercatat pada log run. Parameter awal RF/GB mengikuti ml-spec §5 melalui blok `initial` di config yang disetujui; split dan Gerbang 3 diverifikasi ulang sesudah hash konfigurasi berubah. Verifikasi: 75 tes unit terarah, 21 tes leakage/T09 nyata, dan `train select` berhasil untuk sembilan fit model. Tidak menggunakan target uji atau menjalankan tuning.

### 2026-12-14
- **T5.2 `train select` determinism and split isolation:** catat seed/config/run_id, buang timestamp runtime dari artefak agar hasil stabil, dan pertahankan guard Gerbang 2/3 berbasis fingerprint terkini. Tes mengulang stage dengan input/seed sama dan membuktikan kedua laporan identik byte demi byte, menolak bukti Gate 3 kedaluwarsa, serta memakai token harga uji nonnumerik untuk memastikan evaluator hanya menerima riwayat hingga `val_end`. Verifikasi: 8 tes fokus lulus, 21 tes leakage/T09 nyata lulus, serta `train select` pada data lokal selesai untuk tiga seri (151 origin per seri). Tidak melakukan training.
- **T5.1 baseline sanity:** implementasikan `train select` untuk naive dan seasonal naive pada origin validasi melalui evaluator rekursif bersama; simpan tabel MAE/RMSE/MAPE/ME dan ringkasan `n_h`/tren di `reports/` yang diabaikan Git. Ketiga seri menunjukkan `n_h=151` tiap horizon; naive konstan `y(T)` dan cocok hitungan MAE manual. MAE naive H1→H7 meningkat 1,286× (beras), 3,784× (cabai), dan 1,605× (telur). Penurunan kecil beras H4→H5 ditelusuri: 74 origin membaik, 75 memburuk, selisih total -Rp164; bukan anomali hitung. Verifikasi final: 12 tes unit terarah, 21 tes leakage, `train check`/T09 nyata, dan `train select` berhasil. Tidak memakai nilai target uji atau melakukan training.
- **T4.4 Gerbang 2 disetujui:** ketiga seri memenuhi minimum dengan margin latih +512, validasi +121 hari/+121 origin, dan uji +91 hari/+91 origin. Pemilik proyek menyetujui hasil tinjauan H7 dan mengizinkan P5 dimulai; keputusan dicatat di `data/DECISIONS.md`. Tanggal OD-07 tidak berubah dan tidak ada training pada T4.4.
- **T4.3 Gerbang 3:** tambahkan `train check` untuk menjalankan tes leakage dan memverifikasi target split nyata, dengan bukti lulus yang terikat pada fingerprint kode/tes dan `config_hash`. `train select` menolak jika bukti Gerbang 2/3 tidak ada atau kedaluwarsa; eksekusi seleksi tetap menjadi T5.2. Verifikasi: 21 tes leakage lulus; T09 nyata lulus pada tiga seri.
- **T4.2 Gerbang 2:** tambahkan `train split` untuk mengunci `SplitPlan` berbasis OD-07, menghitung label layak dari Lapisan 2, menolak seri di bawah minimum, dan mencatat konfigurasi serta hitungan bertimestamp sebelum training. Perbarui T20 menjadi 712 label latih aktual per seri dan luruskan status imputasi aktual di T18; blok kalender/origin tidak berubah. Verifikasi: 5 tes split lulus; `train split` sukses pada ketiga seri; regression penuh 765 tes lulus.
- **T4.1 Lapisan 2:** implementasikan `python -m src.train features` untuk membangun CSV fitur per seri melalui builder kausal bersama; target tersimpan hanya `observed`, imputasi tetap dapat menjadi konteks, dan hitungan eksklusi dicatat. Verifikasi: 13 tes terkait lulus; eksekusi lokal menghasilkan 1.026 baris tanpa NaN untuk masing-masing dari tiga seri. Keluaran berada di `data/processed/` yang diabaikan Git.
- **T2.13 Gerbang 3:** leakage 17/17 dan unit 738/738 lulus untuk T01–T11 serta T14–T16; verifikasi kontrak `train_price_min/max` konsisten dengan OA-01/KK-03. Benchmark sintetis naive, 151 origin × horizon 7: 1.057 baris dalam 13,689979 detik sebagai baseline estimasi P5, bukan klaim performa model. T09 pada data nyata menunggu P4; T12/T13 menunggu artefak P6.
- **T2.12 architecture boundaries:** tegakkan batas impor/I/O dengan pemeriksaan AST dan buktikan evaluator memakai satu recursive forecaster. Forecasting menerima `Config` melalui injection agar tetap tanpa pembacaan YAML; keputusan kontraknya tercatat di `data/DECISIONS.md`. Verifikasi: 3 tes arsitektur dan 759 tes regression lulus.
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
