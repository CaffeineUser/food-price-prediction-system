# ML Specification — Food Price Prediction System

> **Status:** Spesifikasi v0.2.3 (difinalisasi berdasarkan `eda-report.md` dan keputusan OD-08; **belum ada model yang dilatih dan belum ada metrik model yang dihitung**)
> **Dokumen induk:** `project-overview.md`
> **Dokumen acuan:** `requirements.md`, `data-specification.md` (v0.2.1), `eda-report.md` (EDA 2026-12-11), `architecture.md` (§4.3, OA-01), `data/DECISIONS.md`
> **Tanggal penyusunan:** 11 Desember 2026 (v0.1) · **Revisi v0.2:** 12 Desember 2026 · **Revisi v0.2.1:** 12 Desember 2026 · **Revisi v0.2.2:** 14 Desember 2026 · **Revisi v0.2.3:** 14 Desember 2026
> **Fungsi dokumen:** Kontrak pemodelan. Menjelaskan bagaimana model prediksi harga pangan harian harus dikembangkan, dievaluasi, dipilih, dan dipakai pada inferensi. Seluruh kode `src/feature_engineering.py`, `src/train.py`, `src/evaluate.py`, dan `src/forecasting.py` harus mengikuti dokumen ini. Jika kode dan dokumen berbeda, dokumen diperbarui dengan catatan di `data/DECISIONS.md`.

**Konvensi penanda** (sama dengan `data-specification.md`, ditambah **[FINAL v0.2]**):

| Penanda | Arti |
|---|---|
| **[WAJIB]** | Aturan tetap, tidak boleh dilanggar |
| **[FINAL v0.2]** | Keputusan yang ditetapkan pada v0.2 berdasarkan EDA atau keputusan proyek, dan dicatat di `DECISIONS.md`. Diubah hanya lewat revisi dokumen + catatan `DECISIONS.md`, dan **tidak pernah** setelah melihat metrik uji akhir |
| **[USULAN]** | Nilai awal yang masuk akal; boleh diubah, tetapi **sebelum** melihat metrik uji akhir, dan perubahannya dicatat di `DECISIONS.md` |
| **[EKSPERIMEN]** | Variasi yang boleh diuji; hanya masuk model final jika terbukti lebih baik pada **validasi** |
| **[SEBAIKNYA]** | Praktik baik; tidak memblokir tahap berikutnya jika ditunda |

---

## 0. Aturan Kerja untuk AI Pengembang

Bagian ini mengikat siapa pun (manusia atau AI) yang mengimplementasikan dokumen ini.

1. **Jangan mengarang hasil.** Tidak ada angka MAE/RMSE/MAPE, tidak ada klaim "model X terbaik", dan tidak ada klaim "akurat" sebelum dihitung dari kode yang benar-benar dijalankan pada data aktual. Jika kode belum dijalankan, katakan belum dijalankan. Angka naive pada Bagian 8.4 berasal dari EDA dan hanya tolok ukur kewajaran, bukan hasil model.
2. **Hormati gerbang.** **Gerbang 1** pada `data-specification.md` (Bagian 13) **wajib `PASS`** untuk seri yang bersangkutan sebelum pemodelan dimulai. **Gerbang 0 formal** boleh tetap berstatus `NOT VERIFIED` **hanya** selama ada persetujuan pemilik proyek untuk eksperimen akademik lokal (OML-08, tercatat di `DECISIONS.md`); pengecualian itu **tidak berarti Gerbang 0 formal telah `PASS`**. Jika Gerbang 1 gagal atau persetujuan tidak ada, hentikan dan laporkan; jangan memodelkan data bulanan sebagai pengganti. **Status per 2026-12-12:**
   - **Gerbang 1:** EDA memproyeksikan lolos untuk ketiga seri (Bagian 7.2), tetapi status formal baru sah setelah `quality_report_<series_id>.json` dengan `gate_status = PASS` dihasilkan pada Langkah 0.
   - **Gerbang 0 (formal):** dua butir (lisensi tertulis, sinkronisasi Kementan–Bapanas) tetap `NOT VERIFIED`. **Gerbang 0 formal belum lulus.**
   - **Persetujuan pemilik proyek (OML-08, v0.2.1):** pemilik proyek menyetujui **preprocessing, training, dan evaluasi model secara lokal** dalam ruang lingkup **eksperimen akademik**. Ini adalah **pengecualian pengelolaan risiko yang terdokumentasi**, **bukan** kelulusan Gerbang 0 formal, **bukan** lisensi, dan **bukan** izin dari penyedia data. Persetujuan ini tidak mengubah status `NOT VERIFIED` di atas. Gerbang 1 tetap harus lulus pada Langkah 0.
   - **Larangan yang tetap berlaku:** dataset mentah (`data/raw/`), data terproses (`data/processed/`), dan artefak model (`models/`, `*.joblib`) tidak boleh dipublikasikan atau didistribusikan ulang dan tidak boleh masuk repositori publik; atribusi sumber wajib; tidak boleh ada klaim sinkronisasi/kesetaraan data Kementan dengan Bapanas; PIHPS BI tetap pembanding deskriptif terpisah.
3. **Tanggal batas split ditetapkan dulu, metrik dilihat kemudian.** Tanggal batas latih/validasi/uji **sudah ditetapkan** pada Bagian 7.3 dan dicatat di `DECISIONS.md` sebelum model apa pun dilatih. Langkah 2 hanya memverifikasi bahwa data aktual (hash `MANIFEST.csv`) masih sama.
4. **Set uji akhir disentuh sekali**, hanya setelah model dan hiperparameter dikunci (Bagian 12, Langkah 9). Jika hasil uji jelek, **jangan** menyetel ulang model berdasarkan skor uji; laporkan apa adanya. Jika ditemukan bug dan uji harus diulang, catat di `DECISIONS.md` beserta alasannya.
5. **Random Forest tidak dianggap terbaik** sampai kriteria Bagian 9 membuktikannya. Begitu pula tidak ada fitur, ablasi, atau mode target yang dianggap bermanfaat sebelum lolos validasi. Naive forecast adalah lawan yang harus dikalahkan, bukan formalitas.
6. **Satu implementasi forecasting rekursif** dipakai oleh evaluasi dan aplikasi. Dilarang menulis ulang logika rekursif di `app.py` atau di notebook.
7. **Setiap keputusan non-trivial dicatat** (`DECISIONS.md`): pilihan target, pembuangan fitur, ambang, hasil tuning, alasan pemilihan model.
8. **Kalau dokumen ini ambigu atau bertentangan dengan data aktual, berhenti dan ajukan pertanyaan/usulan revisi.** Jangan menebak diam-diam.
9. **Data mentah tidak diubah.** `data/raw/` bersifat *immutable* (diverifikasi `scripts/verify_raw_manifest.py`); seluruh pembersihan terjadi di Lapisan 1 dan 2, bukan pada berkas mentah.

---

## 1. Ringkasan Keputusan Desain

| Aspek | Keputusan |
|---|---|
| Jenis masalah | Regresi deret waktu univariat dengan fitur lag/rolling/kalender (supervised, satu seri per model) |
| Unit model | Satu model terpisah per `series_id` = komoditas × wilayah × tingkat harga (OD-08, **FINAL**) → 3 seri saat ini: Beras Medium, Cabai Merah Keriting, Telur Ayam Ras (Sumatera Utara, konsumen, Rp/kg). Strategi algoritma mengikuti OML-06 yang masih berstatus usulan. |
| Target pelatihan | Harga hari *t* (`price_idr`), diprediksi dari informasi sampai hari *t−1* |
| Keluaran aplikasi | 7 estimasi harian untuk *T+1 … T+7*, dengan *T* = observasi terakhir |
| Data hilang | `ffill(limit=3)` kausal (per celah), `nan_tolerance_in_window = 0` **[FINAL v0.2]** (Bagian 4.3) |
| Target imputasi | `exclude_imputed_targets = true`: tidak dipakai sebagai label latih maupun pasangan evaluasi **[FINAL v0.2]** |
| Fitur | Katalog tetap 9 fitur (4 lag, 3 rolling, 2 kalender) **[FINAL v0.2]**; ablasi E1–E3 **[EKSPERIMEN]** |
| Strategi 7 hari | **Recursive one-step forecasting** (CON-005), kontrak `recursive_forecast(history, spec: ForecastSpec, horizon)` (OA-01) |
| Algoritma | Linear Regression (baseline ML), Random Forest (utama), Gradient Boosting (pembanding) + naive forecast (baseline non-ML) |
| Split | Kronologis, **731 / 157 / 157 hari** (latih 2024-01-31…2026-01-30; validasi 2026-01-31…2026-07-06; uji 2026-07-07…2026-12-10), **151 origin** per blok validasi/uji **[FINAL v0.2]** |
| Metrik | MAE, RMSE, MAPE per komoditas dan per horizon *h* = 1…7 (H1–H7), plus agregat `macro` dan `pooled` |
| Kriteria pemilihan | MAE rata-rata horizon pada **validasi**, harus mengalahkan naive secara bermakna, stabil, lalu aturan kesederhanaan |
| Anti-leakage | `shift` sebelum `rolling`, split kronologis, scaler di dalam `Pipeline`, masking riwayat saat evaluasi, tes properti "masa depan tidak berpengaruh" |

---

## 2. Formulasi Masalah Forecasting

### 2.1 Notasi

- Untuk satu seri, `y(d)` adalah harga (Rp per satuan) pada tanggal kalender `d`. Deret dipandang pada **kalender harian penuh** (Lapisan 1 `data-specification.md`), sehingga *t−k* selalu berarti *k hari kalender sebelumnya*, bukan *k baris sebelumnya*.
- `T` adalah *forecast origin*: tanggal terakhir yang harga aktualnya diketahui saat prediksi dibuat.
- `h ∈ {1,…,7}` adalah horizon. Tanggal target adalah `T + h` hari.
- `ŷ(T+h | T)` adalah estimasi harga pada `T+h` yang dibuat dengan informasi sampai `T`.
- `H(T) = { y(d) : d ≤ T }` adalah himpunan informasi yang boleh dipakai (riwayat sampai `T`).

### 2.2 Masalah satu langkah (yang dilatih)

Model belajar fungsi

```text
y(t) ≈ f( x(t) ),   x(t) = φ( y(t-1), y(t-2), ... , y(t-30) ; kalender(t) )
```

dengan `φ` adalah pembentukan fitur (Bagian 4) yang **hanya** memakai `y(d)` untuk `d ≤ t−1` dan fitur kalender dari tanggal `t` itu sendiri (hari dan bulan tanggal target diketahui sebelumnya, sehingga tidak bocor).

### 2.3 Masalah tujuh hari (yang dilaporkan)

Estimasi tujuh hari dibangun dari model satu langkah secara rekursif (Bagian 6):

```text
ŷ(T+1|T) = f( φ( H(T) ) )
ŷ(T+2|T) = f( φ( H(T) ∪ {ŷ(T+1|T)} ) )
...
ŷ(T+7|T) = f( φ( H(T) ∪ {ŷ(T+1|T),…,ŷ(T+6|T)} ) )
```

Kualitas model dinilai pada keluaran tujuh hari ini (bukan hanya pada prediksi satu langkah), karena itulah yang dilihat pengguna aplikasi.

### 2.4 Hal yang bukan bagian masalah

Tidak ada penjelasan kausal, interval prediksi, atau rekomendasi tindakan (OOS-002, OOS-003, OOS-007). Fitur eksternal (cuaca, kebijakan, hari raya) tidak dipakai di v0.2; lihat `data-specification.md` Bagian 12 untuk kandidat pengembangan lanjutan. Sumber B (PIHPS BI) bukan masukan model dan bukan *ground truth* (OD-01, OD-04).

---

## 3. Target Prediksi Tujuh Hari

### 3.1 Definisi

| Hal | Spesifikasi |
|---|---|
| Variabel target (pelatihan) | `target(t) = price_idr(t)` pada Lapisan 2, **hanya** untuk tanggal berstatus `observed` (Bagian 4.3) |
| Satuan | Rupiah per `unit` seri (mis. Rp/kg); metrik dihitung selalu dalam satuan asli |
| Keluaran inferensi | Tepat 7 nilai untuk tanggal `T+1 … T+7` (hari kalender, tanpa celah) |
| Definisi `T` | Tanggal terakhir pada Lapisan 1 yang memiliki harga valid (`observed` atau `imputed_ffill`) dan lolos validasi kecukupan riwayat (Bagian 6.3) |
| Hari yang diprediksi | Semua hari kalender, termasuk akhir pekan dan libur, mengikuti kalender harian penuh Lapisan 1 (EDA: Sumber A terbit 7 hari/minggu, 0 hari Sabtu/Minggu hilang) |

### 3.2 Mode target **[EKSPERIMEN]**

Model berbasis pohon (Random Forest, Gradient Boosting) **tidak dapat mengekstrapolasi** di luar rentang nilai target yang pernah dilihat saat pelatihan. Jika harga cenderung naik melewati level historis, prediksi pohon cenderung "menempel" pada batas rentang latih. Untuk itu ada dua mode target:

| `target_mode` | Variabel yang dilatih | Pengembalian ke harga |
|---|---|---|
| `level` (**default**, sesuai dokumen induk) | `y(t)` | langsung |
| `diff_lag1` **[EKSPERIMEN]** (E1) | `y(t) − lag_1(t)` | `ŷ(t) = lag_1(t) + f̂(x(t))` |

Aturan:

- Mode dipilih **per seri dan per algoritma pada data validasi saja**, memakai aturan adopsi Bagian 4.5.
- Untuk Linear Regression kedua mode setara secara matematis (karena `lag_1` ada di fitur), sehingga hanya `level` yang dilatih.
- Mode yang dipakai **wajib** dicatat di metadata (`target_mode`), dan prediksi **wajib** dikembalikan ke satuan Rupiah sebelum metrik dihitung (sesuai `data-specification.md` Bagian 9, larangan transformasi diam-diam).
- Pada mode `diff_lag1`, `lag_1` **wajib** ada pada `feature_names` (ablasi tidak pernah membuangnya).
- Transformasi log tidak dipakai di v0.2 (CON-006 membatasi algoritma; log menambah kompleksitas pengembalian nilai). Jika diuji kelak, wajib dicatat sebagai perubahan spesifikasi.

**Dasar EDA untuk mempertahankan E1** (bukan bukti bahwa E1 akan menang): (a) ACF `delta_1d` lag 1 bernilai `+0,2090` pada Cabai dengan autokorelasi positif lag 1–6 (momentum) sehingga pergerakan harian relatif terhadap `lag_1` bisa lebih mudah dipelajari daripada level mutlak; (b) Cabai Merah Keriting memiliki hari-hari di bawah minimum rentang 2024–2025 (2,33% hari pada 2026, Apr 2026 yang jatuh pada **blok validasi**) dan puncak `Rp 84.263/kg` pada Sep–Okt 2025; (c) Beras mengalami kenaikan rezim Jun–Agu 2025 hingga `Rp 15.228/kg`. Untuk Beras dan Telur, seluruh harga 2026 berada di dalam rentang 2024–2025, sehingga risiko ekstrapolasi pada blok uji untuk kedua seri ini rendah menurut EDA.

---

## 4. Feature Engineering

### 4.1 Daftar fitur (katalog tetap, urutan tetap) **[FINAL v0.2]**

`FEATURE_NAMES` **[WAJIB]** adalah **katalog** penuh. Urutan ini disimpan di metadata artefak (FR-FEA-006). Sebuah model memakai **subset terurut** dari katalog ini (`spec.feature_names`): seluruhnya pada konfigurasi dasar, atau tanpa `month` dan/atau `day_of_week` bila ablasi E2/E3 diadopsi.

| # | Fitur | Definisi pada target tanggal `t` | Info yang dipakai |
|---|---|---|---|
| 1 | `lag_1` | `y(t−1)` | sampai `t−1` |
| 2 | `lag_7` | `y(t−7)` | sampai `t−7` |
| 3 | `lag_14` | `y(t−14)` | sampai `t−14` |
| 4 | `lag_30` | `y(t−30)` | sampai `t−30` |
| 5 | `rolling_mean_7` | rata-rata `y(t−7 … t−1)` | sampai `t−1` |
| 6 | `rolling_mean_14` | rata-rata `y(t−14 … t−1)` | sampai `t−1` |
| 7 | `rolling_std_7` | simpangan baku sampel (`ddof=1`) `y(t−7 … t−1)` | sampai `t−1` |
| 8 | `day_of_week` | hari dalam minggu dari `t` (Senin = 0) | kalender `t` |
| 9 | `month` | bulan kalender dari `t` (1–12) | kalender `t` |

Fitur `any_imputed_in_window` pada `data-specification.md` hanya untuk analisis sensitivitas dan **bukan** masukan model.

**Dasar EDA** untuk memasukkan fitur ke katalog (alasan penyertaan, **bukan** bukti manfaat; manfaat hanya dibuktikan pada validasi):

| Fitur | Temuan EDA (Sumber A, `n = 1.071` observasi/seri) |
|---|---|
| `lag_1` | ACF(1) level: Beras `0,9558`, Cabai `0,9919`, Telur `0,9632` |
| `lag_7` | ACF(7): `0,9002` / `0,9045` / `0,8994` |
| `lag_14` | ACF(14): `0,8277` / `0,7813` / `0,8157` |
| `lag_30` | ACF(30): `0,5950` / `0,5237` / `0,6190` (korelasi masih jauh di atas pita *white noise* `±0,0598`) |
| `rolling_mean_7`, `rolling_mean_14` | ACF(1) `delta_1d` negatif pada Beras (`−0,3543`) dan Telur (`−0,3523`): *bounce* harian, rata-rata pendek meredam derau 1 hari. Pada Cabai `+0,2090` dengan lag 1–6 positif: rata-rata bergulir menangkap arah tren beberapa hari |
| `rolling_std_7` | Volatilitas heterogen: CV Cabai `34,34%` vs Beras `1,96%` dan Telur `3,20%`; rezim volatil berganti antarperiode |
| `day_of_week` | Kruskal-Wallis level tidak signifikan (`p = 0,8669 / 0,9993 / 0,9962`); pada `delta_1d` signifikan untuk Beras (`p = 0,000447`) dan Cabai (`p = 0,000565`), tidak untuk Telur (`p = 0,1097`). Efek kecil terhadap variabilitas total → ablasi E3 |
| `month` | Pola bulanan tidak konsisten antartahun (puncak Beras Jul–Agu 2025 tidak berulang pada 2024/2026; puncak Cabai bergeser Mar 2024 → Sep–Okt 2025 → Okt–Des 2026); hanya ~2 siklus tahunan penuh pada blok latih → ablasi E2 |

**Kandidat fitur yang sengaja *tidak* dimasukkan pada v0.2** (agar tidak melebar sebelum versi dasar terbukti): `lag_2`/`lag_3` (PACF level lag 2–3 Beras `0,3332 / 0,2480` dan Telur `0,3331 / 0,1184`), `rolling_std_14`, `rolling_mean_30`, dan selisih turunan seperti `lag_1 − lag_7`. Kandidat ini baru boleh dipertimbangkan setelah Langkah 11, harus kausal, dan wajib terbukti bermanfaat di validasi (FR-FEA-008); dicatat sebagai perubahan spesifikasi.

### 4.2 Implementasi acuan

Satu fungsi vektorisasi dipakai oleh pelatihan, evaluasi, dan inferensi **[WAJIB]** (FR-FEA-005, AC-F03.3). Fungsi **selalu menghitung seluruh katalog**; pemilihan subset dilakukan pemanggil dengan `frame[list(spec.feature_names)]`.

```python
FEATURE_NAMES = [
    "lag_1", "lag_7", "lag_14", "lag_30",
    "rolling_mean_7", "rolling_mean_14", "rolling_std_7",
    "day_of_week", "month",
]

def build_feature_frame(price: pd.Series) -> pd.DataFrame:
    """
    price: float64, DatetimeIndex harian KONTINU (freq='D'), NaN = tidak ada nilai.
    Mengembalikan fitur untuk SETIAP tanggal pada indeks; target tanggal t
    tidak pernah ikut dalam fiturnya sendiri.
    """
    assert price.index.is_monotonic_increasing and price.index.is_unique
    assert (price.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    s = price.astype("float64")
    past = s.shift(1)                      # <- shift SEBELUM rolling
    f = pd.DataFrame(index=s.index)
    f["lag_1"]  = s.shift(1)
    f["lag_7"]  = s.shift(7)
    f["lag_14"] = s.shift(14)
    f["lag_30"] = s.shift(30)
    f["rolling_mean_7"]  = past.rolling(7,  min_periods=7).mean()
    f["rolling_mean_14"] = past.rolling(14, min_periods=14).mean()
    f["rolling_std_7"]   = past.rolling(7,  min_periods=7).std(ddof=1)
    f["day_of_week"] = s.index.dayofweek
    f["month"]       = s.index.month
    return f[FEATURE_NAMES]
```

Catatan implementasi:

- `min_periods` sama dengan ukuran jendela (ketat): jendela yang memuat `NaN` menghasilkan `NaN`, bukan rata-rata parsial. Ini yang menegakkan `nan_tolerance_in_window = 0`.
- **Pada inferensi**, baris fitur untuk tanggal target `t` dibentuk dengan menambahkan satu baris `NaN` pada indeks `t` ke riwayat, memanggil fungsi yang sama, lalu mengambil baris terakhir. Karena fitur memakai `shift(1)` atau lebih, nilai `NaN` placeholder tersebut tidak pernah masuk fitur. Cara ini menjamin tidak ada dua implementasi yang berbeda.
- Fitur dihitung pada **kalender harian penuh per seri**. Celah yang tidak diisi tetap `NaN` dan merambat ke fitur yang jendelanya menyentuh celah itu. Dengan demikian segmentasi pada celah panjang (pola C/D di data-spec §7.2) terjadi otomatis dan fitur tidak pernah melintasi celah secara diam-diam.
- Riwayat yang dipakai adalah `price_idr` setelah imputasi terbatas Lapisan 1 (nilai `imputed_ffill` diperlakukan sebagai nilai riwayat biasa pada **fitur**; statusnya tetap dicatat di Lapisan 1 dan hanya dipakai untuk menyaring **label** dan **pasangan evaluasi**, Bagian 4.3).
- Untuk efisiensi, evaluasi dan inferensi boleh memotong riwayat ke `MAX_LOOKBACK + 15` hari terakhir (`MAX_LOOKBACK = 30`) sebelum memanggil fungsi; ada tes yang membuktikan hasilnya identik dengan tanpa pemotongan (Bagian 14).

### 4.3 Kebijakan data hilang, kelayakan baris, dan label imputasi **[FINAL v0.2]** (OD-06, OML-02)

**Dasar EDA.** Sumber A memiliki 3 celah (total 4 hari, `0,3721%` dari 1.075 hari kalender) yang **identik pada ketiga komoditas**: `2024-12-25…26` (2 hari), `2025-01-01` (1 hari), `2026-01-01` (1 hari). Celah terpanjang 2 hari; 0 hari Sabtu/Minggu hilang. Tanpa imputasi, `4` hari hilang itu membuang `41` baris pasca-*warm-up* tambahan (jendela 14/30 hari yang ketat), sehingga baris layak turun dari `1.045` menjadi `1.004`. Proyeksi EDA untuk penerapan `ffill(limit=3)` kausal menyelamatkan semua `1.045` tanggal setelah *warm-up* 30 hari; angka tersebut bukan jumlah label Lapisan 2 aktual (lihat OD-06/T4.2).

| Parameter | Nilai | Makna |
|---|---|---|
| `ffill_limit_days` | **3** | Imputasi hanya mengisi celah (hari kalender berturut-turut tanpa nilai) yang panjangnya **≤ 3 hari dan berada di antara dua observasi**. Nilai pengisi = observasi terakhir sebelum celah. Tanda `obs_status = imputed_ffill` |
| `nan_tolerance_in_window` | **0** | Baris latih/evaluasi dibuang jika ada `NaN` pada salah satu dari 9 fitur katalog atau pada target. Tidak ada rata-rata parsial, tidak ada isi ulang |
| `exclude_imputed_targets` | **true** | Tanggal berstatus `imputed_ffill` **tidak** dipakai sebagai label pelatihan dan **tidak** dipakai sebagai aktual pada pasangan evaluasi (Bagian 8.2) |

Aturan **[WAJIB]**:

1. **Kausal.** Imputasi hanya memakai nilai sebelum celah. Dilarang interpolasi, `bfill`, mean/median global (data-spec §9; K5). Tidak ada imputasi setelah observasi terakhir (tidak mengisi ke masa depan); keusangan data di akhir seri ditangani aturan *staleness* (data-spec pola E).
2. **Per celah, bukan per sel.** `pandas.Series.ffill(limit=3)` akan mengisi **tiga sel pertama** dari celah yang lebih panjang. Itu bertentangan dengan data-spec §7.2 pola C (celah 4–7 hari tidak diisi sama sekali). Implementasi wajib memeriksa panjang celah terlebih dahulu: celah > 3 hari tetap `NaN` seluruhnya. (Pada data aktual celah maksimum 2 hari sehingga perbedaannya tidak muncul, tetapi kode harus benar untuk data yang diperbarui; tes T18.)
3. **Kelayakan baris.** Sebuah baris latih/evaluasi layak jika **semua 9 fitur katalog dan target non-`NaN`**. Kelayakan dinilai pada **9 fitur penuh** (bukan subset ablasi) agar semua varian ablasi dilatih dan dievaluasi pada **himpunan baris yang identik**. Baris tidak layak **dibuang, tidak diisi**, dan jumlahnya dicatat (AC-F03.4, AC-F03.5).
4. **Label.** Dari baris layak, baris yang `obs_status`-nya `imputed_ffill` pada tanggal target **dikeluarkan dari label latih** (`exclude_imputed_targets = true`). Nilai imputasi **tetap** boleh muncul sebagai `lag_*`/`rolling_*` baris lain (itu nilai riwayat, bukan label). Lapisan 2 aktual menyimpan 712 label latih observed per seri: dari 731 hari kalender, empat target berstatus non-observed dikecualikan dan 15 target observed tidak memiliki fitur lengkap setelah celah 2025-01-01 (OD-06/T4.2).
5. **Mode `diff_lag1`.** Label `y(t) − lag_1(t)` dibentuk hanya jika `y(t)` berstatus `observed`; `lag_1(t)` boleh berupa nilai imputasi.
6. **Pencatatan.** Jumlah dan persentase hari imputasi, jumlah label yang dikeluarkan, dan jumlah pasangan evaluasi yang dikeluarkan dicatat di laporan dan metadata (`missing_policy`, Bagian 11). Gerbang 1 membatasi imputasi ≤ 10% (`max_pct_imputed`); EDA: 0,37%.

**Konsekuensi yang diakui:** `ffill` menyamarkan volatilitas pada tiga tanggal yang benar-benar diimputasi dan menghasilkan satu periode tiga hari berharga konstan (Natal 2024: `2024-12-24…26`). Baris `source_missing` pada `2025-01-01` tidak diimputasi. Pengaruh imputasi kecil (0,37% dari empat tanggal kalender yang hilang) tetapi nyata; dilaporkan pada keterbatasan (Bagian 16).

### 4.4 Perlakuan fitur per algoritma

| Algoritma | Perlakuan |
|---|---|
| Random Forest, Gradient Boosting | Fitur dipakai apa adanya; tanpa penskalaan |
| Linear Regression | `Pipeline`: `ColumnTransformer` → *one-hot* untuk `day_of_week` (dan `month` bila dipakai) + `StandardScaler` untuk fitur numerik harga → `LinearRegression`. Seluruh `fit` hanya pada data latih |
| Naive | Tidak ada fitur belajar; memakai `lag_1` |
| Seasonal naive 7 hari | Tidak ada fitur belajar; memakai `lag_7` |

`day_of_week` dan `month` bertipe integer untuk pohon, tetapi **tidak boleh** dimasukkan sebagai angka ordinal ke model linear (makna urutan palsu).

### 4.5 Ablasi **[EKSPERIMEN]** (dipertahankan dari v0.1) dan aturan adopsi **[FINAL v0.2]**

Dijalankan hanya setelah baseline dan tiga model dasar berjalan, dan dievaluasi **hanya pada validasi**:

| Kode | Eksperimen | Berlaku untuk | Alasan (dimutakhirkan dengan EDA) |
|---|---|---|---|
| E1 | `target_mode = diff_lag1` | RF, GB | Mengatasi keterbatasan ekstrapolasi pohon (Bagian 3.2); momentum `delta_1d` Cabai; Cabai 2026 sempat di bawah rentang latih |
| E2 | Tanpa fitur `month` | LR, RF, GB | Blok latih hanya ±2 siklus tahunan penuh (data total ~35,3 bulan) dan pola bulanan tidak konsisten antartahun (ASM-002) |
| E3 | Tanpa fitur `day_of_week` | LR, RF, GB | Tidak signifikan pada level harga; efek `delta_1d` hanya lemah–sedang (Beras, Cabai). **Catatan:** kekhawatiran v0.1 bahwa fitur ini artefak imputasi akhir pekan tidak berlaku, karena EDA menunjukkan 0 hari akhir pekan hilang dan hanya 0%–2,6% hari berselisih nol |

**Protokol (urutan tetap, satu faktor per langkah, semua pada validasi dengan hiperparameter awal Bagian 5):**

1. **Konfigurasi dasar** `B0`: `level`, 9 fitur.
2. **E1** (hanya RF/GB): bandingkan `B0` vs `diff_lag1`. **Adopsi** hanya jika `MAE_macro(E1) ≤ 0,98 × MAE_macro(B0)` (lebih baik lebih dari 2%). Hasilnya menjadi konfigurasi dasar `B1` (= `B0` bila ditolak). E1 ditentukan lebih dulu karena mode target mengubah peran fitur kalender.
3. **E2** dan **E3** masing-masing dibandingkan terhadap `B1`. Fitur **dibuang** jika `MAE_macro(varian) ≤ 1,02 × MAE_macro(B1)` (tidak lebih buruk dari 2%): model lebih sederhana menang pada seri statistik (selaras K6, `tie_band_rel`).
4. Jika **E2 dan E3 keduanya lolos**, varian gabungan (tanpa `month` dan `day_of_week`) dievaluasi **satu kali** dan diadopsi hanya jika juga `≤ 1,02 × MAE_macro(B1)`; jika tidak, adopsi hanya yang `MAE_macro`-nya lebih rendah.
5. Hasil akhir (`B*`) per **seri × algoritma** dikunci sebelum tuning hiperparameter (Bagian 5.5). Seluruh varian dan skornya dicatat di `reports/tuning_<series_id>.csv`, termasuk yang ditolak.

Catatan statistik: dengan 3 seri × 3 algoritma × ≤ 5 varian dan hanya ±22 minggu independen pada validasi, selisih kecil mudah menjadi derau. Itulah sebabnya margin 2% dan syarat stabilitas K4a/K4b tetap berlaku pada model akhir. Kombinasi lain di luar protokol ini tidak dijalankan pada v0.2.

Aturan tambahan: `lag_1` tidak pernah diablasi. Fitur baru di luar katalog ikut aturan Bagian 4.1 (kandidat ditunda).

---

## 5. Algoritma dan Hyperparameter Awal

Semua model memakai scikit-learn. Seluruh `random_state` diambil dari satu konfigurasi (`ml_config.yaml`, Bagian 13) dengan `SEED = 42` **[USULAN]** (FR-MOD-007).

### 5.1 Baseline non-ML: Naive forecast **[WAJIB]**

```text
ŷ(T+h | T) = y(T)     untuk semua h = 1…7
```

Diimplementasikan sebagai "model" dengan antarmuka yang sama (`predict` mengembalikan `lag_1`; `ForecastSpec.feature_names = ("lag_1",)`, `target_mode = "level"`) sehingga dijalankan oleh **modul rekursif yang sama**; hasilnya otomatis konstan sama dengan `y(T)`.

Baseline tambahan **[USULAN]**: *seasonal naive 7 hari* (`ŷ(t) = lag_7`, `feature_names = ("lag_7",)`, juga lewat antarmuka yang sama). Hasilnya dilaporkan sebagai pembanding tambahan, tetapi **kriteria pemilihan memakai naive biasa** agar sesuai FR-MOD-004.

### 5.2 Linear Regression (baseline ML)

| Parameter | Nilai awal |
|---|---|
| Estimator | `LinearRegression()` default (`fit_intercept=True`) |
| Pra-pemrosesan | `Pipeline` seperti Bagian 4.4 |
| Tuning | Tidak ada (peran: pembanding sederhana) |

Catatan: dengan `lag_1` sebagai fitur, regresi linear cenderung mendekati *random walk*; wajar jika hasilnya dekat naive. Jangan menambah Ridge/Lasso di v0.2 (CON-006).

### 5.3 Random Forest Regressor (algoritma utama)

| Parameter | Nilai awal | Ruang pencarian tuning **[USULAN]** |
|---|---|---|
| `n_estimators` | 300 | tetap 300 |
| `max_depth` | `None` | {6, 10, `None`} |
| `min_samples_leaf` | 3 | {1, 3, 5} |
| `max_features` | 1.0 | {1.0, 0.5} |
| `bootstrap` | `True` | tetap |
| `oob_score` | `False` | **dilarang dipakai untuk evaluasi** (bootstrap acak, tidak kronologis) |
| `random_state` | 42 | tetap |
| `n_jobs` | -1 | tetap |

18 kombinasi. Ruang pencarian kecil sengaja dipilih: label latih hanya ±712 baris (satu seri), dan tuning berlebih pada validasi pendek menimbulkan *overfitting* ke validasi.

### 5.4 Gradient Boosting Regressor (pembanding)

| Parameter | Nilai awal | Ruang pencarian tuning **[USULAN]** |
|---|---|---|
| `loss` | `squared_error` | tetap |
| `n_estimators` | 300 | {200, 400} |
| `learning_rate` | 0.05 | {0.03, 0.1} |
| `max_depth` | 3 | {2, 3, 4} |
| `subsample` | 0.8 | tetap |
| `min_samples_leaf` | 5 | tetap |
| `n_iter_no_change` / `validation_fraction` | **tidak dipakai** | *early stopping* sklearn memakai pemisahan **acak** dari data latih sehingga melanggar urutan waktu. Dilarang |
| `random_state` | 42 | tetap |

12 kombinasi.

### 5.5 Prosedur tuning **[WAJIB]**

1. Tuning hanya memakai data **latih + validasi**; set uji akhir tidak boleh disentuh (AC-F04.4, FR-EVA-010).
2. Kriteria tuning = `MAE_macro` pada validasi dari **prediksi rekursif 7 hari** (Bagian 8.3), bukan MAE satu langkah. Alasan: hiperparameter yang bagus untuk satu langkah belum tentu baik setelah kesalahan terakumulasi.
3. Dilarang memakai `GridSearchCV`/`cross_val_score` dengan `KFold` acak atau `shuffle=True`. Jika memakai utilitas sklearn, gunakan `TimeSeriesSplit` atau pembagi kustom yang kronologis.
4. **[FINAL v0.2]** Dengan 151 origin validasi (EDA §2.2), validasi tunggal adalah kriteria tuning default (data tidak tergolong pendek). Jika dua atau lebih konfigurasi teratas berselisih ≤ 2% pada `MAE_macro` validasi (tidak dapat dibedakan), pilih yang `MAE_macro`-nya terendah rata-rata pada **expanding-window CV** (Bagian 7.4).
5. **[USULAN]** Urutan: ablasi E1–E3 (Bagian 4.5, hiperparameter awal) → kunci `B*` → tuning hiperparameter pada `B*`. Tuning tidak dijalankan untuk varian yang sudah ditolak; ini mengendalikan jumlah perbandingan dan waktu komputasi.
6. Seluruh hasil tuning (setiap kombinasi dan skornya) disimpan di `reports/tuning_<series_id>.csv`; konfigurasi terpilih dicatat di `DECISIONS.md`.
7. Jumlah total kombinasi dibatasi sesuai Bagian 5.3–5.4 agar pelatihan tetap menit, bukan jam (NFR-PERF-004).

---

## 6. Strategi Recursive Forecasting

### 6.1 Algoritma

Untuk forecast origin `T` dan riwayat `H(T)`:

```text
1. Validasi riwayat (Bagian 6.3) dan invarian spec. Jika gagal → tolak, tanpa angka.
2. hist ← salinan H(T)                (riwayat asli tidak boleh berubah)
3. untuk h = 1 … 7:
     t ← T + h hari
     tambahkan baris t = NaN ke hist             (placeholder target)
     frame ← build_feature_frame(hist)           (fungsi yang SAMA dengan pelatihan)
     x ← frame.iloc[-1][list(spec.feature_names)]
     jika x memuat NaN → tolak (fitur tak dapat dibentuk)
     raw ← spec.estimator.predict(x sebagai DataFrame 1 baris)
     ŷ_t ← raw                                   jika target_mode = "level"
            frame.iloc[-1]["lag_1"] + raw        jika target_mode = "diff_lag1"
     hist[t] ← ŷ_t                               (masuk riwayat sementara)
4. kembalikan [ŷ(T+1), …, ŷ(T+7)] beserta tanggal dan metadata dari spec
```

### 6.2 Antarmuka acuan **[FINAL v0.2]** (keputusan OA-01)

`recursive_forecast` menerima `ForecastSpec` yang lebih sempit daripada `ModelBundle`, sehingga (a) evaluasi dapat memakai model **di memori** pada setiap origin/lipatan tanpa menyimpan ke disk, dan (b) `forecasting.py` tidak bergantung pada format artefak (DR-03, DR-04 di `architecture.md` §4.2–4.3). Ini hanya penyempitan tipe argumen; **perilaku tidak berubah** terhadap v0.1.

```python
@dataclass(frozen=True)
class ForecastSpec:
    series_id: str
    estimator: Any                       # objek dengan predict(DataFrame) -> ndarray
    feature_names: tuple[str, ...]       # subset terurut dari FEATURE_NAMES (Bagian 4.1)
    target_mode: str                     # "level" | "diff_lag1"
    unit: str
    algorithm: str
    model_version: str
    train_price_min: float | None        # min harga AKTUAL (Rp/unit) pada label latih, apa pun target_mode
    train_price_max: float | None        # max harga AKTUAL (Rp/unit) pada label latih, apa pun target_mode

@dataclass(frozen=True)
class ForecastResult:
    series_id: str
    origin_date: pd.Timestamp           # T
    dates: list[pd.Timestamp]           # T+1 … T+7
    values: list[float]                 # estimasi (Rp/unit)
    flags: list[str]                    # per langkah: "", "negative", "suspicious_jump", "out_of_train_range", ...
    model_version: str
    algorithm: str
    target_mode: str

def recursive_forecast(history: pd.Series, spec: ForecastSpec, horizon: int = 7, *, cfg: Config) -> ForecastResult:
    """history: harga aktual SAMPAI T saja (indeks harian kontinu). Tidak dimodifikasi.
    horizon: 1..7 (default 7). cfg diinjeksi oleh pemanggil; fungsi tidak membaca YAML."""
```

`Config` yang sama dengan konfigurasi efektif proses harus diinjeksi saat pemanggilan. `forecasting.py` tidak memuat konfigurasi sendiri atau melakukan I/O; batas horizon, kebutuhan riwayat, dan pagar prediksi diambil dari objek tersebut.

Aturan kontrak:

- `ModelBundle.to_spec()` (di `schemas.py`) memetakan `series_id`, `unit`, `algorithm`, `model_version`, `target_mode`, `train_price_min/max` (dari `metadata["train_price_min"]`/`["train_price_max"]`), dan `tuple(metadata["feature_names"])` dari artefak; `model` menjadi `estimator`. Evaluasi dan latih membangun `ForecastSpec` langsung dari estimator di memori. Dilarang memberi `recursive_forecast` sebuah `ModelBundle` atau jalur berkas.
- **Invarian** yang diperiksa saat `ForecastSpec` dibuat/dipakai: `feature_names` tidak kosong, tanpa duplikat, himpunan bagian dari `FEATURE_NAMES` dengan urutan katalog; `target_mode ∈ {level, diff_lag1}`; `lag_1 ∈ feature_names` bila `diff_lag1`; `train_price_min` dan `train_price_max` keduanya `None` atau keduanya ada dengan `0 < train_price_min ≤ train_price_max`; `horizon ∈ {1,…,7}` (nilai di luar rentang ditolak). Pelanggaran → galat tanpa angka.
- **Semantik `train_price_min/max` [FINAL v0.2.1].** Keduanya adalah minimum dan maksimum **harga aktual dalam Rupiah per unit** (`y(t)`, status `observed`) pada baris label yang dipakai melatih estimator tersebut (setelah pengecualian target imputasi, Bagian 4.3). Nilai ini **selalu dalam skala harga**, termasuk ketika `target_mode = diff_lag1`: tidak boleh diisi dengan min/max label `y(t) − lag_1(t)`. Karena itu nama lama `train_target_min/max` (ambigu terhadap label `diff_lag1`) diganti. Nilai dihitung saat pelatihan dari data latih tahap yang bersangkutan (tahap pemilihan: target ≤ `train_end`; uji akhir: ≤ `val_end`; artefak aplikasi: sesuai `refit_scope`).
- Konstanta `MAX_LOOKBACK = 30` dan `min_history_days = 30` berasal dari konfigurasi modul, bukan dari spec.
- `ForecastResult` tidak berubah; seluruh metadata hasilnya diturunkan dari `spec`.

### 6.3 Validasi kecukupan riwayat sebelum prediksi **[WAJIB]**

| Pemeriksaan | Aturan | Di mana |
|---|---|---|
| Indeks harian kontinu, terurut, unik | wajib | `forecasting.py` |
| Panjang riwayat | ≥ `min_history_days` = 30 hari | `forecasting.py` |
| Kelengkapan jendela | `y(T−29 … T)` seluruhnya non-`NaN` (nilai `imputed_ffill` dihitung valid). Menjamin `lag_30` dan jendela rolling untuk langkah pertama; langkah berikutnya bergantung pada nilai prediksi | `forecasting.py` |
| Invarian `ForecastSpec` | Bagian 6.2 | `forecasting.py` |
| Cocok dengan seri | `series_id`, `unit`, dan `feature_names` pada metadata artefak sama dengan seri pilihan pengguna dan kode saat ini | `registry`/`service`, **sebelum** `to_spec()` (forecasting tidak melihat artefak) |
| Kebaruan `T` | mengikuti `max_staleness_days_warn/block` di data-spec (7 / 30 hari) — ditangani lapisan aplikasi, bukan di dalam fungsi forecasting | aplikasi |

### 6.4 Pagar keamanan keluaran

- Nilai `ŷ ≤ 0` ditandai `negative` dan membuat seluruh hasil ditolak (tidak ditampilkan sebagai valid) **[USULAN]**.
- Perubahan harian `|ŷ(t)/ŷ(t−1) − 1|` melebihi `outlier.daily_change_flag_pct` (data-spec, 0,50) ditandai `suspicious_jump` dan menghasilkan peringatan di aplikasi; nilai **tidak** diubah atau dipotong diam-diam (FR-FOR-008). Untuk referensi: lonjakan harian terbesar yang teramati pada Sumber A adalah `+26,87%` (Cabai), jadi ambang 50% hampir tidak mungkin terpicu oleh data nyata.
- Tidak ada *clipping* ke rentang historis. Pemeriksaan `out_of_train_range` dilakukan terhadap **harga hasil rekonstruksi** `ŷ(t)` dalam Rupiah (pada `diff_lag1` setelah `lag_1 + f̂(x)`), **bukan** terhadap keluaran mentah estimator berupa perubahan harga. Jika `ŷ(t) < spec.train_price_min` atau `ŷ(t) > spec.train_price_max` (dilewati bila keduanya `None`), beri tanda `out_of_train_range` pada langkah itu dan peringatan; nilai tidak dimodifikasi. Pemeriksaan berlaku pada setiap langkah `h = 1…horizon`, termasuk langkah yang bergantung pada prediksi sebelumnya.

### 6.5 Konsekuensi yang harus diakui

- Kesalahan langkah ke-*h* ikut menjadi masukan langkah ke-*h+1*, sehingga galat cenderung membesar pada hari-hari akhir (CON-011). EDA pada naive menunjukkan pola yang sama (Bagian 8.4). Karena itu metrik **wajib dilaporkan per horizon**.
- Pada langkah ke-*h*, fitur `lag_k` dengan `k < h` dan sebagian jendela rolling berasal dari nilai prediksi, bukan aktual. Ini disengaja dan harus sama persis antara evaluasi dan aplikasi.
- Strategi **direct multi-horizon** (satu model per `h`) tidak dibangun di v0.2; baru dipertimbangkan jika hasil rekursif buruk dan versi dasar sudah selesai (CON-005).

---

## 7. Train–Validation–Test Split

### 7.1 Prinsip

- Pembagian **kronologis** berdasarkan **tanggal target** pada Lapisan 2; tidak ada pengacakan.
- Tanggal batas **ditetapkan pada Bagian 7.3** dan dicatat di metadata (`split = {train_end, val_end, test_end}`) dan di `DECISIONS.md` **sebelum** ada model yang dilatih (Bagian 0, aturan 3).
- Lapisan 2 dibangun dari seluruh deret **sebelum** pembagian; ini aman karena setiap fitur baris `t` hanya memuat informasi ≤ `t−1`. Yang tidak boleh sebelum pembagian adalah operasi yang bergantung pada statistik keseluruhan (penskalaan, imputasi median, pemilihan fitur).
- **Stabilitas set uji.** Tanggal batas adalah **tanggal absolut**. Jika data diperbarui kelak (ada tanggal setelah 2026-12-10), blok uji **tidak bergeser**; data baru tidak masuk evaluasi v0.2 dan hanya boleh dipakai pada pelatihan ulang artefak (Bagian 7.5). Membuat ulang batas split memerlukan entri `DECISIONS.md` baru dan dilarang dilakukan setelah melihat metrik uji.

### 7.2 Aturan ukuran dan realisasi pada data aktual **[FINAL v0.2]**

Misalkan `n_cal` adalah jumlah hari kalender dari tanggal target layak pertama sampai tanggal terakhir data. Untuk satu forecast origin tujuh hari, jendela yang dibutuhkan 7 hari ke depan, sehingga **jumlah origin pada blok berukuran `n` hari adalah `n − 6`**.

| Blok | Ukuran | Minimum origin | Minimum hari |
|---|---|---|---|
| Uji akhir | `max(ceil(0,15·n_cal), 66)` | 60 origin (selaras data-spec: ≥ 60 baris uji) | 66 hari |
| Validasi | `max(ceil(0,15·n_cal), 36)` | 30 origin **[USULAN]** | 36 hari |
| Latih | sisanya | ≥ 200 baris layak (Gerbang 1) | — |

**Realisasi** (Sumber A, snapshot `data/raw/MANIFEST.csv` per 2026-12-11; data berakhir `2026-12-10`; identik untuk ketiga seri karena tanggal hilangnya identik):

| Besaran | Nilai |
|---|---|
| Tanggal layak pertama (setelah *warm-up* 30 hari) | `2024-01-31` |
| `n_cal` | `1.045` hari (`2024-01-31 … 2026-12-10`) |
| Uji | `max(ceil(0,15 × 1.045) = 157, 66) = 157` hari |
| Validasi | `max(157, 36) = 157` hari |
| Latih | `1.045 − 157 − 157 = 731` hari (≥ 200 ✔) |
| Origin per blok validasi / uji | `157 − 6 = 151` (≥ 60 ✔ untuk uji; ≥ 30 ✔ untuk validasi) |
| Baris label latih layak pada Lapisan 2 aktual | `712` per seri |

Minimum total (≈ 302 hari target layak) terpenuhi dengan selisih besar. Jumlah 712 telah diverifikasi dari Lapisan 2 pada T4.2; tanggal dan blok kalender tetap mengikuti OD-07. Setiap perubahan data harus menghitung ulang jumlah ini dan memenuhi minimum yang dikonfigurasi. Catatan: pada data 365 hari porsi uji 15% hanya ≈ 50 hari (tidak cukup), itulah alasan minimum 66 hari; pada data aktual aturan minimum tidak mengikat.

### 7.3 Garis batas dan asal prediksi **[FINAL v0.2]**

```text
|---------------- LATIH ----------------|----- VALIDASI -----|------ UJI AKHIR ------|
 target ≤ train_end                       train_end < target    val_end < target
                                           ≤ val_end              ≤ test_end

Origin validasi:  T ∈ [train_end, val_end − 7]    (target T+1…T+7 ⊂ blok validasi)
Origin uji:       T ∈ [val_end,   test_end − 7]   (target T+1…T+7 ⊂ blok uji)
```

| Parameter | Nilai |
|---|---|
| `train_end` | **2026-01-30** (latih: target `2024-01-31 … 2026-01-30`, 731 hari) |
| `val_end` | **2026-07-06** (validasi: target `2026-01-31 … 2026-07-06`, 157 hari) |
| `test_end` | **2026-12-10** (uji: target `2026-07-07 … 2026-12-10`, 157 hari) |
| Origin validasi | `T ∈ [2026-01-30, 2026-06-29]` → 151 origin |
| Origin uji | `T ∈ [2026-07-06, 2026-12-03]` → 151 origin |

Tiga tanggal yang benar-benar berstatus imputasi (`2024-12-25`, `2024-12-26`, `2026-01-01`) seluruhnya jatuh pada **blok latih**, sehingga blok validasi dan uji tidak mengandung target imputasi. `2025-01-01` memiliki baris sumber `source_missing`, bukan target hasil imputasi, dan juga berada di blok latih. Blok uji berakhir pada Desember 2026 yang **parsial** (1–10 Des); ini disebutkan di laporan.

Aturan:

1. Model dilatih hanya pada baris dengan `target ≤ train_end` (tahap pemilihan) atau `≤ val_end` (tahap uji akhir), setelah menyaring target imputasi (Bagian 4.3).
2. Pada origin `T` mana pun, **riwayat yang diberikan ke modul forecasting dipotong di `T`** (`price.loc[:T]`). Harga aktual `T+1…T+7` secara fisik tidak diberikan ke fungsi (Bagian 10, K6). Riwayat sebelum `T` yang berasal dari periode validasi **boleh** dipakai sebagai masukan fitur pada origin uji karena sudah diketahui pada saat itu.
3. Origin disusun berurutan setiap hari (selangkah 1 hari) **[USULAN]**. Karena target antarorigin saling tumpang tindih, sampel metrik **tidak independen**; ukuran sampel efektif (≈ 151/7 ≈ 22 minggu independen) jauh lebih kecil dari jumlah origin dan hal ini wajib dinyatakan di laporan (AC-F05.7).
4. Origin dikecualikan dari evaluasi jika jendela riwayatnya gagal validasi Bagian 6.3. **Pengecualian bersifat per pasangan `(T, h)`**: pasangan dengan aktual tidak ada atau berstatus imputasi tidak dihitung (Bagian 8.2), sedangkan pasangan lain pada origin yang sama tetap dihitung. Jumlah origin dan pasangan yang dipakai dan yang dikecualikan dicatat.

### 7.4 Validasi silang kronologis untuk stabilitas dan tie-break tuning **[FINAL v0.2]**

*Expanding-window* pada latih+validasi dengan `K = 4` lipatan dan blok evaluasi `B = 60` hari (≥ 36; 54 origin per lipatan). Blok evaluasi saling lepas dan lipatan terakhir berakhir tepat pada `val_end`:

```text
Lipatan k: latih pada target ≤ c_k ; evaluasi rekursif pada origin T ∈ [c_k, c_k + B − 7]
           dengan target T+1…T+7 ⊂ (c_k, c_k + B]
```

| Lipatan | Latih: target ≤ `c_k` | Blok evaluasi (target) | Origin `T` |
|---|---|---|---|
| 1 | 2025-11-08 | 2025-11-09 … 2026-01-07 | 2025-11-08 … 2025-12-31 |
| 2 | 2026-01-07 | 2026-01-08 … 2026-03-08 | 2026-01-07 … 2026-03-01 |
| 3 | 2026-03-08 | 2026-03-09 … 2026-05-07 | 2026-03-08 … 2026-04-30 |
| 4 | 2026-05-07 | 2026-05-08 … 2026-07-06 | 2026-05-07 … 2026-06-29 |

Dipakai untuk: (a) mengukur **stabilitas** (Bagian 9.3, K4a) dan (b) tie-break tuning (Bagian 5.5, butir 4). Uji akhir tidak ikut serta. Lipatan 1 memuat target imputasi `2026-01-01` (dikeluarkan per pasangan, Bagian 8.2); lipatan 1 juga mencakup latih yang sudah memuat lonjakan Cabai Sep–Okt 2025. Karena hiperparameter dituning pada validasi yang berimpit dengan sebagian lipatan 2–4, K4a adalah **pemeriksaan stabilitas**, bukan estimasi galat tak bias.

### 7.5 Pelatihan ulang

| Tahap | Data latih | Dipakai untuk |
|---|---|---|
| Pemilihan & tuning | target ≤ `train_end` (2026-01-30) | memilih model dan hiperparameter pada validasi |
| Evaluasi uji akhir | target ≤ `val_end` (2026-07-06) (latih+validasi, hiperparameter terkunci) | **satu kali** menghitung metrik uji akhir |
| Artefak aplikasi | target ≤ `val_end` (train+validation; hiperparameter terkunci) **[FINAL, OML-03 / KK-06, 2026-12-18]** | artefak memakai refit yang sama dengan evaluasi akhir; metadata menyatakan `refit_scope = "train+val"` dan `metrics_source = "train+val"` |

Keputusan OML-03 memilih artefak aplikasi yang sama dengan refit evaluasi akhir. `metrics_test` dan `baseline_naive_metrics` berasal dari laporan T6.1 yang terkunci; T6.5 tidak mengevaluasi ulang atau memakai target uji untuk pemilihan. Metadata **wajib** menyatakan model terpilih dan run T6.1 yang menghasilkan metrik tersebut. Keputusan pemilik proyek tercatat di `data/DECISIONS.md`.

---

## 8. Metrik Evaluasi

### 8.1 Definisi

Untuk himpunan pasangan `(origin T, horizon h)` yang dievaluasi, dengan `y = y(T+h)` aktual dan `ŷ = ŷ(T+h | T)`:

```text
MAE  = mean( |y − ŷ| )                        satuan: Rp/unit
RMSE = sqrt( mean( (y − ŷ)² ) )               satuan: Rp/unit
MAPE = 100 × mean( |y − ŷ| / |y| )            satuan: %
```

Metrik pendukung **[SEBAIKNYA]**:

| Metrik | Definisi | Kegunaan |
|---|---|---|
| ME (bias) | `mean(ŷ − y)` | Menunjukkan kecenderungan kurang/lebih menduga (mis. model pohon yang "menempel" saat tren naik) |
| Skill vs naive | `1 − MAE_model / MAE_naive` (= `−ΔMAE / MAE_naive`) | Persentase perbaikan terhadap baseline pada horizon yang sama, atau pada `MAE_macro` untuk seri yang sama |
| MASE | `MAE_model / MAE_naive_in-sample` | Opsional; skala-bebas |

### 8.2 Aturan perhitungan **[WAJIB]**

1. **Satuan asli.** Metrik dihitung pada harga dalam Rupiah. Jika `target_mode = diff_lag1`, prediksi dikembalikan ke harga dulu.
2. **Per horizon H1–H7.** Hitung `MAE_h`, `RMSE_h`, `MAPE_h` (dan ME) untuk `h = 1…7` secara terpisah, per seri/komoditas dan per model (AC-F05.3, FR-EVA-006). Keluaran tabel berformat panjang dengan kolom minimum: `series_id, model, config, split, h, n, MAE, RMSE, MAPE, ME`; baris tambahan `h = "macro"` dan `h = "pooled"`.
3. **Agregat.** Laporkan dua agregat: (a) `macro` = rata-rata metrik di atas `h = 1…7` (dipakai untuk pemilihan), dan (b) `pooled` = seluruh pasangan `(T, h)` digabung. Jangan hanya melaporkan satu angka agregat.
   - **Definisi `MAE_macro` [FINAL v0.2.1].** Untuk **satu seri, satu model/konfigurasi, dan satu blok evaluasi** (validasi, uji, atau satu lipatan CV): `MAE_macro = (1/7) · Σ_{h=1…7} MAE_h`, yaitu rata-rata sederhana tujuh nilai `MAE_h` (tiap horizon berbobot sama, tidak diboboti `n_h`). `RMSE_macro` dan `MAPE_macro` didefinisikan sama.
   - **Tidak ada pencampuran.** `MAE_macro` **tidak** merata-ratakan antarkomoditas/seri, antarmodel, atau antarblok. Seluruh keputusan pemilihan (K2–K6, aturan adopsi E1–E3, tuning) membandingkan `MAE_macro` pada seri yang sama dan blok yang sama. Nilai per lipatan CV dilaporkan terpisah per lipatan; rata-rata lintas lipatan (tie-break Bagian 5.5 butir 4) adalah rata-rata dari `MAE_macro` per lipatan untuk satu seri dan satu model. Rata-rata lintas komoditas hanya ringkasan tambahan (butir 7), tidak dipakai untuk memilih.
4. **Target imputasi [FINAL v0.2].** `eval.exclude_imputed_targets = true`: hanya pasangan dengan aktual `y(T+h)` berstatus `observed` yang dihitung, karena target hasil `ffill` mudah ditebak oleh naive dan menggelembungkan kualitas semu. Prediksi tetap dibuat untuk semua `h`; hanya pasangan yang disaring. Wajib menyertakan **analisis sensitivitas** dengan target imputasi dimasukkan dan `n_h` tiap horizon (`eval.report_sensitivity_with_imputed = true`). Pada data aktual, seluruh tanggal imputasi berada di blok latih, sehingga untuk **validasi dan uji hasil dengan/ tanpa pengecualian harus identik** (`n_h = 151`); selisih berarti ada bug atau data berubah dan pemeriksaan ini menjadi alarm. Pengecualian hanya berdampak pada lipatan CV 1 (target `2026-01-01`, paling banyak 7 pasangan). Keputusan final OML-02.
5. **MAPE.** Harga ≤ 0 sudah ditolak oleh V07 sehingga penyebut positif. Tetap lindungi dengan `y > eps` (`eps = 1`); jumlah pasangan yang dibuang karena ini dilaporkan (seharusnya 0). Jelaskan keterbatasan MAPE di laporan: asimetris (galat `ŷ` terlalu tinggi dan terlalu rendah dihukum berbeda) dan sensitif pada nilai kecil; persentase lebih mudah dibandingkan antarkomoditas daripada Rupiah (cabai ±Rp 44 ribu vs beras ±Rp 14 ribu per kg).
6. **Ketidakpastian.** Laporkan jumlah origin, rentang tanggal origin, dan `n_h` (AC-F05.7). **[SEBAIKNYA]** sertakan interval kepercayaan 95% untuk selisih MAE terhadap naive memakai *moving block bootstrap* pada origin (panjang blok 7–14 hari) karena origin berautokorelasi. **Arah selisih [FINAL v0.2.1]:** `ΔMAE = MAE_model − MAE_naive`, dihitung pada `MAE_macro` untuk satu seri dan satu model; origin dibootstrap **berpasangan** (origin terpilih yang sama dipakai untuk model dan naive). **Batas atas CI 95% `ΔMAE` di bawah nol** menunjukkan penurunan error model terhadap naive; CI yang mencakup nol berarti penurunan error tidak terbukti pada sampel itu. (`skill = −ΔMAE / MAE_naive`.)
7. **Per komoditas.** Metrik tidak boleh dicampur antarkomoditas; rata-rata lintas komoditas hanya sebagai ringkasan tambahan.

### 8.3 Ringkasan angka yang dipakai tiap tahap

| Tahap | Angka utama | Data |
|---|---|---|
| Tuning & pemilihan | `MAE_macro` (rekursif 7 hari) | validasi (dan CV kronologis untuk stabilitas/tie-break) |
| Konsistensi pemilihan | `RMSE_macro`, `MAPE_macro` | validasi |
| Pelaporan akhir | `MAE/RMSE/MAPE` per `h` (H1–H7) + macro + pooled, ME, skill vs naive | uji akhir (sekali) |

### 8.4 Tolok ukur naive dari EDA (hanya untuk uji kewajaran)

EDA menghitung galat naive `y(t+h) − y(t)` pada **seluruh deret** (bukan blok validasi/uji dan bukan keluaran modul rekursif). Angka ini **bukan target dan bukan hasil model**; gunakan hanya untuk mendeteksi hasil yang tidak masuk akal (Bagian 10.2). Rincian `h = 1…7` ada di `data/reports/eda/metrics/horizon_naive_error_growth.csv`.

| Komoditas | `h = 1` MAE (`MAPE`) | `h = 7` MAE (`MAPE`) | Pertumbuhan MAE `h=1 → h=7` |
|---|---|---|---|
| Beras Medium | Rp 49,46 (`0,353%`) | Rp 77,67 (`0,552%`) | ≈ 1,6× |
| Cabai Merah Keriting | Rp 1.120,79 (`2,520%`) | Rp 4.515,28 (`10,209%`) | ≈ 4,0× |
| Telur Ayam Ras | Rp 162,37 (`0,570%`) | Rp 263,62 (`0,923%`) | ≈ 1,6× |

Implikasi untuk evaluasi: galat Cabai tumbuh jauh lebih cepat dengan horizon sehingga `MAE_macro` Cabai didominasi horizon akhir; karena itu K4b (per horizon) dan pelaporan per H1–H7 wajib, bukan opsional.

---

## 9. Baseline dan Kriteria Pemilihan Model

### 9.1 Kandidat

`naive` (baseline non-ML), `seasonal_naive_7` (pembanding tambahan), `LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor` (masing-masing dengan konfigurasi `B*` hasil protokol E1–E3 Bagian 4.5).

### 9.2 Definisi "lebih baik / setara / lebih buruk" terhadap naive **[USULAN]**

Ambang ini bukan target akurasi, melainkan aturan keputusan relatif yang ditetapkan **sebelum** melihat uji akhir (konsisten dengan NFR-VAL-005):

| Keputusan | Syarat pada `MAE_macro` |
|---|---|
| **Lebih baik dari naive** | Skill vs naive ≥ **5%** **dan** (bila bootstrap tersedia) batas atas CI 95% `ΔMAE = MAE_model − MAE_naive` < 0 (Bagian 8.2 butir 6) |
| **Lebih buruk dari naive** | Skill vs naive ≤ **−5%** |
| **Setara** | Selain keduanya |

Pernyataan ini wajib muncul eksplisit di laporan untuk setiap model dan komoditas (AC-F05.6), dan tidak boleh dipoles dengan kata-kata seperti "cukup baik".

### 9.3 Kriteria pemilihan (dievaluasi **pada validasi**, berurutan)

| # | Kriteria | Aturan |
|---|---|---|
| K1 | Kelayakan teknis | Lolos tes anti-leakage (Bagian 14) dan menghasilkan prediksi rekursif lengkap tanpa `NaN`/nilai ≤ 0 |
| K2 | Mengalahkan naive | Kategori "lebih baik dari naive" (Bagian 9.2) pada validasi |
| K3 | Akurasi utama | Di antara yang lolos K1–K2: `MAE_macro` validasi **terendah** |
| K4a | Stabilitas antarlipatan | Pada CV kronologis (Bagian 7.4), `MAE_macro` model < naive di ≥ **75%** lipatan (3 dari 4) |
| K4b | Stabilitas antarhorizon | Tidak ada horizon `h` dengan `MAE_h` > **1,10 ×** `MAE_h` naive |
| K5 | Konsistensi metrik | `RMSE_macro` dan `MAPE_macro` tidak memberi urutan yang bertolak belakang kuat dengan MAE; jika ya, dokumentasikan alasannya dan pilih berdasarkan MAE (metrik utama) |
| K6 | Kesederhanaan (pemutus seri) | Jika beberapa kandidat berada dalam **2%** `MAE_macro` dari yang terbaik, pilih yang lebih sederhana dengan urutan: `LinearRegression` → `RandomForest` → `GradientBoosting` |

Hasil pemilihan ditulis ke `reports/model_selection_<series_id>.json` beserta alasan tiap kriteria, lalu **dikunci** sebelum uji akhir (AC-F04.5). Pemilihan dilakukan **per seri**; algoritma boleh berbeda antar komoditas (OML-06).

### 9.4 Hasil yang mungkin dan konsekuensinya

| Hasil pada validasi | Tindakan |
|---|---|
| Ada model ML yang lolos K1–K4 | Pilih menurut K3/K6; lanjut uji akhir |
| Tidak ada model ML yang "lebih baik dari naive" | Laporkan apa adanya: **tidak terbukti** ML memberi nilai tambah untuk seri itu. Aplikasi tetap boleh menampilkan model terbaik, tetapi metadata `beats_naive = false` dan antarmuka **wajib** menampilkan peringatan tersebut (OML-04). Jangan melonggarkan ambang agar lolos |
| Model terbaik hanya unggul pada sebagian horizon | Laporkan per horizon; pemilihan tetap pada `MAE_macro`, dengan catatan keterbatasan |

### 9.5 Pelaporan uji akhir

Setelah penguncian, evaluasi satu kali pada uji akhir untuk **semua** kandidat (bukan hanya yang terpilih) agar perbandingan jujur: tabel metrik per model × komoditas × horizon, kategori "lebih baik/setara/lebih buruk" terhadap naive, serta grafik aktual vs prediksi (Bagian 15).

---

## 10. Pencegahan Data Leakage

Leakage dicegah secara berlapis: desain, kode, dan pengujian otomatis (NFR-VAL-001).

### 10.1 Daftar kontrol **[WAJIB]**

| ID | Risiko | Kontrol |
|---|---|---|
| K1 | Rolling memuat nilai target hari itu | `shift(1)` **sebelum** `rolling`; tes unit pada deret sintetis (AC-F03.2) |
| K2 | Lag/rolling berbasis baris, bukan hari | Hitung pada kalender harian penuh; celah tetap `NaN`, tidak dihapus |
| K3 | Split acak | Hanya split kronologis; `shuffle` dilarang di semua jalur (CV, tuning, evaluasi) |
| K4 | Statistik global (scaler, median, PCA, seleksi fitur) dihitung dari seluruh data | Semua transformer di dalam `Pipeline` dan `fit` hanya pada data latih |
| K5 | Imputasi memakai masa depan | Hanya `ffill` terbatas per celah (kausal); dilarang interpolasi, `bfill`, mean/median global (data-spec Bagian 9) |
| K6 | Evaluasi 7 hari memakai harga aktual `T+1…T+7` | Fungsi forecasting hanya diberi `price.loc[:T]`; aktual masa depan tidak ada di memori fungsi, dan perbandingan dilakukan **di luar** fungsi |
| K7 | Tuning/pemilihan memakai uji akhir | Uji akhir hanya dibuka pada Langkah 9; skrip uji menolak berjalan jika `model_selection.json` belum terkunci |
| K8 | *Early stopping*/OOB tidak kronologis | `n_iter_no_change` dan `oob_score` dilarang (Bagian 5) |
| K9 | Fitur kalender yang tidak diketahui sebelumnya | Hanya `day_of_week` dan `month` dari tanggal target; fitur hari raya baru boleh jika kalendernya diketahui sebelumnya |
| K10 | Ambang diubah setelah melihat hasil | Perubahan ambang hanya sebelum melihat metrik uji dan wajib dicatat di `DECISIONS.md` |
| K11 | Pembersihan outlier berbasis seluruh data | Batas rentang masuk akal hanya untuk menandai (bukan mengubah) data; lonjakan nyata tidak dibuang (data-spec 7.3; EDA: lonjakan Cabai `+26,87%` pada `2025-09-08` terkonfirmasi di kedua sumber) |
| K12 | Dua implementasi fitur/forecast berbeda (latih vs aplikasi) | Satu fungsi bersama (FR-FEA-005, AC-F07.3); ada tes kesetaraan; `recursive_forecast` hanya menerima `ForecastSpec` |
| K13 | Target transform tak dikembalikan sebelum metrik | `target_mode` dicatat dan diuji bahwa metrik dihitung di Rupiah |
| K14 | Target imputasi menjadi label/aktual evaluasi | `exclude_imputed_targets = true`; tes T17; sensitivitas dilaporkan dan harus identik pada validasi/uji |
| K15 | Batas split atau set uji digeser setelah melihat hasil | Tanggal absolut dikunci di Bagian 7.3; tes T20 membandingkan dengan nilai terkunci |

### 10.2 Tanda bahaya (alarm hasil terlalu bagus)

Anggap ada kemungkinan leakage dan **hentikan serta periksa kode** jika ada salah satu:

- `MAE_1` model ML jauh di bawah naive: skill vs naive > **25%** pada harga yang bergerak mendekati *random walk*. Ambang 25% adalah **heuristik untuk memicu investigasi** (diturunkan dari 50% pada v0.1 agar alarm lebih sensitif; ditetapkan pra-validasi **[FINAL v0.2.1]**). Ambang ini **bukan batas matematis** peningkatan akurasi yang mungkin dicapai model, dan EDA tidak membuktikan batas tersebut: autokorelasi `delta_1d` lag 1 (`−0,35 / +0,21 / −0,35`) hanya konteks deskriptif tentang struktur seri, sedangkan model dengan banyak fitur dapat menangkap pola lain. **Alarm bukan bukti otomatis leakage**: melampaui 25% hanya mewajibkan pemeriksaan kode dan tes (T01–T05, K1–K15) sebelum hasil dipercaya; hasil yang sah tetap mungkin, dan skill di bawah 25% tidak membuktikan ketiadaan leakage. Ia bukan kriteria pemilihan.
- Skor validasi/uji jauh lebih baik daripada skor latih pada seri yang tampak tidak berpola.
- Error tidak naik sama sekali dari `h = 1` ke `h = 7` pada model rekursif (naive pada EDA naik ≈ 1,6× sampai ≈ 4×).
- Metrik berubah drastis ketika satu fitur dibuang, padahal fitur itu seharusnya hanya informasi kalender.
- Prediksi untuk `h = 1` hampir identik dengan harga aktual `T+1` di seluruh origin.
- Hasil validasi/uji berbeda antara `exclude_imputed_targets = true` dan sensitivitas (seharusnya identik; Bagian 8.2 butir 4).

---

## 11. Artefak Model dan Metadata

Satu berkas `.joblib` per seri berisi `ModelBundle`:

```python
bundle = {
    "model": fitted_estimator_or_pipeline,   # termasuk transformer bila ada
    "metadata": metadata,
}
```

`ModelBundle.to_spec()` menghasilkan `ForecastSpec` (Bagian 6.2); `model` → `ForecastSpec.estimator`.

`metadata` **memperluas** skema pada `data-specification.md` Bagian 4.4 dengan kunci tambahan khusus pemodelan:

```python
metadata_ml_extra = {
    "ml_spec_version": "0.2.3",
    "strategy": "recursive_one_step",
    "horizon": 7,
    "target_mode": "level",                  # atau "diff_lag1"
    "feature_names": [...],                  # subset terurut dari FEATURE_NAMES yang dipakai model ini
    "ablation": {"E1": False, "E2": False, "E3": False},   # varian yang diadopsi (Bagian 4.5)
    "max_lookback_days": 30,
    "missing_policy": {"ffill_limit_days": 3, "nan_tolerance_in_window": 0,
                       "exclude_imputed_targets": True,
                       "n_imputed_days": 4, "n_imputed_labels_excluded": 4},
    "split": {"train_end": "2026-01-30", "val_end": "2026-07-06", "test_end": "2026-12-10"},
    "train_price_min": None, "train_price_max": None, # PLACEHOLDER skema (JSON: null), berpasangan. Artefak hasil training WAJIB
                                                      # berisi harga aktual Rp/unit pada label latih (> 0, min <= max),
                                                      # juga untuk diff_lag1; `null`/None hanya sah pada contoh skema ini
    "random_state": 42,
    "library_versions": {"python": "...", "sklearn": "...", "pandas": "...",
                         "numpy": "...", "joblib": "..."},
    "selection": {"criteria_version": "0.2", "chosen_reason": "...",
                  "candidates_val_mae_macro": {...}},
    "beats_naive": True,                     # kategori Bagian 9.2 pada uji akhir
    "refit_scope": "train+val",              # keputusan OML-03 untuk artefak aplikasi
    "metrics_source": "train+val",            # refit ini yang menghasilkan model untuk metrics_test
    "eval": {"n_origins": 0, "origin_start": "...", "origin_end": "...",
             "exclude_imputed_targets": True, "n_per_horizon": {...}},
    "metrics_test": {"MAE": {...}, "RMSE": {...}, "MAPE": {...},  # H1–H7 + macro + pooled
                     "ME": {...}},
    "baseline_naive_metrics": {...},
}
```

Aturan pemuatan (selaras F-06, F-13, NFR-SEC-003):

- Artefak ditolak jika kunci wajib hilang, `feature_names` bukan subset katalog `FEATURE_NAMES` kode saat ini (atau urutannya berbeda), atau `series_id` tidak cocok dengan pilihan pengguna. Pemeriksaan ini dilakukan `registry`/`service` sebelum `to_spec()`.
- Artefak model hasil training ditolak jika `train_price_min`/`train_price_max` bernilai `null`/`None`, tidak berpasangan, `≤ 0`, atau `min > max`. (`None` pada `ForecastSpec` hanya untuk spec tanpa informasi rentang, mis. baseline naive atau *dummy* uji; bukan untuk artefak model.)
- Versi pustaka berbeda dari `library_versions` → **peringatan** (OD-09 default).
- `.joblib` (berbasis pickle) hanya dimuat dari direktori `models/` milik proyek. Artefak tidak boleh masuk repositori publik (keputusan pemilik proyek 2026-12-11; OA-06).
- Verifikasi pasca-simpan: muat ulang di proses baru dan bandingkan prediksi 7 hari dengan model sebelum disimpan (harus identik, AC-F06.2).

---

## 12. Alur Pengembangan Model (Urutan Tetap)

| Langkah | Aktivitas | Keluaran | Gerbang |
|---|---|---|---|
| 0 | Konfirmasi Gerbang 1 (data-spec) lulus untuk seri; catat Gerbang 0 formal tetap `NOT VERIFIED` dengan pengecualian persetujuan pemilik proyek (OML-08, bukan kelulusan gerbang) dan larangan publikasi/distribusi tetap berlaku | `quality_report_<id>.json` dengan `gate_status = PASS` | **Stop jika Gerbang 1 FAIL** |
| 1 | Muat Lapisan 1 (`ffill` per celah, Bagian 4.3), bangun Lapisan 2 dengan `build_feature_frame`; catat baris dibuang dan label imputasi yang dikeluarkan | `features_<id>.csv`, log jumlah baris | — |
| 2 | **Verifikasi** (bukan penetapan ulang) ukuran dan tanggal split terhadap Bagian 7.2–7.3: `n_cal = 1.045`, 731 / 157 / 157, 151 origin, hash `MANIFEST.csv` tidak berubah | catatan verifikasi di `DECISIONS.md` | **Gerbang 2**: ukuran memenuhi minimum dan sama dengan nilai terkunci; jika data berubah, berhenti dan buat entri keputusan baru |
| 3 | Implementasikan `forecasting.py` dan `evaluate.py`; jalankan tes anti-leakage (Bagian 14) | tes lulus | **Gerbang 3**: seluruh tes leakage lulus sebelum model apa pun dievaluasi |
| 4 | Evaluasi naive dan seasonal naive pada validasi (rolling origin, rekursif) | tabel baseline validasi | — |
| 5 | Latih tiga algoritma dengan konfigurasi dasar `B0` dan hiperparameter awal pada split yang sama; evaluasi rekursif pada validasi | tabel perbandingan awal | — |
| 6 | Ablasi E1 → E2/E3 (Bagian 4.5), kunci `B*`; lalu tuning terbatas (Bagian 5.5) pada `B*`; CV kronologis untuk stabilitas/tie-break | `tuning_<id>.csv` | — |
| 7 | Terapkan kriteria Bagian 9.3; pilih model per seri | `model_selection_<id>.json` | — |
| 8 | **Kunci**: commit konfigurasi final dan catat di `DECISIONS.md` | berkas terkunci | **Gerbang 4**: kunci sebelum uji |
| 9 | Latih ulang pada latih+validasi dengan hiperparameter terkunci; evaluasi **sekali** pada uji akhir untuk semua kandidat | tabel metrik uji, grafik | — |
| 10 | Latih ulang sesuai kebijakan artefak (Bagian 7.5); simpan `.joblib` + metadata; verifikasi muat ulang | `models/model_<series_id>.joblib` | — |
| 11 | Susun laporan evaluasi dan keterbatasan (Bagian 15, 16) | `reports/evaluation_report.md` | — |

Jika waktu proyek tinggal dua minggu, urutan ini tidak diubah; yang dipangkas adalah ablasi E1–E3 dan bootstrap, bukan Gerbang 3, 4, dan evaluasi rekursif (CON-008).

---

## 13. Konfigurasi `ml_config.yaml` **[USULAN]**

Berkas ini belum dibuat (belum ada implementasi); isi berikut adalah kontrak yang harus dipakai saat dibuat pada fase implementasi.

```yaml
ml_spec_version: "0.2.3"
seed: 42
horizon: 7
strategy: recursive_one_step
target_mode_candidates: [level, diff_lag1]     # diff_lag1 hanya untuk RF/GB
features: [lag_1, lag_7, lag_14, lag_30, rolling_mean_7, rolling_mean_14,
           rolling_std_7, day_of_week, month]  # katalog penuh; subset per model via ablasi
max_lookback_days: 30
min_history_days: 30

missing:
  ffill_limit_days: 3              # per celah (celah > 3 hari tidak diisi sama sekali)
  nan_tolerance_in_window: 0
  exclude_imputed_targets: true    # label latih (juga dibaca oleh eval.exclude_imputed_targets)

split:
  train_end: "2026-01-30"
  val_end:   "2026-07-06"
  test_end:  "2026-12-10"
  test_frac: 0.15                  # dipakai hanya untuk verifikasi (Bagian 7.2)
  val_frac: 0.15
  min_test_days: 66                # = 60 origin + 6
  min_val_days: 36                 # = 30 origin + 6
  origin_step_days: 1

cv:
  folds: 4
  block_days: 60                   # 54 origin per lipatan

ablation:
  E1_adopt_if_mae_leq: 0.98        # relatif terhadap B0 (lebih baik > 2%)
  E2_E3_drop_if_mae_leq: 1.02      # relatif terhadap B1 (tidak lebih buruk > 2%)

eval:
  exclude_imputed_targets: true
  report_sensitivity_with_imputed: true
  mape_eps: 1.0
  bootstrap: {enabled: true, block_len: 10, n_boot: 2000, seed: 42}

selection:
  beats_naive_min_skill: 0.05
  worse_than_naive_max_skill: -0.05
  cv_folds: 4
  cv_min_win_rate: 0.75
  horizon_tolerance_vs_naive: 1.10
  tie_band_rel: 0.02
  tie_order: [LinearRegression, RandomForest, GradientBoosting]

models:
  random_forest:
    fixed: {n_estimators: 300, bootstrap: true, n_jobs: -1}
    grid: {max_depth: [6, 10, null], min_samples_leaf: [1, 3, 5], max_features: [1.0, 0.5]}
  gradient_boosting:
    fixed: {loss: squared_error, subsample: 0.8, min_samples_leaf: 5}
    grid: {n_estimators: [200, 400], learning_rate: [0.03, 0.1], max_depth: [2, 3, 4]}

forecast_guards:
  reject_nonpositive: true
  suspicious_daily_change_pct: 0.50

leakage_alarm:                     # heuristik pemicu investigasi, bukan bukti leakage dan bukan batas teoretis
  h1_skill_vs_naive_gt: 0.25
```

Semua ambang berada di sini (NFR-MNT-002) dan versi berkas ikut disimpan di metadata.

---

## 14. Pengujian Wajib

Uji otomatis (`pytest`) berikut harus lulus sebelum Langkah 4 (Gerbang 3) dan tetap dijalankan setiap perubahan kode (NFR-TST-002, NFR-MNT-004).

| ID | Uji | Cara |
|---|---|---|
| T01 | **Fitur tanpa leakage (nilai diketahui)** | Deret sintetis `y(d) = d` (hari ke-d). Pastikan `lag_1(t) = t−1`, `rolling_mean_7(t) = rata-rata(t−7…t−1)`, `rolling_std_7(t)` sesuai hitungan manual, dan tidak ada fitur yang memuat `y(t)` |
| T02 | **Uji perturbasi masa depan (properti)** | Ubah `y(d)` untuk semua `d ≥ t` dengan angka acak besar; fitur baris `t` harus **tidak berubah** (membuktikan `shift` benar) |
| T03 | **Masking evaluasi** | Untuk origin `T`, ubah semua aktual setelah `T` menjadi angka acak; `recursive_forecast(price.loc[:T], …)` harus identik. Fungsi evaluasi harus menghasilkan prediksi yang sama jika aktual masa depan diganti |
| T04 | **Kesetaraan latih–inferensi** | Fitur dari `build_feature_frame` pada riwayat lengkap = fitur baris-per-baris yang dibentuk lewat jalur inferensi (placeholder `NaN`) untuk riwayat yang sama |
| T05 | **Pemotongan lookback** | Hasil dengan riwayat dipotong `MAX_LOOKBACK + 15` hari = hasil tanpa pemotongan |
| T06 | **Rekursif dalam horizon yang didukung (1–7)** | Seluruhnya lewat kontrak publik `recursive_forecast(history, spec, horizon)` dengan `horizon ≤ 7`. (a) *Dummy* `lag_1 + 1` (`level`): keluaran `y(T)+1, +2, …, +7` (membuktikan langkah `h ≥ 2` memakai prediksi langkah sebelumnya sebagai `lag_1`). (b) *Dummy* `rolling_mean_7` pada riwayat sintetis `y(d) = d`: keluaran sama dengan hitungan manual independen yang mengganti satu nilai riwayat per langkah dengan prediksi sebelumnya (membuktikan jendela rolling langkah `h` memuat `h−1` prediksi). (c) *Dummy* konstanta `+1` pada `diff_lag1`: keluaran `y(T)+1, +2, …, +7`. (d) *Dummy* `lag_7`: untuk semua `h ≤ 7` nilai `lag_7` berasal dari **aktual** (`T+h−7 ≤ T`), sehingga keluaran tidak bergantung pada prediksi dan identik dengan `y(T+h−7)`. (e) `horizon = 1` menghasilkan satu nilai yang sama dengan elemen pertama pada `horizon = 7`. (f) `horizon = 0` dan `horizon = 8` ditolak dengan galat tanpa angka. Propagasi prediksi ke `lag_7` baru terjadi pada horizon ≥ 8 dan **tidak diuji** karena di luar kontrak publik |
| T07 | **Riwayat asli tidak berubah** | `history` sebelum dan sesudah pemanggilan identik (AC-F07.4) |
| T08 | **Naive = konstan** | Naive lewat modul rekursif menghasilkan tujuh nilai sama dengan `y(T)` |
| T09 | **Split kronologis** | Maksimum tanggal latih < minimum tanggal validasi < minimum tanggal uji; tidak ada tumpang tindih target |
| T10 | **Metrik** | MAE/RMSE/MAPE pada contoh kecil sama dengan hitungan manual; kasus `y ≤ eps` ditangani; metrik di Rupiah untuk `diff_lag1` |
| T11 | **Reproduksibilitas** | Pelatihan diulang dengan seed sama menghasilkan prediksi identik (AC-F04.3) |
| T12 | **Metadata artefak** | Artefak tanpa kunci wajib ditolak; `feature_names` tak cocok ditolak (AC-F06.4, AC-F13.5); artefak model dengan `train_price_min/max` `null`, tidak berpasangan, `≤ 0`, atau `min > max` ditolak; `ml_spec_version` tercatat `"0.2.3"` |
| T13 | **Muat ulang artefak** | Prediksi sebelum simpan = sesudah muat di proses baru (AC-F06.2) |
| T14 | **Kecukupan riwayat** | Riwayat < 30 hari atau memuat `NaN` di `T−29…T` ditolak tanpa angka (AC-F07.6) |
| T15 | **Pagar keluaran** | Model *dummy* yang mengeluarkan nilai ≤ 0 ditolak |
| T16 | **Anti-shuffle** | Pemindaian kode/uji: tidak ada `shuffle=True`, `train_test_split` acak, `KFold` acak, `oob_score`, atau `n_iter_no_change` pada jalur evaluasi |
| T17 | **Target imputasi dikecualikan** | Deret sintetis dengan tanggal berstatus `imputed_ffill`: (a) tanggal itu tidak ada di label latih namun nilainya tetap muncul sebagai `lag_*`/`rolling_*` baris lain; (b) pasangan `(T, h)` yang aktualnya imputasi tidak masuk metrik, `n_h` turun sesuai, dan pasangan lain pada origin yang sama tetap dihitung; (c) dengan flag sensitivitas, hasil dengan/tanpa pengecualian berbeda **hanya** bila ada target imputasi dalam blok |
| T18 | **Imputasi kausal per celah** | (a) celah 1–3 hari diisi dengan observasi terakhir sebelumnya; (b) celah ≥ 4 hari tetap `NaN` **seluruhnya** (bukan 3 sel pertama); (c) tidak ada pengisian setelah observasi terakhir; (d) mengubah nilai setelah suatu celah tidak mengubah nilai pengisinya; (e) pada data aktual Lapisan 1: tiga hari berstatus `imputed_ffill` (`2024-12-25`, `2024-12-26`, `2026-01-01`), sedangkan `2025-01-01` berstatus `source_missing` dan tidak diimputasi |
| T19 | **Kontrak `ForecastSpec`** | `recursive_forecast` menolak argumen `ModelBundle`/jalur berkas; `ForecastSpec` dengan `feature_names` bukan subset katalog, duplikat, atau `diff_lag1` tanpa `lag_1` ditolak; model dengan subset fitur (tanpa `month` dan/atau `day_of_week`) menerima kolom sesuai urutan `spec.feature_names`; `ModelBundle.to_spec()` memetakan seluruh field termasuk `train_price_min/max`; `train_price_min/max` tidak berpasangan (satu `None`) atau `min > max` atau `min ≤ 0` ditolak; pada `diff_lag1`, `out_of_train_range` dievaluasi terhadap harga rekonstruksi (*dummy* yang mengeluarkan `+Δ` kecil dari `lag_1` di dalam rentang **tidak** ditandai walau `Δ` berada di luar rentang `[min, max]`; *dummy* yang menghasilkan harga rekonstruksi di luar rentang ditandai) |
| T20 | **Batas split terkunci** | Pada data aktual: `train_end = 2026-01-30`, `val_end = 2026-07-06`, `test_end = 2026-12-10`; blok 731 / 157 / 157 hari; 151 origin validasi dan 151 uji; 712 baris label latih layak per seri. Perubahan ukuran data mewajibkan verifikasi ulang dan entri keputusan sebelum training |

---

## 15. Pelaporan Evaluasi

`reports/evaluation_report.md` harus memuat (AC-F05.3 s.d. AC-F05.7, NFR-VAL-004):

1. **Ringkasan data per seri**: sumber (Sumber A; Sumber B tidak dipakai sebagai model maupun *ground truth*), rentang, tanggal batas split, jumlah baris latih/validasi/uji, jumlah origin, rentang origin, jumlah hari imputasi dan label yang dikeluarkan, serta catatan bahwa Desember 2026 bersifat parsial (1–10 Des).
2. **Tabel metrik** per komoditas × model × horizon **H1–H7** (MAE, RMSE, MAPE, ME) beserta agregat `macro` dan `pooled`, dan `n` sampel per horizon.
3. **Perbandingan dengan naive**: skill vs naive per horizon dan macro; kategori "lebih baik/setara/lebih buruk" menurut Bagian 9.2; CI bootstrap bila tersedia.
4. **Grafik**: (a) aktual vs prediksi `h = 1` dan `h = 7` pada periode uji; (b) MAE per horizon untuk semua model; (c) contoh beberapa forecast 7 hari pada origin yang dipilih tanpa memilih yang tampak bagus (mis. kuartil MAE).
5. **Sensitivitas**: hasil dengan dan tanpa target imputasi (pada validasi/uji harus identik; Bagian 8.2 butir 4), serta hasil seluruh varian ablasi E1–E3 termasuk yang ditolak.
6. **Keputusan pemilihan**: tabel kriteria K1–K6 per kandidat dan alasan model terpilih.
7. **Keterbatasan** (Bagian 16) dan peringatan bahwa tidak ada klaim akurasi permanen.

Larangan pelaporan: klaim "akurat" berdasarkan grafik yang tampak mirip, skor data latih, atau satu angka agregat tanpa rincian horizon.

---

## 16. Keterbatasan yang Harus Dinyatakan

- Kesalahan terakumulasi pada hari-hari akhir horizon akibat strategi rekursif (CON-011); pada naive, galat Cabai tumbuh ≈ 4× dari `h = 1` ke `h = 7`.
- Model hanya belajar dari riwayat harga dan kalender sederhana; guncangan eksternal tidak dimodelkan (CON-012). Cabai Merah Keriting sangat siklis (CV `34,34%`; gelombang lonjakan Feb–Mar 2024, Sep–Okt 2025, Okt–Des 2026), dan pergeseran median 90 hari mencapai `+169%` — pembalikan rezim pada horizon 4–7 sulit dipelajari dari riwayat harga saja.
- Model pohon tidak mengekstrapolasi di luar rentang harga latih; pada tren naik/turun yang menembus rentang historis, estimasi dapat bias (lihat ME dan Bagian 3.2).
- Dengan data ~35,3 bulan dan blok latih ±2 siklus tahunan penuh, pola musiman bulanan hanya terlihat dua sampai tiga siklus dan tidak konsisten antartahun sehingga tidak dapat dipelajari andal (ASM-002).
- Origin evaluasi berautokorelasi dan jumlahnya terbatas (151 origin ≈ 22 minggu independen); metrik adalah estimasi dengan ketidakpastian yang tidak kecil. Blok uji adalah satu rentang waktu (Jul–Des 2026) dengan satu rezim harga; hasilnya belum tentu berlaku pada periode lain.
- Blok uji berakhir pada Desember 2026 yang parsial (10 hari), dan akhir blok uji bertepatan dengan fase tinggi Cabai (rata-rata `Rp 71.219/kg` pada 1–10 Des 2026).
- Imputasi `ffill` pada empat hari libur (0,37% hari) menyamarkan volatilitas dan menghasilkan satu periode tiga hari konstan; label imputasi dikeluarkan, tetapi nilainya tetap memengaruhi fitur baris sekitarnya.
- Perubahan jumlah pelapor/metodologi sumber dapat menimbulkan patahan yang bukan berasal dari pasar (data-spec Bagian 12). Lisensi formal dan sinkronisasi Kementan–Bapanas berstatus `NOT VERIFIED`; penggunaan dibatasi eksperimen akademik lokal dan **tidak boleh** diklaim sebagai data resmi Bapanas.
- Kinerja historis tidak menjamin kinerja mendatang (CON-013).

---

## 17. Keputusan Terbuka Khusus Pemodelan

Status per v0.2 (12 Desember 2026). Catatan lengkap ada di `data/DECISIONS.md`.

| ID | Keputusan | Status v0.2 | Nilai / usulan |
|---|---|---|---|
| OML-01 | Apakah `target_mode = diff_lag1` boleh menggantikan `level` untuk RF/GB | **Terbuka (eksperimen)** — aturan adopsi **FINAL**: `MAE_macro(E1) ≤ 0,98 × MAE_macro(B0)` pada validasi | Uji pada Langkah 6 |
| OML-02 | Perlakuan target imputasi dalam metrik dan label | **FINAL v0.2** | `exclude_imputed_targets = true` untuk label latih dan evaluasi; sensitivitas dilaporkan (harus identik pada validasi/uji) |
| OML-03 | Kebijakan artefak akhir: latih ulang pada semua data atau pada latih+validasi | **FINAL (2026-12-18; keputusan pemilik proyek)** | `refit_scope="train+val"`, `metrics_source="train+val"`; artefak menyimpan model refit yang dievaluasi di T6.1 |
| OML-04 | Perlakuan bila tidak ada model ML yang mengalahkan naive | **Terbuka** (bergantung hasil validasi) | Tampilkan model terbaik dengan peringatan `beats_naive = false`; catat di laporan |
| OML-05 | Mempertahankan fitur `month` | **Aturan keputusan FINAL**, hasil terbuka | E2: buang `month` bila `MAE_macro(E2) ≤ 1,02 × MAE_macro(B1)`; keputusan per seri × algoritma |
| OML-06 | Satu algoritma untuk semua komoditas atau dipilih per seri | **Dipertahankan dari v0.1 (usulan, selaras OD-08)** | Usulan: algoritma dipilih per seri pada validasi dan dilaporkan |
| OML-07 | Ambang keputusan 5%, 75%, 1,10, 2% (dan alarm leakage 25%) | **Dikunci pra-validasi** | Pakai nilai Bagian 9; ubah hanya sebelum Langkah 8 dengan catatan |
| OML-08 | Perluasan otorisasi terbatas pemilik proyek (11 Des 2026, `SIAP EDA DENGAN PEMBATASAN`) ke preprocessing, training, dan evaluasi model lokal | **DISETUJUI PEMILIK PROYEK (v0.2.1)** — persetujuan pengelolaan risiko, **bukan** kelulusan Gerbang 0 formal | Lingkup: eksperimen akademik lokal. Lisensi formal dan sinkronisasi Kementan–Bapanas tetap `NOT VERIFIED`; larangan publikasi/distribusi dataset, data terproses, dan artefak model tetap berlaku |
| OA-01 | Tanda tangan `recursive_forecast` memakai `ForecastSpec` (`architecture.md` §4.3) | **FINAL v0.2** — diterapkan pada Bagian 6.2 | Perilaku tidak berubah |

---

## 18. Ketertelusuran terhadap Dokumen Lain

| Bagian dokumen ini | Mendukung kebutuhan |
|---|---|
| 2–3 Formulasi dan target | project-overview §6.1, §6.4; FR-FOR-001–002; AC-F07.1 |
| 4 Feature engineering | FR-FEA-001–008; AC-F03.1–03.5; data-spec §4.3, §7.2; OD-06; EDA §2.1–2.2, §4.2–4.4 |
| 5 Algoritma dan hyperparameter | FR-MOD-001–007; AC-F04.1–04.5; CON-006 |
| 6 Recursive forecasting | FR-FOR-001–008; AC-F07.1–07.6; NFR-VAL-003; architecture §4.2–4.3 (DR-03, DR-04), OA-01 |
| 7 Split | FR-EVA-001–003, FR-EVA-010; AC-F05.1; data-spec §9.1; OD-07; EDA §2.2 |
| 8 Metrik | FR-EVA-005–007, FR-EVA-009; AC-F05.2–05.5, 05.7; OML-02; EDA §4.5 |
| 9 Baseline dan pemilihan | FR-MOD-004, FR-EVA-008; AC-F04.5, AC-F05.6; NFR-VAL-004–005 |
| 10 Anti-leakage | NFR-VAL-001–002; AC-F03.2; AC-F04.4 |
| 11 Artefak | FR-ART-001–007; AC-F06.1–06.5; data-spec §4.4 |
| 14 Pengujian | NFR-TST-001–003; NFR-MNT-004 |

---

## 19. Riwayat Revisi

| Versi | Tanggal | Perubahan |
|---|---|---|
| 0.1 | 2026-12-11 | Draf awal berdasarkan `project-overview.md`, `requirements.md`, dan `data-specification.md` v0.1; seluruh nilai bertanda [USULAN]/[EKSPERIMEN] menunggu validasi terhadap data aktual |
| 0.2 | 2026-12-12 | Finalisasi berdasarkan `eda-report.md` (data aktual ~35,3 bulan / 1.075 hari, bukan asumsi 365 hari). (1) Kebijakan data hilang `ffill(limit=3)` kausal per celah, `nan_tolerance_in_window = 0` dan `exclude_imputed_targets = true` untuk label latih **dan** evaluasi (Bagian 4.3, 8.2; OD-06, OML-02). (2) Katalog 9 fitur difinalkan dengan dasar EDA; kandidat tambahan ditunda (4.1). (3) Ablasi E1–E3 dipertahankan dengan protokol berurutan dan aturan adopsi numerik (4.5, 5.5). (4) Split dikunci: 731/157/157 hari, tanggal absolut, 151 origin per blok; lipatan CV 4 × 60 hari dikonkretkan (7). (5) `recursive_forecast` memakai `ForecastSpec` (6.2; OA-01), `feature_names` menjadi subset katalog per model, validasi kecocokan artefak dipindah ke `registry`/`service`. (6) Tolok ukur naive EDA (8.4), alarm leakage `MAE_1` diperketat dari 50% ke 25% (10.2), kontrol K14–K15. (7) Tes T17–T20 baru (14), `ml_config.yaml` diperluas (13), metadata artefak diperluas (11), keterbatasan EDA ditambahkan (16), status OML-01…08 dan OA-01 (17). (8) Gerbang 0 formal tetap `NOT VERIFIED`; OML-08 ditambahkan |
| 0.2.1 | 2026-12-12 | Revisi terarah; algoritma, fitur, tanggal split, hasil EDA, dan dataset **tidak berubah**. (1) **OML-08** dicatat sebagai persetujuan pemilik proyek untuk preprocessing, training, dan evaluasi lokal dalam lingkup eksperimen akademik; dibedakan tegas dari kelulusan Gerbang 0 formal (tetap `NOT VERIFIED`), larangan publikasi/distribusi tetap berlaku (Bagian 0 butir 2, 12 Langkah 0, 17). (2) Kontrak `ForecastSpec`/metadata/`to_spec()`: `train_target_min/max` → **`train_price_min/max`**, berisi rentang harga aktual (Rp) pada label latih termasuk untuk `diff_lag1`; `out_of_train_range` diperiksa terhadap harga rekonstruksi; invarian dan horizon 1–7 dipertegas (Bagian 6.2, 6.4, 11, T19). (3) **`MAE_macro`** didefinisikan sebagai rata-rata MAE H1–H7 untuk satu seri, satu model, satu blok, tanpa pencampuran antarkomoditas; arah bootstrap **`ΔMAE = MAE_model − MAE_naive`**, batas atas CI 95% < 0 = penurunan error (Bagian 8.1, 8.2 butir 3 dan 6, 9.2). (4) **T06** disesuaikan dengan horizon maksimum 7; pemeriksaan langkah ke-8 dihapus (Bagian 14). (5) **Alarm leakage 25%** dipertahankan sebagai heuristik pemicu investigasi; klaim bahwa ACF `delta_1d` membatasi peningkatan model dihapus; alarm bukan bukti leakage (Bagian 10.2, 13) |
| 0.2.1 (perbaikan konsistensi) | 2026-12-12 | Tanpa perubahan keputusan teknis. (1) Pembuka Bagian 0 butir 2 diselaraskan dengan OML-08: Gerbang 1 wajib `PASS`; Gerbang 0 formal boleh `NOT VERIFIED` hanya dengan persetujuan pemilik proyek, dan itu bukan berarti Gerbang 0 `PASS`. (2) `ml_spec_version` pada contoh metadata dan `ml_config.yaml` → `"0.2.1"`. (3) Contoh `train_price_min/max` memakai placeholder `null` berpasangan; artefak hasil training wajib berisi nilai aktual positif (Bagian 11, T12) |
| 0.2.2 | 2026-12-14 | Finalisasi OD-08: satu model/artifak terpisah per `series_id`. OML-06 tidak diubah dan tetap berstatus usulan. Selaraskan `ml_spec_version` metadata/config. Tidak ada model yang dilatih atau metrik yang dihitung |
| 0.2.3 | 2026-12-14 | T4.2: perbarui T20 dan proyeksi label latih dari 727 menjadi 712 per seri berdasarkan Lapisan 2 aktual; pertahankan tanggal OD-07 dan blok kalender 731/157/157. Tidak mengubah parameter model, tanggal batas, atau protokol evaluasi |
