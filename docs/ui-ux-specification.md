# UI/UX Specification — Food Price Prediction System

> **Status:** Draf spesifikasi v0.1 (belum divalidasi terhadap data aktual dan versi Gradio yang dipin)
> **Dokumen induk:** `project-overview.md`
> **Dokumen acuan:** `requirements.md`, `data-specification.md` (v0.1), `ml-specification.md` (v0.1), `architecture.md` (v0.1)
> **Tanggal penyusunan:** 11 Desember 2026
> **Fungsi dokumen:** Kontrak antarmuka untuk `app.py` dan `src/presentation.py`. Dokumen ini menetapkan apa yang dilihat dan dialami pengguna. Logika inferensi, validasi, dan pesan galat tetap berada di `service.py` dan `errors.py` sesuai `architecture.md`. Jika implementasi menyimpang, dokumen diperbarui dengan catatan di `data/DECISIONS.md`.

**Konvensi penanda**

| Penanda | Arti |
|---|---|
| **[WAJIB]** | Diturunkan langsung dari requirements/arsitektur; tidak boleh dilanggar |
| **[DIREKOMENDASIKAN]** | Keputusan desain UI yang belum ditetapkan dokumen lain; rasional diberikan; boleh diubah dengan catatan di `DECISIONS.md` |
| **[KEPUTUSAN TERBUKA]** | Bergantung pada hasil audit data atau keputusan yang belum final (lihat Bagian 12) |

ID: `UI-xx` (komponen), `UF-xx` (alur pengguna), `UX-AC-xx` (acceptance criteria UI/UX), `RD-xx` (keputusan desain yang direkomendasikan).

---

## Daftar Isi

1. Tujuan dan Prinsip Desain
2. Target Pengguna dan Kebutuhan Interaksi
3. Struktur Halaman dan Layout
4. Komponen UI
5. Alur Interaksi Pengguna
6. Penyajian Hasil Prediksi 7 Hari (Tabel dan Grafik)
7. Informasi Dataset, Model, dan Keterbatasan
8. Penanganan Kondisi Error dan Peringatan
9. Responsivitas dan Aksesibilitas
10. Konten, Bahasa, dan Format
11. Kriteria Penerimaan UI/UX
12. Keputusan Desain yang Direkomendasikan dan Keputusan Terbuka
13. Panduan Implementasi dan Ketertelusuran
14. Riwayat Revisi

---

## 1. Tujuan dan Prinsip Desain

### 1.1 Tujuan antarmuka

Antarmuka harus memungkinkan pengguna **memilih komoditas → menekan Prediksi → membaca estimasi harga 7 hari ke depan beserta konteks dan keterbatasannya**, tanpa pengetahuan Machine Learning (NFR-USA-001, NFR-USA-002). Antarmuka adalah satu halaman Gradio (`gr.Blocks`) yang tipis: seluruh logika berada di `service.py`; UI hanya menerima input dan merender `PredictionResponse` (arsitektur §8.1).

### 1.2 Prinsip desain

| ID | Prinsip | Konsekuensi konkret | Sumber |
|---|---|---|---|
| DP-01 | **Kejujuran di atas kesan akurat** | Peringatan "ini estimasi" selalu terlihat tanpa scroll; kata "akurat", "pasti", "dijamin" tidak dipakai; tidak ada pita keyakinan/interval | NFR-ACC-002, OOS-007 |
| DP-02 | **Satu tugas utama, satu tombol** | Pilih → Prediksi → Baca. Tidak ada tab, wizard, atau pengaturan lanjutan | NFR-USA-002 |
| DP-03 | **Angka dulu, konteks menyusul** | Urutan hasil: peringatan → ringkasan data terakhir → tabel & grafik → detail model/data | F-09 – F-12 |
| DP-04 | **Tidak menampilkan hasil yang tidak valid** | Saat gagal, tabel/grafik/ringkasan dikosongkan; tidak ada hasil lama tersisa | FR-ERR-006, FR-ERR-008 |
| DP-05 | **Setiap angka dapat ditelusuri** | Info model/data/metrik diambil dari metadata artefak, bukan teks tetap | AC-F12.4, NFR-ACC-001 |
| DP-06 | **Jangan hanya mengandalkan warna** | Status dibedakan oleh ikon, label teks, dan gaya garis, bukan warna saja | NFR-USA-006 |
| DP-07 | **Bahasa awam, pesan dapat ditindaklanjuti** | Pesan galat menyebut apa yang salah dan apa yang bisa dilakukan; tanpa istilah teknis | NFR-USA-005 |
| DP-08 | **Tidak ada fitur di luar dokumen proyek** | Tanpa login, riwayat pengguna, perbandingan komoditas, interval prediksi, rekomendasi beli/jual, notifikasi | OOS-001 – OOS-007 |
| DP-09 | **Ringkas** | Detail teknis disimpan di accordion; halaman utama tetap bersih | — |

### 1.3 Di luar lingkup UI

Autentikasi, akun, riwayat pengguna, penyimpanan preferensi, unggah data/model, pelatihan dari UI, perbandingan antarkomoditas, interval/kuantil prediksi, rekomendasi pembelian/penjualan, data real-time, mode gelap kustom, multi-bahasa. Semuanya tidak memiliki dasar dalam dokumen proyek (OOS-001 – OOS-007, NFR-USA-001).

---

## 2. Target Pengguna dan Kebutuhan Interaksi

### 2.1 Aktor yang dilayani UI

| Aktor | Peran pada UI | Kebutuhan utama |
|---|---|---|
| **A-01 Pengguna akhir** | Pengguna utama | Cepat melihat estimasi 7 hari dan memahami bahwa itu hanya estimasi |
| **A-03 Peninjau/Evaluator** | Pengguna sekunder | Menelusuri model, sumber data, periode, dan metrik langsung dari UI |

A-02 (pengembang) tidak dilayani lewat UI; ia memakai CLI dan laporan.

### 2.2 Profil dan konteks penggunaan

| Aspek | Asumsi (dari dokumen proyek) |
|---|---|
| Pengetahuan teknis | Tidak diasumsikan memahami Machine Learning, MAE, atau "recursive forecasting" (NFR-USA-001) |
| Bahasa | Indonesia |
| Perangkat | Laptop dan layar ponsel (NFR-USA-003) |
| Mode akses | Lokal/demonstrasi, satu pengguna interaktif, tanpa autentikasi (AP-09, OOS-006) |
| Tujuan | Eksplorasi dan demonstrasi; bukan dasar keputusan jual-beli (project-overview §2) |

### 2.3 Kebutuhan interaksi → solusi UI

| Kebutuhan (requirements) | Solusi UI | Komponen |
|---|---|---|
| UN-01 Memilih komoditas | Dropdown komoditas dari registry | UI-02 |
| UN-02 Memilih wilayah (bersyarat) | Dropdown hanya jika > 1 wilayah valid; selain itu info tetap | UI-03 / UI-04 |
| UN-03 Harga & tanggal observasi terakhir | Panel ringkasan | UI-08 |
| UN-04 Tabel 7 hari | Tabel statis | UI-09 |
| UN-05 Grafik riwayat + prediksi | Grafik Matplotlib | UI-10 |
| UN-06 Model, sumber, tanggal data | Accordion informasi | UI-11 |
| UN-07 Peringatan estimasi | Banner di atas hasil | UI-07 |
| UN-08 Pesan jelas saat gagal | Banner galat + pengosongan hasil | UI-07, Bagian 8 |
| UN-09 Tingkat kesalahan historis | Accordion metrik per horizon (SEBAIKNYA) | UI-12 |

---

## 3. Struktur Halaman dan Layout

### 3.1 Struktur: satu halaman, satu kolom utama

Tidak ada tab atau halaman lain. Urutan vertikal **[WAJIB]**:

```text
1. Header           (judul, subjudul, cara pakai satu baris)
2. Panel Input      (komoditas, wilayah/info wilayah, tombol Prediksi)
3. Panel Hasil
   3a. Banner       (peringatan estimasi + peringatan/galat lain)   ← selalu paling atas
   3b. Ringkasan    (komoditas, wilayah, tingkat harga, tanggal & harga terakhir)
   3c. Tabel 7 hari  +  Grafik
4. Accordion        (Informasi model dan data · Metrik evaluasi · Keterbatasan)
5. Footer           (atribusi sumber, status proyek)
```

### 3.2 Wireframe desktop (lebar ≥ 1024 px)

```text
┌──────────────────────────────────────────────────────────────────────────┐
│ Prediksi Harga Pangan                                                    │
│ Estimasi harga 7 hari ke depan berbasis Machine Learning (proyek         │
│ eksperimen). Pilih komoditas → tekan Prediksi → baca hasil.              │
├──────────────────────────────────────────────────────────────────────────┤
│ [Komoditas ▾            ]  [Wilayah ▾ / "Wilayah: Nasional"]  [Prediksi] │
├──────────────────────────────────────────────────────────────────────────┤
│ ℹ Ini ESTIMASI model, bukan harga aktual/resmi dan bukan jaminan …      │
│ ⚠ (peringatan lain, jika ada)                                           │
├──────────────────────────────────────────────────────────────────────────┤
│ Beras medium · Nasional · Harga eceran                                   │
│ Data terakhir: 10 Des 2026 — Rp 14.250/kg                                │
├───────────────────────────────┬──────────────────────────────────────────┤
│ Estimasi 7 hari ke depan      │  [ Grafik: aktual (garis solid) +        │
│ Hari | Tanggal | Estimasi |Sat│    estimasi (garis putus-putus) ]        │
│  1   | 11 Des… | Rp 14.300|…  │                                          │
│  …   (7 baris)               │  Keterangan teks grafik                  │
├───────────────────────────────┴──────────────────────────────────────────┤
│ ▸ Informasi model dan data  (terbuka)                                    │
│ ▸ Metrik evaluasi per horizon (tertutup)                                 │
│ ▸ Keterbatasan prediksi (tertutup)                                       │
├──────────────────────────────────────────────────────────────────────────┤
│ Data: Badan Pangan Nasional (Bapanas) · Proyek eksperimen                │
└──────────────────────────────────────────────────────────────────────────┘
```

### 3.3 Wireframe ponsel (lebar ≈ 360 px)

Satu kolom; urutan DOM sama dengan desktop. Tabel di atas grafik.

```text
┌────────────────────────┐
│ Prediksi Harga Pangan  │
│ (subjudul)             │
│ [Komoditas ▾         ] │
│ [Wilayah ▾ / info    ] │
│ [      Prediksi      ] │
│ ℹ Ini ESTIMASI …       │
│ ⚠ (jika ada)           │
│ Ringkasan              │
│ Tabel 7 hari           │
│ Grafik                 │
│ ▸ Info model dan data  │
│ ▸ Metrik evaluasi      │
│ ▸ Keterbatasan         │
│ Footer                 │
└────────────────────────┘
```

### 3.4 Aturan layout

| Aturan | Spesifikasi |
|---|---|
| Kerangka | `gr.Blocks`; Input dalam `gr.Row` dengan kolom `min_width` sehingga otomatis menumpuk di layar sempit |
| Tabel + grafik | **[DIREKOMENDASIKAN] RD-03:** `gr.Row` dengan dua `gr.Column`: tabel (`scale=2`, `min_width≈320`) dan grafik (`scale=3`, `min_width≈420`). Di layar sempit menumpuk: tabel dulu, grafik berikutnya |
| Lebar konten | Maks. ±1100 px di tengah pada layar lebar agar baris teks tetap terbaca |
| Kepadatan | Satu aksi utama (tombol Prediksi); tombol sekunder tidak ada |
| Urutan baca = urutan fokus | Urutan DOM/tab: komoditas → wilayah → Prediksi → banner → ringkasan → tabel → grafik → accordion |
| Posisi banner | **[WAJIB]** Di dalam panel hasil, di atas ringkasan, sehingga terlihat tanpa scroll bersama hasil pertama (AC-F12.2) |

### 3.5 Keadaan layar (state)

| State | Tampilan |
|---|---|
| **Awal (belum prediksi)** | Banner berisi petunjuk satu baris: "Pilih komoditas lalu tekan **Prediksi**." Komponen hasil kosong. Accordion Keterbatasan tetap dapat dibuka |
| **Memproses** | Indikator pemuatan bawaan Gradio pada komponen keluaran; tombol Prediksi memakai `trigger_mode="once"` agar tidak terkirim ganda **[DIREKOMENDASIKAN]** |
| **Sukses** | Banner (estimasi + peringatan jika ada), ringkasan, tabel, grafik, informasi |
| **Sukses dengan peringatan** | Seperti sukses; banner memuat peringatan tambahan (Bagian 8.3) |
| **Gagal (BLOCK)** | Banner galat; ringkasan, tabel, grafik, info, dan metrik dikosongkan (Bagian 8.2) |
| **Aplikasi tanpa model valid** | Banner "Tidak ada model yang tersedia"; tombol Prediksi nonaktif; aplikasi tidak crash (arsitektur §8.2) |
| **Pilihan diubah setelah ada hasil** | **[DIREKOMENDASIKAN] RD-02:** area hasil dikosongkan kembali ke state awal agar hasil yang tampil tidak pernah bertentangan dengan pilihan di dropdown |

---

## 4. Komponen UI

Nama komponen Gradio mengikuti arsitektur §8.3. Parameter spesifik Gradio (mis. `show_copy_button`, `trigger_mode`, `show_row_numbers`) **harus diverifikasi terhadap versi Gradio yang dipin di `requirements.txt`**; jika tidak tersedia, gunakan perilaku setara dan catat di `DECISIONS.md`.

### 4.1 Daftar komponen

| ID | Komponen | Gradio | Peran | Input | Output / sumber |
|---|---|---|---|---|---|
| UI-01 | Header | `gr.Markdown` (statis) | Judul, subjudul, cara pakai | — | Teks statis |
| UI-02 | Pilihan komoditas | `gr.Dropdown` | Memilih komoditas | Pilihan pengguna | Opsi dari `registry.commodities()` |
| UI-03 | Pilihan wilayah | `gr.Dropdown` | Memilih wilayah | Pilihan pengguna | Opsi dari `registry.regions(commodity)`; **tampil hanya jika > 1 wilayah valid** |
| UI-04 | Info wilayah tetap | `gr.Markdown` | Menampilkan wilayah ketika hanya ada satu | — | Nama wilayah dari registry |
| UI-05 | Tombol prediksi | `gr.Button` (primary) | Memicu `on_predict` | Klik | Memanggil `service.predict` |
| UI-06 | (dicadangkan) | — | — | — | — |
| UI-07 | Banner | `gr.Markdown` | Peringatan estimasi, peringatan lain, galat | — | `PredictionResponse.banner` / `ErrorInfo` |
| UI-08 | Ringkasan data terakhir | `gr.Markdown` | Konteks titik awal prediksi | — | Riwayat (`history`) + metadata |
| UI-09 | Tabel estimasi 7 hari | `gr.Dataframe` (`interactive=False`) | Angka per tanggal | — | `ForecastResult` |
| UI-10 | Grafik | `gr.Plot` | Tren aktual + estimasi | — | Matplotlib `Figure` |
| UI-11 | Informasi model dan data | `gr.Accordion` + `gr.Markdown` | Ketertelusuran | — | `bundle.metadata` |
| UI-12 | Metrik evaluasi per horizon | `gr.Accordion` + `gr.Markdown` | Tingkat kesalahan historis (SEBAIKNYA) | — | `metadata.metrics_test`, `baseline_naive_metrics` |
| UI-13 | Keterbatasan prediksi | `gr.Accordion` + `gr.Markdown` (statis) | Pengungkapan keterbatasan | — | Teks tetap + bagian kondisional dari metadata |
| UI-14 | Footer | `gr.Markdown` (statis) | Atribusi sumber data | — | `app_config.attribution.source_text` |

### 4.2 Spesifikasi per komponen

**UI-02 Komoditas** [WAJIB]
- Label: "Komoditas". `info`: "Pilih komoditas yang ingin diprediksi."
- Opsi hanya komoditas dengan artefak valid (AC-F08.1). Nama tampilan berasal dari registry/metadata, bukan ditulis tetap. Nama harus sesuai nomenklatur sumber (mis. varian cabai yang dipilih pada audit data; lihat OD-04/data-spec §3.1).
- `allow_custom_value=False`, tidak dapat dikosongkan oleh pengguna tanpa tindakan sengaja.
- Nilai awal: **[DIREKOMENDASIKAN] RD-01** komoditas pertama dalam daftar agar pengguna baru dapat langsung menekan Prediksi. Handler tetap memvalidasi nilai kosong/tak dikenal (AC-F08.4, AC-F08.5).
- Perubahan nilai: memperbarui UI-03/UI-04 dan mengosongkan area hasil (RD-02).

**UI-03 / UI-04 Wilayah** [WAJIB]
- Jika tepat satu wilayah valid untuk komoditas terpilih: tampilkan UI-04 sebagai teks tetap ("Wilayah: **Nasional**") dan sembunyikan UI-03 (AC-F08.2). Tidak boleh ada dropdown dengan satu opsi.
- Jika > 1 wilayah valid: tampilkan UI-03, label "Wilayah", opsi hanya wilayah yang memiliki data dan model tervalidasi untuk komoditas tersebut (AC-F08.3).
- Status awal (satu wilayah vs banyak) ditentukan dari registry; saat ini bergantung pada OD-02 **[KEPUTUSAN TERBUKA]**.

**UI-05 Tombol Prediksi** [WAJIB]
- Label: "Prediksi". Gaya `primary`, lebar penuh di ponsel, tinggi sentuh ≥ 44 px.
- Event: `click(on_predict, inputs=[komoditas, wilayah], outputs=[banner, ringkasan, tabel, grafik, info, metrik])`. Tidak ada prediksi otomatis saat halaman dimuat atau dropdown berubah (FR-APP-003).
- Nonaktif bila registry kosong.

**UI-07 Banner** [WAJIB]
- Selalu komponen pertama pada panel hasil. Isi disusun `presentation.render_banner` dari `PredictionResponse` atau `ErrorInfo`. Aturan isi pada Bagian 8.
- Gaya callout dibedakan oleh **ikon + label teks + garis tepi**, bukan warna saja. Implementasi: `gr.Markdown` berisi `<div class="fp-callout fp-info|fp-warn|fp-error">` dengan CSS kustom ringkas. Kelayakan HTML dalam Markdown diverifikasi pada versi Gradio yang dipin.

**UI-08 Ringkasan** [WAJIB] (AC-F09.1 – F09.3)

| Baris | Isi | Sumber |
|---|---|---|
| Judul | `{Komoditas} · {Wilayah} · {Tingkat harga}` mis. "Beras medium · Nasional · Harga eceran" | metadata |
| Data terakhir | `{DD MMM YYYY}` | baris terakhir valid Lapisan 1 (`T`) |
| Harga terakhir | `Rp 14.250/kg` | `y(T)` |
| Usia data | "(N hari yang lalu)" | `today − T` (zona `Asia/Jakarta`) |

**UI-09 Tabel** dan **UI-10 Grafik**: Bagian 6. **UI-11 – UI-13**: Bagian 7.

### 4.3 Kontrak input–output handler

```text
on_predict(commodity: str | None, region: str | None) -> 6-tuple
  keluaran selalu 6 elemen, urutan tetap:
  (banner_md, summary_md, table_df, figure, info_md, metrics_md)
  sukses : semua terisi
  gagal  : banner = galat; lima lainnya kosong (None / DataFrame kosong / "")
```

**[WAJIB]** Jumlah dan urutan keluaran identik pada sukses dan gagal (arsitektur §8.4). Handler tidak melempar eksepsi ke Gradio. Tidak memakai `gr.State` untuk menyimpan hasil.

---

## 5. Alur Interaksi Pengguna

### 5.1 UF-01 Alur utama (jalur bahagia)

```text
Buka aplikasi
  → (startup: registry terisi; dropdown menampilkan komoditas valid)
Pilih komoditas                      [wilayah muncul/berubah bila perlu]
  → Tekan "Prediksi"
  → (indikator memproses)
  → Panel hasil muncul: banner estimasi → ringkasan → tabel + grafik
  → (opsional) buka accordion: informasi model/data, metrik, keterbatasan
  → (opsional) ganti komoditas → hasil dikosongkan → ulangi
```

Kriteria waktu: setelah artefak termuat, hasil muncul ≤ 5 detik (NFR-PERF-001).

### 5.2 UF-02 Pemilihan wilayah (hanya jika > 1 wilayah valid)

```text
Pilih komoditas → daftar wilayah diperbarui sesuai komoditas
  → pilih wilayah → Prediksi
```

Jika wilayah yang dipilih sebelumnya tidak tersedia untuk komoditas baru, pilihan wilayah di-reset ke nilai pertama yang valid.

### 5.3 UF-03 Hasil dengan peringatan

```text
Prediksi → hasil tampil + banner memuat peringatan tambahan
  (data usang 8–30 hari / model tidak terbukti mengalahkan baseline /
   lonjakan harian pada estimasi / estimasi di luar rentang latih)
  → pengguna membaca peringatan di atas hasil; hasil tetap ditampilkan
```

### 5.4 UF-04 Prediksi ditolak (error)

```text
Prediksi → service menolak (mis. data > 30 hari, riwayat < 30 hari, artefak tak cocok)
  → banner galat: apa yang salah + apa yang bisa dilakukan
  → ringkasan, tabel, grafik, info, metrik dikosongkan
  → pengguna mengubah pilihan atau menghubungi pengelola; aplikasi tetap berjalan
```

### 5.5 UF-05 Pengosongan setelah galat

```text
Sukses (hasil A tampil) → pilihan diubah → hasil dikosongkan (RD-02)
  → Prediksi → gagal → hanya banner galat tampil (tidak ada sisa hasil A)
```

### 5.6 UF-06 Startup tanpa model valid / data tidak ada

```text
Buka aplikasi → registry kosong atau berkas riwayat tidak ada
  → banner informatif menggantikan petunjuk awal; dropdown kosong; tombol nonaktif
```

### 5.7 UF-07 Pemanggilan tidak sah (API Gradio)

Nilai komoditas/wilayah di luar registry dikirim langsung ke handler → `E-SEL-002` ditampilkan sebagai banner; tidak ada prediksi (AC-F08.4).

---

## 6. Penyajian Hasil Prediksi 7 Hari

### 6.1 Prinsip

Tabel dan grafik harus **konsisten** (nilai identik, AC-F11.3), selalu berlabel "estimasi", dan keduanya hanya muncul bila prediksi valid. Tidak ada interval kepercayaan, panah naik/turun bernada saran, atau teks yang menyiratkan rekomendasi.

### 6.2 Tabel estimasi (UI-09) **[WAJIB]**

| Kolom | Isi | Format | Contoh |
|---|---|---|---|
| `Hari ke-` | h = 1…7 | bilangan bulat | `1` |
| `Tanggal` | `T + h` | `DD MMM YYYY`, bulan Indonesia | `11 Des 2026` |
| `Estimasi harga` | `ŷ(T+h)` dibulatkan ke rupiah | `Rp 14.300` (titik ribuan, tanpa desimal) | `Rp 14.300` |
| `Satuan` | `unit` seri | `Rp/kg` | `Rp/kg` |

Aturan:
- Tepat 7 baris, tanggal berurutan harian tanpa celah, dimulai `T + 1` (AC-F10.1, AC-F10.2).
- Judul/label tabel: "Estimasi harga 7 hari ke depan". Header kolom harga memuat kata "Estimasi" (AC-F10.3). Keterangan di bawah tabel: "Nilai di atas adalah estimasi model, bukan harga aktual."
- `interactive=False`; teks dapat disalin (AC-F10.4). Pengunduhan CSV **tidak disediakan** pada v0.1 (hanya BOLEH di requirements; tidak ada kebutuhan lain yang mendasarinya).
- Tidak ada kolom tambahan (mis. selisih persen) karena tidak ada dasar di requirements.
- Jika ada estimasi bertanda `suspicious_jump`, baris tetap ditampilkan apa adanya (nilai tidak diubah/dipotong, ml-spec §6.4); peringatan disebutkan di banner dengan nomor hari.

### 6.3 Grafik (UI-10) **[WAJIB]** kecuali dinyatakan lain

| Aspek | Spesifikasi |
|---|---|
| Pustaka | Matplotlib **OO API** (`matplotlib.figure.Figure`), backend `Agg`; tidak memakai `pyplot` global (AC-F11.4, arsitektur §8.6) |
| Ukuran | `figsize ≈ (9, 4.6)`; Gradio menskalakan lebar. Ukuran font ≥ 11 pt agar terbaca di ponsel |
| Latar | Putih eksplisit (`facecolor="white"`) agar terbaca pada mode terang maupun gelap Gradio **[DIREKOMENDASIKAN] RD-08** |
| Jendela riwayat | `ui.plot_history_days` (default 90 hari terakhir sampai `T`) dari `app_config.yaml` |
| Seri aktual | Garis **solid**, warna biru tua, tanpa penanda, lebar ±2 |
| Seri estimasi | Garis **putus-putus** + penanda lingkaran, warna oranye tua; dimulai dari titik aktual `T` (segmen penghubung) lalu `T+1…T+7`. Perbedaan dibaca dari gaya garis dan penanda, bukan hanya warna (NFR-USA-006) |
| Pemisah | Garis vertikal tipis pada `T` berlabel "Data terakhir"; area estimasi dapat diberi arsiran sangat tipis berlabel "Estimasi" |
| Celah data | Hari tanpa nilai ditampilkan sebagai **putus pada garis**, tidak diinterpolasi (konsisten dengan larangan interpolasi) |
| Judul | `{Komoditas} — {Wilayah}: harga aktual dan estimasi 7 hari` |
| Sumbu X | Label "Tanggal"; tick maks. ±6; format `DD MMM` bulan Indonesia (formatter kustom, tidak bergantung locale OS) |
| Sumbu Y | Label `Harga (Rp/kg)` sesuai satuan; tick dengan titik ribuan; batas otomatis dengan padding ±5%; sumbu tidak dipaksa mulai dari nol **[DIREKOMENDASIKAN]** agar variasi harga terbaca |
| Legenda | "Harga aktual" dan "Estimasi model"; diletakkan tidak menutupi garis (mis. `loc="best"` atau di atas plot) |
| Konsistensi | Nilai plot = nilai tabel (dibulatkan sama) |
| Tidak ada | Pita ketidakpastian, anotasi nilai per titik, tooltip interaktif (gambar statis), proyeksi lebih dari 7 hari |
| Alternatif teks | Keterangan di bawah grafik: "Grafik menampilkan harga aktual {tgl awal} s.d. {tgl T} dan estimasi {T+1} s.d. {T+7}. Nilai lengkap ada pada tabel." (aksesibilitas, Bagian 9.3) |
| Pembersihan | `Figure` tidak didaftarkan ke `pyplot`; bila `pyplot` dipakai, `plt.close(fig)` di blok `finally` |

### 6.4 Banner peringatan estimasi (bagian dari hasil) **[WAJIB]**

Teks tetap pada setiap hasil sukses (diletakkan di UI-07):

> ℹ **Ini estimasi, bukan harga aktual.** Angka berikut dihasilkan model Machine Learning dari pola harga yang lalu. Bukan harga resmi dan bukan jaminan harga mendatang. Kesalahan dapat membesar pada hari-hari akhir karena prediksi dilakukan berantai.

Memenuhi AC-F12.2 dan AC-F12.3. Teks tidak boleh diringkas hingga menghilangkan tiga unsur: bukan harga aktual/resmi, bukan jaminan, galat membesar di akhir horizon.

---

## 7. Informasi Dataset, Model, dan Keterbatasan

Seluruh nilai dinamis pada UI-11 dan UI-12 **bersumber dari metadata artefak** (AC-F12.4). Jika kunci metadata hilang, artefak sudah ditolak sebelum UI merender (AC-F06.4); UI tidak boleh mengisi nilai pengganti.

### 7.1 UI-11 Accordion "Informasi model dan data" — **terbuka secara default** **[WAJIB]**

Satu `gr.Markdown` dengan dua subbagian.

**Model**

| Item | Sumber metadata | Contoh |
|---|---|---|
| Algoritma | `algorithm` | Random Forest Regressor |
| Versi model | `model_version` | v0.1.0 |
| Tanggal pelatihan | `trained_at` | 11 Des 2026 |
| Strategi prediksi | `strategy`, `horizon` | Prediksi satu hari ke depan yang diulang berantai selama 7 hari |
| Data latih sampai | `data_end` | 10 Des 2026 |
| Pembanding sederhana | `beats_naive` | "Pada pengujian, model ini lebih baik daripada tebakan sederhana (harga besok = harga terakhir)." / "…**tidak terbukti** lebih baik…" |
| Versi pustaka | `library_versions` | Ditampilkan kecil; bila berbeda dari lingkungan: catatan peringatan `W-LIB-VERSION` |

**Data**

| Item | Sumber metadata | Contoh |
|---|---|---|
| Sumber | `source_name` + `attribution.source_text` | Badan Pangan Nasional (Bapanas), Panel Harga Pangan |
| Tanggal pengambilan data | `source_retrieved_at` | 10 Des 2026 |
| Periode data | `data_start` – `data_end` | 01 Jan 2025 – 10 Des 2026 |
| Komoditas / wilayah / tingkat harga | `commodity_id`, `region_id`, `price_level` (nama tampilan) | Beras medium / Nasional / Harga eceran |
| Satuan | `unit` | Rp/kg |
| Jumlah hari dengan data asli | `n_observed` | … |
| Hari tanpa data | `pct_missing` | …% |
| Hari yang diisi | `n_imputed`, `imputation_rule` | "N hari diisi dengan harga hari sebelumnya (maks. 3 hari berturut-turut)" — baris hanya tampil jika `n_imputed > 0` |

Nilai tanggal memakai format `DD MMM YYYY`; angka persen memakai koma desimal (`3,2%`).

### 7.2 UI-12 Accordion "Metrik evaluasi per horizon" — **tertutup secara default** [SEBAIKNYA] (F-15)

Satu `gr.Markdown` berisi catatan, tabel, dan peringatan:

```text
Hasil pengujian pada data historis (periode uji: {origin_start} – {origin_end},
{n_origins} titik awal prediksi). Bukan jaminan kinerja mendatang.

| Hari ke- | Kesalahan rata-rata model (MAE) | Kesalahan relatif (MAPE) | MAE tebakan sederhana |
|---|---|---|---|
| 1 | Rp … | …% | Rp … |
| … (sampai 7)
| Rata-rata | Rp … | …% | Rp … |

Keterangan: MAE = rata-rata selisih absolut estimasi dan harga aktual (dalam rupiah).
MAPE = selisih relatif dalam persen. Semakin kecil semakin baik.
Tebakan sederhana = harga hari berikutnya dianggap sama dengan harga terakhir.
```

- Sumber: `metrics_test` (per horizon + `macro`) dan `baseline_naive_metrics`.
- Jika `metrics_source` menunjukkan model aplikasi dilatih ulang pada data lebih banyak daripada model yang diuji (`refit_scope = "all"`), tambahkan satu baris: "Metrik berasal dari model yang diuji pada periode di atas; model aplikasi dilatih ulang dengan data lebih baru." (kejujuran metadata, ml-spec §7.5).
- Kolom "MAE tebakan sederhana" membuat pengguna dan peninjau dapat menilai nilai tambah model (RN-03). Kolom ini **[DIREKOMENDASIKAN] RD-06**; jika tidak ingin ditampilkan, kolom boleh dihapus tanpa memengaruhi komponen lain.
- RMSE dan ME tidak ditampilkan di UI (tersedia di laporan evaluasi) agar tidak membebani pengguna awam.

### 7.3 UI-13 Accordion "Keterbatasan prediksi" — **tertutup secara default** [WAJIB]

Judul accordion: "Keterbatasan prediksi (baca sebelum memakai hasil)". Isi (teks tetap, kecuali butir bersyarat):

1. Hasil adalah estimasi model; bukan harga resmi, bukan jaminan harga mendatang.
2. Kesalahan dapat membesar pada hari-hari akhir karena setiap hari diprediksi dari hasil prediksi hari sebelumnya.
3. Model hanya belajar dari pola harga masa lalu dan kalender sederhana (hari dan bulan). Cuaca ekstrem, gagal panen, kebijakan, hari raya, dan kejadian tak terduga tidak diperhitungkan.
4. Kinerja dapat menurun jika pola harga berubah. Hasil pengujian lalu tidak menjamin kinerja mendatang.
5. Harga bersumber dari laporan/agregasi instansi sumber, bukan transaksi di setiap pasar. Hasil untuk satu wilayah tidak berlaku untuk wilayah lain.
6. Data tidak diperbarui otomatis; kemutakhiran bergantung pada tanggal data terakhir yang tersedia.
7. *(bersyarat: hanya jika `n_imputed > 0`)* Hari tanpa laporan diisi dengan harga sebelumnya sehingga dapat menyamarkan fluktuasi.
8. Aplikasi ini tidak memberikan saran membeli, menjual, atau intervensi pasar.

Butir 1–6 dan 8 mengacu CON-010 – CON-013, NFR-ACC-002/003, OOS-003.

### 7.4 Footer (UI-14)

"Data: {attribution.source_text}. Proyek eksperimen penerapan Machine Learning; hasil bukan harga resmi." Satu baris, ukuran kecil namun tetap kontras memadai.

---

## 8. Penanganan Kondisi Error dan Peringatan

Kode, tingkat keparahan, dan teks sumber berasal dari `errors.py` dan arsitektur §10.3; dokumen ini menetapkan **cara penyajiannya**. UI tidak membuat teks galat sendiri dan tidak membedakan kasus dengan string ad hoc.

### 8.1 Tingkat tampilan

| Tingkat | Ikon + label | Perilaku hasil | Gaya |
|---|---|---|---|
| `INFO` | ℹ "Info" | Hasil ditampilkan | `fp-info` (netral) |
| `WARN` | ⚠ "Peringatan" | Hasil **tetap** ditampilkan | `fp-warn` (kuning/amber) |
| `BLOCK` | ⛔ "Tidak dapat memprediksi" | Hasil **dikosongkan** | `fp-error` (merah) |

Label teks selalu hadir; warna hanya pendukung (DP-06).

### 8.2 Struktur pesan galat (BLOCK) **[WAJIB]**

```text
⛔ **{Judul singkat}**
{Apa yang terjadi, 1 kalimat, bahasa non-teknis.}
**Yang dapat dilakukan:** {tindakan konkret.}
(Kode referensi: {incident_id}  ← hanya untuk E-UNEXPECTED)
```

Aturan:
- Tidak memuat jalur berkas, nama kelas/modul, atau *stack trace* (FR-ERR-007, TA-08).
- Saat BLOCK terjadi, `on_predict` mengembalikan `cleared_outputs(banner=…)`: ringkasan, tabel, grafik, info, dan metrik kosong (AC-F13.8).
- Teks peringatan "ini estimasi" tidak ditampilkan pada galat (tidak ada angka yang diestimasi).

### 8.3 Peta kondisi → tampilan

Teks lengkap dan kode ada di arsitektur §10.3. Ringkasan penyajian:

| Kondisi (kode) | Tingkat | Tampilan di UI | Hasil |
|---|---|---|---|
| Belum memilih (E-SEL-001) | BLOCK | Banner: "Pilih komoditas terlebih dahulu, lalu tekan Prediksi." | Dikosongkan |
| Pilihan tak dikenal (E-SEL-002) | BLOCK | Banner: pilihan tidak dikenali, pilih dari daftar | Dikosongkan |
| Data tidak ditemukan (E-DATA-001) | BLOCK | Banner spesifik "data harga tidak ditemukan" + hubungi pengelola | Dikosongkan |
| Data < 30 hari (E-DATA-002) | BLOCK | Banner menyebut jumlah tersedia dan minimum (30 hari) | Dikosongkan |
| Data > 30 hari lalu (E-DATA-003) | BLOCK | Banner menyebut tanggal data terakhir; data perlu diperbarui | Dikosongkan |
| Celah/`NaN` di jendela fitur (E-DATA-004) | BLOCK | Banner menyebut rentang tanggal yang kosong | Dikosongkan |
| Model hilang / rusak / metadata tak lengkap / tak cocok (E-ART-001 – 005) | BLOCK | Banner pesan ramah; detail hanya di log | Dikosongkan |
| Estimasi ≤ 0 (E-FOR-001) | BLOCK | Banner: hasil tidak masuk akal sehingga tidak ditampilkan | Dikosongkan |
| Galat tak terduga (E-UNEXPECTED) | BLOCK | Banner umum + kode referensi | Dikosongkan |
| Data 8–30 hari lalu (W-STALE) | WARN | Banner peringatan menonjol dengan tanggal dan jumlah hari | **Ditampilkan** |
| Model tidak terbukti mengalahkan tebakan sederhana (W-NOT-BEAT-NAIVE) | WARN | Banner peringatan + juga baris di UI-11 | Ditampilkan |
| Lonjakan harian estimasi > 50% (W-JUMP) | WARN | Banner menyebut hari ke-h | Ditampilkan |
| Estimasi di luar rentang latih (W-OUT-OF-RANGE) | WARN | Banner peringatan | Ditampilkan |
| Model dilatih sebelum data terbaru (W-MODEL-OLDER-THAN-DATA) | INFO | Baris di UI-11 (bukan banner) | Ditampilkan |
| Versi pustaka beda (W-LIB-VERSION) | INFO | Catatan kecil di UI-11 | Ditampilkan |

### 8.4 Urutan dalam banner (sukses dengan peringatan)

1. ℹ Peringatan estimasi (selalu, Bagian 6.4)
2. ⚠ W-STALE
3. ⚠ W-NOT-BEAT-NAIVE
4. ⚠ W-JUMP
5. ⚠ W-OUT-OF-RANGE

Maksimal empat butir peringatan tambahan; masing-masing satu atau dua kalimat. Peringatan estimasi tidak boleh terdorong keluar layar pertama oleh peringatan lain (AC-F12.2); bila banner menjadi panjang, susunan di atas dipertahankan dan butir 2–5 ringkas.

### 8.5 Kegagalan render

Jika salah satu komponen gagal dirender (mis. grafik), **seluruh keluaran diperlakukan gagal** dan tampil E-UNEXPECTED; tabel tidak boleh tampil sendirian (arsitektur §10.4, AC-F11.3).

### 8.6 Kondisi startup

| Kondisi | Tampilan |
|---|---|
| Registry kosong | Banner `INFO/WARN`: "Tidak ada model yang tersedia. Hubungi pengelola aplikasi." Dropdown kosong, tombol nonaktif |
| Berkas riwayat tidak ada/tak terbaca | Banner serupa; tombol nonaktif |
| Sebagian artefak tidak valid | Tidak ditampilkan di dropdown; tidak ada pesan ke pengguna (dicatat di log) |
| Konfigurasi tidak valid | Proses berhenti di terminal dengan pesan jelas (arsitektur §8.2) |

---

## 9. Responsivitas dan Aksesibilitas

### 9.1 Responsivitas (NFR-USA-003)

| Lebar viewport | Tata letak |
|---|---|
| ≥ 1024 px (laptop) | Input satu baris (komoditas \| wilayah \| tombol); tabel dan grafik berdampingan |
| 640–1023 px (tablet) | Input satu baris atau dua baris; tabel dan grafik berdampingan bila muat, jika tidak menumpuk |
| < 640 px (ponsel) | Satu kolom; dropdown dan tombol lebar penuh; tabel di atas grafik; accordion lebar penuh |

Aturan:
- Tidak ada scroll horizontal pada halaman. Tabel 4 kolom harus muat di 360 px (teks `wrap`); bila tidak, scroll horizontal hanya di dalam komponen tabel.
- Grafik mempertahankan rasio dan tetap terbaca di 360 px (font ≥ 11 pt pada ukuran asli, ≤ 6 tick sumbu X).
- Target sentuh ≥ 44 × 44 px untuk tombol dan dropdown; jarak antarkontrol ≥ 8 px.
- Pembesaran teks sampai 200% tidak menyebabkan konten terpotong atau tumpang tindih.
- Mengandalkan responsivitas bawaan Gradio; CSS kustom dibatasi pada callout, jarak, dan lebar maksimum.

### 9.2 Aksesibilitas (target: praktik setara WCAG 2.1 AA sejauh dikendalikan aplikasi)

| Area | Aturan |
|---|---|
| Label | Setiap kontrol input memiliki label teks terlihat dan `info` singkat; tidak ada kontrol tanpa label |
| Keyboard | Seluruh alur (pilih → Prediksi → buka accordion) dapat diselesaikan hanya dengan keyboard; urutan fokus mengikuti urutan visual; indikator fokus tidak dihilangkan oleh CSS kustom |
| Kontras | Teks dan ikon pada callout kustom memiliki rasio kontras ≥ 4,5:1 terhadap latarnya; garis grafik ≥ 3:1 terhadap latar putih |
| Tidak hanya warna | Status (info/peringatan/galat) memakai ikon + label teks; seri grafik dibedakan gaya garis + penanda + legenda (NFR-USA-006) |
| Pengguna buta warna | Palet grafik biru tua vs oranye tua (dapat dibedakan pada deuteranopia/protanopia) dan gaya garis berbeda |
| Alternatif teks grafik | Keterangan teks di bawah grafik + seluruh nilai tersedia pada tabel (grafik tidak membawa informasi yang tidak ada di tabel) |
| Bahasa jelas | Kalimat pendek, tanpa singkatan tak dijelaskan (MAE/MAPE selalu disertai keterangan) |
| Perubahan dinamis | Banner diperbarui sebagai teks dalam DOM sehingga dapat dibaca pembaca layar; tidak ada informasi yang hanya muncul sebagai gambar (kecuali grafik, dengan alternatif di atas) |
| Gerakan | Tidak ada animasi kustom, auto-refresh, atau konten bergerak |
| Batasan | Aksesibilitas komponen bawaan Gradio mengikuti pustakanya; kepatuhan penuh WCAG tidak diklaim dan diverifikasi manual (Bagian 11) |

---

## 10. Konten, Bahasa, dan Format

### 10.1 Format **[WAJIB]** (NFR-USA-004)

| Elemen | Format | Contoh |
|---|---|---|
| Harga | `Rp` + spasi + titik ribuan, tanpa desimal untuk Rp/kg; satuan `/kg` pada konteks inline | `Rp 14.250/kg` |
| Tanggal | `DD MMM YYYY`, singkatan bulan Indonesia: Jan, Feb, Mar, Apr, Mei, Jun, Jul, Agu, Sep, Okt, Nov, Des | `10 Des 2026` |
| Persentase | Koma desimal, satu angka di belakang koma | `3,2%` |
| Jumlah hari | Angka + "hari" | `4 hari yang lalu` |
| Zona waktu | `Asia/Jakarta` untuk "hari ini" dan usia data | — |

Pemformatan hanya dilakukan di `presentation.py`; formatter tidak mengubah nilai estimasi selain pembulatan tampilan.

### 10.2 Mikrocopy

| Elemen | Teks |
|---|---|
| Judul halaman | Prediksi Harga Pangan |
| Subjudul | Estimasi harga 7 hari ke depan berbasis Machine Learning. Proyek eksperimen. |
| Cara pakai | 1. Pilih komoditas · 2. Tekan **Prediksi** · 3. Baca estimasi dan keterbatasannya |
| Label komoditas | Komoditas |
| Label wilayah | Wilayah |
| Tombol | Prediksi |
| Petunjuk awal | Pilih komoditas lalu tekan **Prediksi**. |
| Judul tabel | Estimasi harga 7 hari ke depan |
| Judul accordion | Informasi model dan data · Metrik evaluasi per horizon · Keterbatasan prediksi (baca sebelum memakai hasil) |

### 10.3 Daftar kata terlarang pada teks UI

"akurat", "pasti", "dijamin", "harga resmi" (selain dalam konteks negasi: "bukan harga resmi"), "harga sebenarnya besok", "sebaiknya beli/jual", "rekomendasi", "prediksi tepat". Peringatan dan galat tidak boleh menyalahkan pengguna.

---

## 11. Kriteria Penerimaan UI/UX

Metode verifikasi: **M** = uji manual terdokumentasi, **O** = uji otomatis (unit/integrasi/arsitektur; TA-xx dari arsitektur §12), **I** = inspeksi kode/konfigurasi. Pengujian responsif dilakukan pada lebar 360, 768, dan 1280 px.

### 11.1 Struktur dan input

| ID | Kriteria | Metode | Acuan |
|---|---|---|---|
| UX-AC-01 | Halaman memuat urutan: header → input → banner → ringkasan → tabel/grafik → accordion → footer, dalam satu halaman tanpa tab | M | §3.1 |
| UX-AC-02 | Dropdown komoditas hanya memuat komoditas yang memiliki artefak valid | O, M | AC-F08.1 |
| UX-AC-03 | Jika hanya satu wilayah valid, tidak ada dropdown wilayah; wilayah tampil sebagai teks tetap | O, M | AC-F08.2 |
| UX-AC-04 | Jika > 1 wilayah valid, daftar wilayah berubah sesuai komoditas dan hanya memuat wilayah ber-model valid | O, M | AC-F08.3 |
| UX-AC-05 | Menekan Prediksi tanpa pilihan menampilkan pesan meminta pilihan; tidak ada prediksi | O | AC-F08.5 |
| UX-AC-06 | Nilai komoditas/wilayah tak dikenal yang dikirim lewat API ditolak dengan pesan validasi | O | AC-F08.4 |
| UX-AC-07 | Prediksi hanya berjalan setelah klik Prediksi; perubahan dropdown tidak memicu prediksi | O | FR-APP-003 |
| UX-AC-08 | Klik ganda cepat tidak memicu dua permintaan paralel (`trigger_mode="once"` atau setara) | M | RD-04 |

### 11.2 Hasil

| ID | Kriteria | Metode | Acuan |
|---|---|---|---|
| UX-AC-09 | Ringkasan menampilkan komoditas, wilayah, tingkat harga, tanggal terakhir, harga terakhir beserta satuan; tanggal dan harga identik dengan baris terakhir valid pada data terproses | O | AC-F09.1 – 09.3 |
| UX-AC-10 | Tabel memuat tepat 7 baris dengan kolom Hari ke-, Tanggal, Estimasi harga, Satuan; tanggal berurutan harian mulai `T+1` | O | AC-F10.1, 10.2 |
| UX-AC-11 | Harga tabel berformat `Rp 14.250` (titik ribuan), tanggal `DD MMM YYYY`; header/label menyebut "Estimasi" | O, M | AC-F10.3, NFR-USA-004 |
| UX-AC-12 | Grafik memuat garis aktual (solid) dan estimasi (putus-putus + penanda) yang berbeda tanpa bergantung warna, penanda `T`, judul, label sumbu dengan satuan, dan legenda | M | AC-F11.1, 11.2, NFR-USA-006 |
| UX-AC-13 | Nilai pada grafik identik dengan nilai tabel | O | AC-F11.3 |
| UX-AC-14 | Memuat grafik berulang (≥ 100 kali) tidak menambah jumlah `Figure` terbuka pada `pyplot` secara kumulatif | O | AC-F11.4 |
| UX-AC-15 | Hasil tidak menampilkan interval/pita ketidakpastian, rekomendasi, atau prediksi di luar 7 hari | I, M | DP-08, OOS-003, OOS-007 |

### 11.3 Informasi dan peringatan

| ID | Kriteria | Metode | Acuan |
|---|---|---|---|
| UX-AC-16 | Banner peringatan estimasi terlihat di atas hasil tanpa scroll pada 1280 × 720 dan 360 × 640 saat hasil pertama muncul | M | AC-F12.2 |
| UX-AC-17 | Banner memuat tiga unsur: bukan harga aktual/resmi, bukan jaminan harga mendatang, galat dapat membesar pada hari-hari akhir | O (teks), M | AC-F12.2, 12.3 |
| UX-AC-18 | Panel informasi menampilkan algoritma, versi model, tanggal pelatihan, sumber data, periode data, tanggal data terakhir, dan tanggal pengambilan data | O, M | AC-F12.1 |
| UX-AC-19 | Seluruh nilai pada panel informasi sama dengan metadata artefak uji (tidak ada nilai tertulis tetap) | O | AC-F12.4, TA-10 |
| UX-AC-20 | Jika `beats_naive = false`, banner dan panel informasi menampilkan peringatan bahwa model tidak terbukti lebih baik daripada tebakan sederhana | O | OML-04, W-NOT-BEAT-NAIVE |
| UX-AC-21 | Data 8–30 hari: hasil tampil dengan peringatan menonjol; > 30 hari: ditolak tanpa angka | O | AC-F13.3 |
| UX-AC-22 | Panel metrik (jika diaktifkan) menampilkan MAE/MAPE hari ke-1…7, berlabel periode uji, disertai catatan "bukan jaminan kinerja mendatang" | O, M | AC-F15.1, 15.2 |
| UX-AC-23 | Accordion Keterbatasan memuat butir 1–6 dan 8 (Bagian 7.3); butir 7 hanya muncul bila `n_imputed > 0` | O, M | NFR-ACC-003 |

### 11.4 Error

| ID | Kriteria | Metode | Acuan |
|---|---|---|---|
| UX-AC-24 | Untuk setiap kondisi gagal F-13 (AC-F13.1 – 13.7), banner galat spesifik tampil dan tidak ada tabel/grafik/ringkasan | O | TA-06 |
| UX-AC-25 | Setelah sukses lalu gagal, ringkasan, tabel, grafik, info, dan metrik kosong; hanya banner galat tersisa | O | AC-F13.8, TA-07 |
| UX-AC-26 | Pesan galat tidak memuat `/`, `\`, `Traceback`, `.py`, atau nama kelas | O | TA-08 |
| UX-AC-27 | Setiap pesan BLOCK menyatakan apa yang salah dan apa yang dapat dilakukan; E-UNEXPECTED menampilkan kode referensi | M | NFR-USA-005, AC-F13.7 |
| UX-AC-28 | Aplikasi tetap responsif setelah galat; permintaan berikutnya yang valid berhasil | O | NFR-REL-001 |
| UX-AC-29 | Jika registry kosong, aplikasi tetap terbuka dengan banner informatif dan tombol nonaktif | O | arsitektur §8.2 |
| UX-AC-30 | Kegagalan render satu komponen membuat seluruh keluaran gagal (tidak ada tabel tanpa grafik) | O | arsitektur §10.4 |

### 11.5 Responsivitas, aksesibilitas, dan konten

| ID | Kriteria | Metode | Acuan |
|---|---|---|---|
| UX-AC-31 | Pada 360, 768, dan 1280 px tidak ada scroll horizontal halaman; tabel dan grafik tetap terbaca | M | NFR-USA-003 |
| UX-AC-32 | Pada lebar < 640 px urutan visual: input → banner → ringkasan → tabel → grafik → accordion | M | §3.3 |
| UX-AC-33 | Tombol dan dropdown memiliki target sentuh ≥ 44 px pada ponsel | M | §9.1 |
| UX-AC-34 | Seluruh alur utama dapat diselesaikan hanya dengan keyboard dengan indikator fokus terlihat | M | §9.2 |
| UX-AC-35 | Setiap kontrol memiliki label; status banner memiliki ikon dan label teks, bukan warna saja | I, M | NFR-USA-006 |
| UX-AC-36 | Kontras teks callout ≥ 4,5:1 dan garis grafik ≥ 3:1 (diukur dengan alat kontras) | M | §9.2 |
| UX-AC-37 | Pembesaran 200% tidak menyebabkan teks terpotong atau tumpang tindih | M | §9.1 |
| UX-AC-38 | Seluruh teks antarmuka berbahasa Indonesia; tidak ada istilah ML tanpa keterangan; tidak ada kata terlarang (Bagian 10.3) | I, M | NFR-USA-001 |
| UX-AC-39 | Pengguna baru dapat menyelesaikan alur pilih → prediksi → baca hasil tanpa petunjuk tambahan dalam uji manual dengan ≥ 3 orang non-teknis; kendala dicatat | M | NFR-USA-002 |
| UX-AC-40 | Waktu dari klik Prediksi sampai hasil tampil ≤ 5 detik pada laptop tanpa GPU setelah model termuat | O | NFR-PERF-001, TA-13 |

---

## 12. Keputusan Desain yang Direkomendasikan dan Keputusan Terbuka

### 12.1 Keputusan yang direkomendasikan (belum ditetapkan dokumen lain)

| ID | Keputusan | Rasional | Alternatif |
|---|---|---|---|
| RD-01 | Komoditas awal sudah terpilih (item pertama) | Mengurangi satu langkah bagi pengguna baru; handler tetap menangani nilai kosong | Kosong + pesan E-SEL-001 |
| RD-02 | Mengubah pilihan mengosongkan area hasil | Mencegah hasil komoditas A tampil di samping pilihan komoditas B | Hasil dipertahankan sampai klik berikutnya |
| RD-03 | Tabel dan grafik berdampingan di layar lebar, bertumpuk di layar sempit | Angka dan tren dibaca bersamaan; stack otomatis di ponsel | Selalu bertumpuk |
| RD-04 | `trigger_mode="once"` pada tombol Prediksi | Menghindari permintaan ganda | Tanpa pembatasan |
| RD-05 | Accordion Informasi terbuka; Metrik dan Keterbatasan tertutup | Memenuhi keterlihatan info model (AC-F12.1) tanpa memanjangkan halaman; peringatan kunci sudah ada di banner | Seluruhnya terbuka |
| RD-06 | Kolom "MAE tebakan sederhana" pada panel metrik | Memungkinkan penilaian nilai tambah model terhadap baseline (RN-03) | Hanya metrik model |
| RD-07 | Panel metrik dirender sebagai `gr.Markdown` (catatan + tabel dalam satu keluaran), bukan `gr.Dataframe` | Catatan periode uji dan disclaimer ikut dalam satu komponen sehingga selalu sinkron dan dikosongkan bersama | `gr.Dataframe` + komponen catatan tambahan |
| RD-08 | Grafik berlatar putih eksplisit | Terbaca pada mode terang dan gelap Gradio | Mengikuti tema |
| RD-09 | Sumbu Y grafik tidak dipaksa mulai dari nol | Variasi 7 hari tampak jelas; label sumbu dan tabel menjaga transparansi | Mulai dari nol |
| RD-10 | Tidak menyediakan unduhan CSV pada v0.1 | Hanya BOLEH di requirements; menjaga UI minimal | Menambah `gr.DownloadButton` |
| RD-11 | Jendela riwayat grafik 90 hari | Dalam rentang 60–90 hari pada AC-F11.1; menampilkan konteks tren tanpa menyesakkan grafik | 60 hari |

### 12.2 Keputusan terbuka yang memengaruhi UI

| ID | Keputusan | Bergantung pada | Dampak UI |
|---|---|---|---|
| OD-02 / OD-08 | Cakupan wilayah dan model per komoditas–wilayah | Audit data | Ada atau tidaknya UI-03; UI-04 sebagai teks tetap |
| OD-04 | Komoditas yang lolos Gerbang 1 dan nama varian (mis. cabai merah keriting/besar) | Audit data | Daftar dan nama tampilan UI-02 |
| OD-05 | Ambang usia data (default 7/30 hari) | Frekuensi pembaruan data | Kapan W-STALE/E-DATA-003 muncul |
| OD-09 | Kebijakan versi pustaka beda (peringatan vs tolak) | Preferensi tim | Tampilan `W-LIB-VERSION` |
| OML-04 / OA-05 | Perlakuan model yang tidak mengalahkan naive; letak peringatan | Hasil evaluasi | Banner + panel (direkomendasikan di dokumen ini) |
| OML-03 | Kebijakan artefak akhir (`refit_scope`) | Preferensi ketertelusuran | Catatan metrik di Bagian 7.2 |
| — | Versi Gradio yang dipin | `requirements.txt` | Ketersediaan parameter komponen (Bagian 4) dan HTML dalam Markdown |

---

## 13. Panduan Implementasi dan Ketertelusuran

### 13.1 Pemetaan ke modul

| Modul | Tanggung jawab UI |
|---|---|
| `app.py` | Membangun `gr.Blocks` (UI-01 – UI-14), mengikat event, `on_predict`, `on_commodity_change`, `cleared_outputs`; tidak berisi logika forecasting/validasi |
| `presentation.py` | `render_banner`, `render_summary`, `render_table`, `render_figure`, `render_info`, `render_metrics`, `render_limitations`, `render_error`, formatter Rupiah/tanggal/persen, CSS callout |
| `service.py` | Menyediakan `PredictionResponse` dan `ErrorInfo`; tidak mengimpor Gradio |
| `errors.py` | Satu-satunya sumber teks galat dan peringatan |
| `config/app_config.yaml` | `ui.plot_history_days`, `ui.show_horizon_metrics`, `ui.launch`, `ui.queue`, `attribution.source_text` |

Batas impor (DR-01 – DR-03) tetap berlaku: `app.py` dan `presentation.py` tidak mengimpor `train`, `evaluate`, `preprocessing`, `estimators`, dan seterusnya.

### 13.2 Aturan implementasi tambahan

- Tidak ada teks galat atau peringatan ditulis langsung di `app.py`.
- `render_*` adalah fungsi murni (input data → Markdown/DataFrame/Figure) sehingga dapat diuji tanpa Gradio.
- `cleared_outputs` menghasilkan struktur identik dengan keluaran sukses.
- Peluncuran default `server_name="127.0.0.1"`, `share=False` (arsitektur §8.7).
- `show_horizon_metrics: false` menghilangkan accordion UI-12 saat membangun UI.

### 13.3 Ketertelusuran

| Bagian dokumen ini | Mendukung |
|---|---|
| §1 Prinsip | NFR-ACC-002/003, NFR-USA-001/002/005/006, OOS-001 – 007 |
| §3 Layout | NFR-USA-003; AC-F12.2; arsitektur §8.3 |
| §4 Komponen | F-08 – F-12, F-15; FR-APP-001 – 013; AC-F08.1 – 08.5 |
| §5 Alur | UN-01 – UN-09; project-overview §7.2 |
| §6 Tabel & grafik | F-10, F-11; FR-APP-006 – 009; AC-F10.x, AC-F11.x |
| §7 Info & keterbatasan | F-12, F-15; AC-F12.x, AC-F15.x; CON-010 – 013 |
| §8 Error | F-13; FR-ERR-001 – 008; arsitektur §10 |
| §9 Responsif & aksesibilitas | NFR-USA-003, NFR-USA-006 |
| §10 Format | NFR-USA-001, NFR-USA-004 |
| §11 Kriteria | NFR-TST-001 – 003; arsitektur §12 (TA-06 – TA-10, TA-13) |

---

## 14. Riwayat Revisi

| Versi | Tanggal | Perubahan |
|---|---|---|
| 0.1 | 2026-12-11 | Draf awal berdasarkan `project-overview.md`, `requirements.md`, `data-specification.md`, `ml-specification.md`, dan `architecture.md`. Butir RD-xx menunggu konfirmasi; nilai tampilan menunggu hasil audit data, evaluasi model, dan versi Gradio yang dipin |
