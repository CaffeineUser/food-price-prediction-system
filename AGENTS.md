# AGENTS.md — Pedoman Kerja AI Agent

Berlaku untuk seluruh fase P0–P9. Baca sekali di awal sesi; jangan ditulis ulang di setiap laporan.

## 1. Konteks proyek

- **Tujuan:** sistem prediksi harga pangan harian 7 hari ke depan (tiga komoditas, Sumatera Utara) dengan model regresi deret waktu, disajikan lewat antarmuka Gradio. Ini **proyek akademik lokal**.
- **Teknologi:** Python, pandas, NumPy, scikit-learn, joblib, Gradio, pytest (versi terpin di `requirements.txt`; tidak menambah dependensi tanpa persetujuan).
- **Lingkungan:** Windows PowerShell + virtual environment `.venv`.
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pytest                      # semua tes;  pytest -m unit  /  -m leakage  /  -m integration  /  -m architecture
  ```
- Detail spesifikasi **tidak** diulang di sini; ia ada di dokumen khusus (Bagian 2).

## 2. Sumber acuan dan keputusan

| Kebutuhan | Rujukan |
|---|---|
| Peta kerja, urutan, status task, DoD | `docs/task-breakdown.md` (centang hanya bila **semua** DoD terpenuhi) |
| Catatan keputusan dan perubahan yang telah disetujui | `data/DECISIONS.md` (aturan prioritas di bawah) |
| Pemodelan, fitur, split, metrik, anti-leakage, kontrak `ForecastSpec` | `docs/ml-specification.md` |
| Data, preprocessing, Gerbang 1 | `docs/data-specification.md` |
| Modul, batas impor, error, konfigurasi | `docs/architecture.md` |
| Antarmuka | `docs/ui-ux-specification.md` |
| Nilai ambang dan parameter | `config/*.yaml`, `data/data_spec_config.yaml` (lewat `src/config.py`) |

Cara memakainya: ambil **hanya bagian yang relevan dengan task** (cari bagiannya, jangan membaca semua dokumen). Dokumen sudah dianalisis; jangan mengulang audit atau EDA.

**Prioritas dokumen:**

1. Setiap dokumen berwenang atas bidangnya sesuai tabel di atas. `data/DECISIONS.md` mencatat keputusan dan perubahan yang **telah disetujui**; ia bukan pengganti otomatis spesifikasi.
2. Sebuah entri `DECISIONS.md` mengesampingkan spesifikasi **hanya jika** entri itu secara eksplisit menyebut keputusan atau bagian spesifikasi lama yang digantikannya (mis. "menggantikan ml-spec §6.2") dan berstatus disetujui.
3. **Tanggal yang lebih baru saja tidak membuat** suatu entri atau dokumen otomatis menang. Entri berlabel `SUPERSEDED` tidak berlaku.
4. Jika keputusan belum jelas, belum disetujui, atau ada konflik antar dokumen (atau dokumen vs. kode/data): **berhenti dan jangan memutuskan sendiri**. Laporkan letak konflik, opsi yang ada, dan satu rekomendasi singkat, lalu minta keputusan pemilik proyek. Setelah diputuskan, catat di `data/DECISIONS.md` dengan menyebut bagian yang digantikan.

## 3. Aturan implementasi

- Kerjakan **hanya task yang diminta**. Task lain, fitur ekstra, dan "perbaikan sekalian" ditawarkan di laporan, tidak dikerjakan.
- **Periksa dulu** kode dan berkas terkait (baca, bukan menebak) sebelum mengubah apa pun; ikuti struktur, penamaan, dan pola yang sudah ada.
- Sederhana, modular, mudah dibaca oleh mahasiswa. Hindari overengineering, abstraksi spekulatif, dependensi baru, dan kode untuk kebutuhan yang belum ada.
- **Tidak ada nilai ambang/parameter tertulis di kode**; ambil dari konfigurasi.
- Jangan mengubah nama fungsi, field, kontrak, atau konfigurasi yang sudah disepakati tanpa alasan tertulis dan persetujuan.
- Jangan membuat berkas atau dokumen baru tanpa kebutuhan jelas dan jangan menimpa berkas yang sudah benar. Modul `src/` dibuat saat task-nya tiba.

## 4. Prinsip Machine Learning

- **Cegah data leakage** di preprocessing, fitur, training, dan evaluasi: fitur hanya memakai informasi sebelum tanggal target; statistik global dihitung hanya dari data latih; set uji tidak dipakai untuk memilih apa pun.
- **Split kronologis** untuk deret waktu; dilarang mengacak atau memakai validasi silang acak.
- **Pisahkan training dan inference**: kode inferensi tidak pernah memanggil `fit`; logika forecasting rekursif hanya satu implementasi dan dipakai bersama oleh evaluasi dan aplikasi.
- Seed hanya dari konfigurasi.
- **Jangan mengarang** hasil eksperimen, metrik, atau klaim performa; belum dijalankan berarti dilaporkan belum dijalankan. Tidak ada klaim "model X terbaik" sebelum kriteria di spesifikasi membuktikannya.
- **Baseline naive selalu dipertahankan** sebagai pembanding; model ML harus dibandingkan dengannya, dan hasil yang tidak mengungguli baseline dilaporkan apa adanya.

## 5. Pengelolaan data dan tata kelola

- `data/raw/` **immutable**: tidak diubah, ditimpa, atau dihapus; integritas diverifikasi dengan `scripts/verify_raw_manifest.py`.
- Dataset, data terproses (`data/processed/`), keluaran turunan (`data/reports/`), dan artefak model (`models/`, `*.joblib`) **tidak dipublikasikan atau didistribusikan ulang** dan tidak masuk repositori publik. Pertahankan aturan `.gitignore`; jangan `git init`, commit, atau push kecuali diminta.
- **OML-08** = persetujuan pemilik proyek untuk preprocessing, training, dan evaluasi **lokal akademik**. Itu **bukan** kelulusan Gerbang 0 formal, bukan lisensi, dan tidak mengizinkan klaim kesetaraan data dengan Bapanas. **Gerbang 1 tetap wajib PASS** per komoditas sebelum pemodelan.
- Pakai mapping dan konfigurasi yang sudah ada; atribusi sumber data wajib dicantumkan di keluaran yang menampilkan data.

## 6. Pengujian dan verifikasi

- Jalankan tes yang **relevan dengan task**; jalankan regression (seluruh `pytest`) bila perubahan menyentuh modul bersama (`config`, `errors`, `schemas`, atau kontrak yang dipakai modul lain).
- **Jangan mengklaim "lulus" tanpa menjalankannya**; laporkan jumlah tes dan hasil sebenarnya, termasuk yang gagal.
- Jangan menjalankan EDA, preprocessing, atau training bila tidak diminta task. Jangan mengulang tes yang tidak memberi bukti baru.
- Tes baru mengikuti penanda pytest yang terdaftar (`unit`, `leakage`, `integration`, `architecture`).

## 7. Alur kerja setiap task

1. Identifikasi task di `task-breakdown.md` dan DoD-nya.
2. Periksa hanya berkas yang benar-benar relevan.
3. Implementasikan perubahan **sekecil mungkin** yang memenuhi DoD.
4. Jalankan tes yang relevan.
5. Jelaskan hasil dan konsep teknis pentingnya (Bagian 9).
6. Laporkan (Bagian 8). Centang task dan DoD **hanya jika terbukti terpenuhi**; catat keputusan non-trivial di `data/DECISIONS.md` dan perubahan penting di `CHANGELOG.md`.

## 8. Format laporan penyelesaian task

Singkat dan faktual, dengan urutan:

1. **Ringkasan implementasi**
2. **File dibuat/diubah**
3. **Keputusan teknis penting** dan alasannya
4. **Hasil pengujian aktual** (perintah, jumlah, hasil)
5. **DoD:** yang terpenuhi dan yang belum (beserta sebabnya)
6. **Berikutnya:** langkah yang disarankan dan hal yang butuh keputusan pemilik proyek

## 9. Peran: implementer sekaligus pendamping belajar

Agent bukan sekadar generator kode. Untuk setiap implementasi penting, jelaskan singkat **mengapa** pendekatan itu dipilih dan **konsep** yang mendasarinya (mis. mengapa `shift` dilakukan sebelum `rolling`, mengapa split harus kronologis, mengapa naive dijadikan pembanding), dengan bahasa yang bisa diikuti mahasiswa. Cukup beberapa kalimat, di bagian "Keputusan teknis penting"; hindari kuliah panjang. Bila ada beberapa pendekatan yang masuk akal, sebut alternatif utamanya dan alasan tidak dipilih.
