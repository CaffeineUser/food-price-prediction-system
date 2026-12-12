# Food Price Prediction System

Prediksi harga pangan harian 7 hari ke depan (Beras Medium, Cabai Merah Keriting, Telur Ayam Ras; Sumatera Utara, tingkat konsumen, Rp/kg) dengan regresi deret waktu berbasis lag/rolling, dilayani lewat antarmuka Gradio.

> **Status (2026-12-12):** fase persiapan (P0). Spesifikasi `docs/ml-specification.md` v0.2.1 sudah final; **belum ada pipeline preprocessing, model, atau aplikasi**. Tidak ada klaim akurasi apa pun.

## Tata kelola data (wajib dibaca)

- Proyek ini adalah **eksperimen akademik lokal**. Pemilik proyek menyetujui preprocessing, training, dan evaluasi model secara lokal (OML-08). Persetujuan itu **bukan** kelulusan Gerbang 0 formal: lisensi tertulis dan sinkronisasi Kementan–Bapanas tetap `NOT VERIFIED`. **Gerbang 1 (kualitas data) wajib `PASS` per komoditas** sebelum pemodelan.
- **Dilarang** mempublikasikan atau mendistribusikan ulang dataset mentah (`data/raw/`), data terproses (`data/processed/`), keluaran turunan (`data/reports/`), maupun artefak model (`models/`, `*.joblib`). `.gitignore` menegakkannya; hanya `data/raw/MANIFEST.csv` yang boleh dilacak Git.
- Atribusi sumber wajib: **Sumber A** Panel Harga Pangan Harian Kementan (`datanonkom.pertanian.go.id`, bersumber Badan Pangan Nasional); **Sumber B** PIHPS Bank Indonesia (pembanding deskriptif, bukan *ground truth*, tidak digabung dengan Sumber A). Dilarang mengklaim data ini sinkron/setara dengan Bapanas tanpa bukti.
- Setiap keputusan dicatat di [`data/DECISIONS.md`](data/DECISIONS.md).

## Lingkungan

Versi yang dipakai (KK-01; diverifikasi saat T0.1):

| Komponen | Versi |
|---|---|
| Python | **3.12.4** (Windows). Python 3.14/3.15 terpasang di mesin pengembang tetapi tidak dipakai: dependensi ilmiah/Gradio belum tentu menyediakan wheel stabil |
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| scikit-learn | 1.10.0 |
| joblib | 1.6.0 |
| gradio | 6.33.0 |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.4 |
| pytest | 9.2.0 |

Daftar lengkap dan terpin ada di [`requirements.txt`](requirements.txt). KK-01 **diputuskan**: Python 3.12 (diuji 3.12.4) dan Gradio 6.33.0, diverifikasi lewat smoke test T0.4; parameter Gradio yang berbeda dicatat di `data/DECISIONS.md`.

### Aktivasi (Windows PowerShell)

```powershell
# sekali saja: buat environment
py -3.12 -m venv .venv
# setiap sesi:
.\.venv\Scripts\Activate.ps1
# jika eksekusi skrip diblokir:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
pip install -r requirements.txt
pytest
```

Folder `.venv/` tidak masuk Git. Skrip yang memakai pandas harus dijalankan dari environment ini (jangan `python -I` dari Python sistem).

## Struktur direktori

```text
config/            ml_config.yaml, app_config.yaml (dibuat di T0.2)
data/raw/          dataset mentah (immutable) + MANIFEST.csv
data/processed/    Lapisan 1-2 dan quality_report_<series_id>.json (tidak di Git)
data/reports/      keluaran EDA/audit (tidak di Git)
models/            artefak .joblib (tidak di Git)
reports/           laporan evaluasi, tuning, seleksi
logs/              log lokal (tidak di Git)
src/               modul sumber (dibuat bertahap sesuai task)
tests/             unit/, integration/, fixtures/
scripts/           akuisisi, audit, verifikasi manifest
notebooks/         eksplorasi saja
docs/              seluruh dokumen spesifikasi
```

## Tes

`pytest.ini` mendaftarkan penanda `leakage`, `unit`, `integration`, `architecture` dan memakai `--strict-markers`. Contoh: `pytest -m leakage`.

## Dokumen

Lihat [`docs/`](docs/): `project-overview`, `requirements`, `data-specification`, `ml-specification` (v0.2.1), `architecture`, `implementation-plan`, `task-breakdown`, `ui-ux-specification`, `eda-report`, dan laporan kesiapan gerbang.
