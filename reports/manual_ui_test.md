# Catatan Uji Manual UI — T8.8

**Tanggal:** 2026-12-18  
**Cakupan:** UX-AC bertanda `M` pada `docs/ui-ux-specification.md`  
**Lingkungan:** aplikasi Gradio lokal di `127.0.0.1:7860`; Chrome 159.0.8154.59 headless; sumber kode pada checkout ini.

## Ringkasan eksekusi

Aplikasi lokal berhasil dijalankan dan mengembalikan HTTP 200. Chrome headless tidak dapat menyelesaikan rendering: proses GPU berhenti dengan pesan `GPU process isn't usable`. Karena itu tidak ada screenshot yang dapat dipakai sebagai bukti visual dan viewport 360/768/1280 px, zoom, keyboard, fokus, klik ganda, serta ukuran target sentuh belum dapat diverifikasi melalui browser. Tidak ada peserta non-teknis yang terlibat.

Status **Lulus (inspeksi sumber)** hanya berarti kontrak tampak di kode; status itu bukan pengganti uji visual/manual yang diminta. Setiap item mencatat tindak lanjut agar pemeriksaan yang belum terverifikasi tidak dianggap lulus.

## Hasil per kriteria manual

| Kriteria | Status | Bukti / tindak lanjut |
|---|---|---|
| UX-AC-01 — urutan konten satu halaman | Lulus (inspeksi sumber) | `app.py` membangun header, input, banner, ringkasan, tabel/grafik, accordion, lalu atribusi. Verifikasi urutan visual setelah browser dapat dirender. |
| UX-AC-02 — pilihan komoditas sesuai registry | Belum diuji manual | Dropdown dibangun dari `store.commodities()`. Periksa daftar yang tampil di browser dengan registry valid. |
| UX-AC-03 — wilayah tunggal sebagai teks tetap | Belum diuji manual | Kode memilih teks tetap saat hanya satu wilayah; verifikasi pada fixture satu wilayah. |
| UX-AC-04 — wilayah bergantung komoditas bila jamak | Belum diuji manual | Kode memperbarui pilihan wilayah; verifikasi perpindahan komoditas pada fixture multi-wilayah. |
| UX-AC-08 — klik ganda tidak membuat permintaan paralel | Lulus (inspeksi sumber), interaksi belum diuji | `predict_button.click(..., trigger_mode="once")` ada di `app.py`. Simulasikan klik ganda cepat dan amati hanya satu permintaan. |
| UX-AC-11 — format tabel harga dan tanggal | Lulus (inspeksi sumber), visual belum diuji | Formatter menghasilkan Rupiah bertitik dan tanggal Indonesia; uji hasil tabel pada browser. |
| UX-AC-12 — grafik membedakan aktual/estimasi | Lulus (inspeksi sumber), visual belum diuji | Garis aktual solid; estimasi putus-putus dengan penanda; ada legenda, judul, label sumbu, dan penanda tanggal terakhir di `src/presentation.py`. Pastikan terbaca pada viewport sempit. |
| UX-AC-15 — tanpa interval, rekomendasi, atau >7 hari | Lulus (inspeksi sumber) | Penyaji membentuk tabel/grafik untuk tujuh hari dan keterbatasan menyatakan aplikasi tidak memberi saran jual/beli. Tetap periksa seluruh hasil visual. |
| UX-AC-16 — banner estimasi di atas hasil tanpa scroll | Belum diuji | Periksa hasil pertama di 1280×720 dan 360×640; tidak ada bukti viewport karena renderer browser gagal. |
| UX-AC-17 — tiga unsur peringatan | Lulus (inspeksi teks sumber), visual belum diuji | Teks banner menyebut bukan harga aktual/resmi, bukan jaminan mendatang, dan galat dapat membesar di hari akhir. Periksa keterbacaan dan posisi saat hasil tampil. |
| UX-AC-18 — informasi model/data lengkap | Lulus (inspeksi sumber), nilai runtime belum diuji | Panel menampilkan metadata dan tanggal observasi terakhir. Cocokkan nilainya dengan metadata artefak melalui alur browser. |
| UX-AC-22 — metrik berlabel periode dan disclaimer | Belum diuji manual | Periksa isi accordion metrik dengan respons yang menyediakan metrik; pastikan MAE/MAPE per horizon dan disclaimer terlihat. |
| UX-AC-23 — isi accordion keterbatasan | Lulus (inspeksi sumber), interaksi belum diuji | Daftar menampilkan butir 1–6 dan 8, serta butir 7 bersyarat `n_imputed > 0`. Buka accordion dan verifikasi tampilannya. |
| UX-AC-27 — pesan blok menyebut masalah dan tindakan | Lulus (inspeksi sumber), semua keadaan belum diuji | `render_error` menyajikan pesan, tindakan, dan label status. Jalankan keadaan BLOCK dan E-UNEXPECTED untuk memastikan teks runtime. |
| UX-AC-31 — tanpa scroll horizontal pada 360/768/1280 px | Belum diuji | Ukur `scrollWidth` terhadap lebar viewport pada ketiga ukuran; periksa tabel dan grafik. |
| UX-AC-32 — urutan visual ponsel | Belum diuji | Pada lebar <640 px pastikan urutan input → banner → ringkasan → tabel → grafik → accordion. DOM responsif belum diamati. |
| UX-AC-33 — target sentuh minimal 44 px | Belum diuji | Ukur tinggi tombol dan dropdown yang dirender di viewport ponsel; belum ada pengukuran browser. |
| UX-AC-34 — alur keyboard dan indikator fokus | Belum diuji | Navigasikan seluruh alur dengan Tab/Enter/Space dan pastikan fokus terlihat. |
| UX-AC-35 — label kontrol dan status tidak mengandalkan warna | Lulus (inspeksi sumber terbatas), visual belum diuji | Dropdown memiliki label; callout memakai ikon/teks status. Pastikan label terasosiasi dan ikon tampil setelah sanitasi/render Gradio. |
| UX-AC-36 — kontras callout ≥4,5:1 dan garis ≥3:1 | Lulus (perhitungan warna sumber) | Rasio luminans dihitung dari warna CSS/plot: info 9,52:1; peringatan 8,75:1; galat 9,16:1; garis aktual 12,19:1; estimasi 5,02:1. Semua melewati ambang spesifikasi. Belum diukur dengan alat pada warna piksel hasil render. |
| UX-AC-37 — zoom 200% tanpa potong/tumpang tindih | Belum diuji | Atur zoom 200% di browser dan periksa seluruh halaman, tabel, grafik, serta kontrol. |
| UX-AC-38 — bahasa Indonesia dan kata terlarang | Lulus sebagian (inspeksi teks yang disentuh), audit UI penuh belum diuji | Banner dan keterbatasan yang diperiksa berbahasa Indonesia serta tidak memakai klaim terlarang. Audit seluruh teks dinamis dan keadaan error di UI masih diperlukan. |
| UX-AC-39 — uji dengan ≥3 pengguna non-teknis | Belum diuji; dijadwalkan T9.4 | Belum ada sesi/peserta. Jalankan skenario pilih → prediksi → baca hasil dengan minimal tiga orang dan catat hambatan tanpa memberi petunjuk. |

## Tindak lanjut untuk menutup T8.8

1. Jalankan sesi browser dengan renderer yang berfungsi dan hasil prediksi tersedia; ulangi viewport 360×640, 768 px, 1280×720, serta zoom 200%.
2. Rekam ukuran target sentuh, scroll horizontal, urutan responsif, navigasi keyboard/fokus, banner di atas lipatan layar, dan klik ganda.
3. Periksa hasil dinamis (tabel, metrik, panel informasi, callout, galat) pada UI yang telah dirender; simpan bukti pengukuran kontras dari alat browser.
4. Jadwalkan UX-AC-39 sesuai T9.4 dan tautkan catatan hasil peserta setelah sesi dilakukan.

**Kesimpulan T8.8:** parsial. Catatan telah dibuat, tetapi sebagian kriteria M masih menunggu verifikasi manual; DoD T8.8 belum terpenuhi.
