# Release Notes — Peningkatan P0–P3 (1 Desember 2026)

## Yang sudah diimplementasikan

### P0 — kritis
- Normalisasi estimasi sigma sekarang menggunakan residual high-frequency Haar HH (bukan Laplacian ksize 3 dibagi sqrt20 secara keliru). Masih **proxy heuristik**, bukan nilai sigma fisik scanner.
- Indikator impuls, noise halus, dan kontras rendah dipisah dan dikembalikan sebagai flags; keputusan rekomendasi diberi catatan ketidakpastian.
- Pemuatan checkpoint via `weights_only=True`; validasi nama kelas dan struktur `state_dict`.
- Mode fallback tidak lagi menampilkan distribusi peluang penyakit. Skor softmax model dipisahkan dari skor kestabilan sinyal.
- `scripts/evaluate_ai_predictions.py` memungkinkan specificity, FPR, balanced accuracy, AUC, Brier, dan ECE jika label + skor per-sampel tersedia; **data mentah tidak ada**, tidak ada klaim validasi klinis baru.

### P1 — wajib
- Benchmark kualitas image-level terpisah dari repetisi waktu, warm-up, manifest eksperimen+SHA, seed dan environment. Default 3 phantom; JPG tidak diverifikasi dan dikecualikan.
- Benchmark multilevel 10 intensitas derau dan dua pipeline tersedia di `results/multilevel/`.
- `data/README.md` mencatat keempat file, hash, provenance dan batasan; `models/README.md` adalah model card.
- `tests/` + CI GitHub Actions, uji algoritma dan metrik; alat kalibrasi heuristik dan import data privat.
- Sebagian refactoring: tema di `ui/theme.py`, wipe viewer di `ui/before_after.py`, halaman advanced dan panduan dipisah di `pages/`; inti `app.py` tetap menjalankan enam tab lain untuk meminimalkan risiko regresi.

### P2 — penyempurnaan
- Pilihan preset derau, ROI zoom, peta selisih, delta PSNR/SSIM, batch ZIP berisi hasil+parameter+SHA.
- AI dijalankan lewat tombol; inferensi/Grad-CAM di-cache berdasarkan citra dan revisi checkpoint; opacity heatmap berubah tanpa mengulangi inferensi.
- Dua pipeline Median→CLAHE, Bilateral→CLAHE, metrik kontras dan ketajaman, CNR ROI (pengguna memilih lokasi).
- Konsolidasi sebagian tema dan komponen, dokumentasi aturan uji visual Light/Dark di `docs/UI_TEST_MATRIX.md`.

### P3 — opsional
- Loader DICOM monochrome 2D single-frame dengan windowing display dan penolakan berkas tidak didukung; dependency pydicom opsional.
- **Model AI tambahan sengaja belum ditambahkan:** tanpa data training/evaluasi yang dapat diaudit, menambah model berisiko memperburuk ketepatan ilmiah; checkpoint yang ada lebih baik divalidasi dahulu.

## Batasan yang masih memerlukan tindakan eksternal

- Belum tersedia data pasien/radiografi publik terkurasi dan berlisensi terverifikasi. JPG di repo perlu audit provenance dan kemungkinan dihapus dari rilis publik bila izin tidak ada.
- Dataset/prediksi per-sampel dari training AI tidak disertakan; cannot recompute AUC/specificity reliably from existing summary CSV alone.
- Pengujian live Streamlit di browser, berbagai versi Streamlit, performa perangkat Windows, serta DICOM dari scanner nyata belum dilakukan di lingkungan ini. Harus diuji sebelum demo.
- Perubahan konseptual AI memperluas ruang lingkup dibanding syarat klasik; AI harus disajikan sebagai materi tambahan, bukan klaim penelitian utama.
- Dokumentasi artikel/laporan Google Drive milik tim belum otomatis diperbarui dalam paket source ini. Perbarui hasil dan tabel final sesuai CSV release.

## Checklist sebelum merge ke main

1. Pastikan penanggung jawab dataset mengaudit JPG `xray_toraks_asli.jpg`; hapus dari repo publik jika tidak ada hak redistribusi.
2. Jalankan `python -m pytest -q` di Python 3.11+ dan tes Streamlit interaktif pada Windows.
3. Uji Light/Dark, sidebar dropdown, upload PNG/JPG/DICOM, Before–After, batch, pipeline, dan tab AI/fallback.
4. Periksa jumlah sampel pada CSV; jangan menyamakan ulangan timing dengan citra independen.
5. Jika `git pull --ff-only origin main` gagal akibat konflik, jangan force-push; selesaikan konflik dulu dan ulas perubahan anggota lain.
