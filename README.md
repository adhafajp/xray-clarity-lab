# XRay Clarity Lab — Penyaringan Citra X-Ray Berderau (Experimental)

**Proyek mata kuliah Pengolahan Citra Digital.** Membandingkan Median, Bilateral, dan CLAHE pada citra X-Ray berderau. Fitur AI MobileNetV2 dan Grad-CAM bersifat **opsional, eksperimental, non-klinis**, terpisah dari studi filter. Aplikasi **bukan perangkat diagnosis atau penilaian radiologi**.

## Instalasi Windows

```bat
cd /d "C:\Users\ASUS\Desktop\Project_Pengolahan_Citra\xray-clarity-lab"
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

AI opsional: `python -m pip install -r requirements-ai.txt` (PyTorch dan torchvision harus kompatibel). DICOM opsional: `python -m pip install -r requirements-dicom.txt`. Tes: `python -m pip install -r requirements-dev.txt && python -m pytest -q` (jalankan dua perintah terpisah di CMD jika `&&` tidak didukung terminal).

## Fitur web (6 tab)

1. **Analisis Otomatis:** hanya menggunakan citra aktif dari **sidebar** (Normal Contrast, Low Contrast, Local Opacity, Xray Toraks Asli, atau file yang diunggah lewat **Upload Sendiri**); tidak ada pemilih/uploader kedua di dalam tab ini. Tersedia indikasi derau/kontras + rekomendasi heuristik, tombol **Jalankan Analisis** untuk inferensi opsional MobileNetV2/Grad-CAM, dan simulasi pemulihan. Hasil lama otomatis dinonaktifkan bila citra atau checkpoint berubah. Hasil tidak diklaim klinis; asal/lisensi contoh JPG masih memerlukan verifikasi.
2. **Perbandingan Filter:** slider Before–After yang arah kiri/kanannya benar, ROI zoom, peta selisih dan ΔPSNR/ΔSSIM.
3. **Metrik & Grafik:** PSNR, SSIM, MSE dan waktu pada konfigurasi aktif; ekspor CSV/grafik.
4. **Histogram:** sebaran intensitas tiap metode.
5. **Uji Banyak Citra:** batch upload PNG/JPG/DICOM, hash isi untuk invalidasi cache, ekspor CSV atau paket ZIP dengan parameter dan provenance hash.
6. **Panduan & Istilah:** fungsi/parameter utama untuk demonstrasi.

**Sidebar:** pilih citra contoh atau unggah sendiri, preset derau ringan/berat/kontras rendah, pengaturan seed, Gaussian/Salt-and-Pepper, dan parameter filter. Light/Dark Mode tetap tersedia melalui toolbar. CSS dan komponen dipisah pada `ui/`. Direktori `pages/` bawaan Streamlit tidak digunakan lagi, sehingga sidebar tidak menampilkan halaman kosong `advanced` dan `guide`.

## Reproduksi benchmark (tanpa AI)

```bash
python scripts/run_benchmark.py
python scripts/run_benchmark.py --multilevel --pipelines --output-dir results/multilevel
python scripts/calibrate_noise.py
```

Benchmark dasar hanya menguji **3 phantom sintetis** dengan seed=42 dan 2 tingkat derau standar. Satu JPG lain tersedia untuk contoh visual tetapi sumber/lisensinya **belum diverifikasi** dan **tidak termasuk benchmark utama**. `--include-extra` mengikutsertakan JPG atas tanggung jawab peneliti; jangan menyebut hasil tersebut sebagai evaluasi klinis.

Skrip mencatat `benchmark_detail.csv` untuk metrik kualitas **sekali per gambar**, `benchmark_timing.csv` untuk pengukuran waktu berulang, `benchmark_timing_per_image.csv`, `benchmark_summary.csv` dan `experiment_manifest.json` untuk reproduksi. `results/multilevel/` masih menyimpan data benchmark historis 5 level Gaussian, 5 level impuls, dan 2 pipeline gabungan pada tiga phantom. Eksperimen pipeline gabungan tidak lagi ditampilkan sebagai tab aplikasi.

MSE/PSNR/SSIM menggunakan citra sebelum **derau sintetis ditambahkan** sebagai referensi. Nilai ini bukan ukuran akurasi diagnosis. CLAHE meningkatkan kontras, bukan penghilang derau utama. RMS contrast, entropi dan Tenengrad juga dapat meningkat akibat derau.

## AI: hanya investigasi teknis

Model terletak di `models/xray_mobilenetv2.pt`, dengan provenance dan hash pada [Model Card](models/README.md). Pemuatan menggunakan `weights_only=True`; fallback tanpa model tidak mengklaim probabilitas diagnosis. CSV AI lama adalah **hasil tersimpan yang belum direproduksi dengan dataset mentah**; revalidasi menggunakan CSV prediksi per sampel:

```bash
python scripts/evaluate_ai_predictions.py path/to/heldout_predictions.csv --output results/ai_metrics_revalidated.json
```

Kolom wajib: `true_label,pred_label`; opsional: `score_pneumonia` 0..1. Tanpa skor, ROC-AUC dan kalibrasi tidak dilaporkan. Tidak ada model tambahan atau dataset pelatihan baru yang disisipkan tanpa validasi.

## Data, privasi, dan pengujian

Lihat [data/README.md](data/README.md) tentang 3 phantom, JPG tak terverifikasi, provenance, batasan dan pengimporan data privat. **DICOM** terbatas pada grayscale single-frame; metadata tidak disertakan pada gambar hasil, tetapi tulisan identitas yang tercetak langsung pada gambar harus ditinjau manusia. Jangan unggah citra beridentitas pasien ke deployment publik.

`tests/` berisi regression tests dan `.github/workflows/tests.yml` menjalankan pemeriksaan otomatis pada push/PR. Pengujian AI dengan dataset eksternal, browser Streamlit end-to-end, dan DICOM dengan variasi scanner tetap memerlukan tes lapangan. Lihat [Release Notes](docs/RELEASE_NOTES.md).

## Struktur ringkas

```text
app.py                         # Orkestrasi Streamlit
ui/theme.py                    # Tema, token, CSS
ui/before_after.py             # Wipe slider interaktif
ui/guide.py                    # Panduan interaktif (bukan halaman terpisah)
src/noise.py                   # Gaussian & Salt-and-Pepper
src/filters.py                 # 3 filter klasik
src/advanced.py                # Pipeline dan metrik pelengkap
src/metrics.py                 # MSE, PSNR, SSIM
src/detector.py                # Heuristik + MobileNetV2/Grad-CAM
src/ai_evaluation.py           # Metrik klasifikasi dari label per sampel
src/dicom_io.py                # Loader DICOM opsional
scripts/run_benchmark.py      # Benchmark quality/timing terpisah
scripts/evaluate_ai_predictions.py
scripts/calibrate_noise.py
scripts/import_dataset.py
models/                        # Checkpoint lama dan model card
results/                       # Hasil penelitian phantom (bukan klinis)
tests/                         # Pytest
```

## Catatan pembaruan laporan

Setelah memakai versi ini, perbarui BAB III–V serta artikel ilmiah agar jumlah tab, statistik benchmark, metodologi pengukuran waktu, data yang diuji, dan fitur AI konsisten. Jangan mengutip akurasi AI historis sebagai hasil validasi baru. Tujuan resmi tetap **Penyaringan Citra Medis** dengan algoritma klasik.
