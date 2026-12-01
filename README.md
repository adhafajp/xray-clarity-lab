# xray-clarity-lab

Proyek Akhir Mata Kuliah **Pengolahan Citra Digital** (Program Studi S1 Informatika, Universitas Pembangunan Nasional "Veteran" Yogyakarta, TA 2026/2027).

**Judul:** Analisis Komparatif Filter Median, Bilateral, dan CLAHE untuk Peningkatan Kualitas Citra X-Ray Berderau Berbasis Web.

Aplikasi ini membandingkan kinerja **Median Filter**, **Bilateral Filter**, dan **CLAHE** pada citra X-Ray yang diberi derau **Gaussian** maupun **Salt-and-Pepper**. Pengujian berfokus pada metrik kualitas citra (*MSE*, *PSNR*, *SSIM*, waktu pemrosesan, kontras RMS, dan korelasi tepi) serta perbandingan visual, dilengkapi uji ketahanan model klasifikasi **MobileNetV2 + Grad-CAM** sebagai evaluasi teknis hilir. Seluruh pengujian bersifat **edukatif dan non-klinis**, bukan perangkat diagnosis medis.

## Fitur Aplikasi Web (6 Tab)

Seluruh sumber citra terpusat pada **sidebar** (pilih citra contoh atau unggah PNG, JPG, maupun DICOM `.dcm` 2D grayscale opsional) beserta pengaturan preset derau, *seed*, dan parameter filter:

1. **Analisis Otomatis:** Mendeteksi karakteristik derau/kontras citra aktif, memberikan rekomendasi filter otomatis, menyediakan tombol **Jalankan Analisis Otomatis / AI** untuk inferensi MobileNetV2 & peta panas Grad-CAM, serta simulasi pemulihan derau.
2. **Perbandingan Filter:** Visualisasi interaktif dengan *wipe slider* Before–After, ROI *zoom*, peta selisih (*difference map*), serta selisih ΔPSNR dan ΔSSIM.
3. **Metrik & Grafik:** Perhitungan MSE, PSNR (dB), SSIM, waktu eksekusi (ms), dan metrik pelengkap beserta ekspor tabel CSV/grafik.
4. **Histogram:** Perbandingan sebaran intensitas piksel (0–255) untuk citra asli, berderau, dan hasil ketiga filter.
5. **Uji Banyak Citra:** Pemrosesan *batch* multi-citra (PNG/JPG/DICOM) lengkap dengan ekspor CSV atau arsip ZIP berisi parameter pengujian.
6. **Panduan & Istilah:** Kamus ringkas parameter, jenis derau, dan metrik kualitas citra agar mudah dipahami saat demonstrasi.

## Struktur Folder

```text
xray-clarity-lab/
├── app.py                                # Orkestrasi utama antarmuka Streamlit (6 tab)
├── ui/
│   ├── theme.py                          # Tema Light/Dark Mode, token, dan CSS
│   ├── before_after.py                   # Komponen wipe slider Before–After
│   ├── guide.py                          # Konten tab Panduan & Istilah
│   └── autoscan_sources.py               # Manajemen sumber citra tunggal dari sidebar
├── src/
│   ├── noise.py                          # Generator derau Gaussian & Salt-and-Pepper (seed terkontrol)
│   ├── filters.py                        # Implementasi Median Filter, Bilateral Filter, dan CLAHE
│   ├── metrics.py                        # Perhitungan MSE, PSNR, dan SSIM
│   ├── advanced.py                       # Pipeline hibrida (Denoise → CLAHE) & metrik pelengkap
│   ├── detector.py                       # Deteksi kualitas otomatis, MobileNetV2, & Grad-CAM
│   ├── ai_evaluation.py                  # Evaluasi metrik klasifikasi per sampel
│   ├── dicom_io.py                       # Loader DICOM (.dcm) 2D grayscale opsional
│   └── sample_generator.py               # Pembuat 3 phantom X-Ray sintetis 512×512
├── scripts/
│   ├── run_benchmark.py                  # Benchmark otomatis kualitas & waktu eksekusi ke results/
│   ├── calibrate_noise.py                # Kalibrasi ambang detektor kualitas otomatis
│   ├── evaluate_ai_predictions.py        # Revalidasi metrik AI dari CSV prediksi
│   ├── import_dataset.py                 # Utilitas impor dataset radiografi eksternal
│   └── train_cnn_colab.py                # Skrip pelatihan MobileNetV2 (Colab)
├── notebooks/
│   └── train_xray_mobilenetv2.ipynb      # Notebook pelatihan MobileNetV2 di Google Colab
├── models/
│   ├── xray_mobilenetv2.pt               # Bobot model MobileNetV2 (Normal vs Pneumonia)
│   └── README.md                         # Dokumentasi model dan batasan penggunaan
├── data/
│   ├── sample_xray/                      # 3 phantom sintetis & sampel X-Ray untuk demo
│   └── README.md                         # Dokumentasi data uji
├── results/                              # Output CSV, grafik perbandingan, & hasil multilevel
└── tests/                                # Unit & regression tests (pytest)
```

## Instalasi dan Menjalankan Aplikasi

1. Masuk ke direktori proyek dan (opsional) aktifkan *virtual environment*:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   ```
2. Pasang dependensi inti:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Opsional)* Pasang dukungan Deep Learning (MobileNetV2 & Grad-CAM), DICOM, atau pengujian:
   ```bash
   pip install -r requirements-ai.txt
   pip install -r requirements-dicom.txt
   pip install -r requirements-dev.txt
   ```
4. Jalankan aplikasi web Streamlit:
   ```bash
   streamlit run app.py
   ```

## Reproduksi Benchmark & Pengujian

- **Benchmark standar (3 phantom sintetis 512×512, seed=42):**
  ```bash
  python scripts/run_benchmark.py
  ```
- **Benchmark multilevel & pipeline hibrida (`Denoise → CLAHE`):**
  ```bash
  python scripts/run_benchmark.py --multilevel --pipelines --output-dir results/multilevel
  ```
- **Kalibrasi heuristik & unit test:**
  ```bash
  python scripts/calibrate_noise.py
  pytest -q
  ```

## Fitur Tambahan: Evaluasi Ketahanan MobileNetV2 & Grad-CAM

Aplikasi menyertakan modul klasifikasi **MobileNetV2** (`src/detector.py`) untuk menguji dampak derau dan ketiga filter klasik terhadap kestabilan prediksi (*Normal vs Pneumonia*) beserta peta panas fokus area (**Grad-CAM**):

- **Mode Fallback Otomatis:** Jika PyTorch atau berkas bobot tidak tersedia, aplikasi tetap berjalan normal menggunakan analisis pola intensitas berbasis OpenCV tanpa *error*.
- **Mode Deep Learning Lokal:** Bobot `models/xray_mobilenetv2.pt` dimuat secara lokal dengan `weights_only=True`. Untuk melatih ulang model pada dataset publik *Chest X-Ray Images (Pneumonia)* (CC BY 4.0), jalankan `notebooks/train_xray_mobilenetv2.ipynb` di Google Colab (GPU T4, ±15 menit), lalu simpan bobot hasilnya ke folder `models/`.

## Pustaka Utama

- `opencv-python-headless` (Median Filter, Bilateral Filter, CLAHE, histogram)
- `numpy`, `pandas`, dan `matplotlib` (operasi matriks, derau, metrik, grafik, ekspor CSV)
- `streamlit` (antarmuka web interaktif)
- `torch` & `torchvision` *(opsional)* (inferensi MobileNetV2 dan Grad-CAM)
- `pydicom` *(opsional)* (pembacaan berkas DICOM `.dcm` 2D grayscale)
- `pytest` *(opsional)* (pengujian otomatis pada folder `tests/`)
