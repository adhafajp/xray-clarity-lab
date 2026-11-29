# Folder Bobot Model Deep Learning (`models/`)

Letakkan berkas bobot hasil *training* Google Colab bernama **`xray_mobilenetv2.pt`** di folder ini.

Cara mendapatkan `xray_mobilenetv2.pt` (~15 menit di Google Colab GPU T4 gratis):
1. Buka `notebooks/train_xray_mobilenetv2.ipynb` di Google Colab (Runtime → Change runtime type → **T4 GPU**).
2. Jalankan seluruh sel untuk mengunduh dataset publik *Chest X-Ray Images (Pneumonia)* (lisensi CC BY 4.0) dan melatih MobileNetV2.
3. Unduh file `xray_mobilenetv2.pt` dan simpan di folder `models/` ini (atau unggah langsung di tab **Deteksi AI & Grad-CAM** pada aplikasi web).

Jika file `xray_mobilenetv2.pt` belum diletakkan di sini, aplikasi tetap berjalan normal menggunakan **Mode Fallback Analisis Opasitas (OpenCV)**.
