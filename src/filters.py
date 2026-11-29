"""Implementasi tiga metode pengolahan citra klasik: Median, Bilateral, dan CLAHE.

Modul ini mengukur waktu pemrosesan setiap metode menggunakan `time.perf_counter()`
dalam satuan milidetik (ms) untuk menganalisis kompromi antara kualitas rekonstruksi
dan efisiensi komputasi.
"""

import time
import cv2
import numpy as np


def _validate_image(image):
    """Memastikan citra masukan bertipe grayscale 8-bit sebelum difilter."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Citra harus berupa numpy.ndarray.")
    if image.dtype != np.uint8 or image.ndim != 2 or min(image.shape, default=0) < 1:
        raise ValueError("Citra harus berupa grayscale 8-bit dengan dimensi tidak kosong.")


def _make_odd(n, min_val=3):
    """Memastikan ukuran kernel selalu bilangan ganjil (3, 5, 7, ...) agar memiliki pusat."""
    n = max(int(n), min_val)
    return n if n % 2 == 1 else n + 1


def apply_median_filter(image, ksize=5):
    """Menerapkan Median Filter (filter non-linear berbasis statistik urutan).

    Prinsip algoritma:
    - Untuk setiap piksel, seluruh nilai dalam jendela ksize x ksize diurutkan,
      lalu piksel pusat diganti dengan nilai tengah (median).
    - Karena piksel ekstrem (0 atau 255 pada derau Salt-and-Pepper) selalu berada
      di ujung urutan, derau impuls terhapus efektif tanpa banyak mengaburkan tepi.
    """
    _validate_image(image)
    k = _make_odd(ksize, 3)
    t0 = time.perf_counter()
    out = cv2.medianBlur(image, k)
    ms = (time.perf_counter() - t0) * 1000.0
    return out, ms


def apply_bilateral_filter(image, diameter=9, sigma_color=75.0, sigma_space=75.0):
    """Menerapkan Bilateral Filter (filter penghalus yang menjaga ketajaman tepi).

    Prinsip algoritma:
    - Setiap piksel dihitung sebagai rata-rata berbobot dari tetangganya dalam
      diameter `d`, menggunakan perkalian dua bobot Gaussian:
      1. Bobot spasial (`sigma_space`): makin dekat jarak piksel, makin besar bobotnya.
      2. Bobot intensitas (`sigma_color`): makin mirip derajat abu-abunya, makin besar bobotnya.
    - Dampaknya: area datar yang terkena derau Gaussian menjadi halus, sementara
      batas tepi anatomi (yang beda intensitasnya tajam) tetap dipertahankan.
    """
    _validate_image(image)
    d = max(int(diameter), 1)
    t0 = time.perf_counter()
    out = cv2.bilateralFilter(image, d, float(sigma_color), float(sigma_space))
    ms = (time.perf_counter() - t0) * 1000.0
    return out, ms


def apply_clahe(image, clip_limit=2.0, tile_grid_size=8):
    """Menerapkan CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Prinsip algoritma:
    - Citra dibagi menjadi petak-petak lokal berukuran `tile_grid_size x tile_grid_size`,
      lalu histogram tiap petak diratakan secara adaptif untuk memperjelas kontras lokal.
    - `clip_limit` memotong puncak histogram sebelum pemerataan agar penguatan kontras
      tidak berlebihan dan derau pada area homogen tidak ikut menguat drastis.
    - Catatan: CLAHE adalah metode peningkatan kontras (bukan peredam derau utama),
      sehingga jika diterapkan langsung pada citra berderau nilai PSNR bisa menurun.
    """
    _validate_image(image)
    grid = max(int(tile_grid_size), 2)
    t0 = time.perf_counter()
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(grid, grid))
    out = clahe.apply(image)
    ms = (time.perf_counter() - t0) * 1000.0
    return out, ms


def run_all_methods(
    noisy_image,
    median_ksize=5,
    bilateral_d=9,
    bilateral_sigma_color=75.0,
    bilateral_sigma_space=75.0,
    clahe_clip_limit=2.0,
    clahe_grid_size=8,
):
    """Menjalankan ketiga metode pada citra berderau yang sama untuk komparasi objektif."""
    _validate_image(noisy_image)
    med_img, med_ms = apply_median_filter(noisy_image, median_ksize)
    bil_img, bil_ms = apply_bilateral_filter(
        noisy_image, bilateral_d, bilateral_sigma_color, bilateral_sigma_space
    )
    clahe_img, clahe_ms = apply_clahe(noisy_image, clahe_clip_limit, clahe_grid_size)

    return {
        "Median Filter": {"image": med_img, "elapsed_ms": med_ms},
        "Bilateral Filter": {"image": bil_img, "elapsed_ms": bil_ms},
        "CLAHE": {"image": clahe_img, "elapsed_ms": clahe_ms},
    }
