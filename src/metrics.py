"""Modul evaluasi kuantitatif kualitas citra: MSE, PSNR, dan SSIM.

Seluruh metrik di bawah termasuk kategori Full-Reference Image Quality Assessment
(FR-IQA), artinya citra hasil pemrosesan selalu dibandingkan terhadap citra acuan
(ground truth) yang berukuran dan berformat sama.
"""

import cv2
import numpy as np


def _validate_pair(ref, target):
    """Memastikan citra acuan dan citra uji valid serta memiliki dimensi identik."""
    for name, img in (("ref", ref), ("target", target)):
        if not isinstance(img, np.ndarray):
            raise TypeError(f"Citra {name} harus berupa numpy.ndarray.")
        if img.dtype != np.uint8 or img.ndim != 2 or min(img.shape, default=0) < 1:
            raise ValueError(f"Citra {name} harus berupa grayscale 8-bit dengan dimensi tidak kosong.")
    if ref.shape != target.shape:
        raise ValueError(f"Ukuran citra tidak sama: {ref.shape} vs {target.shape}.")


def compute_mse(ref, target):
    """Menghitung Mean Squared Error (MSE).

    Rumus: MSE = (1 / (M * N)) * sum((I_ref - I_target)^2)
    Arti teknis: rata-rata kuadrat selisih intensitas piksel. Nilai mendekati 0
    menunjukkan kesalahan rekonstruksi yang semakin kecil.
    """
    _validate_pair(ref, target)
    diff = ref.astype(np.float64) - target.astype(np.float64)
    return float(np.mean(diff ** 2))


def compute_psnr(ref, target, max_val=255.0):
    """Menghitung Peak Signal-to-Noise Ratio (PSNR) dalam satuan desibel (dB).

    Rumus: PSNR = 10 * log10(MAX^2 / MSE), dengan MAX = 255 untuk citra 8-bit.
    Arti teknis: mengukur fidelitas sinyal hasil penyaringan dalam skala logaritmik.
    Semakin tinggi nilai dB, semakin dekat citra hasil terhadap citra acuan.
    """
    mse = compute_mse(ref, target)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((max_val ** 2) / mse))


def compute_ssim(ref, target, data_range=255.0):
    """Menghitung Structural Similarity Index (SSIM) pada rentang 0 sampai 1.

    Prinsip algoritma (Wang dkk., 2004):
    - Menggeser jendela Gaussian 11x11 (sigma = 1.5) untuk membandingkan tiga aspek
      yang lebih sesuai dengan persepsi mata manusia:
      1. Luminansi (rata-rata intensitas lokal mu1, mu2)
      2. Kontras (variansi lokal sigma1^2, sigma2^2)
      3. Struktur tepi (kovariansi lokal sigma12)
    - Konstanta stabilisasi C1 = (0.01 * L)^2 dan C2 = (0.03 * L)^2 mencegah
      pembagian mendekati nol pada area yang sangat datar.
    - Nilai mendekati 1.0 berarti struktur visual citra hampir identik dengan acuan.
    """
    _validate_pair(ref, target)
    img1 = ref.astype(np.float64)
    img2 = target.astype(np.float64)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / den))


def evaluate_enhancement(ref, processed, elapsed_ms=0.0):
    """Menggabungkan seluruh metrik evaluasi kualitas citra dan waktu pemrosesan."""
    return {
        "PSNR (dB)": round(compute_psnr(ref, processed), 4),
        "SSIM": round(compute_ssim(ref, processed), 4),
        "MSE": round(compute_mse(ref, processed), 4),
        "Waktu (ms)": round(float(elapsed_ms), 3),
    }
