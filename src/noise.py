"""Modul pembangkit derau sintetis untuk simulasi gangguan pada citra X-Ray.

Dalam mata kuliah Pengolahan Citra Digital, pengujian filter penyaringan
memerlukan citra acuan (ground truth) yang diberi derau secara terkontrol agar
tingkat pemulihan kualitas sinyal (MSE, PSNR, SSIM) dapat diukur secara objektif.
"""

import numpy as np


def _validate_image(image):
    """Memastikan masukan adalah citra grayscale 8-bit (uint8, rentang 0-255)."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Citra harus berupa numpy.ndarray.")
    if image.dtype != np.uint8 or image.ndim != 2 or min(image.shape, default=0) < 1:
        raise ValueError("Citra harus berupa grayscale 8-bit dengan dimensi tidak kosong.")


def add_gaussian_noise(image, sigma=20.0, seed=42):
    """Menambahkan derau aditif Gaussian pada citra grayscale.

    Model matematis:
        I'(x, y) = clip(I(x, y) + N(0, sigma^2), 0, 255)

    Arti teknis:
    - Derau Gaussian memodelkan fluktuasi acak yang menyebar merata di seluruh
      piksel (sering menyerupai butiran halus/pasir akibat derau elektronik sensor).
    - `sigma` (simpangan baku) menentukan kekuatan derau: makin besar nilainya,
      makin lebar sebaran gangguan intensitasnya.
    - `seed` mengunci urutan bilangan acak agar pola derau selalu identik
      setiap percobaan diulang (eksperimen bersifat deterministik & adil).
    """
    _validate_image(image)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, float(sigma), image.shape)
    result = np.clip(image.astype(np.float64) + noise, 0, 255)
    return result.astype(np.uint8)


def add_salt_and_pepper_noise(image, amount=0.05, salt_ratio=0.5, seed=42):
    """Menambahkan derau impuls (Salt-and-Pepper) pada citra grayscale.

    Arti teknis:
    - Derau impuls mengganti sebagian piksel secara acak menjadi nilai ekstrem:
      255 (putih pekat = 'salt') dan 0 (hitam pekat = 'pepper').
    - `amount` menentukan proporsi piksel yang rusak (misal 0.05 = 5% piksel).
    - `salt_ratio = 0.5` membagi jumlah titik putih dan hitam secara seimbang.
    """
    _validate_image(image)
    rng = np.random.default_rng(seed)
    result = image.copy()
    amount = float(np.clip(amount, 0.0, 0.5))
    rand_map = rng.random(image.shape)

    result[rand_map < (amount * salt_ratio)] = 255
    result[(rand_map >= (amount * salt_ratio)) & (rand_map < amount)] = 0
    return result


def apply_noise(image, noise_type="gaussian", intensity=20.0, seed=42):
    """Antarmuka terpadu untuk memilih jenis derau sesuai skenario pengujian."""
    _validate_image(image)
    mode = noise_type.strip().lower()
    if mode == "gaussian":
        return add_gaussian_noise(image, sigma=intensity, seed=seed)
    if mode in ("salt_pepper", "salt_and_pepper", "sp"):
        return add_salt_and_pepper_noise(image, amount=intensity, seed=seed)
    if mode == "none":
        return image.copy()
    raise ValueError(f"Jenis derau tidak dikenal: {noise_type}")
