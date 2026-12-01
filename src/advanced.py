"""Optional classical pipelines and supplementary *technical* image-quality metrics.

CNR requires a user-selected object/background ROI. Global contrast and Tenengrad
are not equivalent to diagnostic usefulness and may increase with noise.
"""
from __future__ import annotations
import time
import cv2
import numpy as np
from src.filters import apply_median_filter, apply_bilateral_filter, apply_clahe

PIPELINE_NAMES = ("Median → CLAHE", "Bilateral → CLAHE")

def combined_pipeline(image: np.ndarray, method: str, median_ksize: int = 5,
                      bilateral_d: int = 9, sigma_color: float = 75.0,
                      sigma_space: float = 75.0, clip_limit: float = 2.0,
                      grid: int = 8) -> tuple[np.ndarray, float]:
    """Denoise first, then enhance local contrast; return total elapsed ms."""
    if method not in PIPELINE_NAMES:
        raise ValueError(f"Pipeline tidak tersedia: {method}")
    t = time.perf_counter()
    if method.startswith("Median"):
        denoised, _ = apply_median_filter(image, median_ksize)
    else:
        denoised, _ = apply_bilateral_filter(image, bilateral_d, sigma_color, sigma_space)
    output, _ = apply_clahe(denoised, clip_limit, grid)
    return output, (time.perf_counter() - t) * 1000

def rms_contrast(img: np.ndarray) -> float:
    """Global RMS contrast on normalized [0,1] pixel intensity."""
    return float(np.std(img.astype(np.float64) / 255.0))

def entropy_bits(img: np.ndarray) -> float:
    """Shannon entropy in bits per pixel (8-bit input)."""
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1)
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())

def tenengrad(img: np.ndarray) -> float:
    """Mean squared Sobel gradient magnitude (sharpness proxy)."""
    v = img.astype(np.float32)
    gx = cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))

def edge_preservation_index(ref: np.ndarray, result: np.ndarray) -> float:
    """Pearson correlation of Sobel magnitudes; *not* clinical edge fidelity."""
    if ref.shape != result.shape:
        raise ValueError("Ukuran gambar tidak sama")
    def grad(a):
        f = a.astype(np.float32)
        x = cv2.Sobel(f, cv2.CV_32F, 1, 0)
        y = cv2.Sobel(f, cv2.CV_32F, 0, 1)
        return cv2.magnitude(x, y).ravel().astype(np.float64)
    a,b = grad(ref),grad(result)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 1.0 if np.allclose(a,b) else 0.0
    return float(np.corrcoef(a,b)[0,1])

def contrast_to_noise_ratio(image: np.ndarray, object_roi: tuple[int,int,int,int],
                            background_roi: tuple[int,int,int,int]) -> float:
    """CNR = |mean(object)-mean(background)| / std(background).

    ROI coordinates are x1,y1,x2,y2; validates bounds and nonempty masks.
    """
    if image.ndim != 2:
        raise ValueError("CNR memerlukan grayscale")
    h,w=image.shape
    def roi(bounds):
        x1,y1,x2,y2=map(int,bounds)
        if not (0<=x1<x2<=w and 0<=y1<y2<=h):
            raise ValueError("ROI di luar batas atau kosong")
        return image[y1:y2,x1:x2].astype(np.float64)
    obj,background=roi(object_roi),roi(background_roi)
    noise=background.std()
    return float(abs(obj.mean()-background.mean())/noise) if noise>1e-9 else float('inf')

def supplemental_metrics(ref: np.ndarray, img: np.ndarray) -> dict[str,float]:
    return {"Kontras RMS":round(rms_contrast(img),5),"Entropi (bit)":round(entropy_bits(img),4),
            "Tenengrad":round(tenengrad(img),3),"Korelasi Tepi":round(edge_preservation_index(ref,img),4)}
