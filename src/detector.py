"""Modul analisis kualitas citra otomatis, pemilihan filter, dan klasifikasi MobileNetV2 + Grad-CAM.

Alur teknis modul ini mencakup tiga tahapan:
1. Analisis kualitas citra (`analyze_image_quality`):
   - Mendeteksi rasio piksel impuls ekstrem (indikasi derau Salt-and-Pepper).
   - Mengestimasi simpangan baku derau halus (Gaussian) menggunakan pendekatan
     Median Absolute Deviation (MAD) pada respons operator Laplacian.
   - Menghitung simpangan baku intensitas area objek untuk mendeteksi kontras rendah.
2. Penyaringan adaptif (`auto_enhance_image`):
   - Memilih dan menerapkan filter klasik yang paling sesuai (Median, Bilateral, atau CLAHE).
3. Klasifikasi citra & pemetaan atensi spasial (`XRayGradCAMDetector`):
   - Menggunakan arsitektur MobileNetV2 yang dilatih pada dataset publik Chest X-Ray.
   - Menghitung Grad-CAM (Gradient-weighted Class Activation Mapping) pada peta fitur
     konvolusi terakhir (`feat.retain_grad()`) untuk memvisualisasikan area paru yang
     paling memengaruhi skor prediksi kelas, lalu mengekstrak kotak pembatas (bounding box)
     dari kontur aktivasi tertinggi.

Catatan: seluruh keluaran ditujukan untuk pembelajaran dan evaluasi teknis non-klinis.
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

from src.filters import apply_bilateral_filter, apply_clahe, apply_median_filter

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "xray_mobilenetv2.pt"
CLASS_NAMES = ("NORMAL", "PNEUMONIA")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Empirically fitted thresholds on 3 synthetic phantoms only; no clinical calibration.
def load_heuristic_thresholds() -> dict[str, float]:
    fallback = {"impulse_ratio":0.0054,"sigma_proxy":2.225,"contrast_spread":152.5}
    path = Path(__file__).resolve().parent / "heuristic_thresholds.json"
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        obj = parsed.get("thresholds", {})
        return {key:float(obj.get(key, value)) for key,value in fallback.items()}
    except (OSError,ValueError,TypeError,AttributeError):
        return fallback

HEURISTIC_THRESHOLDS = load_heuristic_thresholds()

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    models = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def analyze_image_quality(gray_img: np.ndarray) -> dict[str, Any]:
    """Heuristic indicators, not calibrated radiographic noise measurements.

    High-frequency Haar HH coefficient has unit standard deviation for i.i.d.
    pixel noise (the four coefficients each have magnitude 1/2). Restrict
    measurement to smooth regions to reduce anatomical edges as confounders.
    This is still a *proxy*, particularly on already compressed radiographs.
    """
    if not isinstance(gray_img, np.ndarray) or gray_img.ndim != 2:
        raise ValueError("Analisis otomatis memerlukan citra grayscale 2D")
    img_u8 = np.asarray(gray_img, dtype=np.uint8)
    med3 = cv2.medianBlur(img_u8, 3)
    residual = np.abs(img_u8.astype(np.int16) - med3.astype(np.int16))
    extreme = (img_u8 <= 2) | (img_u8 >= 253)
    impulse_ratio = float(np.mean(extreme & (residual > 55)))
    f = img_u8.astype(np.float32)
    hh = (f[:-1,:-1] - f[:-1,1:] - f[1:,:-1] + f[1:,1:]) / 2.0
    smooth = cv2.GaussianBlur(f,(5,5),1.0)
    sm_hh = (smooth[:-1,:-1] - smooth[:-1,1:] - smooth[1:,:-1] + smooth[1:,1:])/2.0
    threshold = np.percentile(np.abs(sm_hh), 65)
    flat = np.abs(sm_hh) <= max(float(threshold), 1e-6)
    sample = hh[flat]
    if sample.size < 32:
        sample = hh.ravel()
    sigma_est = float(np.median(np.abs(sample - np.median(sample))) * 1.4826)
    p05,p95=np.percentile(img_u8,[5,95])
    contrast_spread = float(p95-p05)
    foreground=img_u8[img_u8>12]
    contrast_std = float(np.std(foreground)) if foreground.size>100 else float(np.std(img_u8))
    low_contrast=contrast_spread < HEURISTIC_THRESHOLDS["contrast_spread"]
    impulse=impulse_ratio >= HEURISTIC_THRESHOLDS["impulse_ratio"]
    gaussian=(sigma_est >= HEURISTIC_THRESHOLDS["sigma_proxy"]) and not impulse
    flags={"impuls":impulse,"gaussian":gaussian,"kontras_rendah":low_contrast}
    if impulse:
        condition, rec = "Indikasi Derau Impuls", "Median Filter"
    elif gaussian:
        condition, rec = "Indikasi Derau Halus", "Bilateral Filter"
    elif low_contrast:
        condition, rec = "Indikasi Kontras Rendah", "CLAHE"
    else:
        condition, rec = "Belum Ada Gangguan Dominan", "Tanpa Filter Tambahan"
    reason=(f"Indikator impuls {impulse_ratio*100:.2f}%; proxy sigma derau {sigma_est:.1f}; "
            f"rentang persentil 5–95 {contrast_spread:.1f}/255. "
            f"Rekomendasi heuristik: {rec}; indikator dapat dipengaruhi tekstur, tepi, dan kompresi gambar.")
    return {"condition":condition,"recommended_filter":rec,"reason":reason,
            "impulse_ratio":round(impulse_ratio,4),"sigma_est":round(sigma_est,2),
            "contrast_std":round(contrast_std,2),"contrast_spread":round(contrast_spread,2),
            "indicators":flags,"uncertain":True,
            "uncertainty_note":"Estimasi heuristik tidak dikalibrasi untuk akuisisi X-Ray nyata; validasi manual diperlukan."}


def auto_enhance_image(gray_img: np.ndarray) -> dict[str, Any]:
    """Menjalankan analisis kualitas lalu menerapkan filter rekomendasi secara otomatis."""
    info = analyze_image_quality(gray_img)
    rec = info["recommended_filter"]
    if rec == "Median Filter":
        enhanced, ms = apply_median_filter(gray_img, ksize=5)
    elif rec == "Bilateral Filter":
        enhanced, ms = apply_bilateral_filter(gray_img, diameter=9, sigma_color=75.0, sigma_space=75.0)
    elif rec == "CLAHE":
        enhanced, ms = apply_clahe(gray_img, clip_limit=2.0, tile_grid_size=8)
    else:
        enhanced, ms = gray_img.copy(), 0.0

    return {
        **info,
        "enhanced_image": enhanced,
        "filter_ms": round(float(ms), 2),
    }


def build_mobilenetv2(num_classes: int = 2):
    """Membangun arsitektur MobileNetV2 dengan kepala klasifikasi 2 kelas."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("Pustaka PyTorch/torchvision belum terpasang.")
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.25),
        nn.Linear(in_features, num_classes),
    )
    # Nonaktifkan operasi inplace pada ReLU6 agar gradien Grad-CAM selalu aman dihitung
    for module in model.modules():
        if hasattr(module, "inplace"):
            module.inplace = False
    return model


def _preprocess_for_cnn(gray_img: np.ndarray, size: int = 224):
    """Mengubah citra grayscale 8-bit menjadi tensor RGB 224x224 ternormalisasi ImageNet."""
    resized = cv2.resize(gray_img, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    norm = (rgb - mean) / std
    chw = np.transpose(norm, (2, 0, 1))[None, ...]
    return torch.from_numpy(chw)


def extract_focus_boxes(
    cam_01: np.ndarray,
    img_shape: tuple[int, int],
    threshold: float = 0.56,
    max_boxes: int = 2,
) -> list[tuple[int, int, int, int]]:
    """Mengekstrak kotak pembatas (bounding box) dari kontur aktivasi tertinggi Grad-CAM."""
    h, w = img_shape[:2]
    cam_resized = cv2.resize(cam_01.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    mask = (cam_resized >= threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = h * w * 0.015

    scored = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < min_area:
            continue
        peak = float(cam_resized[y : y + bh, x : x + bw].max())
        scored.append((peak * area, (x, y, x + bw, y + bh)))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in scored[:max_boxes]]


def overlay_heatmap(gray_img: np.ndarray, cam_01: np.ndarray, alpha: float = 0.38) -> np.ndarray:
    """Memadukan peta panas Grad-CAM (skala 0..1) di atas citra grayscale X-Ray."""
    h, w = gray_img.shape[:2]
    cam_resized = cv2.resize(cam_01.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    base_rgb = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(base_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0.0)


def draw_detection_overlay(
    gray_img: np.ndarray,
    cam_01: np.ndarray,
    label: str,
    confidence: float,
    view_mode: str = "both",
    alpha: float = 0.38,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Menggambar kotak area fokus dan label skor di atas citra X-Ray (dengan batas tepi aman)."""
    h, w = gray_img.shape[:2]
    boxes = extract_focus_boxes(cam_01, (h, w))

    if view_mode == "heatmap":
        return overlay_heatmap(gray_img, cam_01, alpha=alpha), boxes

    canvas = (
        overlay_heatmap(gray_img, cam_01, alpha=alpha)
        if view_mode == "both"
        else cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)
    )

    is_alert = "PNEUMONIA" in label.upper() or "KEPADATAN" in label.upper()
    box_color = (234, 88, 12) if is_alert else (16, 185, 129)
    thickness = max(2, int(round(min(h, w) / 180)))
    corner_len = max(14, int(round(min(h, w) / 22)))

    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thickness, cv2.LINE_AA)
        ct = thickness + 2
        cl = min(corner_len, (x2 - x1) // 3, (y2 - y1) // 3)
        for (px, py, dx, dy) in [
            (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
        ]:
            cv2.line(canvas, (px, py), (px + dx * cl, py), box_color, ct, cv2.LINE_AA)
            cv2.line(canvas, (px, py), (px, py + dy * cl), box_color, ct, cv2.LINE_AA)

        if idx == 0:
            tag = f"{label} ({confidence:.1f}%)"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.42, min(h, w) / 780.0)
            (tw, th), _ = cv2.getTextSize(tag, font, font_scale, 2)
            pad_x, pad_y = 8, 5
            pill_w = tw + 2 * pad_x
            pill_h = th + 2 * pad_y
            # Jaga agar label tidak pernah terpotong di tepi kanan atau atas gambar
            bx1 = max(2, min(x1, w - pill_w - 2))
            bx2 = min(w - 2, bx1 + pill_w)
            by1 = max(2, y1 - pill_h)
            by2 = min(h - 2, by1 + pill_h)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), box_color, -1)
            cv2.putText(
                canvas, tag, (bx1 + pad_x, by2 - pad_y),
                font, font_scale, (255, 255, 255), 1, cv2.LINE_AA,
            )

    return canvas, boxes


class XRayGradCAMDetector:
    """Mesin inferensi MobileNetV2 + Grad-CAM dengan pemetaan klasik cadangan."""

    def __init__(self, model_path: Path | str | None = None, model_bytes: bytes | None = None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.mode = "classic_analysis"
        self.status_message = ""
        self.class_names = list(CLASS_NAMES)
        self.model = None
        self.device = "cpu"
        self._load_model(model_bytes=model_bytes)

    def _load_model(self, model_bytes: bytes | None = None) -> None:
        if not TORCH_AVAILABLE:
            self.mode = "classic_analysis"
            self.status_message = (
                "Berjalan pada mode pemetaan intensitas klasik (PyTorch belum terpasang di perangkat ini)."
            )
            return

        if model_bytes is None and not self.model_path.exists():
            self.mode = "classic_analysis"
            self.status_message = (
                f"Berkas bobot `{self.model_path.name}` belum tersedia di folder `models/`. "
                "Aplikasi menampilkan pemetaan intensitas lokal klasik."
            )
            return

        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            source = io.BytesIO(model_bytes) if model_bytes is not None else str(self.model_path)
            # Never execute arbitrary pickle objects from an untrusted checkpoint.
            checkpoint = torch.load(source, map_location="cpu", weights_only=True)

            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
                names = checkpoint.get("class_names", CLASS_NAMES)
                if not isinstance(names, (tuple,list)) or tuple(names) != CLASS_NAMES:
                    raise ValueError("Checkpoint harus menggunakan kelas NORMAL dan PNEUMONIA berurutan")
                self.class_names = list(names)
            elif isinstance(checkpoint, dict):
                state_dict = checkpoint
            else:
                raise ValueError("Format berkas bobot tidak dikenali.")

            if not isinstance(state_dict, dict) or not state_dict or not all(isinstance(k, str) for k in state_dict):
                raise ValueError("state_dict checkpoint tidak valid")
            model = build_mobilenetv2(num_classes=len(self.class_names))
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()
            self.model = model
            self.mode = "cnn_gradcam"
            self.status_message = (
                f"Model klasifikasi MobileNetV2 dan pemetaan Grad-CAM aktif ({self.device.upper()})."
            )
        except Exception as exc:
            self.model = None
            self.mode = "classic_analysis"
            self.status_message = (
                "Model tidak dapat dimuat secara aman; menggunakan analisis intensitas klasik. "
                f"Detail teknis: {type(exc).__name__}."
            )

    def _predict_cnn(self, gray_img: np.ndarray, alpha: float = 0.38, view_mode: str = "both") -> dict[str, Any]:
        """Menjalankan inferensi MobileNetV2 serta menghitung peta aktivasi Grad-CAM."""
        t0 = time.perf_counter()
        with torch.enable_grad():
            inp = _preprocess_for_cnn(gray_img).to(self.device)
            self.model.zero_grad(set_to_none=True)

            # Ekstrak peta fitur konvolusi terakhir dan simpan gradiennya untuk Grad-CAM
            feat = self.model.features(inp)
            feat.retain_grad()
            pooled = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
            logits = self.model.classifier(pooled)

            probs = F.softmax(logits, dim=1)[0]
            pred_idx = int(torch.argmax(probs).item())
            logits[0, pred_idx].backward()

            # Bobot kanal Grad-CAM: rata-rata spasial gradien terhadap peta fitur
            act = feat.detach()[0]
            grad = feat.grad.detach()[0]
            weights = grad.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
            if cam.max() > 1e-8:
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            else:
                cam = np.zeros_like(cam)

            prob_list = probs.detach().cpu().numpy().tolist()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        raw_label = self.class_names[pred_idx]
        label = "Indikasi Pneumonia" if raw_label.upper() == "PNEUMONIA" else "Normal"
        conf = round(float(prob_list[pred_idx]) * 100.0, 2)
        prob_map = {
            ("Indikasi Pneumonia" if self.class_names[i].upper() == "PNEUMONIA" else "Normal"): round(
                float(prob_list[i]) * 100.0, 2
            )
            for i in range(len(self.class_names))
        }
        overlay, boxes = draw_detection_overlay(gray_img, cam, label, conf, view_mode=view_mode, alpha=alpha)
        return {
            "mode": "cnn_gradcam",
            "label": label,
            "confidence": conf,
            "probs": prob_map,
            "heatmap": cam,
            "overlay": overlay,
            "boxes": boxes,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def _predict_classic(self, gray_img: np.ndarray, alpha: float = 0.38, view_mode: str = "both") -> dict[str, Any]:
        """Pemetaan kepadatan intensitas lokal klasik berbasis OpenCV."""
        t0 = time.perf_counter()
        img_f = gray_img.astype(np.float32) / 255.0
        smooth = cv2.GaussianBlur(img_f, (21, 21), 5.0)
        local_detail = cv2.absdiff(img_f, smooth)
        lap = np.abs(cv2.Laplacian(img_f, cv2.CV_32F, ksize=3))
        noise_proxy = float(np.mean(lap))

        h, w = img_f.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        radial = np.exp(-(((xx - w / 2.0) / (w * 0.34)) ** 2 + ((yy - h / 2.0) / (h * 0.36)) ** 2))

        sal = cv2.GaussianBlur(smooth * 0.65 + local_detail * 1.4, (31, 31), 7.0) * radial
        if sal.max() > 1e-8:
            cam = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
        else:
            cam = np.zeros_like(sal)

        stability = round(float(np.clip(100.0 * np.exp(-noise_proxy * 3.2), 12.0, 98.5)), 2)
        high_opacity_ratio = float(np.mean((cam > 0.65) & (img_f > 0.50)))
        label = "Kepadatan Lokal Tinggi" if high_opacity_ratio > 0.08 else "Sebaran Intensitas Merata"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        overlay, boxes = draw_detection_overlay(gray_img, cam, label, stability, view_mode=view_mode, alpha=alpha)

        return {
            "mode": "classic_analysis",
            "label": label,
            "confidence": stability,  # heuristic signal score, NEVER a clinical confidence
            "probs": {},
            "signal_stability": stability,
            "heatmap": cam,
            "overlay": overlay,
            "boxes": boxes,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def predict(self, gray_img: np.ndarray, alpha: float = 0.38, view_mode: str = "both") -> dict[str, Any]:
        if self.mode == "cnn_gradcam" and self.model is not None:
            return self._predict_cnn(gray_img, alpha=alpha, view_mode=view_mode)
        return self._predict_classic(gray_img, alpha=alpha, view_mode=view_mode)

    def compare_pipeline(
        self,
        ref: np.ndarray,
        noisy: np.ndarray,
        outputs: dict[str, dict[str, Any]],
        alpha: float = 0.38,
        view_mode: str = "both",
    ) -> dict[str, dict[str, Any]]:
        """Membandingkan hasil deteksi pada citra asli, berderau, dan ketiga hasil filter."""
        variants = [
            ("Citra Asli", ref),
            ("Citra Berderau", noisy),
            ("Median Filter", outputs["Median Filter"]["image"]),
            ("Bilateral Filter", outputs["Bilateral Filter"]["image"]),
            ("CLAHE", outputs["CLAHE"]["image"]),
        ]
        return {name: self.predict(img, alpha=alpha, view_mode=view_mode) for name, img in variants}
