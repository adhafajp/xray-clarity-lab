"""XRay Clarity Lab | dashboard UI/UX for the existing image-processing pipeline.

UI changes are self-contained: algorithms remain in src/noise.py, src/filters.py,
and src/metrics.py. The reference image is only a visual inspiration.
"""
from __future__ import annotations

import base64
import hashlib
import json
import zipfile
from datetime import datetime, timezone
import io
import os
from html import escape
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, UnidentifiedImageError

from src.filters import run_all_methods
from src.metrics import evaluate_enhancement
from src.noise import apply_noise
from src.sample_generator import create_default_samples
from src.detector import XRayGradCAMDetector, auto_enhance_image, draw_detection_overlay, DEFAULT_MODEL_PATH
from src.dicom_io import read_dicom_grayscale
from ui.theme import PALETTES, apply_dashboard_theme
from ui.before_after import before_after_view
from ui.guide import render_guide_tab
from ui.autoscan_sources import resolve_sidebar_image, autoscan_fingerprint

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "data" / "sample_xray"
XRAY_TULANG_SAMPLE = SAMPLE_DIR / "xray_toraks_asli.jpg"
MAX_UPLOAD_MB = 20
METHODS = ("Median Filter", "Bilateral Filter", "CLAHE")



@st.cache_data(show_spinner=False, max_entries=32)
def load_gray_bytes(raw_bytes: bytes, filename: str = "") -> np.ndarray:
    if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"Ukuran berkas maksimal {MAX_UPLOAD_MB} MB.")
    if filename.lower().endswith(".dcm"):
        return read_dicom_grayscale(raw_bytes)
    try:
        Image.MAX_IMAGE_PIXELS = 32_000_000
        with Image.open(io.BytesIO(raw_bytes)) as image:
            image.verify()
        with Image.open(io.BytesIO(raw_bytes)) as image:
            # Use the same 8-bit grayscale representation as the original project.
            result = np.asarray(image.convert("L"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Berkas tidak dapat dibaca sebagai PNG/JPG yang valid.") from exc
    if result.ndim != 2 or min(result.shape) < 16:
        raise ValueError("Citra harus berukuran minimal 16 × 16 piksel.")
    return result


@st.cache_data(show_spinner=False, max_entries=16)
def load_gray_file(path: str, modified_ns: int, file_size: int) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Citra tidak ditemukan: {path}")
    if image.ndim != 2 or image.dtype != np.uint8 or min(image.shape) < 16:
        raise ValueError("Citra contoh harus grayscale 8-bit dan minimal 16 piksel.")
    return image


def get_samples() -> list[Path]:
    files = sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if SAMPLE_DIR.exists() else []
    if not files:
        files = create_default_samples(SAMPLE_DIR)
    # Prefer the known synthetic phantoms; JPG provenance is not verified.
    files.sort(key=lambda p: (0 if p.name.startswith("sample_xray_") else 1, p.name.lower()))
    return files


def fig_to_bytes(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    buffer.seek(0)
    return buffer.getvalue()


def png_b64(image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Gagal mengonversi citra untuk tampilan.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def safe_label(value: object) -> str:
    return escape(str(value), quote=True)


def metric_string(value: float, places: int = 2) -> str:
    if not np.isfinite(value):
        return "∞" if value > 0 else "—"
    return f"{value:.{places}f}"




def heading(title: str, subtitle: str, chip: str = "") -> None:
    optional = f'<span class="section-chip">{safe_label(chip)}</span>' if chip else ""
    st.markdown(
        f'<div class="section-heading"><div><h2>{safe_label(title)}</h2>'
        f'<p>{safe_label(subtitle)}</p></div>{optional}</div>',
        unsafe_allow_html=True,
    )


def flip_dashboard_theme() -> None:
    """Switch theme without keeping the original CSS-dependent toggle widget."""
    st.session_state["dark_mode"] = not st.session_state.get("dark_mode", False)


def dashboard_toolbar() -> None:
    """Display branding and the real Streamlit theme control in one visible row."""
    title_col, theme_col = st.columns([5, 1.3], gap="medium", vertical_alignment="center")
    with title_col:
        st.markdown(
            '<div class="topbar"><div><div class="eyebrow">XRAY CLARITY LAB</div>'
            '<div class="crumb">Pengolahan Citra Digital &nbsp;/&nbsp; Penyaringan &amp; Evaluasi Citra X-Ray</div>'
            '</div><span class="top-pill">● &nbsp; EVALUASI NON-KLINIS</span></div>',
            unsafe_allow_html=True,
        )
    with theme_col:
        # The button is a real Streamlit control. Its CSS draws a high-contrast switch track.
        # It does not rely on the BaseWeb DOM shape used internally by st.toggle().
        next_mode_label = "☀️ Mode Terang" if st.session_state["dark_mode"] else "🌙 Mode Gelap"
        with st.container(key="theme_toggle_control"):
            st.button(
                next_mode_label,
                key="theme_mode_button",
                help="Beralih ke mode terang" if st.session_state["dark_mode"] else "Beralih ke mode gelap",
                on_click=flip_dashboard_theme,
                width="stretch",
            )


def dashboard_hero(ref_image: np.ndarray) -> None:
    visual = png_b64(ref_image)
    st.markdown(
        '<div class="hero"><div class="hero-copy">'
        '<div class="hero-kicker">PENGOLAHAN CITRA MEDIS &nbsp; / &nbsp; 2026</div>'
        '<h1>Penyaringan Citra X-Ray.<br>Evaluasi Kualitas Terukur.</h1>'
        '<div class="hero-desc">Bandingkan filter Median, Bilateral, dan CLAHE pada citra X-Ray berderau, '
        'ukur fidelitas sinyal (PSNR, SSIM, MSE), serta amati pengaruhnya pada klasifikasi citra.</div>'
        '<div class="hero-tags"><span>3 FILTER KLASIK</span><span>2 JENIS DERAU</span>'
        '<span>PEMBELAJARAN NON-KLINIS</span></div></div>'
        f'<div class="hero-visual"><img src="data:image/png;base64,{visual}" alt="Preview citra uji"></div></div>',
        unsafe_allow_html=True,
    )


def stat_card(title: str, value: str, footer: str, glyph: str, accent: str) -> str:
    return (
        f'<div class="stat-card" style="--stat-accent:{accent}"><div class="stat-top">'
        f'<span>{safe_label(title)}</span><span class="stat-symbol">{safe_label(glyph)}</span></div>'
        f'<div class="stat-value" title="{safe_label(value)}">{safe_label(value)}</div>'
        f'<div class="stat-footer" title="{safe_label(footer)}">{safe_label(footer)}</div></div>'
    )


def render_stats(ref: np.ndarray, img_name: str, df: pd.DataFrame, theme: str) -> None:
    p = PALETTES[theme]
    only_methods = df[df["Metode"].isin(METHODS)]
    best_psnr = only_methods.loc[only_methods["PSNR (dB)"].idxmax()]
    best_ssim = only_methods.loc[only_methods["SSIM"].idxmax()]
    fastest = only_methods.loc[only_methods["Waktu (ms)"].idxmin()]
    cards = [
        stat_card("CITRA UJI", f"{ref.shape[1]} × {ref.shape[0]}", img_name, "▣", p["accent"]),
        stat_card("PSNR TERTINGGI", f"{metric_string(best_psnr['PSNR (dB)'])} dB", best_psnr["Metode"], "↗", p["blue"]),
        stat_card("SSIM TERTINGGI", metric_string(best_ssim["SSIM"], 4), best_ssim["Metode"], "◉", p["green"]),
        stat_card("WAKTU TERCEPAT (1 UJI)", f"{metric_string(fastest['Waktu (ms)'])} ms", fastest["Metode"], "⚡", p["amber"]),
    ]
    st.markdown('<div class="stats">' + "".join(cards) + '</div>', unsafe_allow_html=True)


def make_comparison_figure(ref, noisy, outputs, metrics_map, theme="light"):
    p = PALETTES[theme]
    items = [
        ("Citra Asli", ref, None),
        ("Berderau", noisy, metrics_map["Citra Berderau"]),
        *[(method, outputs[method]["image"], metrics_map[method]) for method in METHODS],
    ]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.8), dpi=130)
    fig.patch.set_facecolor(p["chart"])
    for ax, (label, img, m) in zip(axes, items):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.axis("off")
        ax.set_facecolor(p["chart"])
        ax.set_title(label if m is None else
                     f"{label}\nPSNR {metric_string(m['PSNR (dB)'])} dB | SSIM {m['SSIM']:.4f}",
                     fontsize=10 if m is None else 8.5, fontweight="bold", color=p["text"], pad=10)
    fig.tight_layout(pad=1.4)
    return fig


def make_metrics_chart(df, theme="light"):
    p = PALETTES[theme]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1), dpi=125)
    fig.patch.set_facecolor(p["chart"])
    colors = [p["muted"], "#6e5af2", "#38b5aa", "#f0a552"]
    labels = [("PSNR (dB)", "PSNR · Higher is better"),
              ("SSIM", "SSIM · Higher is better"),
              ("Waktu (ms)", "Processing time · Lower is better")]
    for ax, (column, title) in zip(axes, labels):
        ax.set_facecolor(p["chart"])
        raw = df[column].astype(float).to_numpy()
        finite = raw[np.isfinite(raw)]
        ceiling = max(1.0, float(np.max(finite)) * 1.20) if len(finite) else 1.0
        heights = [ceiling * .90 if (np.isposinf(v)) else max(0.0, v) for v in raw]
        bars = ax.bar(range(len(df)), heights, color=colors[:len(df)], width=.58, zorder=3)
        ax.set_title(title, fontsize=11, color=p["text"], fontweight="bold", pad=18)
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels([name.replace(" Filter", "").replace("Citra Berderau", "Berderau")
                            for name in df["Metode"]], rotation=16, ha="right", fontsize=8.5)
        ax.set_ylim(0, ceiling * 1.13)
        ax.tick_params(axis="both", colors=p["muted"], labelsize=8)
        ax.grid(axis="y", color=p["grid"], alpha=.85, zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for bar, val in zip(bars, raw):
            label = metric_string(val, 4 if column == "SSIM" else 2)
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ceiling * .02,
                    label, ha="center", va="bottom", fontsize=8, color=p["text"])
    fig.tight_layout(pad=2.2)
    return fig


def make_histogram_chart(ref, noisy, outputs, theme="light"):
    p = PALETTES[theme]
    fig, ax = plt.subplots(figsize=(12.5, 4.3), dpi=125)
    fig.patch.set_facecolor(p["chart"])
    ax.set_facecolor(p["chart"])
    series = [
        ("Citra Asli", ref, p["text"], "-"),
        ("Berderau", noisy, p["muted"], "--"),
        ("Median Filter", outputs["Median Filter"]["image"], "#7465f5", "-"),
        ("Bilateral Filter", outputs["Bilateral Filter"]["image"], "#36b8aa", "-"),
        ("CLAHE", outputs["CLAHE"]["image"], "#f0a453", "-"),
    ]
    for name, img, color, style in series:
        hist = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
        ax.plot(hist, label=name, color=color, linestyle=style, linewidth=1.8)
    ax.set_title("Distribusi intensitas piksel", color=p["text"], fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Intensitas · 0–255", color=p["muted"])
    ax.set_ylabel("Jumlah piksel", color=p["muted"])
    ax.set_xlim(0, 255)
    ax.grid(alpha=.8, color=p["grid"], linestyle="--")
    ax.tick_params(colors=p["muted"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend = ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=9)
    for text in legend.get_texts():
        text.set_color(p["text"])
    fig.tight_layout(pad=1.8)
    return fig




def selected_metrics_panel(method: str, metrics: dict, noise: str) -> None:
    descriptions = {
        "Median Filter": "Mengurangi derau impuls dengan nilai median piksel di sekitar titik yang diproses.",
        "Bilateral Filter": "Menghaluskan citra sambil mempertimbangkan jarak spasial dan perbedaan intensitas piksel.",
        "CLAHE": "Meningkatkan kontras lokal. Bukan metode denoising murni; PSNR rendah tidak selalu berarti implementasi salah.",
    }
    data = metrics[method]
    boxes = [
        ("PSNR", metric_string(data["PSNR (dB)"]) + " dB"),
        ("SSIM", metric_string(data["SSIM"], 4)),
        ("MSE", metric_string(data["MSE"])),
        ("WAKTU", metric_string(data["Waktu (ms)"]) + " ms"),
    ]
    mini = "".join(f'<div class="metric-mini"><span>{safe_label(name)}</span>'
                   f'<b>{safe_label(val)}</b></div>' for name, val in boxes)
    st.markdown(
        f'<div class="detail-panel"><div class="detail-eyebrow">FILTER YANG DIPILIH</div>'
        f'<div class="detail-title">{safe_label(method)}</div>'
        f'<div class="detail-copy">{safe_label(descriptions[method])}</div>'
        f'<div class="metric-pair">{mini}</div>'
        f'<div class="note-strip">Perhitungan menggunakan citra input sebelum derau buatan sebagai referensi. '
        f'Tampilan ini untuk evaluasi teknis, bukan diagnosis medis.</div></div>',
        unsafe_allow_html=True,
    )


def sidebar_controls(samples: list[Path]) -> dict | None:
    with st.sidebar:
        st.markdown(
            '<div class="brand-sidebar"><div class="brand-logo">XR</div>'
            '<div><div class="brand-name">clarity<span style="color:#ac9cff">lab</span></div>'
            '<div class="brand-sub">X-RAY IMAGE STUDIO</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-group">01 &nbsp; / &nbsp; SUMBER CITRA</div>', unsafe_allow_html=True)
        input_mode = st.radio("Sumber citra", ["Citra Contoh", "Upload Sendiri"], label_visibility="collapsed")
        uploaded, chosen_sample = None, None
        if input_mode == "Upload Sendiri":
            uploaded = st.file_uploader("Upload X-Ray (PNG/JPG/DICOM opsional)", type=["png", "jpg", "jpeg", "dcm"],
                                        help="Maksimum 20 MB per file. DICOM membutuhkan pydicom; input diubah ke grayscale 8-bit untuk eksperimen non-klinis.")
        else:
            chosen_sample = st.selectbox("Pilih citra contoh", samples,
                                         format_func=lambda path: path.stem.replace("sample_xray_", "").replace("_", " ").title())
        st.markdown('<div class="sidebar-group">02 &nbsp; / &nbsp; SIMULASI DERAU</div>', unsafe_allow_html=True)
        preset = st.selectbox("Preset eksperimen", ["Custom", "Gaussian Ringan", "Gaussian Berat", "Salt-and-Pepper Ringan", "Salt-and-Pepper Berat", "Kontras Rendah"], help="Pilih preset atau Custom untuk mengatur semuanya sendiri.")
        default_noise = "Salt-and-Pepper" if preset.startswith("Salt-and-Pepper") else ("Tanpa Derau" if preset == "Kontras Rendah" else "Gaussian")
        noise_choices = ["Gaussian", "Salt-and-Pepper", "Tanpa Derau"]
        noise_name = st.selectbox("Jenis derau", noise_choices, index=noise_choices.index(default_noise), key=f"noise_type_{preset}")
        noise_map = {"Gaussian": "gaussian", "Salt-and-Pepper": "salt_pepper", "Tanpa Derau": "none"}
        noise_type = noise_map[noise_name]
        if noise_type == "gaussian":
            noise_level = st.slider("Intensitas · Sigma", 5.0, 60.0, 5.0 if preset == "Gaussian Ringan" else (40.0 if preset == "Gaussian Berat" else 20.0), 1.0, key=f"sigma_{preset}")
        elif noise_type == "salt_pepper":
            noise_level = st.slider("Rasio piksel berderau", 0.01, 0.25, 0.01 if preset.endswith("Ringan") else (0.15 if preset.endswith("Berat") else 0.05), 0.01, format="%.2f", key=f"salt_{preset}")
        else:
            noise_level = 0.0
            st.caption("Tidak ada derau sintetis yang ditambahkan.")
        seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1,
                               help="Gunakan seed tetap agar hasil derau dapat direproduksi.")
        st.markdown('<div class="sidebar-group">03 &nbsp; / &nbsp; PARAMETER FILTER</div>', unsafe_allow_html=True)
        with st.expander("Median Filter", expanded=False):
            median_k = st.select_slider("Ukuran kernel (ganjil)", options=[3, 5, 7, 9, 11], value=5)
        with st.expander("Bilateral Filter", expanded=False):
            bilat_d = st.select_slider("Diameter", options=[5, 7, 9, 11, 15], value=9)
            bilat_sc = st.slider("Sigma color", 10.0, 150.0, 75.0, 5.0)
            bilat_ss = st.slider("Sigma space", 10.0, 150.0, 75.0, 5.0)
        with st.expander("CLAHE", expanded=False):
            clahe_clip = st.slider("Clip limit", 1.0, 8.0, 2.0, 0.5)
            clahe_grid = st.select_slider("Tile grid", options=[4, 8, 12, 16], value=8)
        st.markdown(
            '<div class="sidebar-foot">✦ <b>Catatan penelitian</b><br>'
            'Aplikasi membandingkan kualitas citra secara komputasional. '
            'Jangan gunakan hasilnya sebagai dasar diagnosis klinis.</div>',
            unsafe_allow_html=True,
        )
    if input_mode == "Upload Sendiri" and uploaded is None:
        return None
    try:
        if uploaded is not None:
            ref_img = load_gray_bytes(uploaded.getvalue(), uploaded.name)
            img_name = uploaded.name
        else:
            stat = chosen_sample.stat()
            ref_img = load_gray_file(str(chosen_sample), stat.st_mtime_ns, stat.st_size)
            img_name = chosen_sample.name
    except (ValueError, FileNotFoundError) as exc:
        st.error(str(exc))
        return None
    return {
        "ref": ref_img, "img_name": img_name, "noise_type": noise_type,
        "noise_name": noise_name, "noise_level": noise_level, "seed": int(seed),
        "filter_params": dict(
            median_ksize=median_k, bilateral_d=bilat_d,
            bilateral_sigma_color=bilat_sc, bilateral_sigma_space=bilat_ss,
            clahe_clip_limit=clahe_clip, clahe_grid_size=clahe_grid,
        ),
    }


def render_visual_tab(ref, noisy, outputs, metrics_map, img_name, noise_type, theme):
    heading("Perbandingan Sebelum & Sesudah", "Geser garis tengah untuk melihat perbedaan citra secara langsung.", "VISUAL")
    before_options = {"Citra Berderau": noisy, "Citra Asli": ref}
    controls_left, controls_right = st.columns(2)
    with controls_left:
        before_name = st.selectbox("Bandingkan dari", list(before_options), index=0)
    with controls_right:
        selected = st.selectbox("Hasil metode", list(METHODS), index=1)
    left, right = st.columns([1.73, 1.0], gap="medium")
    with left:
        before_after_view(before_options[before_name], outputs[selected]["image"], before_name, selected, theme)
    with right:
        selected_metrics_panel(selected, metrics_map, noise_type)
    with st.expander("🔎 ROI zoom & peta perbedaan (piksel)"):
        cx, cy, size = st.columns(3)
        with cx: roi_x = st.slider("Pusat ROI X (%)", 0, 100, 50, key="roi_x")
        with cy: roi_y = st.slider("Pusat ROI Y (%)", 0, 100, 50, key="roi_y")
        with size: roi_size = st.slider("Ukuran ROI (%)", 10, 60, 30, key="roi_size")
        h,w=ref.shape
        span_x=max(8,round(w*roi_size/100));span_y=max(8,round(h*roi_size/100))
        x1=max(0,min(w-span_x,round(w*roi_x/100)-span_x//2))
        y1=max(0,min(h-span_y,round(h*roi_y/100)-span_y//2))
        crop=(slice(y1,y1+span_y),slice(x1,x1+span_x))
        before=before_options[before_name];after=outputs[selected]["image"]
        diff=cv2.absdiff(before,after)
        d1,d2,d3=st.columns(3)
        with d1:st.image(before[crop],caption=f"Sebelum: {before_name}",width="stretch",clamp=True)
        with d2:st.image(after[crop],caption=f"Setelah: {selected}",width="stretch",clamp=True)
        with d3:st.image(cv2.applyColorMap(np.clip(diff[crop].astype(np.float32)*4,0,255).astype(np.uint8),cv2.COLORMAP_INFERNO),channels="BGR",caption="Selisih piksel ×4 (visualisasi)",width="stretch")
        st.caption(f"Piksel berubah: {100*np.mean(before!=after):.2f}% · Rata-rata selisih: {float(np.mean(diff)):.2f}/255. Peta ×4 bukan metrik fidelitas.")
        if "Citra Berderau" in before_options:
            initial_psnr=metrics_map['Citra Berderau']['PSNR (dB)']
            delta_psnr=metrics_map[selected]['PSNR (dB)']-initial_psnr
            delta_txt=f"{delta_psnr:+.2f} dB" if np.isfinite(delta_psnr) else "— (PSNR tak hingga)"
            st.caption(f"ΔPSNR {delta_txt} · ΔSSIM {metrics_map[selected]['SSIM']-metrics_map['Citra Berderau']['SSIM']:+.4f} terhadap citra berderau")
    heading("Galeri Hasil Pemrosesan", "Lima visual disusun agar perubahan tekstur dan kontras mudah dibandingkan.")
    gallery = [
        ("Citra Asli", ref), ("Citra Berderau", noisy),
        *[(name, outputs[name]["image"]) for name in METHODS],
    ]
    cols = st.columns(5, gap="small")
    for col, (title, img) in zip(cols, gallery):
        with col:
            st.markdown(f'<div class="gallery-label">{safe_label(title)}</div>', unsafe_allow_html=True)
            st.image(img, width="stretch", clamp=True)
    st.download_button("↓ Unduh kolase perbandingan (PNG)",
                       cached_comparison_image(ref, noisy, outputs, metrics_map, theme),
                       file_name=f"hasil_{Path(img_name).stem}_{noise_type}.png",
                       mime="image/png", key="download_comparison")


def render_metrics_tab(df, img_name, noise_type, theme):
    heading("Metrik Kualitas Citra & Kecepatan", "Nilai PSNR, SSIM, MSE, serta waktu pemrosesan untuk setiap metode.", "EVALUASI")
    st.markdown('<div class="note-strip">PSNR dan SSIM lebih tinggi biasanya menunjukkan kesamaan lebih besar dengan '
                'citra referensi. MSE dan waktu proses lebih rendah umumnya lebih baik. '
                'CLAHE berfokus pada kontras lokal, sehingga skornya perlu ditafsirkan sesuai tujuan.</div>',
                unsafe_allow_html=True)
    st.dataframe(df, width="stretch", hide_index=True)
    chart_png = cached_metrics_image(df, theme)
    st.image(chart_png, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("↓ Ekspor data metrik (CSV)", data=df.to_csv(index=False).encode("utf-8"),
                           file_name=f"metrik_{Path(img_name).stem}_{noise_type}.csv", mime="text/csv")
    with c2:
        st.download_button("↓ Ekspor grafik (PNG)", chart_png,
                           file_name=f"grafik_{Path(img_name).stem}_{noise_type}.png", mime="image/png")


def render_histogram_tab(ref, noisy, outputs, img_name, noise_type, theme):
    heading("Sebaran Intensitas Piksel (Histogram)", "Amati perubahan distribusi derajat keabuan (0–255) sebelum dan sesudah difilter.", "HISTOGRAM")
    chart_png = cached_histogram_image(ref, noisy, outputs, theme)
    st.image(chart_png, width="stretch")
    st.download_button("↓ Unduh histogram (PNG)", chart_png,
                       file_name=f"histogram_{Path(img_name).stem}_{noise_type}.png", mime="image/png")
    st.markdown('<div class="note-strip">Histogram menunjukkan distribusi intensitas, bukan informasi diagnostik. '
                'Perubahan sebaran setelah CLAHE terutama mencerminkan peningkatan kontras lokal.</div>',
                unsafe_allow_html=True)


def render_batch_tab(cfg, theme):
    heading("Evaluasi Banyak Citra Sekaligus", "Uji beberapa berkas citra dengan parameter dan random seed yang sama.", "UJI BATCH")
    st.markdown('<div class="note-strip">Setiap citra asli diperlakukan sebagai referensi sebelum penambahan '
                'derau sintetis. Rata-rata dan standar deviasi ditampilkan per metode. '
                'Nama dan asal dataset harus didokumentasikan secara terpisah.</div>', unsafe_allow_html=True)
    batch_files = st.file_uploader("Pilih beberapa citra PNG/JPG/DICOM", type=["png", "jpg", "jpeg", "dcm"],
                                   accept_multiple_files=True, key="batch_files")
    if not batch_files:
        st.markdown(
            '<div class="batch-empty"><span class="batch-empty-icon">ⓘ</span>'
            '<span>Tambahkan dua atau lebih citra untuk mulai membandingkan hasil batch.</span></div>',
            unsafe_allow_html=True,
        )
        return
    if st.button("▶ Jalankan evaluasi batch", type="primary", key="run_batch"):
        rows, issues = [], []
        progress = st.progress(0)
        for i, f in enumerate(batch_files):
            try:
                original = load_gray_bytes(f.getvalue(), f.name)
                noisy = apply_noise(original, noise_type=cfg["noise_type"],
                                    intensity=cfg["noise_level"], seed=cfg["seed"])
                outputs = run_all_methods(noisy, **cfg["filter_params"])
                rows.append({"Citra": f.name, "Metode": "Citra Berderau",
                             **evaluate_enhancement(original, noisy, 0.0)})
                for method, result in outputs.items():
                    rows.append({"Citra": f.name, "Metode": method,
                                 **evaluate_enhancement(original, result["image"], result["elapsed_ms"])})
            except (ValueError, cv2.error) as exc:
                issues.append(f"{f.name}: {exc}")
            progress.progress((i + 1) / len(batch_files))
        st.session_state["batch_result"] = {"rows": rows, "errors": issues,
                                             "signature": (cfg["noise_type"], cfg["noise_level"],
                                                           cfg["seed"], tuple(cfg["filter_params"].items()),
                                                           tuple((f.name, hashlib.sha256(f.getvalue()).hexdigest()) for f in batch_files))}
    result = st.session_state.get("batch_result")
    signature = (cfg["noise_type"], cfg["noise_level"], cfg["seed"],
                 tuple(cfg["filter_params"].items()), tuple((f.name, hashlib.sha256(f.getvalue()).hexdigest()) for f in batch_files))
    if result and result["signature"] != signature:
        st.info("Parameter atau daftar berkas berubah. Jalankan evaluasi batch kembali untuk hasil terbaru.")
        return
    if not result:
        return
    for error in result["errors"]:
        st.warning(error)
    if not result["rows"]:
        st.error("Tidak ada citra yang berhasil diproses.")
        return
    detail = pd.DataFrame(result["rows"])
    summary = detail.groupby("Metode", sort=False)[["PSNR (dB)", "SSIM", "MSE", "Waktu (ms)"]].agg(["mean", "std"])
    summary.columns = [f"{column}_{stat}" for column, stat in summary.columns]
    summary = summary.fillna({col: 0 for col in summary.columns if col.endswith("_std")}).round(4).reset_index()
    st.success(f"Berhasil mengevaluasi {detail['Citra'].nunique()} citra.")
    st.dataframe(summary, width="stretch", hide_index=True)
    with st.expander("Lihat hasil untuk setiap citra"):
        st.dataframe(detail, width="stretch", hide_index=True)
    d1, d2 = st.columns(2)
    with d1:
        st.download_button("↓ Unduh ringkasan batch (CSV)", summary.to_csv(index=False).encode("utf-8"),
                           file_name=f"batch_summary_{cfg['noise_type']}.csv", mime="text/csv")
    with d2:
        st.download_button("↓ Unduh detail per citra (CSV)", detail.to_csv(index=False).encode("utf-8"),
                           file_name=f"batch_detail_{cfg['noise_type']}.csv", mime="text/csv")
    export = io.BytesIO()
    with zipfile.ZipFile(export, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("summary.csv", summary.to_csv(index=False))
        archive.writestr("detail.csv", detail.to_csv(index=False))
        archive.writestr("manifest.json", json.dumps({
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "noise_type": cfg["noise_type"], "noise_level": cfg["noise_level"],
            "seed": cfg["seed"], "filter_params": cfg["filter_params"],
            "files": [{"name": f.name, "sha256": hashlib.sha256(f.getvalue()).hexdigest()} for f in batch_files],
            "interpretation": "Metrics compare output against reference before synthetic noise; non-clinical"
        }, ensure_ascii=False, indent=2))
    st.download_button("↓ Unduh paket batch + metadata (ZIP)", export.getvalue(),
                       file_name=f"batch_complete_{cfg['noise_type']}.zip", mime="application/zip")


@st.cache_data(show_spinner=False, max_entries=24)
def cached_evaluation(ref: np.ndarray, noise_type: str, noise_level: float,
                      seed: int, filter_items: tuple) -> tuple:
    """Only recompute if the image/noise/filter configuration changed, not the UI theme."""
    noisy = apply_noise(ref, noise_type=noise_type, intensity=noise_level, seed=seed)
    outputs = run_all_methods(noisy, **dict(filter_items))
    metrics = {"Citra Berderau": evaluate_enhancement(ref, noisy, 0.0)}
    for method, result in outputs.items():
        metrics[method] = evaluate_enhancement(ref, result["image"], result["elapsed_ms"])
    df = pd.DataFrame([{"Metode": method, **value} for method, value in metrics.items()])
    return noisy, outputs, metrics, df


@st.cache_data(show_spinner=False, max_entries=20)
def cached_comparison_image(ref, noisy, outputs, metrics, theme: str) -> bytes:
    fig = make_comparison_figure(ref, noisy, outputs, metrics, theme)
    try:
        return fig_to_bytes(fig)
    finally:
        plt.close(fig)


@st.cache_data(show_spinner=False, max_entries=20)
def cached_metrics_image(df, theme: str) -> bytes:
    fig = make_metrics_chart(df, theme)
    try:
        return fig_to_bytes(fig)
    finally:
        plt.close(fig)


@st.cache_data(show_spinner=False, max_entries=20)
def cached_histogram_image(ref, noisy, outputs, theme: str) -> bytes:
    fig = make_histogram_chart(ref, noisy, outputs, theme)
    try:
        return fig_to_bytes(fig)
    finally:
        plt.close(fig)




@st.cache_resource(show_spinner=False)
def load_ai_detector(model_revision: str = "") -> XRayGradCAMDetector:
    # Revision key invalidates the model resource cache when weights change.
    return XRayGradCAMDetector()


def model_revision() -> str:
    if not DEFAULT_MODEL_PATH.exists():
        return "no-checkpoint"
    stt = DEFAULT_MODEL_PATH.stat()
    return f"{stt.st_size}-{stt.st_mtime_ns}"


@st.cache_data(show_spinner=False, max_entries=10)
def cached_ai_prediction(img: np.ndarray, revision: str) -> dict:
    # Cached prediction excludes UI overlays; transparency changes never recompute Grad-CAM.
    return load_ai_detector(revision).predict(img, alpha=0.38, view_mode="both")


def redraw_detection(img: np.ndarray, prediction: dict, alpha: float, view_mode: str) -> dict:
    result = dict(prediction)
    result["overlay"], result["boxes"] = draw_detection_overlay(
        img, prediction["heatmap"], prediction["label"], prediction["confidence"],
        view_mode=view_mode, alpha=alpha)
    return result


def make_comparison_3panel_png(panels: list[tuple[str, dict, str]], theme: str = "light") -> bytes:
    p = PALETTES[theme]
    fig, axes = plt.subplots(1, len(panels), figsize=(15.5, 4.9), dpi=140, facecolor=p["chart"])
    for ax, (title, res, sub) in zip(axes, panels):
        ax.imshow(res["overlay"])
        ax.axis("off")
        ax.set_title(
            f"{title}\n{res['label']} (skor {res['confidence']:.1f}%)\n{sub}",
            fontsize=9.5,
            fontweight="bold",
            color=p["text"],
            pad=8,
        )
    fig.tight_layout(pad=1.0)
    try:
        return fig_to_bytes(fig)
    finally:
        plt.close(fig)


def render_autoscan_tab(ref, img_name, seed, theme):
    heading(
        "Analisis Kualitas Otomatis & Pemetaan Fokus",
        "Analisis citra yang dipilih di sidebar untuk menilai kondisi derau, menerapkan filter yang sesuai, dan melihat area fokus model klasifikasi.",
        "ANALISIS OTOMATIS",
    )

    # Single source of truth: both this tab and the other analysis tabs
    # consume exactly the image currently selected or uploaded in the sidebar.
    try:
        active_img, active_name = resolve_sidebar_image(ref, img_name)
    except ValueError as exc:
        st.info(str(exc))
        return
    st.caption(f"Citra aktif dari sidebar: **{active_name}** ({active_img.shape[1]}×{active_img.shape[0]} piksel).")

    c_mode, c_alpha = st.columns([1.35, 0.95], gap="medium")
    with c_mode:
        mode_label = st.radio(
            "Mode tampilan visual",
            ["Kotak + Peta Warna", "Kotak Fokus", "Peta Warna Saja"],
            horizontal=True,
            key="autoscan_view_mode",
        )
    with c_alpha:
        alpha = st.slider(
            "Transparansi peta warna",
            min_value=0.15,
            max_value=0.70,
            value=0.38,
            step=0.05,
            key="autoscan_alpha",
        )

    view_map = {"Kotak + Peta Warna": "both", "Kotak Fokus": "bbox", "Peta Warna Saja": "heatmap"}
    view_mode = view_map[mode_label]

    revision = model_revision()
    detector = load_ai_detector(revision)
    auto_res = auto_enhance_image(active_img)
    identity = autoscan_fingerprint(active_img, active_name, revision)
    # Never show an earlier analysis after a sidebar image or model change.
    # Changing light/dark mode, heatmap opacity, or visualization mode retains
    # the result as they do not affect this stable fingerprint.
    if st.session_state.get("autoscan_active_identity") != identity:
        st.session_state["autoscan_active_identity"] = identity
        st.session_state.pop("autoscan_snapshot", None)
        st.session_state.pop("autoscan_sim_signature", None)
    if st.button("▶ Mulai Analisis Citra", type="primary", key="run_auto_analysis"):
        with st.spinner("Menghitung analisis citra dan peta fokus..."):
            result = cached_ai_prediction(auto_res["enhanced_image"], revision)
        st.session_state["autoscan_snapshot"] = {"identity": identity, "filter": auto_res["recommended_filter"], "prediction": result}
    snapshot = st.session_state.get("autoscan_snapshot", {})
    if snapshot.get("identity") != identity or snapshot.get("filter") != auto_res["recommended_filter"]:
        st.info("Tekan tombol **Mulai Analisis Citra** di atas untuk melihat hasil klasifikasi dan peta fokus Grad-CAM.")
        st.caption(f"Pratinjau kondisi citra: rekomendasi {auto_res['recommended_filter']} · derau halus σ ≈ {auto_res['sigma_est']} · piksel ekstrem {auto_res['impulse_ratio']*100:.2f}% · rentang kontras {auto_res['contrast_spread']:.1f}.")
        return
    pred = redraw_detection(auto_res["enhanced_image"], snapshot["prediction"], alpha, view_mode)

    is_alert = "PNEUMONIA" in pred["label"].upper() or "KEPADATAN" in pred["label"].upper()
    badge_bg = "#c2410c" if is_alert else "#047857"

    left_stage, right_stage = st.columns([1.25, 1.0], gap="large")
    with left_stage:
        st.image(pred["overlay"], width="stretch", clamp=True)
        st.caption(
            f"Citra aktif: **{active_name}** ({active_img.shape[1]}×{active_img.shape[0]} px) · "
            f"{'MobileNetV2 + Grad-CAM' if pred['mode'] == 'cnn_gradcam' else 'Pemetaan Intensitas Klasik'}"
        )

    with right_stage:
        st.markdown(
            f'<div style="background:{badge_bg};color:#ffffff;padding:18px 20px;border-radius:14px;'
            f'margin-bottom:14px;box-shadow:0 6px 20px rgba(0,0,0,0.12);">'
            f'<div style="font-size:11px;letter-spacing:1px;font-weight:700;opacity:0.9;">{("HASIL KLASIFIKASI MOBILENETV2" if pred["mode"] == "cnn_gradcam" else "ANALISIS POLA INTENSITAS")}</div>'
            f'<div style="font-size:25px;font-weight:800;margin-top:4px;line-height:1.15;">{safe_label(pred["label"])}</div>'
            f'<div style="font-size:14px;margin-top:6px;opacity:0.95;">{("Tingkat keyakinan" if pred["mode"] == "cnn_gradcam" else "Indeks kestabilan lokal")}: <b>{pred["confidence"]:.1f}%</b> · Waktu Proses {pred["elapsed_ms"]:.1f} ms</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if pred["mode"] == "cnn_gradcam":
            st.markdown("**Distribusi Keyakinan per Kelas:**")
            for cls_name, pct in pred["probs"].items():
                st.progress(min(max(int(round(pct)), 0), 100), text=f"{cls_name}: {pct:.1f}%")
        else:
            st.caption("Mode analisis klasik aktif (tanpa bobot PyTorch), menampilkan peta sebaran intensitas lokal.")

        st.markdown(
            f'<div class="note-strip" style="margin-top:14px;">'
            f'<b>Kondisi Citra Terbaca:</b> {safe_label(auto_res["condition"])}<br>'
            f'<b>Filter Otomatis Diterapkan:</b> {safe_label(auto_res["recommended_filter"])} ({auto_res["filter_ms"]:.2f} ms)<br>'
            f'<b>Penjelasan Ringkas:</b> {safe_label(auto_res["reason"])}'
            f'</div>',
            unsafe_allow_html=True,
        )

        if detector.mode == "cnn_gradcam":
            st.success(detector.status_message)
        else:
            st.info(detector.status_message)

    st.markdown("---")
    heading(
        "Simulasi Gangguan Derau & Pemulihan Otomatis",
        "Uji langsung bagaimana derau menurunkan kualitas gambar serta keyakinan model, lalu lihat pemulihannya setelah difilter.",
        "UJI KETAHANAN",
    )
    sim_col1, sim_col2 = st.columns([1.2, 1.0], gap="medium")
    with sim_col1:
        attack_choice = st.selectbox(
            "Jenis & tingkat gangguan yang diujikan:",
            [
                "Salt-and-Pepper Ringan (5%)",
                "Salt-and-Pepper Berat (15%)",
                "Salt-and-Pepper Ekstrem (25%)",
                "Gaussian Sedang (sigma = 20)",
                "Gaussian Berat (sigma = 45)",
            ],
            index=1,
            key="autoscan_attack_choice",
        )
    with sim_col2:
        run_sim = st.button("▶ Jalankan Simulasi Pemulihan", type="primary", width="stretch", key="btn_run_sim")

    attack_signature = hashlib.sha256(f"{identity}|{attack_choice}|{seed}".encode()).hexdigest()
    if run_sim:
        st.session_state["autoscan_sim_signature"] = attack_signature
    if st.session_state.get("autoscan_sim_signature") == attack_signature:
        attack_map = {
            "Salt-and-Pepper Ringan (5%)": ("salt_pepper", 0.05, "Salt-and-Pepper 5%"),
            "Salt-and-Pepper Berat (15%)": ("salt_pepper", 0.15, "Salt-and-Pepper 15%"),
            "Salt-and-Pepper Ekstrem (25%)": ("salt_pepper", 0.25, "Salt-and-Pepper 25%"),
            "Gaussian Sedang (sigma = 20)": ("gaussian", 20.0, "Gaussian (σ=20)"),
            "Gaussian Berat (sigma = 45)": ("gaussian", 45.0, "Gaussian (σ=45)"),
        }
        n_type, n_lvl, atk_lbl = attack_map[attack_choice]

        noisy_img = apply_noise(active_img, noise_type=n_type, intensity=n_lvl, seed=int(seed))
        recovered_info = auto_enhance_image(noisy_img)
        recovered_img = recovered_info["enhanced_image"]

        m_noisy = evaluate_enhancement(active_img, noisy_img, 0.0)
        m_recov = evaluate_enhancement(active_img, recovered_img, recovered_info["filter_ms"])

        with st.spinner("Memproses simulasi tiga tahap..."):
            pred_clean = redraw_detection(active_img, cached_ai_prediction(active_img, revision), alpha, view_mode)
            pred_noisy = redraw_detection(noisy_img, cached_ai_prediction(noisy_img, revision), alpha, view_mode)
            pred_recov = redraw_detection(recovered_img, cached_ai_prediction(recovered_img, revision), alpha, view_mode)

        p1, p2, p3 = st.columns(3, gap="medium")
        panels = [
            ("1. Citra Asli (Acuan)", pred_clean, "Tanpa gangguan"),
            (f"2. Setelah Derau ({atk_lbl})", pred_noisy, f"PSNR {m_noisy['PSNR (dB)']:.2f} dB · SSIM {m_noisy['SSIM']:.3f}"),
            (f"3. Hasil Pemulihan ({recovered_info['recommended_filter']})", pred_recov, f"PSNR {m_recov['PSNR (dB)']:.2f} dB · SSIM {m_recov['SSIM']:.3f}"),
        ]
        for col, (title, res, sub) in zip([p1, p2, p3], panels):
            with col:
                st.markdown(f'<div class="gallery-label">{safe_label(title)}</div>', unsafe_allow_html=True)
                st.image(res["overlay"], width="stretch", clamp=True)
                st.caption(f"**{res['label']}** ({res['confidence']:.1f}%) — {sub}")

        st.download_button(
            "↓ Unduh Hasil Perbandingan 3 Tahap (PNG)",
            data=make_comparison_3panel_png(panels, theme),
            file_name=f"pemulihan_{Path(active_name).stem}_{n_type}.png",
            mime="image/png",
            key="download_demo_3panel",
        )

    eval_csv = Path(__file__).resolve().parent / "results" / "ai_evaluation_summary.csv"
    eval_cm = Path(__file__).resolve().parent / "results" / "ai_confusion_matrices.png"
    if eval_csv.exists():
        with st.expander("Ringkasan Evaluasi pada Dataset Uji Publik (Accuracy, Precision, Recall, F1 & Confusion Matrix)"):
            st.dataframe(pd.read_csv(eval_csv), width="stretch", hide_index=True)
            st.caption("Ringkasan evaluasi model MobileNetV2 pada dataset uji publik Chest X-Ray Images (Pneumonia) untuk seluruh skenario derau dan filter.")
            if eval_cm.exists():
                st.image(str(eval_cm), width="stretch")

    st.markdown(
        '<div class="note-strip">Batasan penggunaan: Keluaran klasifikasi, kotak fokus, dan peta warna Grad-CAM '
        'disediakan khusus untuk kajian teknis kualitas citra dan pembelajaran, bukan sebagai alat diagnosis medis.</div>',
        unsafe_allow_html=True,
    )







def main():
    st.set_page_config(page_title="XRay Clarity Lab | Pengolahan Citra Digital", page_icon="🔬",
                       layout="wide", initial_sidebar_state="expanded")
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False
    theme = "dark" if st.session_state["dark_mode"] else "light"
    apply_dashboard_theme(theme)
    samples = get_samples()
    cfg = sidebar_controls(samples)

    dashboard_toolbar()
    if cfg is None:
        # Clear previous outputs while no sidebar image is active, so a stale
        # analysis cannot reappear after an empty or invalid upload.
        st.session_state.pop("autoscan_snapshot", None)
        st.session_state.pop("autoscan_sim_signature", None)
        st.session_state.pop("autoscan_active_identity", None)
        st.info("Belum ada citra aktif. Pilih **Citra Contoh** atau gunakan **Upload Sendiri** di sidebar untuk memulai, termasuk Analisis Otomatis.")
        return

    ref = cfg["ref"]
    noisy, outputs, metrics, df = cached_evaluation(
        ref, cfg["noise_type"], cfg["noise_level"], cfg["seed"],
        tuple(cfg["filter_params"].items()),
    )
    dashboard_hero(ref)
    render_stats(ref, cfg["img_name"], df, theme)
    tab_auto, tab_v, tab_m, tab_h, tab_b, tab_g = st.tabs([
        "◎  Analisis Otomatis",
        "◈  Perbandingan Filter",
        "▥  Metrik & Grafik",
        "⌁  Histogram",
        "▦  Uji Banyak Citra",
        "ⓘ  Panduan & Istilah",
    ])
    with tab_auto:
        render_autoscan_tab(ref, cfg["img_name"], cfg["seed"], theme)
    with tab_v:
        render_visual_tab(ref, noisy, outputs, metrics, cfg["img_name"], cfg["noise_type"], theme)
    with tab_m:
        render_metrics_tab(df, cfg["img_name"], cfg["noise_type"], theme)
    with tab_h:
        render_histogram_tab(ref, noisy, outputs, cfg["img_name"], cfg["noise_type"], theme)
    with tab_b:
        render_batch_tab(cfg, theme)
    with tab_g:
        render_guide_tab(heading)
    st.markdown('<div class="small-foot">XRAY CLARITY LAB &nbsp;·&nbsp; Proyek Akhir Pengolahan Citra Digital'
                ' &nbsp;·&nbsp; Evaluasi Teknis Non-Klinis</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
