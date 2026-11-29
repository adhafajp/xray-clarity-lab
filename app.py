"""XRay Clarity Lab | dashboard UI/UX for the existing image-processing pipeline.

UI changes are self-contained: algorithms remain in src/noise.py, src/filters.py,
and src/metrics.py. The reference image is only a visual inspiration.
"""
from __future__ import annotations

import base64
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
from src.detector import XRayGradCAMDetector, auto_enhance_image

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "data" / "sample_xray"
MAX_UPLOAD_MB = 20
METHODS = ("Median Filter", "Bilateral Filter", "CLAHE")

PALETTES = {
    "light": {
        "bg": "#f5f5fb", "card": "#ffffff", "card2": "#f9f8ff",
        "text": "#23213d", "muted": "#79768f", "line": "#e7e5f2",
        "accent": "#5947d9", "accent2": "#7c67ed", "sidebar": "#302a64",
        "sidebar2": "#211c4e", "chart": "#ffffff", "grid": "#e8e6f1",
        "green": "#18aa8c", "amber": "#efa44b", "blue": "#459bff",
        "switch_track_off": "#14121f", "switch_track_on": "#6954e8",
    },
    "dark": {
        "bg": "#121124", "card": "#211f38", "card2": "#292642",
        "text": "#f7f5ff", "muted": "#b5b0ce", "line": "#393550",
        "accent": "#a69aff", "accent2": "#c0a9ff", "sidebar": "#1a1738",
        "sidebar2": "#121029", "chart": "#211f38", "grid": "#3b3654",
        "green": "#42d3ad", "amber": "#ffbc68", "blue": "#7cb4ff",
        "switch_track_off": "#524c6e", "switch_track_on": "#8e7cff",
    },
}


@st.cache_data(show_spinner=False, max_entries=32)
def load_gray_bytes(raw_bytes: bytes) -> np.ndarray:
    if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"Ukuran berkas maksimal {MAX_UPLOAD_MB} MB.")
    try:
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
    files.sort(key=lambda p: (0 if "asli" in p.name.lower() else 1, p.name.lower()))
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


def apply_dashboard_theme(theme: str) -> None:
    # Keep the stylesheet byte-for-byte stable; only the marker below changes on a theme switch.
    # This allows CSS transitions instead of swapping a whole stylesheet during Streamlit reruns.
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');
    :root {
      --app-bg: #f5f5fb; --card: #ffffff; --card2: #f9f8ff; --text: #23213d; --muted: #79768f; --line: #e7e5f2; --accent: #5947d9; --accent2: #7c67ed; --sidebar: #302a64; --sidebar2: #211c4e; --switch-track-off: #14121f; --switch-track-on: #6954e8;
      --sidebar-chevron: #352b73;
      --header-toggle-bg: #e9e6f6;
      --header-toggle-hover: #ded9f4;
    }
    .stApp:has(#xray-theme-marker[data-theme="dark"]) {
      --app-bg: #121124; --card: #211f38; --card2: #292642; --text: #f7f5ff; --muted: #b5b0ce; --line: #393550; --accent: #a69aff; --accent2: #c0a9ff; --sidebar: #1a1738; --sidebar2: #121029; --switch-track-off: #524c6e; --switch-track-on: #8e7cff;
      --sidebar-chevron: #efeaff;
      --header-toggle-bg: #292640;
      --header-toggle-hover: #35304f;
    }
    /* Transitions apply to existing DOM nodes; the user's reduced-motion setting is respected. */
    .stApp, .stApp [data-testid="stHeader"], .stApp [data-testid="stSidebar"],
    .stApp .stat-card, .stApp .stat-symbol, .stApp .detail-panel,
    .stApp .metric-mini, .stApp .note-strip, .stApp .batch-empty,
    .stApp .section-chip, .stApp .top-pill,
    .stApp .stTabs [data-baseweb="tab-list"],
    .stApp [data-testid="stFileUploaderDropzone"],
    .stApp [data-testid="stAlert"] {
      transition: background-color .32s ease, border-color .32s ease,
                  box-shadow .32s ease, color .32s ease;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
    .stApp .stat-value, .stApp .stat-footer, .stApp .topbar .crumb,
    .stApp .section-heading h2, .stApp .stTabs [data-baseweb="tab"] {
      transition: color .28s ease;
    }
    @media (prefers-reduced-motion: reduce) {
      .stApp, .stApp *, .stApp *::before, .stApp *::after {
        transition-duration: .01ms !important;
        animation-duration: .01ms !important;
      }
    }
    html, body, [class*="css"], .stApp {font-family: 'DM Sans',sans-serif;}
    .stApp {background:var(--app-bg); color:var(--text);}
    /* Streamlit's fixed top header overlays widgets when the content padding is too small.
       Reserve enough space so the theme switch remains fully visible at every page refresh. */
    .stApp .block-container {max-width:1500px; padding-top:5rem !important; padding-bottom:3.5rem;}
    [data-testid="stHeader"] {background:var(--app-bg)!important; border-bottom:1px solid var(--line);}
    [data-testid="stHeader"] button {color:var(--text);}
    /* The sidebar opener is rendered OUTSIDE the sidebar when it is collapsed.
       Streamlit can assign it a faint default foreground in light mode. */
    .stApp [data-testid="stSidebarCollapsedControl"],
    .stApp [data-testid="stSidebarCollapseButton"] {opacity:1!important;}
    .stApp [data-testid="stSidebarCollapsedControl"] button,
    .stApp [data-testid="stSidebarCollapseButton"] button,
    .stApp button[aria-label="Open sidebar"],
    .stApp button[aria-label="Close sidebar"],
    .stApp button[title="Open sidebar"],
    .stApp button[title="Close sidebar"] {
      color:var(--sidebar-chevron)!important;
      background-color:var(--header-toggle-bg)!important;
      opacity:1!important;
      border:1px solid var(--line)!important;
      border-radius:11px!important;
      transition:background-color .28s ease, color .28s ease, border-color .28s ease;
    }
    .stApp [data-testid="stSidebarCollapsedControl"] button:hover,
    .stApp [data-testid="stSidebarCollapseButton"] button:hover,
    .stApp button[aria-label="Open sidebar"]:hover,
    .stApp button[aria-label="Close sidebar"]:hover {
      background-color:var(--header-toggle-hover)!important;
    }
    .stApp [data-testid="stSidebarCollapsedControl"] button svg,
    .stApp [data-testid="stSidebarCollapseButton"] button svg,
    .stApp button[aria-label="Open sidebar"] svg,
    .stApp button[aria-label="Close sidebar"] svg {
      color:var(--sidebar-chevron)!important;
      stroke:var(--sidebar-chevron)!important;
      opacity:1!important;
      filter:none!important;
    }
    .stApp [data-testid="stSidebarCollapsedControl"] button svg path,
    .stApp [data-testid="stSidebarCollapseButton"] button svg path,
    .stApp button[aria-label="Open sidebar"] svg path,
    .stApp button[aria-label="Close sidebar"] svg path {
      stroke:var(--sidebar-chevron)!important;
      opacity:1!important;
    }
    /* Streamlit sometimes uses a button directly as the collapsed control. */
    .stApp [data-testid="stSidebarCollapsedControl"] > button {color:var(--sidebar-chevron)!important;}
    .stApp h1,.stApp h2,.stApp h3 {font-family:'Outfit','DM Sans',sans-serif; color:var(--text);}
    .stApp p,.stApp label {color:var(--text);}
    [data-testid="stSidebar"] {background:linear-gradient(165deg,var(--sidebar),var(--sidebar2)); border-right:1px solid rgba(255,255,255,.09);}
    [data-testid="stSidebar"] > div:first-child {padding-top:1.3rem;}
    /* Inside the violet sidebar, the collapse arrow remains white in both modes. */
    .stApp [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
    .stApp [data-testid="stSidebar"] button[aria-label="Close sidebar"] {
      color:#f7f4ff!important; background:rgba(255,255,255,.13)!important;
      border-color:rgba(255,255,255,.18)!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg,
    .stApp [data-testid="stSidebar"] button[aria-label="Close sidebar"] svg,
    .stApp [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg path {
      color:#f7f4ff!important; stroke:#f7f4ff!important;
    }
    [data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,[data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] .stMarkdown {color:#f6f4ff;}
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {color:#e9e6ff; font-weight:600;}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#c0bcdd;}
    [data-testid="stSidebar"] hr {border-color:rgba(255,255,255,.18);}

    .stApp [data-testid="stVerticalBlockBorderWrapper"] > div {border-radius:16px;}
    .stApp [data-testid="stMain"] [data-baseweb="select"] > div,
    .stApp [data-testid="stMain"] [data-baseweb="input"] {
       border-radius:12px; background:var(--card2); color:var(--text);
       border-color:var(--line);
    }
    .stApp [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stMain"] [data-baseweb="select"] input,
    .stApp [data-testid="stMain"] [data-baseweb="input"] input {color:var(--text);}
    .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
       background:var(--card2); border:1px dashed var(--line); border-radius:13px;
    }
    .stApp [data-testid="stDataFrame"] {border:1px solid var(--line);}
    .stApp .stTabs [data-baseweb="tab-list"] {
      background:var(--card); padding:7px; border-radius:16px;
      gap:5px; border:1px solid var(--line); box-shadow:0 3px 20px rgba(39,27,100,.03);
    }
    .stApp .stTabs [data-baseweb="tab"] {border-radius:12px; color:var(--muted); font-weight:700; padding:10px 16px;}
    .stApp .stTabs [aria-selected="true"] {background:var(--card2); color:var(--accent)!important;}
    .stApp .stTabs [data-baseweb="tab-highlight"] {background:var(--accent);}
    .stApp .stTabs [data-baseweb="tab-border"] {display:none;}
    .stApp .stButton > button[kind="primary"],
    .stApp .stDownloadButton > button {border-radius:12px; background:linear-gradient(110deg,#6550e1,#8065f6); border:none; color:#fff; font-weight:700;}
    .stApp .stDownloadButton > button:hover {background:linear-gradient(110deg,#4c35ce,#6b50de);color:#fff;}
    .stApp [data-testid="stDataFrame"] {border-radius:16px; overflow:hidden;}
    .stApp [data-testid="stImage"] img {border-radius:14px;}
    [data-testid="stAlert"] {border-radius:14px;}
    .brand-sidebar {display:flex; align-items:center; gap:11px; padding:0 0 13px; color:white;}
    .brand-logo {height:40px;width:40px;display:grid;place-items:center;border-radius:13px;
      background:linear-gradient(140deg,#b6a8ff,#7054f5);box-shadow:0 7px 25px rgba(110,78,240,.35);font:800 17px Outfit,sans-serif;}
    .brand-name {font:700 21px Outfit,sans-serif; letter-spacing:-.6px; line-height:1;}
    .brand-sub {color:#c6c0ee;font-size:10px;letter-spacing:2.3px;font-weight:700;margin-top:5px;}
    .sidebar-group {font-size:11px; letter-spacing:2px; font-weight:800; color:#c9c3f7!important; margin:21px 0 7px;}
    .sidebar-foot {background:rgba(255,255,255,.08);border-radius:14px;padding:13px 15px;margin-top:16px;
      color:#eae6ff;font-size:12px;line-height:1.65;border:1px solid rgba(255,255,255,.1);}
    .topbar {display:flex;align-items:center;justify-content:space-between;margin:2px 0 14px;}
    .topbar .eyebrow {font-size:11px;font-weight:800;letter-spacing:2.3px;color:var(--accent);}
    .topbar .crumb {font-size:12px;color:var(--muted);margin-top:4px;}
    .top-pill {display:inline-block;padding:8px 12px;background:var(--card);border:1px solid var(--line);
      color:var(--muted);border-radius:30px;font-size:11px;font-weight:800;}
    .hero {background:linear-gradient(112deg,#4432a8 0%,#6653d2 62%,#8f72f2 100%);border-radius:24px;
      padding:29px 32px 28px; color:#fff;display:flex;gap:20px;min-height:200px;position:relative;overflow:hidden;
      box-shadow:0 14px 40px rgba(72,48,176,.18);margin-bottom:23px;}
    .hero::before{content:'';position:absolute;width:380px;height:380px;right:-70px;top:-120px;border:1px solid rgba(255,255,255,.21);
      border-radius:50%;box-shadow:0 0 0 35px rgba(255,255,255,.045),0 0 0 80px rgba(255,255,255,.045);}
    .hero-copy {position:relative;z-index:2;flex:1;max-width:780px;}
    .hero-kicker {font-size:11px;letter-spacing:2.2px;font-weight:800;color:#d9d2ff;margin-bottom:12px;}
    .hero h1 {font-family:Outfit,sans-serif;color:#fff!important;font-size:clamp(25px,3vw,37px);line-height:1.15;
      font-weight:750;letter-spacing:-.8px;margin:0 0 11px;}
    .hero-desc {font-size:13px;line-height:1.7;color:#e7e3ff;max-width:620px;margin-bottom:14px;}
    .hero-tags span {display:inline-block;border:1px solid rgba(255,255,255,.23);background:rgba(255,255,255,.12);
      border-radius:30px;padding:6px 11px;color:#fff;font-size:10px;letter-spacing:.4px;font-weight:800;margin:0 7px 0 0;}
    .hero-visual {align-self:center;z-index:2;width:178px;height:148px;border:1px solid rgba(255,255,255,.24);
      border-radius:22px;box-shadow:0 10px 27px rgba(29,20,93,.25);background:rgba(17,10,76,.3);
      overflow:hidden;display:flex;align-items:center;justify-content:center;position:relative;}
    .hero-visual::before{content:'';position:absolute;inset:11px;border:1px dashed rgba(226,222,255,.3);border-radius:14px;}
    .hero-visual img {height:128px;width:128px;object-fit:contain;filter:drop-shadow(0 2px 12px rgba(255,255,255,.14));border-radius:8px;}
    .stats {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:15px;margin:3px 0 25px;}
    .stat-card {min-height:129px;background:var(--card);border:1px solid var(--line);border-radius:18px;
      padding:18px 18px 14px; box-shadow:0 6px 24px rgba(30,20,90,.035);position:relative;overflow:hidden;}
    .stat-card::before{content:'';position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--stat-accent);}
    .stat-top {display:flex;align-items:center;justify-content:space-between;color:var(--muted);font-size:11px;font-weight:800;letter-spacing:.45px;gap:5px;}
    .stat-symbol {display:grid;place-items:center;border-radius:11px;color:var(--stat-accent);background:var(--card2);font-size:18px;width:32px;height:32px;}
    .stat-value {font-family:Outfit,sans-serif;font-size:25px;font-weight:750;color:var(--text);margin-top:11px;letter-spacing:-.4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
    .stat-footer {color:var(--muted);font-size:11px;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
    .section-heading {display:flex;justify-content:space-between;align-items:flex-start;gap:10px;margin:20px 0 11px;}
    .section-heading h2 {margin:0!important;font:700 22px Outfit,sans-serif!important;color:var(--text)!important;}
    .section-heading p {margin:4px 0 0;color:var(--muted);font-size:12px;}
    .section-chip {border-radius:30px;color:var(--accent);background:var(--card2);border:1px solid var(--line);
      padding:8px 12px;font-size:11px;font-weight:800;white-space:nowrap;}
    .detail-panel {background:var(--card);border:1px solid var(--line);border-radius:17px;padding:17px 17px 8px;margin:6px 0;}
    .detail-panel .detail-eyebrow{font-size:11px;letter-spacing:1.5px;font-weight:800;color:var(--accent);margin-bottom:7px;}
    .detail-panel .detail-title{font-size:19px;font-weight:800;color:var(--text);font-family:Outfit,sans-serif;margin-bottom:7px;}
    .detail-panel .detail-copy{font-size:12px;line-height:1.65;color:var(--muted);}
    .metric-pair {display:grid;grid-template-columns:1fr 1fr;gap:9px;margin-top:15px;}
    .metric-mini {border-radius:12px;background:var(--card2);padding:11px;min-width:0;}
    .metric-mini span{display:block;color:var(--muted);font-size:10px;font-weight:700;}
    .metric-mini b{font-size:17px;color:var(--text);font-family:Outfit,sans-serif;}
    .note-strip {background:var(--card2);border:1px solid var(--line);padding:12px 15px;border-radius:13px;
      color:var(--muted);font-size:12px;line-height:1.65;margin:13px 0 17px;}
    .gallery-label{font-size:11px;font-weight:800;color:var(--muted);text-transform:uppercase;letter-spacing:.8px;margin:15px 0 8px;}
    .small-foot {font-size:11px;color:var(--muted);margin-top:20px;text-align:center;line-height:1.6;}
    /* =========================================================
       SIDEBAR UNIVERSAL THEME (Consistent High Contrast in Light & Dark)
       ========================================================= */
    /* General text in sidebar */
    .stApp [data-testid="stSidebar"] h1,
    .stApp [data-testid="stSidebar"] h2,
    .stApp [data-testid="stSidebar"] h3,
    .stApp [data-testid="stSidebar"] p,
    .stApp [data-testid="stSidebar"] label,
    .stApp [data-testid="stSidebar"] span,
    .stApp [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
      color:#f7f5ff;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
    .stApp [data-testid="stSidebar"] [data-testid="stRadio"] label p,
    .stApp [data-testid="stSidebar"] [data-testid="stSelectbox"] label p,
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] label p,
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] label p,
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploader"] label p {
      color:#ffffff!important; -webkit-text-fill-color:#ffffff!important;
      opacity:1!important; font-weight:650!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    .stApp [data-testid="stSidebar"] small {
      color:#d1ccf0!important; -webkit-text-fill-color:#d1ccf0!important; opacity:1!important;
    }

    /* Selectbox in sidebar */
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] > div {
      background:rgba(255,255,255,.12)!important;
      border:1px solid rgba(255,255,255,.26)!important;
      border-radius:12px!important;
      color:#ffffff!important;
    }
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] span,
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] input {
      color:#ffffff!important; -webkit-text-fill-color:#ffffff!important;
    }
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] svg {
      color:#ffffff!important; fill:#ffffff!important;
    }

    /* Number Input (Random Seed) in sidebar - fixes invisible input text bug */
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"] {
      background:rgba(255,255,255,.12)!important;
      background-color:rgba(255,255,255,.12)!important;
      border:1px solid rgba(255,255,255,.26)!important;
      border-radius:12px!important;
      overflow:hidden!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="input"],
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="input"] > div,
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="base-input"] {
      background:transparent!important;
      background-color:transparent!important;
      border:none!important;
      box-shadow:none!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] input,
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInputField"] {
      background:transparent!important;
      background-color:transparent!important;
      color:#ffffff!important;
      -webkit-text-fill-color:#ffffff!important;
      font-weight:700!important;
      font-size:14px!important;
      padding-left:12px!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] button {
      background:rgba(255,255,255,.12)!important;
      color:#ffffff!important;
      border:none!important;
      border-left:1px solid rgba(255,255,255,.18)!important;
      width:36px!important;
      transition:background-color .15s ease!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover {
      background:rgba(255,255,255,.25)!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] button svg,
    .stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] button svg path {
      color:#ffffff!important;
      fill:#ffffff!important;
      stroke:#ffffff!important;
    }

    /* Expanders in sidebar (Median Filter, Bilateral Filter, CLAHE) - fixes invisible header bug */
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] {
      border:1px solid rgba(255,255,255,.20)!important;
      background:rgba(255,255,255,.05)!important;
      border-radius:14px!important;
      overflow:hidden!important;
      margin-bottom:11px!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary {
      background:rgba(255,255,255,.08)!important;
      color:#ffffff!important;
      -webkit-text-fill-color:#ffffff!important;
      border-radius:13px!important;
      padding:11px 14px!important;
      transition:background-color .2s ease!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
      background:rgba(255,255,255,.16)!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] details[open] > summary,
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary[aria-expanded="true"] {
      background:rgba(255,255,255,.14)!important;
      border-bottom:1px solid rgba(255,255,255,.15)!important;
      border-bottom-left-radius:0!important;
      border-bottom-right-radius:0!important;
      color:#ffffff!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary :is(p, span, div) {
      color:#ffffff!important;
      -webkit-text-fill-color:#ffffff!important;
      font-weight:700!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary [data-testid="stIconMaterial"],
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
      color:#d8d0ff!important;
      fill:#d8d0ff!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
      background:transparent!important;
      border-top:1px solid rgba(255,255,255,.12)!important;
      padding:14px 14px 16px!important;
    }

    /* Sliders and Select Sliders in sidebar */
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"] {
      color:#f7f5ff!important;
      -webkit-text-fill-color:#f7f5ff!important;
      font-weight:700!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMax"],
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid^="stSliderTickBar"],
    .stApp [data-testid="stSidebar"] [data-testid="stSlider"] div[data-testid="stMarkdownContainer"] p {
      color:#cfc8f7!important;
      -webkit-text-fill-color:#cfc8f7!important;
    }

    /* File uploader in sidebar */
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
      background:rgba(255,255,255,.10)!important;
      border:1px dashed rgba(225,218,255,.45)!important;
      border-radius:13px!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button,
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid^="stBaseButton"] {
      background:#7058e5!important; border:1px solid #b3a5ff!important;
      color:#ffffff!important; -webkit-text-fill-color:#ffffff!important;
      opacity:1!important; font-weight:750!important;
      border-radius:10px!important; box-shadow:0 2px 10px rgba(0,0,0,.12)!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button *,
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid^="stBaseButton"] * {
      color:#ffffff!important; -webkit-text-fill-color:#ffffff!important;
      fill:currentColor!important; opacity:1!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover {
      background:#6042cb!important;border-color:#d6ceff!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] :is(span,small,p,div),
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {
      color:#eeebff!important; -webkit-text-fill-color:#eeebff!important; opacity:1!important;
    }
    /* LIGHT/DARK SWITCH V3: a styled, native Streamlit button with a persistent, high-contrast track.
       Unlike the BaseWeb toggle, the pseudo-elements are stable across Streamlit versions. */
    .stApp .st-key-theme_toggle_control button,
    .stApp .st-key-theme_toggle_control button[kind="secondary"] {
      position:relative!important; display:flex!important; align-items:center!important;
      justify-content:flex-start!important; width:100%!important; min-width:168px!important;
      height:43px!important; padding:9px 12px 9px 58px!important;
      border-radius:999px!important; background:var(--card)!important;
      border:1px solid var(--line)!important;
      color:var(--text)!important; -webkit-text-fill-color:var(--text)!important;
      font-size:12px!important; font-weight:750!important; line-height:1.25!important;
      box-shadow:0 3px 16px rgba(30,20,90,.045)!important;
      transition:background-color .32s ease, border-color .32s ease, color .28s ease;
      cursor:pointer!important;
    }
    .stApp .st-key-theme_toggle_control button:hover {
      border-color:var(--accent)!important; background:var(--card2)!important;
    }
    .stApp .st-key-theme_toggle_control button:focus-visible {
      outline:3px solid var(--accent)!important;outline-offset:2px!important;
    }
    .stApp .st-key-theme_toggle_control button :is(p,span,div) {
      color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;
      font-weight:750!important;
    }
    .stApp .st-key-theme_toggle_control button::before {
      content:""!important;position:absolute!important;left:13px!important;top:50%!important;
      transform:translateY(-50%)!important;width:36px!important;height:21px!important;
      border-radius:999px!important;background:var(--switch-track-off)!important;
      border:1px solid rgba(255,255,255,.20)!important;
      box-shadow:inset 0 1px 2px rgba(0,0,0,.15),0 0 0 1px var(--line)!important;
      opacity:1!important; transition:background-color .32s ease!important;
    }
    .stApp .st-key-theme_toggle_control button::after {
      content:""!important;position:absolute!important;top:50%!important;
      left:17px!important;transform:translateY(-50%)!important;
      width:15px!important;height:15px!important;border-radius:50%!important;
      background:#ffffff!important;box-shadow:0 1px 3px rgba(0,0,0,.25)!important;
      transition:left .32s cubic-bezier(.2,.8,.2,1)!important;
    }
    .stApp:has(#xray-theme-marker[data-theme="dark"]) .st-key-theme_toggle_control button::before {
      background:var(--switch-track-on)!important;
      border-color:#c7baff!important;
    }
    .stApp:has(#xray-theme-marker[data-theme="dark"]) .st-key-theme_toggle_control button::after {left:31px!important;}

    /* File uploader: force contrast on every Streamlit upload control, including Batch Uji. */
    .stApp [data-testid="stFileUploaderDropzone"] {
      background:var(--card2)!important;border:1px dashed var(--line)!important;
      border-radius:14px!important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button,
    .stApp [data-testid="stFileUploaderDropzone"] [data-testid^="stBaseButton"] {
      background:#6550df!important; background-image:none!important;
      border:1px solid #6550df!important; border-radius:10px!important;
      color:#ffffff!important; -webkit-text-fill-color:#ffffff!important;
      opacity:1!important; font-weight:750!important;
      box-shadow:0 3px 10px rgba(69,50,147,.18)!important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button :is(p,span,div),
    .stApp [data-testid="stFileUploaderDropzone"] [data-testid^="stBaseButton"] :is(p,span,div) {
      color:#ffffff!important;-webkit-text-fill-color:#ffffff!important;
      opacity:1!important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button svg,
    .stApp [data-testid="stFileUploaderDropzone"] [data-testid^="stBaseButton"] svg {
      color:#ffffff!important;stroke:#ffffff!important;
    }
    .stApp [data-testid="stFileUploaderDropzone"] button:hover {
      background:#5236c3!important;border-color:#5236c3!important;
    }
    .stApp [data-testid="stFileUploaderDropzoneInstructions"] :is(span,small,p,div),
    .stApp [data-testid="stFileUploaderDropzone"] small {
      color:var(--muted)!important;-webkit-text-fill-color:var(--muted)!important;
      opacity:1!important;
    }
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] :is(span,small,p,div),
    .stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {
      color:#eeebff!important;-webkit-text-fill-color:#eeebff!important;
    }
    /* Ensure all status-message text remains readable even when Streamlit defaults differ. */
    .stApp [data-testid="stAlert"] {
      background:var(--card2)!important;border:1px solid var(--line)!important;
      color:var(--text)!important;
    }
    .stApp [data-testid="stAlert"] :is(p,span,div) {
      color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;
    }
    .batch-empty {
      display:flex;align-items:center;gap:12px;padding:18px 20px;margin:10px 0 17px;
      border:1px solid var(--line);border-left:4px solid var(--accent);
      border-radius:13px;background:var(--card2);color:var(--text)!important;
      font-size:13px;font-weight:600;line-height:1.6;
    }
    .batch-empty .batch-empty-icon {
      display:grid;place-items:center;flex:0 0 auto;border-radius:50%;
      color:var(--accent)!important;background:var(--card);width:29px;height:29px;
      font-size:16px;font-weight:800;
    }
    .batch-empty span {color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;}
    @media(max-width:1000px){.stats{grid-template-columns:repeat(2,minmax(0,1fr));}.hero-visual{width:135px;height:128px;}.hero-visual img{width:105px;height:105px}}
    @media(max-width:650px){.stApp .block-container{padding-top:4.75rem!important;}
      .topbar .crumb{font-size:10px;line-height:1.4;}
      .stApp .st-key-theme_toggle_control button{min-width:145px!important;font-size:11px!important;}
      .stats{grid-template-columns:1fr 1fr;gap:9px;}.stat-card{padding:12px;min-height:112px;}.stat-value{font-size:19px;}
      .hero{padding:23px 19px;}.hero-visual{display:none;}.block-container{padding-left:1rem;padding-right:1rem;}.top-pill{display:none;}}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    st.markdown(
        f'<span id="xray-theme-marker" data-theme="{theme}" '
        'style="display:none" aria-hidden="true"></span>',
        unsafe_allow_html=True,
    )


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
        stat_card("PROSES TERCEPAT", f"{metric_string(fastest['Waktu (ms)'])} ms", fastest["Metode"], "⚡", p["amber"]),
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


def before_after_view(before: np.ndarray, after: np.ndarray,
                      before_label: str, after_label: str, theme: str) -> None:
    """A standalone interactive wipe slider, using Streamlit's supported HTML component."""
    if before.shape != after.shape:
        raise ValueError("Perbandingan hanya mendukung gambar dengan dimensi sama.")
    p = PALETTES[theme]
    left = png_b64(before)
    right = png_b64(after)
    before_label, after_label = safe_label(before_label), safe_label(after_label)
    html = '''<!DOCTYPE html><html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  *{box-sizing:border-box} body{margin:0;font-family:Arial,sans-serif;background:transparent}
  .frame{position:relative;width:100%;height:383px;background:#0d0d1b;border-radius:17px;overflow:hidden;
     border:1px solid __BORDER__;user-select:none;--split:50%}
  .frame img{position:absolute;width:100%;height:100%;object-fit:contain;inset:0;pointer-events:none}
  .frame .after{clip-path:inset(0 calc(100% - var(--split)) 0 0)}
  .frame .line{position:absolute;top:0;bottom:0;left:var(--split);width:2px;background:#fff;
     transform:translateX(-50%);pointer-events:none;box-shadow:0 0 11px rgba(0,0,0,.3)}
  .handle{position:absolute;left:var(--split);top:50%;transform:translate(-50%,-50%);pointer-events:none;
     width:42px;height:42px;display:grid;place-items:center;background:#fff;border-radius:50%;
     color:#4c3ac2;font-size:22px;font-weight:bold;box-shadow:0 4px 22px rgba(0,0,0,.3)}
  .badge{position:absolute;top:16px;z-index:4;color:#fff;background:rgba(18,12,46,.72);border:1px solid rgba(255,255,255,.22);
     backdrop-filter:blur(8px);padding:9px 13px;border-radius:10px;font-size:11px;font-weight:700;max-width:45%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .badge.left{left:15px}.badge.right{right:15px}
  .slider{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:ew-resize;z-index:5;margin:0}
  .below{display:flex;justify-content:space-between;align-items:center;margin:11px 3px;color:__MUTED__;font-size:12px;font-weight:700;gap:10px}
  .below .tip{font-weight:400;text-align:center;flex:1}
  @media(max-width:600px){.frame{height:320px}.badge{font-size:10px;padding:7px}}
</style></head><body>
<div class="frame" id="comparison">
  <img src="data:image/png;base64,__BEFORE__" alt="Sebelum" />
  <img class="after" src="data:image/png;base64,__AFTER__" alt="Sesudah" />
  <div class="line"></div><div class="handle">‹ ›</div>
  <div class="badge left">BEFORE · __BEFORE_LABEL__</div><div class="badge right">AFTER · __AFTER_LABEL__</div>
  <input id="wipe" class="slider" type="range" min="0" max="100" value="50" step="1"
         aria-label="Geser untuk membandingkan sebelum dan sesudah" />
</div>
<div class="below"><span>◀ SEBELUM</span><span class="tip">Geser pembatas atau gunakan tombol panah keyboard</span><span>SESUDAH ▶</span></div>
<script>
const range = document.querySelector('#wipe');
const frame = document.querySelector('#comparison');
range.addEventListener('input', () => frame.style.setProperty('--split',range.value+'%'));
</script></body></html>'''
    for marker, val in {
        "__BORDER__": p["line"], "__MUTED__": p["muted"],
        "__BEFORE__": left, "__AFTER__": right,
        "__BEFORE_LABEL__": before_label, "__AFTER_LABEL__": after_label,
    }.items():
        html = html.replace(marker, val)
    components.html(html, height=433, scrolling=False)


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
            uploaded = st.file_uploader("Upload X-Ray (PNG/JPG)", type=["png", "jpg", "jpeg"],
                                        help="Maksimum 20 MB per file. Citra dikonversi ke grayscale 8-bit.")
        else:
            chosen_sample = st.selectbox("Pilih citra contoh", samples,
                                         format_func=lambda path: path.stem.replace("sample_xray_", "").replace("_", " ").title())
        st.markdown('<div class="sidebar-group">02 &nbsp; / &nbsp; SIMULASI DERAU</div>', unsafe_allow_html=True)
        noise_name = st.selectbox("Jenis derau", ["Gaussian", "Salt-and-Pepper", "Tanpa Derau"])
        noise_map = {"Gaussian": "gaussian", "Salt-and-Pepper": "salt_pepper", "Tanpa Derau": "none"}
        noise_type = noise_map[noise_name]
        if noise_type == "gaussian":
            noise_level = st.slider("Intensitas · Sigma", 5.0, 60.0, 20.0, 1.0)
        elif noise_type == "salt_pepper":
            noise_level = st.slider("Rasio piksel berderau", 0.01, 0.25, 0.05, 0.01, format="%.2f")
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
            ref_img = load_gray_bytes(uploaded.getvalue())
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
    batch_files = st.file_uploader("Pilih beberapa citra PNG/JPG", type=["png", "jpg", "jpeg"],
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
                original = load_gray_bytes(f.getvalue())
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
                                                           tuple((f.name, f.size) for f in batch_files))}
    result = st.session_state.get("batch_result")
    signature = (cfg["noise_type"], cfg["noise_level"], cfg["seed"],
                 tuple(cfg["filter_params"].items()), tuple((f.name, f.size) for f in batch_files))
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
def load_ai_detector(model_bytes: bytes | None = None) -> XRayGradCAMDetector:
    return XRayGradCAMDetector(model_bytes=model_bytes)


def make_comparison_3panel_png(panels: list[tuple[str, dict, str]], theme: str = "light") -> bytes:
    p = PALETTES[theme]
    fig, axes = plt.subplots(1, len(panels), figsize=(15.5, 4.9), dpi=140, facecolor=p["chart"])
    for ax, (title, res, sub) in zip(axes, panels):
        ax.imshow(res["overlay"])
        ax.axis("off")
        ax.set_title(
            f"{title}\n{res['label']} ({res['confidence']:.1f}%)\n{sub}",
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
        "Unggah foto rontgen dada untuk mendeteksi kondisi derau, menerapkan filter paling sesuai, dan melihat area fokus model klasifikasi.",
        "ANALISIS OTOMATIS",
    )

    c_up, c_mode, c_alpha = st.columns([1.45, 1.25, 0.95], gap="medium")
    with c_up:
        quick_upload = st.file_uploader(
            "Unggah foto rontgen dada (PNG/JPG)",
            type=["png", "jpg", "jpeg"],
            key="autoscan_quick_upload",
        )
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

    active_img = ref
    active_name = img_name
    if quick_upload is not None:
        try:
            active_img = load_gray_bytes(quick_upload.getvalue())
            active_name = quick_upload.name
        except ValueError as exc:
            st.error(str(exc))
            return

    detector = load_ai_detector(None)
    auto_res = auto_enhance_image(active_img)
    pred = detector.predict(auto_res["enhanced_image"], alpha=alpha, view_mode=view_mode)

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
            f'<div style="font-size:11px;letter-spacing:1px;font-weight:700;opacity:0.9;">HASIL KLASIFIKASI CITRA (NON-KLINIS)</div>'
            f'<div style="font-size:25px;font-weight:800;margin-top:4px;line-height:1.15;">{safe_label(pred["label"])}</div>'
            f'<div style="font-size:14px;margin-top:6px;opacity:0.95;">Skor Keyakinan: <b>{pred["confidence"]:.1f}%</b> · Waktu Proses {pred["elapsed_ms"]:.1f} ms</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Distribusi Probabilitas:**")
        for cls_name, pct in pred["probs"].items():
            st.progress(min(max(int(round(pct)), 0), 100), text=f"{cls_name}: {pct:.1f}%")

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
        attack_choice = st.radio(
            "Jenis gangguan yang diujikan:",
            ["Salt-and-Pepper (5%)", "Gaussian (sigma = 20)"],
            horizontal=True,
            key="autoscan_attack_choice",
        )
    with sim_col2:
        run_sim = st.button("▶ Jalankan Simulasi Pemulihan", type="primary", width="stretch", key="btn_run_sim")

    if run_sim:
        st.session_state["autoscan_sim_active"] = True

    if st.session_state.get("autoscan_sim_active", False):
        if "Salt-and-Pepper" in attack_choice:
            n_type, n_lvl, atk_lbl = "salt_pepper", 0.05, "Salt-and-Pepper 5%"
        else:
            n_type, n_lvl, atk_lbl = "gaussian", 20.0, "Gaussian (σ=20)"

        noisy_img = apply_noise(active_img, noise_type=n_type, intensity=n_lvl, seed=int(seed))
        recovered_info = auto_enhance_image(noisy_img)
        recovered_img = recovered_info["enhanced_image"]

        m_noisy = evaluate_enhancement(active_img, noisy_img, 0.0)
        m_recov = evaluate_enhancement(active_img, recovered_img, recovered_info["filter_ms"])

        pred_clean = detector.predict(active_img, alpha=alpha, view_mode=view_mode)
        pred_noisy = detector.predict(noisy_img, alpha=alpha, view_mode=view_mode)
        pred_recov = detector.predict(recovered_img, alpha=alpha, view_mode=view_mode)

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
            if eval_cm.exists():
                st.image(str(eval_cm), width="stretch")

    st.markdown(
        '<div class="note-strip">Batasan penggunaan: Keluaran klasifikasi, kotak fokus, dan peta warna Grad-CAM '
        'disediakan khusus untuk kajian teknis kualitas citra dan pembelajaran, bukan sebagai alat diagnosis medis.</div>',
        unsafe_allow_html=True,
    )


def render_guide_tab():
    heading(
        "Panduan Penggunaan & Kamus Istilah",
        "Penjelasan singkat dengan bahasa sehari-hari agar alur pengolahan citra mudah diikuti oleh siapa saja.",
        "PANDUAN",
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            '<div class="note-strip"><b>Langkah 1 — Pilih atau Unggah Citra</b><br>'
            'Gunakan foto rontgen dada bawaan atau unggah berkas PNG/JPG Anda sendiri. '
            'Citra otomatis diubah ke format keabuan (grayscale 8-bit, rentang 0–255).</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="note-strip"><b>Langkah 2 — Amati Analisis & Simulasi</b><br>'
            'Pada tab <b>Analisis Otomatis</b>, sistem menilai apakah citra bersih atau berderau, '
            'memilih filter yang sesuai, lalu menampilkan peta fokus Grad-CAM.</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="note-strip"><b>Langkah 3 — Eksplorasi Parameter Manual</b><br>'
            'Buka tab <b>Perbandingan Filter</b>, <b>Metrik &amp; Grafik</b>, dan <b>Histogram</b> '
            'untuk mengubah slider parameter di sidebar dan mengunduh hasil uji (PNG/CSV).</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Kamus Istilah Ringkas")
    glossary = pd.DataFrame([
        ("Derau Gaussian (sigma)", "Gangguan berupa bintik halus merata seperti pasir. Makin besar nilai sigma, makin kabur/berpasir gambarnya."),
        ("Derau Salt-and-Pepper", "Gangguan berupa titik putih pekat (255) dan hitam pekat (0) yang muncul acak pada persentase piksel tertentu."),
        ("Random Seed (42)", "Kunci acak agar pola derau yang dihasilkan selalu sama persis setiap pengujian diulang sehingga perbandingan tetap adil."),
        ("Median Filter (ksize)", "Mengambil nilai tengah dalam kotak piksel (misal 5×5). Sangat efektif membuang titik hitam-putih Salt-and-Pepper."),
        ("Bilateral Filter (d, sigma)", "Menghaluskan area berderau berdasarkan kedekatan jarak dan kemiripan warna sekaligus, sehingga tepi tulang tetap tajam."),
        ("CLAHE (clipLimit, grid)", "Memperbaiki kontras secara lokal per petak gambar. Cocok untuk citra pudar/kontras rendah, namun bukan peredam derau utama."),
        ("PSNR (dB)", "Mengukur kebersihan sinyal citra hasil terhadap citra asli. Semakin tinggi nilainya (misal >30 dB), semakin baik."),
        ("SSIM (0 sampai 1)", "Mengukur kemiripan struktur, tepi, dan terang-gelap menurut mata manusia. Semakin mendekati 1,0 semakin mirip citra asli."),
        ("MSE", "Rata-rata kuadrat kesalahan nilai piksel terhadap citra asli. Semakin kecil (mendekati 0), semakin sedikit kesalahannya."),
        ("Grad-CAM & Kotak Fokus", "Peta warna yang menunjukkan bagian mana dari citra yang paling memengaruhi keputusan model klasifikasi MobileNetV2."),
    ], columns=["Istilah / Parameter", "Penjelasan Sederhana"])
    st.dataframe(glossary, width="stretch", hide_index=True)

    st.markdown("### Ringkasan Pemilihan Filter")
    cheat = pd.DataFrame([
        ("Bintik hitam-putih tajam (Salt-and-Pepper)", "Median Filter", "Nilai tengah otomatis menyingkirkan piksel ekstrem 0 dan 255."),
        ("Bintik pasir halus merata (Gaussian)", "Bilateral Filter", "Menghaluskan derau tanpa mengaburkan batas struktur tulang."),
        ("Gambar pudar / kontras rendah (tanpa derau berat)", "CLAHE", "Memperjelas detail gelap-terang secara adaptif di tiap petak lokal."),
    ], columns=["Kondisi Citra", "Filter yang Disarankan", "Alasan Singkat"])
    st.dataframe(cheat, width="stretch", hide_index=True)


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
        heading("Mulai dari Citra X-Ray", "Unggah citra PNG/JPG melalui sidebar untuk memulai analisis.")
        st.info("Belum ada citra yang dipilih. Anda juga dapat memilih citra contoh dari panel sebelah kiri.")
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
        render_guide_tab()
    st.markdown('<div class="small-foot">XRAY CLARITY LAB &nbsp;·&nbsp; Proyek Akhir Pengolahan Citra Digital'
                ' &nbsp;·&nbsp; Evaluasi Teknis Non-Klinis</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
