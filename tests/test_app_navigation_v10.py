"""V10: no empty Streamlit pages, no advanced UI, keep X-ray example."""
from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parents[1]

def test_streamlit_does_not_expose_empty_advanced_or_guide_pages():
    assert not (ROOT / "pages").exists()
    app=(ROOT / "app.py").read_text(encoding="utf-8")
    assert "from ui.guide import render_guide_tab" in app
    assert '"⚗  Eksperimen Lanjutan"' not in app
    assert "render_advanced_tab(" not in app
    assert "with tab_g:" in app
    assert (ROOT / "ui" / "guide.py").is_file()

def test_original_chest_bone_xray_remains_accessible_for_ai():
    img=ROOT / "data" / "sample_xray" / "xray_toraks_asli.jpg"
    assert img.is_file()
    image=cv2.imread(str(img),cv2.IMREAD_GRAYSCALE)
    assert image is not None and image.shape == (640,480)
    app=(ROOT / "app.py").read_text(encoding="utf-8")
    assert 'XRAY_TULANG_SAMPLE = SAMPLE_DIR / "xray_toraks_asli.jpg"' in app
    assert 'st.selectbox("Pilih citra contoh", samples' in app
    assert 'resolve_sidebar_image(ref, img_name)' in app
    assert 'Sumber citra Analisis Otomatis' not in app
