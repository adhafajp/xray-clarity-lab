"""V12: sidebar is the ONLY input source for automatic analysis."""
from pathlib import Path
import numpy as np
import pytest

from ui.autoscan_sources import resolve_sidebar_image, autoscan_fingerprint

ROOT=Path(__file__).resolve().parents[1]


def test_sidebar_image_is_used_unchanged():
    img=np.full((16,16), 12, dtype=np.uint8)
    active,name=resolve_sidebar_image(img,"xray_toraks_asli.jpg")
    assert active is img and name == "xray_toraks_asli.jpg"


def test_missing_sidebar_cannot_silently_fallback_to_bone_or_old_upload():
    with pytest.raises(ValueError, match="sidebar"):
        resolve_sidebar_image(None, None)
    with pytest.raises(ValueError, match="sidebar"):
        resolve_sidebar_image(None, "old.jpg")


def test_fingerprint_changes_when_image_name_or_model_changes():
    img=np.full((16,16), 12, dtype=np.uint8)
    fp=autoscan_fingerprint(img,"a.png","rev1")
    assert autoscan_fingerprint(img,"a.png","rev1") == fp
    assert autoscan_fingerprint(img,"b.png","rev1") != fp
    assert autoscan_fingerprint(img,"a.png","rev2") != fp
    img2=img.copy();img2[0,0]=99
    assert autoscan_fingerprint(img2,"a.png","rev1") != fp


def test_automatic_analysis_has_no_second_source_or_uploader():
    app=(ROOT/'app.py').read_text(encoding="utf-8")
    assert 'Sumber citra Analisis Otomatis' not in app
    assert 'autoscan_quick_upload' not in app
    assert 'autoscan_source_v11' not in app
    assert 'resolve_sidebar_image(ref, img_name)' in app
    assert 'autoscan_fingerprint(active_img, active_name, revision)' in app
    assert 'st.session_state.pop("autoscan_snapshot", None)' in app
    assert 'st.session_state.pop("autoscan_sim_signature", None)' in app
    assert 'render_autoscan_tab(None,' not in app


def test_sidebar_still_has_both_example_and_upload_options():
    app=(ROOT/'app.py').read_text(encoding="utf-8")
    assert '["Citra Contoh", "Upload Sendiri"]' in app
    assert 'st.selectbox("Pilih citra contoh", samples' in app
    assert 'Upload X-Ray (PNG/JPG/DICOM opsional)' in app
    sample=ROOT/'data'/'sample_xray'/'xray_toraks_asli.jpg'
    assert sample.exists() and sample.stat().st_size > 0
