from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def test_before_after_visual_orientation_contract():
    src=(ROOT/'ui'/'before_after.py').read_text(encoding='utf-8')
    assert 'clip-path:inset(0 0 0 var(--split))' in src
    assert '<div class="badge left">BEFORE' in src
    assert '<div class="badge right">AFTER' in src
    assert 'aria-label="Geser untuk membandingkan' in src

def test_theme_contrast_contract():
    src=(ROOT/'ui'/'theme.py').read_text(encoding='utf-8')
    assert 'background:#f7f6fd!important; color:#211b40!important' in src
    assert '--sidebar-chevron: #352b73' in src
    assert 'data-testid="stFileUploaderDropzone"' in src
    assert 'prefers-reduced-motion: reduce' in src

def test_avoid_unsafe_model_loading():
    src=(ROOT/'src'/'detector.py').read_text(encoding='utf-8')
    assert 'weights_only=True' in src
    assert 'weights_only=False' not in src
