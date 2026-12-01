from pathlib import Path
import hashlib
import pytest
from src.detector import TORCH_AVAILABLE, XRayGradCAMDetector, DEFAULT_MODEL_PATH

@pytest.mark.skipif(not TORCH_AVAILABLE,reason='Optional AI dependency not installed')
def test_supplied_checkpoint_loads_safely():
    expected='842d2a4bab88198a5d10519661e2c9daf65dfa396c138bd80ec14493c45546c6'
    assert hashlib.sha256(DEFAULT_MODEL_PATH.read_bytes()).hexdigest()==expected
    detector=XRayGradCAMDetector()
    assert detector.mode=='cnn_gradcam'
    assert detector.class_names==['NORMAL','PNEUMONIA']
