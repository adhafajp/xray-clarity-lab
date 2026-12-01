import io
import sys
import numpy as np
import pytest
from src.noise import add_gaussian_noise,add_salt_and_pepper_noise
from src.filters import apply_median_filter,apply_bilateral_filter,apply_clahe
from src.metrics import compute_mse,compute_ssim,compute_psnr
from src.advanced import combined_pipeline, supplemental_metrics, contrast_to_noise_ratio
from src.detector import analyze_image_quality, XRayGradCAMDetector
from src.ai_evaluation import evaluate_predictions
from src.dicom_io import read_dicom_grayscale

@pytest.fixture
def phantom():
    x=np.linspace(30,190,96,dtype=np.uint8)
    img=np.tile(x,(96,1))
    img[20:70,30:65]=100
    return img

def test_noise_zero_and_deterministic(phantom):
    assert np.array_equal(phantom,add_gaussian_noise(phantom,0))
    assert np.array_equal(add_gaussian_noise(phantom,20),add_gaussian_noise(phantom,20))
    noisy=add_salt_and_pepper_noise(phantom,.05)
    assert 0.035 < np.mean(noisy!=phantom) < .065

def test_metrics_identity(phantom):
    assert compute_mse(phantom,phantom)==0
    assert compute_psnr(phantom,phantom)==float('inf')
    assert compute_ssim(phantom,phantom)==pytest.approx(1.0,abs=1e-10)

def test_metrics_reference_ssim(phantom):
    sk=pytest.importorskip('skimage.metrics')
    b=add_gaussian_noise(phantom,10)
    # Custom implementation uses OpenCV border reflect and population variance.
    # Difference versus skimage is tested within a modest tolerance.
    assert abs(compute_ssim(phantom,b)-sk.structural_similarity(phantom,b,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False)) < .03

def test_filters_and_pipelines(phantom):
    noisy=add_salt_and_pepper_noise(phantom,.10)
    median,_=apply_median_filter(noisy,5)
    assert compute_mse(phantom,median)<compute_mse(phantom,noisy)
    for fn in (apply_bilateral_filter,apply_clahe):
        result,_=fn(noisy)
        assert result.shape==phantom.shape and result.dtype==np.uint8
    for method in ('Median → CLAHE','Bilateral → CLAHE'):
        result,ms=combined_pipeline(noisy,method)
        assert result.shape==phantom.shape and ms>=0
        assert 'Kontras RMS' in supplemental_metrics(phantom,result)

def test_auto_quality_proxy():
    from pathlib import Path
    import cv2
    root=Path(__file__).resolve().parents[1]/'data'/'sample_xray'
    normal=cv2.imread(str(root/'sample_xray_normal_contrast.png'),0)
    low=cv2.imread(str(root/'sample_xray_low_contrast.png'),0)
    assert analyze_image_quality(low)['recommended_filter']=='CLAHE'
    assert analyze_image_quality(add_gaussian_noise(normal,20))['recommended_filter']=='Bilateral Filter'
    assert analyze_image_quality(add_salt_and_pepper_noise(normal,.05))['recommended_filter']=='Median Filter'

def test_cnr_roi(phantom):
    with pytest.raises(ValueError):contrast_to_noise_ratio(phantom,(-1,0,10,10),(40,40,50,50))
    assert contrast_to_noise_ratio(phantom,(10,10,20,20),(40,40,50,50))>=0

def test_ai_metrics():
    out=evaluate_predictions(['NORMAL','NORMAL','PNEUMONIA','PNEUMONIA'],['NORMAL','PNEUMONIA','NORMAL','PNEUMONIA'],[.1,.7,.3,.8])
    assert out['TP']==out['TN']==out['FP']==out['FN']==1
    assert out['specificity']==.5 and out['balanced_accuracy']==.5
    assert out['roc_auc'] is not None

def test_dicom_optional_and_no_metadata():
    try:
        import pydicom
    except ImportError:
        with pytest.raises(ValueError,match='pydicom|DICOM'):read_dicom_grayscale(b'not a dicom')
        return
    from pydicom.dataset import FileDataset,FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian,SecondaryCaptureImageStorage,generate_uid
    meta=FileMetaDataset(); meta.TransferSyntaxUID=ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID=SecondaryCaptureImageStorage;meta.MediaStorageSOPInstanceUID=generate_uid()
    ds=FileDataset('x',{},file_meta=meta,preamble=b'\x00'*128)
    ds.PatientName='IDENTITY TEST' # Must NEVER leak to output
    ds.Rows=32;ds.Columns=32;ds.SamplesPerPixel=1;ds.PhotometricInterpretation='MONOCHROME2'
    ds.BitsAllocated=16;ds.BitsStored=12;ds.HighBit=11;ds.PixelRepresentation=0
    ds.PixelData=np.arange(32*32,dtype=np.uint16).tobytes()
    by=io.BytesIO();ds.save_as(by)
    out=read_dicom_grayscale(by.getvalue())
    assert out.shape==(32,32) and out.dtype==np.uint8
