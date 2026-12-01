"""Optional DICOM reader. Returns only anonymized grayscale uint8 pixels, NEVER metadata.

Display windowing is not lossless raw-signal conversion. DICOM is used here only
for classroom visual experiments, not for medical display or diagnosis.
"""
from __future__ import annotations
import io
import numpy as np
import cv2

MAX_DICOM_BYTES = 20*1024*1024
MAX_PIXELS = 32_000_000

def read_dicom_grayscale(raw: bytes) -> np.ndarray:
    if len(raw)>MAX_DICOM_BYTES:
        raise ValueError("Berkas DICOM melebihi 20 MB")
    try:
        import pydicom
        from pydicom.pixel_data_handlers.util import apply_modality_lut,apply_voi_lut
    except ImportError as exc:
        raise ValueError("Pasang dukungan DICOM: pip install -r requirements-dicom.txt") from exc
    try:
        ds=pydicom.dcmread(io.BytesIO(raw),force=False)
        arr=np.asarray(ds.pixel_array)
        if arr.ndim!=2:
            raise ValueError("Hanya DICOM monochrome 2D single-frame yang didukung")
        if arr.size>MAX_PIXELS or min(arr.shape)<16:
            raise ValueError("Ukuran pixel DICOM tidak didukung")
        if ds.get('PhotometricInterpretation','') not in ('MONOCHROME1','MONOCHROME2'):
            raise ValueError("Hanya MONOCHROME1/MONOCHROME2 didukung")
        arr=np.asarray(apply_modality_lut(arr,ds),dtype=np.float64)
        try:
            arr=np.asarray(apply_voi_lut(arr,ds),dtype=np.float64)
        except (ValueError,TypeError,KeyError):
            pass
        valid=np.isfinite(arr)
        if not valid.any():
            raise ValueError("DICOM tidak memiliki piksel valid")
        # Prefer VOI LUT/window when present; otherwise robust display scaling.
        low,high=np.percentile(arr[valid],[0.5,99.5])
        if high<=low:
            low,high=float(np.min(arr[valid])),float(np.max(arr[valid]))
        arr=np.nan_to_num(arr,nan=low,posinf=high,neginf=low)
        out=np.clip((arr-low)/max(high-low,1e-8)*255,0,255).astype(np.uint8)
        if ds.PhotometricInterpretation=='MONOCHROME1':
            out=255-out
        return out.copy()
    except (ValueError,TypeError,KeyError,AttributeError) as exc:
        raise ValueError(f"DICOM tidak dapat diproses: {exc}") from exc
    except Exception as exc:
        raise ValueError("Gagal membaca DICOM; pastikan data valid dan codec pixel terpasang") from exc
