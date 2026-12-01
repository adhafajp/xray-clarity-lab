"""Single-image-source contract for the automated analysis tab.

The sidebar is the only source selector: no fallback or AI-only upload.
Pure utilities allow regression tests without launching Streamlit.
"""
from __future__ import annotations

import hashlib
import numpy as np


def resolve_sidebar_image(sidebar_image: np.ndarray | None, sidebar_name: str | None) -> tuple[np.ndarray, str]:
    """Return the active sidebar image or explain what the user must do."""
    if sidebar_image is None or not sidebar_name:
        raise ValueError("Pilih citra contoh atau unggah gambar melalui sidebar untuk memulai Analisis Otomatis.")
    if not isinstance(sidebar_image, np.ndarray) or sidebar_image.ndim != 2:
        raise ValueError("Citra aktif dari sidebar harus berupa citra grayscale yang valid.")
    return sidebar_image, sidebar_name


def autoscan_fingerprint(image: np.ndarray, name: str, model_revision: str) -> str:
    """Invalidate old AI outputs when the image, source filename or model changes."""
    digest = hashlib.sha256()
    for part in (name.encode("utf-8"), model_revision.encode("utf-8"),
                 str(image.shape).encode("ascii"), str(image.dtype).encode("ascii"),
                 image.tobytes(order="C")):
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()
