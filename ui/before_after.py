"""Interactive before/after wipe viewer; keeps original orientation and keyboard slider."""
from __future__ import annotations
import base64
from html import escape
import cv2
import numpy as np
import streamlit.components.v1 as components
from .theme import PALETTES

def png_b64(image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:raise ValueError("Gagal encoding PNG")
    return base64.b64encode(encoded.tobytes()).decode("ascii")

def safe_label(value):
    return escape(str(value), quote=True)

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
  /* Before remains left of the handle; After is revealed on the RIGHT. */
  .frame .after{clip-path:inset(0 0 0 var(--split))}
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

