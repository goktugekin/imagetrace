"""Streamlit ve diğer istemciler için JPEG Plus bağlantısı."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def _decode(data, flags):
    if data:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
        if image is not None:
            return image
    raise ValueError("Görüntü okunamadı. Geçerli bir PNG veya JPEG seçin.")


def evaluate(data: bytes):
    """Karar, güncel gri harita ve önceki gri harita döndürür."""
    proc = subprocess.run(
        [os.getenv("IMAGETRACE_PYTHON", sys.executable), "-B", "ince_motor.py"],
        cwd=HERE, input=data, capture_output=True, timeout=180,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode:
        print(proc.stderr.decode(errors="replace"), file=sys.stderr)
        raise RuntimeError("JPEG Plus analizi tamamlanamadı. Motor bağımlılıklarını kontrol edin.")
    decision = json.loads(proc.stdout)
    heat, previous = (
        _decode(base64.b64decode(decision.pop(key)), cv2.IMREAD_GRAYSCALE)
        for key in ("map_png", "previous_png")
    )
    return decision, heat, previous


def render(original, heat, alpha=0.65):
    """RGB görüntüye yalnızca destek bulunan bölgeleri ekler."""
    view = original.copy()
    mask = heat > 0
    colors = np.empty_like(view)
    colors[:, :, 0] = 255
    colors[:, :, 1] = np.clip(300 - heat.astype(float) * 1.1, 20, 235).astype(np.uint8)
    colors[:, :, 2] = 20
    view[mask] = cv2.addWeighted(view, 1 - alpha, colors, alpha, 0)[mask]
    if alpha:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, contours, -1, (255, 230, 80), 1, cv2.LINE_AA)
    return view


MAX_ANALYSIS_SIDE = 1600


def analyze_bytes(data: bytes) -> dict:
    """Yüklenen dosyanın özgün baytlarını yeniden sıkıştırmadan analiz eder.

    Çok yüksek çözünürlüklü (>1600 px) fotoğraflarda CPU zaman aşımını önlemek
    için kopyalama taraması 1600 px kopya üzerinde çalıştırılıp maske özgün
    boyuta geri ölçeklenir.
    """
    bgr = _decode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    eval_data = data
    scaled = False
    if max(h, w) > MAX_ANALYSIS_SIDE:
        scale = MAX_ANALYSIS_SIDE / float(max(h, w))
        nw, nh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        small_bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            eval_data = buf.tobytes()
            scaled = True
    decision, heat, _ = evaluate(eval_data)
    if scaled and heat.shape != (h, w):
        heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
        decision["scaled_for_speed"] = True
    return {
        "decision": decision,
        "heat": heat,
        "heatmap_overlay": render(rgb, heat),
    }
