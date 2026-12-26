"""Keep the moving divider in the browser, independent of model inference."""
from base64 import b64encode
from pathlib import Path

import cv2
import streamlit as st


def _preview(rgb, size):
    if rgb.shape[:2] != size[::-1]:
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Karşılaştırma önizlemesi oluşturulamadı.")
    return "data:image/png;base64," + b64encode(buf).decode("ascii")


def show(original, heatmap, label="Isı haritası", *, single=False):
    if original.shape != heatmap.shape:
        st.warning("Görüntü boyutları eşleşmediği için karşılaştırma açılamadı.")
        st.image(heatmap, width="stretch")
        return
    height, width = original.shape[:2]
    factor = min(1, 2400 / max(width, height))
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    template = Path(__file__).with_name("karsilastir.html").read_text(encoding="utf-8-sig")
    from html import escape
    template = template.replace("Isı haritası",escape(label)).replace("Seçili katmanların ısı haritası",escape(label)).replace("ısı haritası yüzde",escape(label)+" yüzde")
    template = template.replace('__MODE__', 'class="single" tabindex="0" aria-label="Yakınlaştırılabilir görüntü"' if single else '').replace('__CENTER__','hidden' if single else '')
    page = (template.replace("__WIDTH__", str(size[0]))
            .replace("__HEIGHT__", str(size[1]))
            .replace("__LIMIT__", str(max(1, round(570 * width / height))))
            .replace("__ORIGINAL__", "" if single else _preview(original, size))
            .replace("__MAP__", _preview(heatmap, size)))
    if single:
        page=page[:page.index('<div id="left">')]+page[page.index('<span class="tag"'):]
    st.iframe(page, height="content")

