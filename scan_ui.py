"""Temporary analysis view. The model always receives the original bytes."""
from base64 import b64encode
from io import BytesIO

from PIL import Image, ImageOps
import streamlit as st

STEPS = (
    ("prepare", "Modeller hazırlanıyor", "Hazırlık"),
    ("copy", "Kopyalanan alanlar aranıyor", "Kopyalama taraması"),
    ("features", "Görüntü izleri çıkarılıyor", "Görüntü özellikleri"),
    ("experts", "Üretim ve rötuş izleri inceleniyor", "Yapay zekâ ve rötuş"),
    ("local", "Bölgesel izler değerlendiriliyor", "Bölgesel analiz"),
    ("report", "Sonuç hazırlanıyor", "Analiz raporu"),
)

def preview(raw):
    with Image.open(BytesIO(raw)) as photo:
        width, height = photo.size
        photo.draft("RGB", (960, 640))
        photo.thumbnail((1080, 800))
        out = BytesIO()
        ImageOps.exif_transpose(photo).convert("RGB").save(out, "JPEG", quality=87)
    uri = b64encode(out.getvalue()).decode("ascii")
    return f"""<div class="scan-field">
        <div class="scan-frame">
            <img alt="İncelenen fotoğrafın önizlemesi" src="data:image/jpeg;base64,{uri}">
            <div class="scan-grid" aria-hidden="true"></div>
            <div class="scan-beam" aria-hidden="true"></div>
            <div class="scan-corners" aria-hidden="true"></div>
        </div>
        <div class="scan-spec">JPEG <span>·</span> {width} × {height} px</div>
    </div>"""

class Scan:
    def __init__(self, raw):
        self.placeholder = st.empty()
        with self.placeholder.container():
            with st.container(key="scanner"):
                image, status = st.columns([1.45, 1], vertical_alignment="center", gap="medium")
                image.html(preview(raw))
                self.status = status.empty()
                self.update("prepare")

    def update(self, stage):
        index = next(i for i, step in enumerate(STEPS) if step[0] == stage)
        rows = []
        for i, (_, _, name) in enumerate(STEPS):
            state = "done" if i < index else "active" if i == index else "pending"
            icon = '<svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M4 10l4 4 8-9"/></svg>' if i < index else f"{i+1:02}"
            current = ' aria-current="step"' if i == index else ""
            rows.append(f'<li class="{state}"{current}><span aria-hidden="true">{icon}</span>{name}</li>')
        self.status.html(f"""<div class="scan-status">
            <div class="scan-count"><i aria-hidden="true"></i> AŞAMA {index+1:02} / {len(STEPS):02}</div>
            <div role="status" aria-live="polite" class="scan-title">{STEPS[index][1]}<span>…</span></div>
            <ol>{''.join(rows)}</ol>
        </div>""")

    def clear(self):
        self.placeholder.empty()

