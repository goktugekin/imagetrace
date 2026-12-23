"""ImageTrace görsel işaretleme ve etkileşimli büyüteç bileşenleri.

Bu modül tamamen offline çalışır (dış CDN veya internet bağlantısı yoktur):
- ``draw_suspicious_regions``: Anti-aliased halkalar ve Türkçe karakter destekli
  etiket hapları çizer. Bölge yoksa görüntüyü piksel piksel değiştirmeden döndürür.
- ``render_interactive_magnifier``: Bellek içi JPEG base64 data URI ile tek
  büyük çerçeve, isteğe bağlı ``İşaretleri Göster / Gizle`` geçiş düğmesi ve
  imleci takip eden dairesel büyüteç merceği içeren HTML/CSS/JS üretir.
"""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:
    from src.forensic_explainer import SuspiciousRegion

# Çerçeve içi yüksek kaliteli görüntüleme için en uzun kenar üst sınırı (piksel).
_MAX_EMBED_LONG_EDGE = 1400
_EMBED_JPEG_QUALITY = 90
_REFERENCE_DISPLAY_WIDTH = 680
_MAX_UPSCALE_FACTOR = 2.2

# Türkçe karakter (ğ, ş, ı, İ, ö, ü, ç, Ğ, Ş, Ö, Ü, Ç) destekli TTF adayları.
_BOLD_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSans.ttf",
)

# Halka renk paleti (RGB sırasıyla).
_COLOR_HIGH_RGB = (239, 68, 68)     # Kırmızı (#EF4444) — düz halka
_COLOR_MEDIUM_RGB = (245, 158, 11)  # Sarı / Amber (#F59E0B) — kesikli halka

_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Görüntüyü bitişik (contiguous) 3 kanallı RGB uint8 dizisine dönüştür."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"Beklenen görüntü biçimi (H, W, 3) RGB; alınan: {arr.shape}"
        )

    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(np.nanmax(arr)) if arr.size else 0.0
        if max_val <= 1.0:
            arr = arr * 255.0
        arr = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(arr)


def _load_turkish_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Türkçe karakterleri kusursuz çizen bir TrueType font yükle."""
    px_size = max(10, int(size))
    cached = _FONT_CACHE.get(px_size)
    if cached is not None:
        return cached

    font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
    for candidate in _BOLD_FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_absolute() and not path.exists():
            continue
        try:
            font = ImageFont.truetype(str(candidate), size=px_size)
            break
        except OSError:
            continue

    if font is None:
        font = ImageFont.load_default()

    _FONT_CACHE[px_size] = font
    return font


def _read_region_fields(
    region: Any,
) -> tuple[float, float, float, float, float, str, str]:
    """SuspiciousRegion veya duck-typed nesneden güvenli alan okuma."""
    cx = float(np.clip(float(getattr(region, "cx", 0.5)), 0.0, 1.0))
    cy = float(np.clip(float(getattr(region, "cy", 0.5)), 0.0, 1.0))
    rx = float(np.clip(float(getattr(region, "rx", 0.08)), 0.01, 0.95))
    ry = float(np.clip(float(getattr(region, "ry", 0.08)), 0.01, 0.95))
    intensity = float(np.clip(float(getattr(region, "intensity", 0.7)), 0.0, 1.0))
    label = str(getattr(region, "label", "") or "").strip()
    raw_severity = str(getattr(region, "severity", "high") or "high").strip().lower()
    severity = "medium" if raw_severity == "medium" else "high"
    return cx, cy, rx, ry, intensity, label, severity


def _build_dashed_ellipse_segments(
    px: int,
    py: int,
    prx: int,
    pry: int,
    base_thickness: int,
) -> list[np.ndarray]:
    """Elips çevresi boyunca eşit yay uzunluklu kesikli çizgi parçaları üret."""
    n_samples = 360
    angles = np.linspace(0.0, 2.0 * np.pi, n_samples + 1, dtype=np.float64)
    xs = px + prx * np.cos(angles)
    ys = py + pry * np.sin(angles)
    seg_lens = np.hypot(np.diff(xs), np.diff(ys))
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    perimeter = float(cum_s[-1])
    if perimeter <= 1.0:
        return []

    dash_px = max(10.0, float(base_thickness) * 4.0)
    gap_px = max(9.0, float(base_thickness) * 3.8)
    n_dashes = max(8, int(round(perimeter / (dash_px + gap_px))))
    period = perimeter / float(n_dashes)
    dash_len = period * 0.48

    segments: list[np.ndarray] = []
    for k in range(n_dashes):
        s_start = k * period
        s_end = s_start + dash_len
        pts_per_dash = max(6, int(round(dash_len / 2.5)))
        s_query = np.linspace(s_start, s_end, pts_per_dash)
        dx = np.interp(s_query, cum_s, xs)
        dy = np.interp(s_query, cum_s, ys)
        pts = np.stack([dx, dy], axis=-1).round().astype(np.int32).reshape(-1, 1, 2)
        segments.append(pts)
    return segments


def _draw_ring_stroke(
    canvas: np.ndarray,
    px: int,
    py: int,
    prx: int,
    pry: int,
    color: tuple[int, int, int],
    thickness: int,
    *,
    dashed_segments: list[np.ndarray] | None,
) -> None:
    """Düz veya kesikli anti-aliased elips konturu çiz."""
    if dashed_segments is None:
        cv2.ellipse(
            canvas,
            (px, py),
            (prx, pry),
            0.0,
            0.0,
            360.0,
            color,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
    elif dashed_segments:
        cv2.polylines(
            canvas,
            dashed_segments,
            isClosed=False,
            color=color,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )


def _boxes_overlap(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    pad: int = 3,
) -> bool:
    """İki (x1, y1, x2, y2) kutusunun çakışıp çakışmadığını kontrol et."""
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def draw_suspicious_regions(
    original_rgb: np.ndarray,
    regions: Sequence[SuspiciousRegion],
) -> np.ndarray:
    """Tespit edilen şüpheli bölgeleri zarif halkalar ve Türkçe etiketlerle çiz.

    Args:
        original_rgb: (H, W, 3) RGB ``uint8`` görüntü.
        regions: ``SuspiciousRegion`` nesneleri dizisi. Boşsa orijinal
            görüntünün kopyası hiçbir değişiklik yapılmadan döndürülür.

    Returns:
        (H, W, 3) RGB ``uint8`` açıklamalı görüntü.
    """
    rgb = _ensure_rgb_uint8(original_rgb)
    region_list = list(regions) if regions is not None else []
    if not region_list:
        return rgb.copy()

    h, w = rgb.shape[:2]
    max_dim = max(h, w)

    # Çizgi kalınlığı ve yazı boyutunu görüntü en uzun kenarına orantıla
    # ki hem 384px CASIA hem 3000px telefon fotoğraflarında tutarlı görünsün.
    ring_thick = max(2, int(round(max_dim * 0.0044)))
    font_size = max(11, int(round(max_dim * 0.029)))
    font = _load_turkish_font(font_size)

    # Katman 1: Yumuşak yarı saydam dolgu (tüm bölgeler)
    canvas = rgb.astype(np.float32)
    fill_layer = rgb.copy()
    fill_mask = np.zeros((h, w), dtype=np.float32)

    parsed_regions: list[
        tuple[int, int, int, int, float, str, tuple[int, int, int], list[np.ndarray] | None]
    ] = []
    for region in region_list:
        cx, cy, rx, ry, intensity, label, severity = _read_region_fields(region)
        px = int(round(cx * (w - 1)))
        py = int(round(cy * (h - 1)))
        prx = max(12, int(round(rx * w)))
        pry = max(12, int(round(ry * h)))
        is_medium = severity == "medium"
        color = _COLOR_MEDIUM_RGB if is_medium else _COLOR_HIGH_RGB
        dashed_segments = (
            _build_dashed_ellipse_segments(px, py, prx, pry, ring_thick)
            if is_medium
            else None
        )
        parsed_regions.append(
            (px, py, prx, pry, intensity, label, color, dashed_segments)
        )

        fill_alpha = (
            (0.08 + 0.06 * intensity) if is_medium else (0.12 + 0.10 * intensity)
        )
        region_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            region_mask,
            (px, py),
            (prx, pry),
            0.0,
            0.0,
            360.0,
            255,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        m = (region_mask.astype(np.float32) / 255.0) * fill_alpha
        # Çakışan bölgelerde aynı pikselde en yüksek alfa uygulansın
        update = m > fill_mask
        fill_mask[update] = m[update]
        fill_layer[update] = color

    alpha_3d = fill_mask[..., None]
    canvas = canvas * (1.0 - alpha_3d) + fill_layer.astype(np.float32) * alpha_3d
    base_rgb = np.clip(canvas, 0.0, 255.0).astype(np.uint8)

    # Katman 2: Koyu dış kontrast gölgesi (açık zeminlerde netlik)
    shadow_layer = base_rgb.copy()
    shadow_thick = ring_thick + max(3, int(round(ring_thick * 0.9)))
    for px, py, prx, pry, _intensity, _label, _color, dashed_segments in parsed_regions:
        _draw_ring_stroke(
            shadow_layer,
            px,
            py,
            prx,
            pry,
            (15, 23, 42),
            shadow_thick,
            dashed_segments=dashed_segments,
        )
    base_rgb = cv2.addWeighted(shadow_layer, 0.42, base_rgb, 0.58, 0.0)

    # Katman 3: İnce beyaz dış parlama çerçevesi (koyu zeminlerde netlik)
    glow_layer = base_rgb.copy()
    glow_thick = ring_thick + max(2, int(round(ring_thick * 0.45)))
    for px, py, prx, pry, _intensity, _label, _color, dashed_segments in parsed_regions:
        _draw_ring_stroke(
            glow_layer,
            px,
            py,
            prx,
            pry,
            (255, 255, 255),
            glow_thick,
            dashed_segments=dashed_segments,
        )
    base_rgb = cv2.addWeighted(glow_layer, 0.62, base_rgb, 0.38, 0.0)

    # Katman 4: Keskin kırmızı (düz) veya sarı/amber (kesikli) ana halka
    for px, py, prx, pry, _intensity, _label, color, dashed_segments in parsed_regions:
        _draw_ring_stroke(
            base_rgb,
            px,
            py,
            prx,
            pry,
            color,
            ring_thick,
            dashed_segments=dashed_segments,
        )

    # Katman 5: Türkçe etiket hapları (Pillow RGBA)
    pil_img = Image.fromarray(base_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    margin = max(4, int(round(max_dim * 0.01)))
    gap = max(5, int(round(max_dim * 0.012)))
    pad_x = max(7, int(round(font_size * 0.65)))
    pad_y = max(3, int(round(font_size * 0.34)))
    dot_r = max(3, int(round(font_size * 0.22)))
    dot_gap = max(4, int(round(font_size * 0.35)))
    outline_w = max(1, int(round(max_dim * 0.0014)))

    placed_boxes: list[tuple[int, int, int, int]] = []

    for px, py, prx, pry, _intensity, label, color, _dashed in parsed_regions:
        if not label:
            continue

        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        pill_w = pad_x + (dot_r * 2) + dot_gap + text_w + pad_x
        pill_h = text_h + pad_y * 2
        radius = max(4, pill_h // 2)

        # Yatay merkezleme (kenarlardan taşmayı engelle)
        x1 = px - pill_w // 2
        x1 = max(margin, min(w - pill_w - margin, x1))

        # Önce halkanın üstüne yerleştir; taşarsa altına al
        above_y = py - pry - pill_h - gap
        below_y = py + pry + gap
        if above_y >= margin:
            y1 = above_y
        elif below_y + pill_h <= h - margin:
            y1 = below_y
        else:
            y1 = max(margin, min(h - pill_h - margin, above_y))

        candidate = (x1, y1, x1 + pill_w, y1 + pill_h)
        if any(_boxes_overlap(candidate, prev) for prev in placed_boxes):
            # Alternatif olarak altına/üstüne taşı
            alt_y = below_y if y1 == above_y else above_y
            alt_y = max(margin, min(h - pill_h - margin, alt_y))
            alt_candidate = (x1, alt_y, x1 + pill_w, alt_y + pill_h)
            if not any(_boxes_overlap(alt_candidate, prev) for prev in placed_boxes):
                y1 = alt_y
                candidate = alt_candidate
            else:
                # Kademeli aşağı kaydır
                step = pill_h + max(3, gap // 2)
                for shift in range(1, 5):
                    ny = max(margin, min(h - pill_h - margin, y1 + shift * step))
                    nc = (x1, ny, x1 + pill_w, ny + pill_h)
                    if not any(_boxes_overlap(nc, prev) for prev in placed_boxes):
                        y1 = ny
                        candidate = nc
                        break

        placed_boxes.append(candidate)
        x2, y2 = x1 + pill_w, y1 + pill_h

        # Koyu yarı saydam yuvarlatılmış hap + ince beyaz kenar
        draw.rounded_rectangle(
            (x1, y1, x2, y2),
            radius=radius,
            fill=(15, 23, 42, 224),
            outline=(255, 255, 255, 78),
            width=outline_w,
        )

        # Renkli küçük gösterge noktası
        dot_cx = x1 + pad_x + dot_r
        dot_cy = (y1 + y2) / 2.0
        draw.ellipse(
            (dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r),
            fill=(color[0], color[1], color[2], 255),
        )

        # Keskin beyaz Türkçe etiket metni (bbox[1] ofsetini dikey ortalamaya dahil et)
        text_x = x1 + pad_x + (dot_r * 2) + dot_gap - bbox[0]
        text_y = y1 + (pill_h - text_h) / 2.0 - bbox[1]
        draw.text(
            (text_x, text_y),
            label,
            font=font,
            fill=(255, 255, 255, 255),
        )

    composited = Image.alpha_composite(pil_img, overlay).convert("RGB")
    return np.ascontiguousarray(np.asarray(composited, dtype=np.uint8))


def _encode_jpeg_data_uri(
    image_rgb: np.ndarray,
    *,
    max_long_edge: int = _MAX_EMBED_LONG_EDGE,
    quality: int = _EMBED_JPEG_QUALITY,
) -> tuple[str, int, int]:
    """RGB uint8 görüntüyü orantılı ölçekleyip bellek içi JPEG data URI üret."""
    rgb = _ensure_rgb_uint8(image_rgb)
    pil_img = Image.fromarray(rgb, mode="RGB")
    w, h = pil_img.size

    long_edge = max(w, h)
    if long_edge > max_long_edge:
        scale = max_long_edge / float(long_edge)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        w, h = pil_img.size

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", w, h


def render_interactive_magnifier(
    original_rgb: np.ndarray,
    annotated_rgb: np.ndarray,
    *,
    has_regions: bool,
    zoom: float = 2.8,
    loupe_size: int = 190,
    max_display_height: int = 560,
) -> tuple[str, int]:
    """Tek büyük fotoğraf çerçevesi ve imleç takipli dairesel büyüteç HTML'i üret.

    Dış CDN veya internet bağlantısı kullanmaz; görüntüler bellek içi JPEG
    base64 data URI olarak doğrudan HTML'e gömülür.

    Args:
        original_rgb: İşaretsiz orijinal RGB ``uint8`` görüntü.
        annotated_rgb: Halkalı/etiketli RGB ``uint8`` görüntü.
        has_regions: ``True`` ise ``İşaretleri Göster / Gizle`` düğmesini
            ekler ve varsayılan olarak işaretli görünümü açar. ``False`` ise
            düğme gösterilmez ve sade orijinal görünüm kullanılır.
        zoom: Büyüteç yakınlaştırma katsayısı (varsayılan ``2.8``).
        loupe_size: Dairesel büyüteç çapı, piksel (varsayılan ``190``).
        max_display_height: Fotoğrafın maksimum görüntüleme yüksekliği, piksel.

    Returns:
        ``(html_str, iframe_height_px)`` demeti.
    """
    zoom_val = max(1.2, min(8.0, float(zoom)))
    loupe_px = max(100, min(320, int(round(loupe_size))))
    max_h = max(180, int(round(max_display_height)))
    show_toggle = bool(has_regions)

    orig_uri, disp_w, disp_h = _encode_jpeg_data_uri(original_rgb)
    if show_toggle:
        annot_uri, _aw, _ah = _encode_jpeg_data_uri(annotated_rgb)
        initial_uri = annot_uri
        js_uris_block = f'  const ORIG_URI = "{orig_uri}";\n  const ANNOT_URI = photo.getAttribute("src");'
    else:
        initial_uri = orig_uri
        js_uris_block = '  const ORIG_URI = photo.getAttribute("src");\n  const ANNOT_URI = ORIG_URI;'

    # Görüntünün çerçeve içindeki kesin hedef boyutunu hesapla ki hem küçük
    # fotoğraflar (ör. 384x256) ferah görünsün hem de iframe_height_px gerçek
    # yükseklikle birebir örtüşüp altta gereksiz boşluk bırakmasın.
    scale = min(
        _MAX_UPSCALE_FACTOR,
        _REFERENCE_DISPLAY_WIDTH / float(max(1, disp_w)),
        max_h / float(max(1, disp_h)),
    )
    target_w = max(1, int(round(disp_w * scale)))
    target_h = max(1, int(round(disp_h * scale)))

    # CSS dikey toplamı: .wrap padding (16) + .img-stage border (2) + .hint (30) = 48px
    # + opsiyonel .toolbar (48px) + küçük güvenlik payı (8px)
    toggle_bar_h = 48 if show_toggle else 0
    chrome_h = 48 + 8
    iframe_height_px = max(220, toggle_bar_h + target_h + chrome_h)

    zoom_label = f"{zoom_val:.1f}".rstrip("0").rstrip(".") + "×"
    alt_text = html.escape("Yüklenen fotoğrafın inceleme görünümü")

    toggle_html = ""
    toggle_js = ""
    if show_toggle:
        toggle_html = """
        <div class="toolbar">
          <button
            type="button"
            id="toggleMarks"
            class="toggle-btn is-on"
            aria-pressed="true"
            title="İşaret halkalarını gizle veya yeniden göster"
          >
            <span class="dot" aria-hidden="true"></span>
            <span id="toggleText">İşaretleri Gizle</span>
          </button>
        </div>"""
        toggle_js = """
  if (toggleBtn) {
    toggleBtn.addEventListener("click", function () {
      showMarks = !showMarks;
      applyLayer();
    });
  }"""

    html_str = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<style>
  * {{
    box-sizing: border-box;
    -webkit-tap-highlight-color: transparent;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    color: #1e293b;
  }}
  .wrap {{
    width: 100%;
    max-width: {_REFERENCE_DISPLAY_WIDTH}px;
    margin: 0 auto;
    padding: 6px 4px 10px 4px;
    display: flex;
    flex-direction: column;
    align-items: center;
  }}
  .toolbar {{
    width: 100%;
    height: 40px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .toggle-btn {{
    appearance: none;
    border: 1px solid rgba(239, 68, 68, 0.28);
    background: #ffffff;
    color: #0f172a;
    font-family: inherit;
    font-size: 13.5px;
    font-weight: 600;
    line-height: 1;
    padding: 9px 18px;
    border-radius: 999px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.07);
    transition: background-color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease, transform 0.12s ease;
    user-select: none;
  }}
  .toggle-btn:hover {{
    background: #f8fafc;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.11);
  }}
  .toggle-btn:active {{
    transform: scale(0.98);
  }}
  .toggle-btn .dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #ef4444;
    box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.18);
    transition: background-color 0.16s ease, box-shadow 0.16s ease;
  }}
  .toggle-btn:not(.is-on) {{
    border-color: rgba(15, 23, 42, 0.15);
    color: #475569;
  }}
  .toggle-btn:not(.is-on) .dot {{
    background: #94a3b8;
    box-shadow: 0 0 0 3px rgba(148, 163, 184, 0.18);
  }}
  .stage-shell {{
    width: 100%;
    display: flex;
    justify-content: center;
  }}
  .img-stage {{
    position: relative;
    display: inline-block;
    max-width: 100%;
    line-height: 0;
    border-radius: 18px;
    overflow: hidden;
    background: #0f172a;
    border: 1px solid rgba(15, 23, 42, 0.08);
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14), 0 2px 6px rgba(15, 23, 42, 0.06);
    cursor: crosshair;
    user-select: none;
    touch-action: none;
  }}
  .img-stage.loupe-active {{
    cursor: none;
  }}
  .photo {{
    display: block;
    width: {target_w}px;
    max-width: 100%;
    height: auto;
    max-height: {max_h}px;
    aspect-ratio: {disp_w} / {disp_h};
    object-fit: contain;
    user-select: none;
    -webkit-user-drag: none;
  }}
  .loupe {{
    position: absolute;
    width: {loupe_px}px;
    height: {loupe_px}px;
    border-radius: 50%;
    border: 3px solid #ffffff;
    box-shadow:
      0 0 0 1px rgba(15, 23, 42, 0.22),
      0 14px 34px rgba(15, 23, 42, 0.36),
      inset 0 0 14px rgba(15, 23, 42, 0.16);
    background-repeat: no-repeat;
    background-color: #0f172a;
    pointer-events: none;
    opacity: 0;
    transform: scale(0.92);
    transition: opacity 0.12s ease, transform 0.12s ease;
    will-change: left, top, background-position, opacity;
  }}
  .loupe.visible {{
    opacity: 1;
    transform: scale(1);
  }}
  .loupe::before {{
    content: "";
    position: absolute;
    left: 50%;
    top: 50%;
    width: 7px;
    height: 7px;
    transform: translate(-50%, -50%);
    border-radius: 50%;
    border: 1.5px solid rgba(255, 255, 255, 0.85);
    box-shadow: 0 0 2px rgba(15, 23, 42, 0.75);
    background: rgba(255, 255, 255, 0.12);
    pointer-events: none;
  }}
  .loupe-badge {{
    position: absolute;
    left: 50%;
    bottom: 9px;
    transform: translateX(-50%);
    padding: 2px 7px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.68);
    color: rgba(255, 255, 255, 0.94);
    font-size: 10.5px;
    font-weight: 600;
    line-height: 1.25;
    letter-spacing: 0.02em;
    pointer-events: none;
  }}
  .hint {{
    margin-top: 10px;
    min-height: 20px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    color: #64748b;
    line-height: 1.3;
    text-align: center;
  }}
  .hint svg {{
    width: 14px;
    height: 14px;
    flex-shrink: 0;
    stroke: #64748b;
  }}
</style>
</head>
<body>
  <div class="wrap">
    {toggle_html}
    <div class="stage-shell">
      <div class="img-stage" id="stage">
        <img id="photo" class="photo" src="{initial_uri}" alt="{alt_text}" draggable="false">
        <div id="loupe" class="loupe" aria-hidden="true">
          <span class="loupe-badge">{zoom_label}</span>
        </div>
      </div>
    </div>
    <div class="hint">
      <svg viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <circle cx="11" cy="11" r="7"></circle>
        <line x1="20" y1="20" x2="16.2" y2="16.2"></line>
      </svg>
      <span>Yakından incelemek için fareyi fotoğrafın üzerinde gezdirin</span>
    </div>
  </div>

<script>
(function () {{
  const stage = document.getElementById("stage");
  const photo = document.getElementById("photo");
  const loupe = document.getElementById("loupe");
  const toggleBtn = document.getElementById("toggleMarks");
  const toggleText = document.getElementById("toggleText");

{js_uris_block}
  const HAS_REGIONS = {"true" if show_toggle else "false"};
  const ZOOM = {zoom_val:.4f};
  const LOUPE_SIZE = {loupe_px};

  let showMarks = HAS_REGIONS;
  let activeUri = showMarks ? ANNOT_URI : ORIG_URI;
  let isDraggingTouch = false;

  function applyLayer() {{
    activeUri = showMarks ? ANNOT_URI : ORIG_URI;
    photo.src = activeUri;
    loupe.style.backgroundImage = 'url("' + activeUri + '")';
    {"if (toggleBtn && toggleText) { toggleBtn.classList.toggle('is-on', showMarks); toggleBtn.setAttribute('aria-pressed', showMarks ? 'true' : 'false'); toggleText.textContent = showMarks ? 'İşaretleri Gizle' : 'İşaretleri Göster'; }" if show_toggle else ""}
  }}

  function showLoupeAt(clientX, clientY) {{
    const rect = photo.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {{
      return;
    }}
    const relX = clientX - rect.left;
    const relY = clientY - rect.top;
    if (relX < 0 || relY < 0 || relX > rect.width || relY > rect.height) {{
      hideLoupe();
      return;
    }}
    const minSide = Math.min(rect.width, rect.height);
    const effSize = Math.min(LOUPE_SIZE, Math.max(110, Math.round(minSide * 0.52)));
    const effHalf = effSize / 2;
    const bgW = rect.width * ZOOM;
    const bgH = rect.height * ZOOM;
    const bgX = -(relX * ZOOM - effHalf);
    const bgY = -(relY * ZOOM - effHalf);

    loupe.style.width = effSize + "px";
    loupe.style.height = effSize + "px";
    loupe.style.left = (relX - effHalf) + "px";
    loupe.style.top = (relY - effHalf) + "px";
    loupe.style.backgroundSize = bgW + "px " + bgH + "px";
    loupe.style.backgroundPosition = bgX + "px " + bgY + "px";
    loupe.classList.add("visible");
    stage.classList.add("loupe-active");
  }}

  function hideLoupe() {{
    loupe.classList.remove("visible");
    stage.classList.remove("loupe-active");
  }}

  applyLayer();
{toggle_js}

  stage.addEventListener("pointerenter", function (e) {{
    if (e.pointerType !== "touch") {{
      showLoupeAt(e.clientX, e.clientY);
    }}
  }});

  stage.addEventListener("pointermove", function (e) {{
    if (e.pointerType === "touch") {{
      if (isDraggingTouch) {{
        showLoupeAt(e.clientX, e.clientY);
      }}
      return;
    }}
    showLoupeAt(e.clientX, e.clientY);
  }});

  stage.addEventListener("pointerdown", function (e) {{
    if (e.pointerType === "touch") {{
      isDraggingTouch = true;
      try {{ stage.setPointerCapture(e.pointerId); }} catch (_) {{}}
      showLoupeAt(e.clientX, e.clientY);
    }}
  }});

  stage.addEventListener("pointerup", function (e) {{
    if (e.pointerType === "touch") {{
      isDraggingTouch = false;
      hideLoupe();
    }}
  }});

  stage.addEventListener("pointercancel", function () {{
    isDraggingTouch = false;
    hideLoupe();
  }});

  stage.addEventListener("pointerleave", function (e) {{
    if (e.pointerType !== "touch") {{
      hideLoupe();
    }}
  }});

  window.addEventListener("resize", hideLoupe);
}})();
</script>
</body>
</html>"""

    return html_str, int(iframe_height_px)
