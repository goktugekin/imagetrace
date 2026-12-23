"""Fotoğraf başına tek okuma ve ayrı kanıt katmanlarıyla hibrit karar."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import advanced_heatmap as hybrid
from . import piksel, donusum, olcek


THRESHOLD = 62
METHODS = ("hybrid", "pixel", "rotation", "mirror", "scale")


@dataclass
class Result:
    original: np.ndarray
    heat: np.ndarray
    masks: dict[str, np.ndarray]
    links: dict
    summary: dict


def _pairs(items):
    return [(tuple(map(int, a)), tuple(map(int, b))) for a,b in items]


def analyze(source, *, contrast=False):
    """Yol, dosya baytları veya UploadedFile alır. Disk çıktısı yazmaz."""
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    elif hasattr(source,"getvalue"):
        data = source.getvalue()
    else:
        raise TypeError("Görüntü yolu veya görüntünün özgün baytları gerekiyor.")
    try:
        image, heat, base, info = hybrid.inspect_bytes(data)
    except cv2.error as exc:
        raise ValueError("Görüntü okunamadı veya işlenemedi.") from exc
    blank = np.zeros(image.shape[:2], bool)
    pixel_mask, count, shift = piksel.check(image)
    pixel_ok = piksel.strong(count)
    transform, transformed, trans_links = donusum.detect(image)
    scale, scaled, scale_links = olcek.detect(image, boost=contrast)
    kind = transform["kind"]
    # Dönüşüm dedektörü döndürme ve yansıma içinden en güçlü adayı döndürür.
    masks = dict(hybrid=base["hybrid"], pixel=pixel_mask if pixel_ok else blank.copy(),
                 rotation=transformed if kind=="rotation" else blank.copy(),
                 mirror=transformed if kind=="mirror" else blank.copy(), scale=scaled)
    links = dict(hybrid=_pairs(info["links"]["hybrid"]),pixel=[],rotation=[],mirror=[],
                 scale=_pairs(scale_links))
    if kind != "none":
        links[kind] = _pairs(trans_links)
    # Önceki deneyde kullanılan, iki ondalığa yuvarlanmış hibrit puanı koru.
    alarms = dict(hybrid=info["score"]>=THRESHOLD, pixel=pixel_ok,
                  rotation=kind=="rotation",mirror=kind=="mirror",scale=scale["ratio"] is not None)
    reasons = [name for name in METHODS if alarms[name]]
    level = "high" if reasons else info["level"]
    # Yalnız alarm veren yöntemlerin alanlarını birleştir. İncelemede hibrit adayı göster.
    active = reasons or (["hybrid"] if level=="review" else [])
    combined = blank.copy()
    for key in active:
        combined |= masks[key]
    masks["combined"] = combined
    links["combined"] = list(dict.fromkeys(p for k in active for p in links[k]))
    meta = dict(level=level,label=hybrid.LABELS[level],alert=bool(reasons),reasons=reasons,
                hybrid_score=info["score"],hybrid_threshold=THRESHOLD,
                hybrid_matches=info["counts"]["hybrid"],alarms=alarms,
                pixel=dict(texture=int(count),shift=list(map(int,shift)) if pixel_ok else None),
                transform=transform,scale=scale,contrast=bool(contrast),
                area={name:float(m.mean()) for name,m in masks.items()})
    return Result(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),cv2.cvtColor(heat,cv2.COLOR_BGR2RGB),
                  masks,links,meta)


def overlay(result, method="combined", *, alpha=.4, lines=True):
    """Seçilen katmanı RGB uint8 olarak döndür. Hesapları yeniden çalıştırmaz."""
    if method not in result.masks or not 0<=alpha<=1:
        raise ValueError("Geçersiz katman veya yoğunluk.")
    frame = hybrid.render(cv2.cvtColor(result.original,cv2.COLOR_RGB2BGR),
                          cv2.cvtColor(result.heat,cv2.COLOR_RGB2BGR),result.masks[method],
                          result.links[method] if lines else [],alpha)
    return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
