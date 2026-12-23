"""Özgün görüntü, ELA, V3 sinyalleri ve kümeli kopya bölgeleriyle birleştirilmiş RGB ısı haritası."""

import argparse
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
from numpy.typing import NDArray

if __package__:
    from . import ip_pipeline as ip
    from . import keypoint_features
else:
    import ip_pipeline as ip
    import keypoint_features


ELA_WEIGHT = 0.42
NOISE_WEIGHT = 0.22
CHROMA_WEIGHT = 0.20
BAG_WEIGHT = 0.16
COPY_MOVE_WEIGHT = 0.38
OVERLAY_WEIGHT = 0.40
DISPLAY_GAIN = 12


class Visuals(TypedDict):
    original: NDArray[np.uint8]
    ela: NDArray[np.uint8]
    heatmap_overlay: NDArray[np.uint8]


def _normalize(values: np.ndarray) -> np.ndarray:
    """Görüntü içi göreli değerleri 0–1 aralığına getir."""
    if values.min() == values.max():
        return np.zeros(values.shape, dtype=np.float32)
    scaled = cv2.normalize(values, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    return np.clip(scaled, 0, 1, out=scaled)


def _noise_map(raw: ip.RawAnalysis) -> np.ndarray:
    """Her blok varyansını ait olduğu piksellere yerleştir, kenarları kırp."""
    height, width = raw.image_bgr.shape[:2]
    grid = _normalize(raw.noise_variances)
    return grid.repeat(ip.BLOCK_SIZE, axis=0).repeat(ip.BLOCK_SIZE, axis=1)[:height, :width]


def _copy_move_map(
    shape: tuple[int, int],
    clustered_pairs: tuple[tuple[tuple[int, int], tuple[int, int]], ...],
) -> np.ndarray:
    """Kümelenmiş kopyala-yapıştır çiftlerinden yumuşak ısı katkısı üret."""
    height, width = shape
    canvas = np.zeros((height, width), dtype=np.float32)
    if not clustered_pairs:
        return canvas
    radius = max(12, min(height, width) // 18)
    for (sx, sy), (dx, dy) in clustered_pairs:
        cv2.circle(canvas, (int(sx), int(sy)), radius, 1.0, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (int(dx), int(dy)), radius, 1.0, thickness=-1, lineType=cv2.LINE_AA)
    ksize = max(11, (radius * 2) | 1)
    blurred = cv2.GaussianBlur(canvas, (ksize, ksize), sigmaX=max(3.0, radius * 0.6))
    return _normalize(blurred)


def generate_visuals(image_path: str) -> Visuals:
    """Diske yazmadan orijinal boyutta üç RGB uint8 görüntü döndür."""
    raw = ip.analyze_raw(image_path)
    image = raw.image_bgr
    diff = raw.ela_diff

    ela = _normalize(np.mean(diff, axis=2, dtype=np.float32))
    noise = _noise_map(raw)
    v3_maps = ip.analyze_v3_maps(image)
    chroma = _normalize(v3_maps.chroma_ela_map)
    bag = _normalize(v3_maps.bag_map)

    combined = (
        ELA_WEIGHT * ela
        + NOISE_WEIGHT * noise
        + CHROMA_WEIGHT * chroma
        + BAG_WEIGHT * bag
    ).astype(np.float32, copy=False)

    kp_detail = keypoint_features.measure_detailed(image)
    if kp_detail.clustered_pairs:
        cm_map = _copy_move_map(image.shape[:2], kp_detail.clustered_pairs)
        combined = (1.0 - COPY_MOVE_WEIGHT) * combined + COPY_MOVE_WEIGHT * cm_map

    # Sadece birleşik haritayı yumuşat. Düz görüntüye yapay renk ekleme.
    smooth = cv2.GaussianBlur(combined, (5, 5), sigmaX=1.0)
    if smooth.max() > smooth.min():
        levels = cv2.convertScaleAbs(_normalize(smooth), alpha=255)
        colors = cv2.applyColorMap(levels, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 1 - OVERLAY_WEIGHT, colors, OVERLAY_WEIGHT, 0)
    else:
        overlay = image

    # 12 kat güçlendirme yalnızca ayrı ELA paneli içindir.
    visible = cv2.convertScaleAbs(diff, alpha=DISPLAY_GAIN)
    return {
        "original": cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        "ela": cv2.cvtColor(visible, cv2.COLOR_BGR2RGB),
        "heatmap_overlay": cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
    }


def save_comparison(image_path: Path, output_dir: Path) -> None:
    """Soldan sağa orijinal, ELA ve ısı haritası panellerini kaydet."""
    visuals = generate_visuals(str(image_path))
    panels = np.hstack((visuals["original"], visuals["ela"], visuals["heatmap_overlay"]))
    ok, png = cv2.imencode(".png", cv2.cvtColor(panels, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError(f"Karşılaştırma PNG'ye çevrilemedi ({image_path}).")
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{image_path.name}_heatmap.png"
    target.write_bytes(png.tobytes())
    print(f"Orijinal | ELA | Isı haritası -> {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+", metavar="GÖRÜNTÜ")
    parser.add_argument("--out", type=Path, default=Path("heatmap_ciktilari"))
    args = parser.parse_args()
    for path in args.images:
        try:
            save_comparison(path, args.out)
        except (ValueError, OSError, cv2.error) as exc:
            parser.exit(1, f"Hata: {exc}\n")
