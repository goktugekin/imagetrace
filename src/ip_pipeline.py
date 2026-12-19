"""ImageTrace'in özgün çözünürlüklü analiz ve yapısal analiz kolları."""

import argparse
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np


BLOCK_SIZE = 16
JPEG_QUALITY = 90
MAX_SIDE = 512
MIN_AREA_RATIO = 0.001


class RawAnalysis(NamedTuple):
    image_bgr: np.ndarray
    ela_diff: np.ndarray          # Üç kanallı ham mutlak fark
    noise_variances: np.ndarray   # Satır ve sütun sırasıyla 16×16 blok varyansları


class StructuralAnalysis(NamedTuple):
    edges: np.ndarray
    otsu_mask: np.ndarray         # Ters çevirme ve morfoloji öncesi maske
    contour_areas: list[float]


def _read_image(path: Path) -> np.ndarray:
    """Türkçe dosya yollarını destekleyerek görüntüyü özgün boyutunda oku."""
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        image = cv2.imdecode(data, flags) if data.size else None
    except (OSError, cv2.error) as exc:
        raise ValueError(f"Görüntü okunamadı ({path}): {exc}") from exc
    if image is None:
        raise ValueError(f"Görüntü okunamadı ({path}). Dosya boş, bozuk veya biçim desteklenmiyor.")
    return image


def block_values(values: np.ndarray, statistic) -> np.ndarray:
    """Örtüşmeyen blokları işle ve kenardaki kısmi blokları da ızgaraya kat."""
    height, width = values.shape
    size = BLOCK_SIZE
    if height % size == 0 and width % size == 0:
        blocks = values.reshape(height // size, size, width // size, size)
        return statistic(blocks, axis=(1, 3), dtype=np.float64)

    rows = []
    for y in range(0, height, size):
        row = []
        for x in range(0, width, size):
            block = values[y:y + size, x:x + size]
            row.append(statistic(block, dtype=np.float64))
        rows.append(row)
    return np.array(rows)


def _ela_diff(image: np.ndarray) -> np.ndarray:
    """JPEG kalite 90 dönüşümünün ölçeklenmemiş, üç kanallı mutlak farkı."""
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("JPEG sıkıştırması başarısız.")
    decoded = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != image.shape:
        raise ValueError("JPEG özgün boyutunda geri açılamadı.")
    return cv2.absdiff(image, decoded)


def _noise_variances(image: np.ndarray) -> np.ndarray:
    """Özgün çözünürlükte işaretli gürültü kalıntısının blok varyanslarını bul."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filtered = cv2.medianBlur(gray, 3)
    residual = gray.astype(np.float32) - filtered.astype(np.float32)
    return block_values(residual, np.var)


def analyze_raw(image_path: str | Path) -> RawAnalysis:
    """Dosyayı bir kez oku. İki ölçümü de aynı özgün görüntüden üret."""
    image = _read_image(Path(image_path))
    return RawAnalysis(image, _ela_diff(image), _noise_variances(image))


def _contour_areas(mask: np.ndarray) -> list[float]:
    """Sınırda baskın rengi arka plan say ve belirgin dış konturları ölç."""
    border = np.zeros_like(mask, dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    if np.mean(mask[border] == 255) > 0.5:
        mask = cv2.bitwise_not(mask)

    kernel = np.ones((3, 3), dtype=np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours]
    return [area for area in areas if area >= MIN_AREA_RATIO * mask.size]


def analyze_structure(image: np.ndarray) -> StructuralAnalysis:
    """Sadece yapısal kolda küçült ve yumuşat. Canny ile Otsu aynı girdiyi kullanır."""
    height, width = image.shape[:2]
    if max(height, width) > MAX_SIDE:
        scale = MAX_SIDE / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smoothed = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.0)
    edges = cv2.Canny(smoothed, 50, 150)
    _, mask = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return StructuralAnalysis(edges, mask, _contour_areas(mask))


def run_pipeline(image_path: str | Path) -> tuple[RawAnalysis, StructuralAnalysis]:
    """İki analiz kolunu tek dosya okumasıyla çalıştır. Diske çıktı yazmaz."""
    raw = analyze_raw(image_path)
    return raw, analyze_structure(raw.image_bgr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, metavar="GÖRÜNTÜ")
    args = parser.parse_args()
    try:
        raw, structure = run_pipeline(args.image)
    except (ValueError, cv2.error) as exc:
        parser.exit(1, f"Hata: {exc}\n")
    print("Özgün görüntü (BGR):", raw.image_bgr.shape)
    print("Ham ELA farkı:", raw.ela_diff.shape)
    print("Gürültü blokları:", raw.noise_variances.shape)
    print("Canny ve Otsu:", structure.edges.shape, structure.otsu_mask.shape)
    print("Belirgin dış kontur sayısı:", len(structure.contour_areas))
