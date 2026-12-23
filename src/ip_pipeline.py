"""ImageTrace'in özgün çözünürlüklü analiz, V3 adli harita ve yapısal analiz kolları."""

import argparse
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np


BLOCK_SIZE = 16
JPEG_QUALITY = 90
MQ_QUALITIES: tuple[int, ...] = (75, 85, 95)
MAX_SIDE = 512
MIN_AREA_RATIO = 0.001
_SRM_TRUNCATION = 12.0
_BAG_CLIP = 16.0

_SRM_KERNEL_H = np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32) / 2.0
_SRM_KERNEL_V = np.array([[0.0, 1.0, 0.0], [0.0, -2.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32) / 2.0
_SRM_KERNEL_SQ = np.array(
    [[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]],
    dtype=np.float32,
) / 4.0


class RawAnalysis(NamedTuple):
    image_bgr: np.ndarray
    ela_diff: np.ndarray          # Üç kanallı ham mutlak fark
    noise_variances: np.ndarray   # Satır ve sütun sırasıyla 16×16 blok varyansları


class V3Maps(NamedTuple):
    chroma_ela_map: np.ndarray          # H×W float32 (YCbCr Cb/Cr ELA farkı)
    chroma_noise_variances: np.ndarray  # 16×16 blok kromatik gürültü varyansları
    bag_map: np.ndarray                 # H×W float32 (8×8 JPEG Block Artifact Grid kayma haritası)
    srm_noise_variances: np.ndarray     # 16×16 blok kenar-bastırmalı SRM yüksek geçiş varyansları
    mq_ela_maps: dict[int, np.ndarray]  # {75, 85, 95} kalite için H×W float32 ELA haritaları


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


def _jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    """Görüntüyü belirtilen JPEG kalitesinde bellek içi sıkıştırıp geri aç."""
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError(f"JPEG sıkıştırması başarısız (Q={quality}).")
    decoded = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != image.shape:
        raise ValueError(f"JPEG özgün boyutunda geri açılamadı (Q={quality}).")
    return decoded


def _ela_diff(image: np.ndarray, quality: int = JPEG_QUALITY) -> np.ndarray:
    """JPEG kalite dönüşümünün ölçeklenmemiş, üç kanallı mutlak farkı."""
    decoded = _jpeg_roundtrip(image, quality)
    return cv2.absdiff(image, decoded)


def _noise_variances(image: np.ndarray) -> np.ndarray:
    """Özgün çözünürlükte işaretli gürültü kalıntısının blok varyanslarını bul."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filtered = cv2.medianBlur(gray, 3)
    residual = gray.astype(np.float32) - filtered.astype(np.float32)
    return block_values(residual, np.var)


def _compute_bag_map(gray_f32: np.ndarray) -> np.ndarray:
    """8×8 JPEG Block Artifact Grid (BAG) güç ve faz kayma haritası (H×W float32).

    İkinci türev farkı yumuşak aydınlatma eğimlerini bastırır; yumuşak kırpma
    gerçek nesne kenarlarının zayıf blok sınırlarını ezmesini engeller. Yerel
    8-periyotlu tepe enerjisi ile küresel faz enerjisi arasındaki fark, ızgara
    dışı (kaydırılmış) ekleme bölgelerini öne çıkarır.
    """
    height, width = gray_f32.shape
    if height < 16 or width < 16:
        return np.zeros((height, width), dtype=np.float32)

    # İkinci türev (yatay ve dikey) + yumuşak kenar bastırma.
    eh = np.zeros((height, width), dtype=np.float32)
    ev = np.zeros((height, width), dtype=np.float32)
    eh[:, 1:-1] = np.abs(
        gray_f32[:, :-2] - 2.0 * gray_f32[:, 1:-1] + gray_f32[:, 2:]
    )
    ev[1:-1, :] = np.abs(
        gray_f32[:-2, :] - 2.0 * gray_f32[1:-1, :] + gray_f32[2:, :]
    )
    np.minimum(eh, _BAG_CLIP, out=eh)
    np.minimum(ev, _BAG_CLIP, out=ev)

    # Çizgi boyunca yumuşat: blok sınırları dikey/yatay sürekli izler oluşturur.
    h_line = cv2.boxFilter(eh, cv2.CV_32F, (1, 17), borderType=cv2.BORDER_REFLECT_101)
    v_line = cv2.boxFilter(ev, cv2.CV_32F, (17, 1), borderType=cv2.BORDER_REFLECT_101)

    # Küresel 8×8 faz hizalamasını bul.
    px = np.array([float(eh[:, r::8].mean()) for r in range(8)], dtype=np.float32)
    py = np.array([float(ev[r::8, :].mean()) for r in range(8)], dtype=np.float32)
    global_rx = int(np.argmax(px))
    global_ry = int(np.argmax(py))

    # Vektörize 8-piksel aralıklı periyodik enerji ([-16, -8, 0, +8, +16] ortalaması).
    h_pad = cv2.copyMakeBorder(h_line, 0, 0, 16, 16, cv2.BORDER_REFLECT_101)
    h_per = 0.2 * (
        h_pad[:, 0:width]
        + h_pad[:, 8:width + 8]
        + h_pad[:, 16:width + 16]
        + h_pad[:, 24:width + 24]
        + h_pad[:, 32:width + 32]
    )
    v_pad = cv2.copyMakeBorder(v_line, 16, 16, 0, 0, cv2.BORDER_REFLECT_101)
    v_per = 0.2 * (
        v_pad[0:height, :]
        + v_pad[8:height + 8, :]
        + v_pad[16:height + 16, :]
        + v_pad[24:height + 24, :]
        + v_pad[32:height + 32, :]
    )

    # Yerel 8-fazlı kontrast (tepe − ortalama): ızgara gücünü düz eğimlerden ayır.
    h_local_max = cv2.dilate(h_per, np.ones((1, 8), dtype=np.uint8))
    h_local_mean = cv2.boxFilter(h_per, cv2.CV_32F, (8, 1), borderType=cv2.BORDER_REFLECT_101)
    h_strength = np.maximum(h_local_max - h_local_mean, 0.0)

    v_local_max = cv2.dilate(v_per, np.ones((8, 1), dtype=np.uint8))
    v_local_mean = cv2.boxFilter(v_per, cv2.CV_32F, (1, 8), borderType=cv2.BORDER_REFLECT_101)
    v_strength = np.maximum(v_local_max - v_local_mean, 0.0)

    # Küresel hizadan sapma (kaydırılmış ekleme yaması sinyali).
    h_global_mask = np.zeros((1, width), dtype=np.float32)
    h_global_mask[0, global_rx::8] = 1.0
    h_at_global = cv2.dilate(
        h_per * h_global_mask, np.ones((1, 8), dtype=np.uint8)
    )
    v_global_mask = np.zeros((height, 1), dtype=np.float32)
    v_global_mask[global_ry::8, 0] = 1.0
    v_at_global = cv2.dilate(
        v_per * v_global_mask, np.ones((8, 1), dtype=np.uint8)
    )

    h_shift = np.maximum(h_local_max - h_at_global, 0.0)
    v_shift = np.maximum(v_local_max - v_at_global, 0.0)

    # Dengeli birleşim: ağırlıklı faz kayması + yerel ızgara gücü sapması.
    shift_map = 0.5 * (h_shift + v_shift)
    strength_map = 0.5 * (h_strength + v_strength)
    bag = shift_map + 0.35 * np.abs(strength_map - float(np.median(strength_map)))
    return cv2.GaussianBlur(bag.astype(np.float32, copy=False), (5, 5), sigmaX=1.0)


def _srm_noise_variances(gray_f32: np.ndarray) -> np.ndarray:
    """Kenar-bastırmalı 3×3 yüksek geçişli SRM çekirdekleriyle blok varyansı."""
    r_h = cv2.filter2D(gray_f32, cv2.CV_32F, _SRM_KERNEL_H, borderType=cv2.BORDER_REFLECT_101)
    r_v = cv2.filter2D(gray_f32, cv2.CV_32F, _SRM_KERNEL_V, borderType=cv2.BORDER_REFLECT_101)
    r_sq = cv2.filter2D(gray_f32, cv2.CV_32F, _SRM_KERNEL_SQ, borderType=cv2.BORDER_REFLECT_101)

    np.clip(r_h, -_SRM_TRUNCATION, _SRM_TRUNCATION, out=r_h)
    np.clip(r_v, -_SRM_TRUNCATION, _SRM_TRUNCATION, out=r_v)
    np.clip(r_sq, -_SRM_TRUNCATION, _SRM_TRUNCATION, out=r_sq)

    var_h = block_values(r_h, np.var)
    var_v = block_values(r_v, np.var)
    var_sq = block_values(r_sq, np.var)
    return (var_h + var_v + var_sq) / 3.0


def _chroma_noise_variances(ycrcb: np.ndarray) -> np.ndarray:
    """YCbCr Cr/Cb kanallarında 3×3 medyan kalıntısının blok varyansları."""
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    res_cr = cr.astype(np.float32) - cv2.medianBlur(cr, 3).astype(np.float32)
    res_cb = cb.astype(np.float32) - cv2.medianBlur(cb, 3).astype(np.float32)
    return 0.5 * (block_values(res_cr, np.var) + block_values(res_cb, np.var))


def analyze_v3_maps(image_bgr: np.ndarray) -> V3Maps:
    """V3 adli sinyalleri (çoklu-Q ELA, kromatik, BAG, SRM) vektörize üret."""
    decoded_90 = _jpeg_roundtrip(image_bgr, JPEG_QUALITY)
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    dec_ycrcb = cv2.cvtColor(decoded_90, cv2.COLOR_BGR2YCrCb)
    chroma_diff = cv2.absdiff(ycrcb[:, :, 1:], dec_ycrcb[:, :, 1:])
    chroma_ela_map = np.mean(chroma_diff, axis=2, dtype=np.float32)

    chroma_noise = _chroma_noise_variances(ycrcb)
    gray_f32 = ycrcb[:, :, 0].astype(np.float32)
    bag_map = _compute_bag_map(gray_f32)
    srm_noise = _srm_noise_variances(gray_f32)

    mq_ela_maps: dict[int, np.ndarray] = {}
    for q in MQ_QUALITIES:
        diff_q = _ela_diff(image_bgr, quality=q)
        mq_ela_maps[q] = np.mean(diff_q, axis=2, dtype=np.float32)

    return V3Maps(
        chroma_ela_map=chroma_ela_map,
        chroma_noise_variances=chroma_noise,
        bag_map=bag_map,
        srm_noise_variances=srm_noise,
        mq_ela_maps=mq_ela_maps,
    )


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
        v3 = analyze_v3_maps(raw.image_bgr)
    except (ValueError, cv2.error) as exc:
        parser.exit(1, f"Hata: {exc}\n")
    print("Özgün görüntü (BGR):", raw.image_bgr.shape)
    print("Ham ELA farkı:", raw.ela_diff.shape)
    print("Gürültü blokları:", raw.noise_variances.shape)
    print("V3 kromatik ELA:", v3.chroma_ela_map.shape)
    print("V3 BAG haritası:", v3.bag_map.shape)
    print("V3 SRM blokları:", v3.srm_noise_variances.shape)
    print("Canny ve Otsu:", structure.edges.shape, structure.otsu_mask.shape)
    print("Belirgin dış kontur sayısı:", len(structure.contour_areas))
