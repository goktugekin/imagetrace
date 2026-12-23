"""Build a balanced 180-JPEG real-photo pilot dataset in ``data/raw/``.

Downloads 72 real CC0 photographs from picsum.photos (60 primary sources
``g001..g060`` + 12 independent splice donor photos that never enter ``clean/``)
and creates:
- ``data/raw/clean/``         : 60 untouched JPEGs (g001..g060)
- ``data/raw/splice/``        : 45 spliced JPEGs (g001..g045, donor patches with
                                quality/noise mismatch and rect/oval masks)
- ``data/raw/copy_move/``     : 45 copy-move JPEGs (g016..g060, textured patches
                                moved >=65 px with shift / rotate / scale variants)
- ``data/raw/resaved_clean/`` : 30 re-saved clean stress-test JPEGs (g001..g030,
                                no pixel edits, re-saved at Q=75/80/85)

Also writes provenance metadata to ``reports/pilot_dataset_info.json``.
All randomness is seeded (``seed=42``) for reproducibility.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import urllib.request

import cv2
import numpy as np

RAW_DIR = Path("data/raw")
INFO_PATH = Path("reports/pilot_dataset_info.json")
SEED = 42

NUM_SOURCES = 100
NUM_DONORS = 16
TOTAL_NEEDED = NUM_SOURCES + NUM_DONORS

# Strictly < 300 so external_eval_v1 (300..440) and v2 (450..620) never overlap.
CANDIDATE_IDS: list[int] = list(range(10, 300))

RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (960, 720),
    (800, 600),
    (1024, 683),
    (900, 600),
)
EXPORT_QUALITIES: tuple[int, ...] = (78, 82, 86, 90, 94)
RESAVE_QUALITIES: tuple[int, ...] = (70, 75, 80, 85)
DONOR_QUALITIES: tuple[int, ...] = (55, 62, 68, 72, 98)


def _download_photo(photo_id: int, width: int = 1024, height: int = 768) -> tuple[int, np.ndarray] | None:
    url = f"https://picsum.photos/id/{photo_id}/{width}/{height}"
    req = urllib.request.Request(url, headers={"User-Agent": "ImageTrace-PilotBuilder/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
    except Exception:
        return None
    buf = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        return None
    if img.shape[1] != width or img.shape[0] != height:
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return photo_id, img


def _encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"JPEG kodlama başarısız (Q={quality})")
    return buf.tobytes()


def _decode_jpeg(data: bytes) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("JPEG geri çözme başarısız.")
    return decoded


def _blend_patch(
    base: np.ndarray,
    patch: np.ndarray,
    mask: np.ndarray,
    y0: int,
    x0: int,
) -> np.ndarray:
    out = base.copy()
    ph, pw = patch.shape[:2]
    roi = out[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
    alpha = mask.astype(np.float32)[:, :, None]
    blended = roi * (1.0 - alpha) + patch.astype(np.float32) * alpha
    out[y0 : y0 + ph, x0 : x0 + pw] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return out


def _make_rect_or_oval_mask(ph: int, pw: int, oval: bool, soft_edge: bool) -> np.ndarray:
    if oval:
        mask = np.zeros((ph, pw), dtype=np.float32)
        center = (pw // 2, ph // 2)
        axes = (max(4, int(pw * 0.46)), max(4, int(ph * 0.46)))
        cv2.ellipse(mask, center, axes, 0.0, 0.0, 360.0, 1.0, -1)
        if soft_edge:
            mask = cv2.GaussianBlur(mask, (9, 9), 2.5)
    else:
        mask = np.ones((ph, pw), dtype=np.float32)
        if soft_edge:
            mask[:3, :] = 0.0
            mask[-3:, :] = 0.0
            mask[:, :3] = 0.0
            mask[:, -3:] = 0.0
            mask = cv2.GaussianBlur(mask, (5, 5), 1.2)
    return np.clip(mask, 0.0, 1.0)


def _create_splice(
    base_img: np.ndarray,
    donor_img: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, object]]:
    bh, bw = base_img.shape[:2]
    dh, dw = donor_img.shape[:2]

    ph = int(round(bh * float(rng.uniform(0.14, 0.24))))
    pw = int(round(bw * float(rng.uniform(0.14, 0.24))))
    ph = max(64, min(ph, dh - 20, bh - 40))
    pw = max(64, min(pw, dw - 20, bw - 40))

    dy0 = int(rng.integers(10, dh - ph - 10))
    dx0 = int(rng.integers(10, dw - pw - 10))
    patch = donor_img[dy0 : dy0 + ph, dx0 : dx0 + pw].copy()

    # Recompress donor patch at a mismatched JPEG quality and add slight sensor noise.
    donor_q = int(DONOR_QUALITIES[int(rng.integers(0, len(DONOR_QUALITIES)))])
    patch = _decode_jpeg(_encode_jpeg(patch, donor_q))
    sigma = float(rng.uniform(2.0, 4.5))
    noise = rng.normal(0.0, sigma, size=patch.shape).astype(np.float32)
    patch = np.clip(np.rint(patch.astype(np.float32) + noise), 0, 255).astype(np.uint8)

    margin_y = max(16, int(bh * 0.06))
    margin_x = max(16, int(bw * 0.06))
    ty0 = int(rng.integers(margin_y, bh - ph - margin_y))
    tx0 = int(rng.integers(margin_x, bw - pw - margin_x))

    is_oval = bool(rng.random() < 0.5)
    soft_edge = bool(is_oval)
    mask = _make_rect_or_oval_mask(ph, pw, oval=is_oval, soft_edge=soft_edge)
    out = _blend_patch(base_img, patch, mask, ty0, tx0)
    meta = {
        "donor_q": donor_q,
        "noise_sigma": round(sigma, 2),
        "shape": "oval" if is_oval else "rect",
        "patch_size": [pw, ph],
    }
    return out, meta


def _pick_textured_window(
    gray: np.ndarray,
    size: int,
    rng: np.random.Generator,
    candidates: int = 6,
) -> tuple[int, int]:
    h, w = gray.shape[:2]
    margin = 16
    best_pos = (margin, margin)
    best_var = -1.0
    for _ in range(candidates):
        sy = int(rng.integers(margin, h - size - margin))
        sx = int(rng.integers(margin, w - size - margin))
        var = float(np.var(gray[sy : sy + size, sx : sx + size]))
        if var > best_var:
            best_var = var
            best_pos = (sy, sx)
    return best_pos


def _pick_distant_target(
    h: int,
    w: int,
    ph: int,
    pw: int,
    sy: int,
    sx: int,
    rng: np.random.Generator,
    min_dist: float = 65.0,
) -> tuple[int, int]:
    margin = 16
    max_y = h - ph - margin
    max_x = w - pw - margin
    best_pos = (margin, margin)
    best_dist = -1.0
    for _ in range(40):
        ty = int(rng.integers(margin, max(margin + 1, max_y + 1)))
        tx = int(rng.integers(margin, max(margin + 1, max_x + 1)))
        dist = math.hypot(ty - sy, tx - sx)
        if dist >= min_dist:
            return ty, tx
        if dist > best_dist:
            best_dist = dist
            best_pos = (ty, tx)
    return best_pos


def _create_copy_move(
    base_img: np.ndarray,
    variant_mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, object]]:
    h, w = base_img.shape[:2]
    gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)

    size = int(rng.integers(115, 176))
    size = min(size, h - 64, w - 64)
    sy, sx = _pick_textured_window(gray, size, rng, candidates=6)
    patch = base_img[sy : sy + size, sx : sx + size].copy()

    angle = 0.0
    scale = 1.0
    if variant_mode == "rotate":
        mag = float(rng.uniform(8.0, 14.0))
        angle = mag if bool(rng.random() < 0.5) else -mag
    elif variant_mode == "scale":
        scale = float(rng.uniform(0.90, 0.94)) if bool(rng.random() < 0.5) else float(rng.uniform(1.06, 1.12))

    if variant_mode != "shift":
        center = (size / 2.0, size / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle, scale)
        patch = cv2.warpAffine(
            patch,
            rot_mat,
            (size, size),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mask = np.ones((size, size), dtype=np.float32)
        mask[:4, :] = 0.0
        mask[-4:, :] = 0.0
        mask[:, :4] = 0.0
        mask[:, -4:] = 0.0
        mask = cv2.GaussianBlur(mask, (7, 7), 1.8)
    else:
        soft = bool(rng.random() < 0.5)
        mask = _make_rect_or_oval_mask(size, size, oval=False, soft_edge=soft)

    ty, tx = _pick_distant_target(h, w, size, size, sy, sx, rng, min_dist=65.0)
    dist = math.hypot(ty - sy, tx - sx)
    out = _blend_patch(base_img, patch, mask, ty, tx)
    meta = {
        "mode": variant_mode,
        "patch_size": size,
        "angle_deg": round(angle, 2),
        "scale": round(scale, 3),
        "shift_px": round(dist, 1),
    }
    return out, meta


def _clean_existing_jpgs(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for item in folder.iterdir():
        if item.is_file() and item.name != ".gitkeep":
            item.unlink()


def main() -> None:
    rng = np.random.default_rng(SEED)
    print(f"Picsum üzerinden {TOTAL_NEEDED} gerçek CC0 fotoğraf indiriliyor (havuz={len(CANDIDATE_IDS)})...")

    downloaded: list[tuple[int, np.ndarray]] = []
    batch_size = 24
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(CANDIDATE_IDS), batch_size):
            batch = CANDIDATE_IDS[start : start + batch_size]
            futures = [pool.submit(_download_photo, pid) for pid in batch]
            for fut in as_completed(futures):
                res = fut.result()
                if res is not None:
                    downloaded.append(res)
            print(f"  Toplam geçerli fotoğraf: {len(downloaded)} / {TOTAL_NEEDED}")
            if len(downloaded) >= TOTAL_NEEDED:
                break

    downloaded.sort(key=lambda pair: pair[0])
    if len(downloaded) < TOTAL_NEEDED:
        raise RuntimeError(
            f"Yeterli gerçek fotoğraf indirilemedi: gerekli={TOTAL_NEEDED}, bulunan={len(downloaded)}"
        )

    selected = downloaded[:TOTAL_NEEDED]
    sources = selected[:NUM_SOURCES]
    donors = selected[NUM_SOURCES:TOTAL_NEEDED]
    print(f"Seçildi: {len(sources)} ana kaynak + {len(donors)} bağımsız splice donor.")

    for sub in ("clean", "splice", "copy_move", "resaved_clean"):
        _clean_existing_jpgs(RAW_DIR / sub)

    clean_bytes_map: dict[int, bytes] = {}
    group_specs: dict[int, dict[str, object]] = {}
    splice_shapes: dict[str, int] = {"rect": 0, "oval": 0}
    cm_modes: dict[str, int] = {"shift": 0, "rotate": 0, "scale": 0}

    # 1. Clean (g001..g100)
    resized_sources: dict[int, np.ndarray] = {}
    for idx, (pid, raw_img) in enumerate(sources):
        gid = idx + 1
        w, h = RESOLUTIONS[idx % len(RESOLUTIONS)]
        q = EXPORT_QUALITIES[idx % len(EXPORT_QUALITIES)]
        img = cv2.resize(raw_img, (w, h), interpolation=cv2.INTER_AREA)
        resized_sources[gid] = img
        data = _encode_jpeg(img, q)
        clean_bytes_map[gid] = data
        (RAW_DIR / "clean" / f"g{gid:03d}_clean.jpg").write_bytes(data)
        group_specs[gid] = {"picsum_id": pid, "width": w, "height": h, "export_q": q}

    # 2. Splice (g001..g060)
    for idx in range(60):
        gid = idx + 1
        base = resized_sources[gid]
        donor_pid, donor_img = donors[int(rng.integers(0, len(donors)))]
        q = int(group_specs[gid]["export_q"])
        spliced, meta = _create_splice(base, donor_img, rng)
        splice_shapes[str(meta["shape"])] += 1
        (RAW_DIR / "splice" / f"g{gid:03d}_splice.jpg").write_bytes(_encode_jpeg(spliced, q))
        group_specs[gid]["splice"] = {"donor_picsum_id": donor_pid, **meta}

    # 3. Copy-Move (g041..g100) -> 30 shift, 15 rotate, 15 scale
    mode_schedule = (["shift"] * 30) + (["rotate"] * 15) + (["scale"] * 15)
    rng.shuffle(mode_schedule)
    for i, gid in enumerate(range(41, 101)):
        base = resized_sources[gid]
        q = int(group_specs[gid]["export_q"])
        mode = mode_schedule[i]
        cm_img, meta = _create_copy_move(base, mode, rng)
        cm_modes[mode] += 1
        (RAW_DIR / "copy_move" / f"g{gid:03d}_copy_move.jpg").write_bytes(_encode_jpeg(cm_img, q))
        group_specs[gid]["copy_move"] = meta

    # 4. Re-saved clean stress test (g001..g040)
    resave_counts: dict[str, int] = {str(q): 0 for q in RESAVE_QUALITIES}
    for idx in range(40):
        gid = idx + 1
        clean_decoded = _decode_jpeg(clean_bytes_map[gid])
        rs_q = RESAVE_QUALITIES[idx % len(RESAVE_QUALITIES)]
        resave_counts[str(rs_q)] += 1
        (RAW_DIR / "resaved_clean" / f"g{gid:03d}_resaved_clean.jpg").write_bytes(
            _encode_jpeg(clean_decoded, rs_q)
        )
        group_specs[gid]["resaved_clean_q"] = rs_q

    counts = {
        "clean": len(list((RAW_DIR / "clean").glob("*.jpg"))),
        "splice": len(list((RAW_DIR / "splice").glob("*.jpg"))),
        "copy_move": len(list((RAW_DIR / "copy_move").glob("*.jpg"))),
        "resaved_clean": len(list((RAW_DIR / "resaved_clean").glob("*.jpg"))),
    }
    total_files = sum(counts.values())

    info = {
        "dataset_type": "real_cc0_controlled_pilot",
        "note": (
            "Gerçek CC0 fotoğraflar (picsum.photos) üzerinde kontrollü/programatik "
            "olarak oluşturulmuş genişletilmiş dengeli pilot veri seti (v2). 16 donor "
            "fotoğraf yalnızca splice yaması için kullanılmış ve clean/ klasörüne konulmamıştır."
        ),
        "seed": SEED,
        "source_count": NUM_SOURCES,
        "donor_count": NUM_DONORS,
        "source_picsum_ids": [pid for pid, _ in sources],
        "donor_picsum_ids": [pid for pid, _ in donors],
        "resolutions": [f"{w}x{h}" for w, h in RESOLUTIONS],
        "export_qualities": list(EXPORT_QUALITIES),
        "resave_qualities": list(RESAVE_QUALITIES),
        "counts": counts,
        "total_images": total_files,
        "splice_shapes": splice_shapes,
        "copy_move_modes": cm_modes,
        "resaved_clean_quality_counts": resave_counts,
        "groups": {f"g{gid:03d}": spec for gid, spec in group_specs.items()},
    }
    INFO_PATH.parent.mkdir(parents=True, exist_ok=True)
    INFO_PATH.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nPilot veri seti hazır -> {RAW_DIR}")
    print(f"  Sınıf sayıları : {counts} (toplam={total_files})")
    print(f"  Splice şekilleri: {splice_shapes}")
    print(f"  Copy-move modlar: {cm_modes}")
    print(f"  Metadata kaydı  : {INFO_PATH}")


if __name__ == "__main__":
    main()
