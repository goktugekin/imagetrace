"""Build zero-leakage weak-spot training data (V4.5) for:
  1. Modern splice (ekleme/montaj) — sharp, feathered, and color-harmonized patches
  2. Regional color/tone shift — HSV hue/sat/val/white-balance local edits
  3. Local blur & Telea/NS inpainting
  4. Full-body waist Liquify slimming pairs (+ exact 96x96 binary PNG masks)
  5. Hard clean negatives (re-saved across Q in {75, 82, 88, 92, 95})

STRICT ZERO-LEAKAGE GUARD: excludes ALL sha256, source_group, and origin values from:
  - data/independent_benchmark_v4/benchmark_manifest.csv (locked 200-image exam)
  - data/dataset_10k_v4/manifest.csv (split == "test")
  - data/paired_human_v4/paired_manifest.csv (split == "test")
  - data/external_eval_v1, data/external_eval_v2, data/casia2_stress_resaved
  - ImageTrace-Final/ImageTrace/demo_samples
"""

from __future__ import annotations

import csv
import gc
import hashlib
import io
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import forensic_explainer as fe

SEED = 777
MATCHED_QUALS = (78, 84, 90, 95)
CLEAN_QUALS = (75, 82, 88, 92, 95)
MIN_SIDE = 192
MAX_SIDE = 1600
MASK_SIZE = 96

DATA_DIR = REPO_ROOT / "data"
OUT_DIR = DATA_DIR / "weakspot_train_v5"
GEN_DIR = OUT_DIR / "general"
WAIST_IMG_DIR = OUT_DIR / "waist_images"
WAIST_MASK_DIR = OUT_DIR / "waist_masks"
FINAL_DEMOS_DIR = REPO_ROOT.parent / "ImageTrace-Final" / "ImageTrace" / "demo_samples"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
STRESS_STEM_RE = re.compile(r"(Au_[a-z]{3}_\d+)", re.IGNORECASE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_rgb_jpeg(bgr: np.ndarray, quality: int) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(
        buf, format="JPEG", quality=int(quality), subsampling=2, optimize=False
    )
    return buf.getvalue()


def decode_bgr(raw: bytes) -> np.ndarray | None:
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None or img.size == 0 or img.ndim != 3:
        return None
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE or max(h, w) > MAX_SIDE:
        return None
    return img


def collect_sacred_exclusions() -> tuple[set[str], set[str], set[str], set[str]]:
    excl_sha: set[str] = set()
    excl_groups: set[str] = set()
    excl_origins: set[str] = set()
    excl_stems: set[str] = set()

    def _add_path_hash(p: Path) -> None:
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            excl_sha.add(sha256_bytes(p.read_bytes()))

    # 1. Locked 200-image independent benchmark
    bench_csv = DATA_DIR / "independent_benchmark_v4" / "benchmark_manifest.csv"
    if bench_csv.is_file():
        df_b = pd.read_csv(bench_csv)
        excl_sha.update(df_b["sha256"].astype(str).tolist())
        excl_groups.update(df_b["source_group"].astype(str).tolist())
        excl_origins.update(df_b["origin"].astype(str).tolist())
        for o in df_b["origin"].astype(str).tolist():
            if "::" in o:
                excl_origins.add(o.split("::")[-1])
            m = STRESS_STEM_RE.search(o)
            if m:
                excl_stems.add(m.group(1).lower())
            # Also exclude COCO raw stem id if present
            if o.startswith("HFCF_small_130.parquet::"):
                stem = Path(o.split("::")[-1]).stem.lower()
                excl_groups.add(f"coco:{stem}")
                excl_groups.add(f"bench_coco:{stem}")

    # 2. dataset_10k_v4 test split
    df10k = pd.read_csv(DATA_DIR / "dataset_10k_v4" / "manifest.csv")
    te10k = df10k[df10k["split"] == "test"]
    excl_sha.update(te10k["sha256"].astype(str).tolist())
    excl_groups.update(te10k["source_group"].astype(str).tolist())
    excl_origins.update(te10k["source_origin"].astype(str).tolist())

    # 3. paired_human_v4 test split
    dfp = pd.read_csv(DATA_DIR / "paired_human_v4" / "paired_manifest.csv")
    tep = dfp[dfp["split"] == "test"]
    excl_groups.update(tep["source_group"].astype(str).tolist())
    for rel in tep["img_path"].tolist():
        _add_path_hash(REPO_ROOT / rel)

    # 4. external eval v1/v2 & stress resaved & demos
    for d in (
        DATA_DIR / "external_eval_v1",
        DATA_DIR / "external_eval_v2",
        DATA_DIR / "casia2_stress_resaved",
        FINAL_DEMOS_DIR,
    ):
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                _add_path_hash(p)
                if d.name == "casia2_stress_resaved":
                    m = STRESS_STEM_RE.search(p.stem)
                    if m:
                        st_l = m.group(1).lower()
                        excl_stems.add(st_l)
                        parts = st_l.split("_")
                        if len(parts) == 3:
                            excl_groups.add(f"casia:{parts[1]}_{parts[2]}")

    print(
        f"[Exclusions] sha={len(excl_sha)}, groups={len(excl_groups)}, "
        f"origins={len(excl_origins)}, stress_stems={len(excl_stems)}"
    )
    return excl_sha, excl_groups, excl_origins, excl_stems


def _organic_mask(h: int, w: int, rng: random.Random, area_lo: float, area_hi: float) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    kind = rng.choice(["ellipse", "blob", "rect_round"])
    target_frac = rng.uniform(area_lo, area_hi)
    area = target_frac * h * w
    aspect = rng.uniform(0.6, 1.65)
    rx = max(14, min(int(w * 0.36), int(round((area * aspect / np.pi) ** 0.5))))
    ry = max(14, min(int(h * 0.36), int(round((area / (aspect * np.pi)) ** 0.5))))
    cx = rng.randint(int(rx * 0.75), max(int(rx * 0.75), w - int(rx * 0.75)))
    cy = rng.randint(int(ry * 0.75), max(int(ry * 0.75), h - int(ry * 0.75)))
    if kind == "rect_round":
        x0 = max(4, cx - rx)
        y0 = max(4, cy - ry)
        x1 = min(w - 4, cx + rx)
        y1 = min(h - 4, cy + ry)
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    else:
        cv2.ellipse(mask, (cx, cy), (rx, ry), rng.uniform(0, 180), 0, 360, 255, -1)
        if kind == "blob":
            dx = rng.randint(-rx // 2, rx // 2)
            dy = rng.randint(-ry // 2, ry // 2)
            cv2.ellipse(
                mask,
                (int(np.clip(cx + dx, 12, w - 12)), int(np.clip(cy + dy, 12, h - 12))),
                (max(10, int(rx * 0.65)), max(10, int(ry * 0.65))),
                rng.uniform(0, 180),
                0,
                360,
                255,
                -1,
            )
    return mask


def _make_splice(base_bgr: np.ndarray, donor_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = base_bgr.shape[:2]
    dh, dw = donor_bgr.shape[:2]
    if (dh, dw) != (h, w):
        donor = cv2.resize(donor_bgr, (w, h), interpolation=cv2.INTER_AREA if dw > w else cv2.INTER_CUBIC)
    else:
        donor = donor_bgr.copy()

    # Optional mild affine shift/flip/scale on donor to break grid alignment
    if rng.random() < 0.5:
        donor = cv2.flip(donor, 1)
    scale = rng.uniform(0.92, 1.15)
    angle = rng.uniform(-12.0, 12.0)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
    M[0, 2] += rng.uniform(-w * 0.08, w * 0.08)
    M[1, 2] += rng.uniform(-h * 0.08, h * 0.08)
    donor = cv2.warpAffine(donor, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    mask = _organic_mask(h, w, rng, 0.05, 0.25)
    mode = rng.random()
    if mode < 0.40:
        # Sharp splice boundary
        alpha = (mask.astype(np.float32) / 255.0)[..., None]
    elif mode < 0.80:
        # Soft feathered splice boundary
        k = rng.choice([7, 11, 15, 21])
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (k, k), k * 0.28)[..., None]
    else:
        # Color-harmonized splice (match mean/std per channel in LAB inside mask)
        m_bool = mask > 127
        if m_bool.sum() >= 50:
            blab = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            dlab = cv2.cvtColor(donor, cv2.COLOR_BGR2LAB).astype(np.float32)
            for c in range(3):
                bm, bs = float(blab[..., c].mean()), float(blab[..., c].std()) + 1e-4
                dm, ds = float(dlab[..., c][m_bool].mean()), float(dlab[..., c][m_bool].std()) + 1e-4
                dlab[..., c] = np.clip((dlab[..., c] - dm) * (0.65 + 0.35 * (bs / ds)) + bm, 0, 255)
            donor = cv2.cvtColor(dlab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (11, 11), 3.0)[..., None]

    # Simulate realistic donor JPEG mismatch before pasting (common in real splices)
    if rng.random() < 0.6:
        dq = rng.choice([68, 76, 85, 92])
        d_dec = decode_bgr(encode_rgb_jpeg(donor, dq))
        if d_dec is not None:
            donor = d_dec

    out = np.clip(donor.astype(np.float32) * alpha + base_bgr.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    return out


def _make_local_color(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = bgr.shape[:2]
    mask = _organic_mask(h, w, rng, 0.06, 0.24)
    kind = rng.choice(["hue_sat", "sat_only", "exposure_wb", "hue_only"])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    mod_bgr = bgr.astype(np.float32)

    if kind == "hue_sat":
        dh = rng.choice([-1, 1]) * rng.uniform(22.0, 62.0)
        hsv[..., 0] = (hsv[..., 0] + dh) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(1.28, 1.72), 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] + rng.choice([-1, 1]) * rng.uniform(10.0, 28.0), 0, 255)
        mod_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    elif kind == "hue_only":
        dh = rng.choice([-1, 1]) * rng.uniform(24.0, 68.0)
        hsv[..., 0] = (hsv[..., 0] + dh) % 180.0
        mod_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    elif kind == "sat_only":
        mul = rng.uniform(1.42, 1.95) if rng.random() < 0.65 else rng.uniform(0.20, 0.55)
        hsv[..., 1] = np.clip(hsv[..., 1] * mul, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] + rng.choice([-1, 1]) * rng.uniform(12.0, 30.0), 0, 255)
        mod_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    else:
        # Warm / cool white-balance + exposure shift
        gain_b = rng.uniform(0.75, 1.28)
        gain_r = rng.uniform(0.75, 1.28)
        dv = rng.choice([-1, 1]) * rng.uniform(16.0, 36.0)
        mod_bgr[..., 0] = np.clip(mod_bgr[..., 0] * gain_b + dv, 0, 255)
        mod_bgr[..., 1] = np.clip(mod_bgr[..., 1] + dv * 0.8, 0, 255)
        mod_bgr[..., 2] = np.clip(mod_bgr[..., 2] * gain_r + dv, 0, 255)

    k = rng.choice([9, 13, 17, 21])
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (k, k), k * 0.28)[..., None]
    out = np.clip(mod_bgr * alpha + bgr.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    return out


def _make_local_blur(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = bgr.shape[:2]
    mask = _organic_mask(h, w, rng, 0.07, 0.18)
    sigma = rng.uniform(3.0, 6.5)
    k = max(5, int(round(sigma * 4)) | 1)
    blurred = cv2.GaussianBlur(bgr, (k, k), sigmaX=sigma, sigmaY=sigma)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (15, 15), 4.0)[..., None]
    return np.clip(blurred.astype(np.float32) * alpha + bgr.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)


def _make_local_inpaint(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = bgr.shape[:2]
    mask = _organic_mask(h, w, rng, 0.05, 0.15)
    flag = cv2.INPAINT_TELEA if rng.random() < 0.5 else cv2.INPAINT_NS
    return cv2.inpaint(bgr, mask, rng.randint(4, 7), flag)


def _apply_waist_liquify(
    bgr: np.ndarray,
    pose: fe._PoseInfo,
    strength: float,
    y_shift_frac: float,
    radius_mul: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal pinch Liquify warp strictly around the detected waist corridor."""
    h, w = bgr.shape[:2]
    ls_x, ls_y = pose.left_shoulder
    rs_x, rs_y = pose.right_shoulder
    lh_x, lh_y = pose.left_hip
    rh_x, rh_y = pose.right_hip

    sh_y = 0.5 * (ls_y + rs_y) * h
    hip_y = 0.5 * (lh_y + rh_y) * h
    torso_h = max(24.0, abs(hip_y - sh_y))
    torso_w = max(24.0, 0.5 * (abs(ls_x - rs_x) + abs(lh_x - rh_x)) * w)

    cx = 0.25 * (ls_x + rs_x + lh_x + rh_x) * w
    cy = sh_y + torso_h * (0.64 + y_shift_frac)
    rx = torso_w * 0.85 * radius_mul
    ry = torso_h * 0.42 * radius_mul

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - cx) / max(1.0, rx)
    dy = (yy - cy) / max(1.0, ry)
    r2 = dx * dx + dy * dy
    weight = np.where(r2 < 1.0, (1.0 - r2) ** 2, 0.0).astype(np.float32)

    # Pull pixels outward in map_x -> pulls body waist inward smoothly
    # Zero shift at exact center cx, maximal inward pinch along left/right flanks
    disp_x = strength * (xx - cx) * weight
    map_x = np.clip(xx + disp_x, 0, w - 1).astype(np.float32)
    map_y = yy
    warped = cv2.remap(bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

    mask_f = (weight > 0.08).astype(np.uint8) * 255
    mask_96 = cv2.resize(mask_f, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST)
    mask_96 = np.where(mask_96 >= 128, 255, 0).astype(np.uint8)
    return warped, mask_96


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    WAIST_IMG_DIR.mkdir(parents=True, exist_ok=True)
    WAIST_MASK_DIR.mkdir(parents=True, exist_ok=True)

    excl_sha, excl_groups, excl_origins, excl_stems = collect_sacred_exclusions()

    # Build strict train-only photo pool from unused HFCF_small_130.parquet + train COCO/CC0/CASIA
    coco_pool: list[tuple[bytes, str, str]] = []  # (bytes, source_group, origin)
    print("[Pool] Reading train-only real photos from HFCF_small_130.parquet ...")
    shard130 = DATA_DIR / "hf_shards" / "HFCF_small_130.parquet"
    t = pq.read_table(shard130, columns=["image_name", "image_data", "label", "nsfw_flag"])
    df_c = t.to_pandas()
    del t
    df_c = df_c[(df_c["label"] == 0) & (~df_c["nsfw_flag"].fillna(True).astype(bool))]
    c_idx = df_c.index.tolist()
    rng.shuffle(c_idx)
    seen_pool_sha: set[str] = set()
    for idx in c_idx:
        row = df_c.loc[idx]
        img_name = str(row["image_name"])
        origin = f"HFCF_small_130.parquet::{img_name}"
        stem = Path(img_name).stem.lower()
        grp = f"coco:{stem}"
        if origin in excl_origins or img_name in excl_origins or grp in excl_groups or f"bench_coco:{stem}" in excl_groups:
            continue
        raw = row["image_data"]
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            continue
        raw_b = bytes(raw)
        if not raw_b.startswith(b"\xff\xd8\xff"):
            continue
        sha = sha256_bytes(raw_b)
        if sha in excl_sha or sha in seen_pool_sha:
            continue
        bgr = decode_bgr(raw_b)
        if bgr is None:
            continue
        seen_pool_sha.add(sha)
        coco_pool.append((raw_b, grp, origin))
    del df_c
    gc.collect()
    print(f"[Pool] Train-safe COCO photos: {len(coco_pool)}")

    # Also add train-only yuksek_kalite_cc0 (high-res!) for modern splice realism
    cc0_pool: list[tuple[bytes, str, str]] = []
    df10k = pd.read_csv(DATA_DIR / "dataset_10k_v4" / "manifest.csv")
    tr_cc0 = df10k[(df10k["split"] == "train") & (df10k["subcategory"] == "yuksek_kalite_cc0")]
    for _, row in tr_cc0.iterrows():
        sg = str(row["source_group"])
        orig = str(row["source_origin"])
        sha = str(row["sha256"])
        if sg in excl_groups or orig in excl_origins or sha in excl_sha or sha in seen_pool_sha:
            continue
        p = DATA_DIR / "dataset_10k_v4" / row["rel_path"]
        if p.is_file():
            raw_b = p.read_bytes()
            if sha256_bytes(raw_b) in excl_sha:
                continue
            seen_pool_sha.add(sha)
            cc0_pool.append((raw_b, sg, orig))
    rng.shuffle(cc0_pool)
    print(f"[Pool] Train-safe CC0 high-res photos: {len(cc0_pool)}")

    # Build combined general pool (favoring unused COCO + CC0)
    rng.shuffle(coco_pool)
    general_pool = coco_pool[:1600] + cc0_pool
    rng.shuffle(general_pool)
    print(f"[Pool] General generation pool: {len(general_pool)} images")

    # 1. Generate 3,600 general weak-spot training images
    qual_idx = 0

    def _next_q(quals: tuple[int, ...] = MATCHED_QUALS) -> int:
        nonlocal qual_idx
        q = quals[qual_idx % len(quals)]
        qual_idx += 1
        return q

    gen_rows: list[dict[str, Any]] = []
    targets = [
        ("splice", 1200, 1),
        ("local_color", 1000, 1),
        ("local_blur", 300, 1),
        ("local_inpaint", 300, 1),
        ("clean_hard_neg", 800, 0),
    ]
    base_cursor = 0
    for edit_type, count, label in targets:
        added = 0
        sub_dir = GEN_DIR / edit_type
        sub_dir.mkdir(parents=True, exist_ok=True)
        while added < count:
            raw_b, grp, orig = general_pool[base_cursor % len(general_pool)]
            base_cursor += 1
            bgr = decode_bgr(raw_b)
            if bgr is None:
                continue
            if edit_type == "splice":
                donor_b, _, _ = general_pool[rng.randint(0, len(general_pool) - 1)]
                donor_bgr = decode_bgr(donor_b)
                if donor_bgr is None:
                    continue
                out_bgr = _make_splice(bgr, donor_bgr, rng)
                q = _next_q(MATCHED_QUALS)
            elif edit_type == "local_color":
                out_bgr = _make_local_color(bgr, rng)
                q = _next_q(MATCHED_QUALS)
            elif edit_type == "local_blur":
                out_bgr = _make_local_blur(bgr, rng)
                q = _next_q(MATCHED_QUALS)
            elif edit_type == "local_inpaint":
                out_bgr = _make_local_inpaint(bgr, rng)
                q = _next_q(MATCHED_QUALS)
            else:
                out_bgr = bgr
                q = _next_q(CLEAN_QUALS)

            out_b = encode_rgb_jpeg(out_bgr, q)
            out_sha = sha256_bytes(out_b)
            if out_sha in excl_sha:
                continue
            h, w = out_bgr.shape[:2]
            added += 1
            out_path = sub_dir / f"{edit_type}_{added:04d}.jpg"
            out_path.write_bytes(out_b)
            gen_rows.append(
                {
                    "id": f"ws_{edit_type}_{added:04d}",
                    "path": str(out_path.relative_to(REPO_ROOT).as_posix()),
                    "label": int(label),
                    "edit_type": edit_type,
                    "source_group": f"ws5_{grp}",
                    "base_group": grp,
                    "origin": orig,
                    "sha256": out_sha,
                    "jpeg_quality": int(q),
                    "width": int(w),
                    "height": int(h),
                }
            )
        print(f"  [General] {edit_type}: {added}/{count}", flush=True)

    gen_csv = OUT_DIR / "general_manifest.csv"
    with gen_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(gen_rows[0].keys()))
        w.writeheader()
        w.writerows(gen_rows)

    # 2. Scan train-only COCO + train-only CASIA Au_cha for full/half-body waist pairs (~400 sources -> ~1,200 rows)
    print("\n[Waist] Scanning train-only COCO & CASIA Au_cha for pose/waist candidates ...")
    body_candidates: list[tuple[bytes, str, str]] = list(coco_pool)
    au_dir = DATA_DIR / "casia2" / "CASIA2.0_revised" / "Au"
    au_cha = sorted(au_dir.glob("Au_cha_*.jpg"))
    rng.shuffle(au_cha)
    for p in au_cha:
        stem_low = p.stem.lower()
        if stem_low in excl_stems:
            continue
        parts = stem_low.split("_")
        sg = f"casia:{parts[1]}_{parts[2]}" if len(parts) == 3 else f"casia:{stem_low}"
        if sg in excl_groups:
            continue
        raw_b = p.read_bytes()
        if sha256_bytes(raw_b) in excl_sha:
            continue
        body_candidates.append((raw_b, sg, p.name))

    waist_rows: list[dict[str, Any]] = []
    valid_sources = 0
    target_sources = 400
    for idx_c, (raw_b, grp, orig) in enumerate(body_candidates):
        if valid_sources >= target_sources:
            break
        bgr = decode_bgr(raw_b)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pose = fe._detect_pose_mediapipe(rgb, bgr.shape[:2])
        if pose is None:
            continue
        # Ensure torso spans meaningful height & waist sits comfortably inside frame
        sh_y = 0.5 * (pose.left_shoulder[1] + pose.right_shoulder[1])
        hip_y = 0.5 * (pose.left_hip[1] + pose.right_hip[1])
        if (hip_y - sh_y) < 0.14 or hip_y > 0.96 or sh_y < 0.02:
            continue

        valid_sources += 1
        src_tag = f"wsrc_{valid_sources:04d}"
        # 1 clean re-saved variant
        qc = _next_q(MATCHED_QUALS)
        cb = encode_rgb_jpeg(bgr, qc)
        csha = sha256_bytes(cb)
        if csha in excl_sha:
            valid_sources -= 1
            continue
        cp = WAIST_IMG_DIR / f"{src_tag}_clean.jpg"
        cmp = WAIST_MASK_DIR / f"{src_tag}_clean.png"
        cp.write_bytes(cb)
        Image.fromarray(np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8), mode="L").save(cmp)
        h, w = bgr.shape[:2]
        waist_rows.append(
            {
                "pair_id": f"{src_tag}_clean",
                "img_path": cp.relative_to(REPO_ROOT).as_posix(),
                "mask_path": cmp.relative_to(REPO_ROOT).as_posix(),
                "is_edited": 0,
                "edit_type": "",
                "source_group": f"ws5w:{grp}",
                "split": "train",
                "jpeg_quality": int(qc),
                "width": int(w),
                "height": int(h),
                "sha256": csha,
            }
        )

        # 2 diverse Liquify waist variants (moderate + stronger)
        for v_idx, (str_lo, str_hi) in enumerate(((0.14, 0.24), (0.24, 0.36)), start=1):
            strength = rng.uniform(str_lo, str_hi)
            y_shift = rng.uniform(-0.10, 0.10)
            rad_mul = rng.uniform(0.85, 1.25)
            wbgr, mask96 = _apply_waist_liquify(bgr, pose, strength, y_shift, rad_mul)
            if (mask96 > 0).sum() < 12:
                continue
            qw = _next_q(MATCHED_QUALS)
            wb = encode_rgb_jpeg(wbgr, qw)
            wsha = sha256_bytes(wb)
            if wsha in excl_sha:
                continue
            wp = WAIST_IMG_DIR / f"{src_tag}_waist_{v_idx}.jpg"
            wmp = WAIST_MASK_DIR / f"{src_tag}_waist_{v_idx}.png"
            wp.write_bytes(wb)
            Image.fromarray(mask96, mode="L").save(wmp)
            waist_rows.append(
                {
                    "pair_id": f"{src_tag}_waist_{v_idx}",
                    "img_path": wp.relative_to(REPO_ROOT).as_posix(),
                    "mask_path": wmp.relative_to(REPO_ROOT).as_posix(),
                    "is_edited": 1,
                    "edit_type": "waist",
                    "source_group": f"ws5w:{grp}",
                    "split": "train",
                    "jpeg_quality": int(qw),
                    "width": int(w),
                    "height": int(h),
                    "sha256": wsha,
                }
            )
        if valid_sources % 80 == 0:
            print(f"  [Waist] sources={valid_sources}/{target_sources}, rows={len(waist_rows)} (scanned={idx_c+1})", flush=True)

    waist_csv = OUT_DIR / "waist_manifest.csv"
    with waist_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(waist_rows[0].keys()))
        w.writeheader()
        w.writerows(waist_rows)

    # Final sacred leakage assertions
    all_gen_sha = {r["sha256"] for r in gen_rows}
    all_w_sha = {r["sha256"] for r in waist_rows}
    assert (all_gen_sha & excl_sha) == set()
    assert (all_w_sha & excl_sha) == set()
    assert ({r["base_group"] for r in gen_rows} & excl_groups) == set()

    print(
        f"\n[WEAKSPOT V5 DATA READY] elapsed={time.time()-t0:.1f}s\n"
        f"  general: {len(gen_rows)} rows {dict(Counter(r['edit_type'] for r in gen_rows))}\n"
        f"  waist:   {len(waist_rows)} rows from {valid_sources} body sources "
        f"(clean={sum(1 for r in waist_rows if r['is_edited']==0)}, waist={sum(1 for r in waist_rows if r['is_edited']==1)})\n"
        f"  leakage: 0 sha / 0 group overlap with all held-out benchmarks!"
    )


if __name__ == "__main__":
    main()
