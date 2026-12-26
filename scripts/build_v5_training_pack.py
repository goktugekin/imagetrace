"""Build balanced V5.0 zero-leakage training pack for ImageTrace.

Parts:
  A) clean_hard_neg_manifest.csv (2,000 images, label=0)
     - Single JPEG re-saves across Q in (70, 75, 80, 85, 90, 95)
     - Double-JPEG / mild-resize clean re-saves (social messaging simulation)
     - Mild global auto-tone/HDR clean adjustments (+/-6%)
  B) fg_splice_manifest.csv (600 images, label=1)
     - Real foreground cutout splices via MediaPipe SelfieSegmenter or GrabCut
     - Sharp, feathered, and LAB-harmonized edges + donor JPEG mismatch
  C) human_balanced_manifest.csv (Uzman 3 384x384 + Uzman 2 class 0/1)
     - +450 eyes, +450 nose, +350 lips, +350 skin (+ exact 96x96 binary PNG masks)
     - +450 matched clean re-saved portraits (incl. double-JPEG)
     - +450 clean full/half-body hard negatives (Q=70..95 & double-JPEG)

STRICT ZERO-LEAKAGE GUARD:
  Excludes ALL sha256, source_group, origin, and Au_* stems from:
    - data/independent_benchmark_v4/benchmark_manifest.csv
    - data/dataset_10k_v4/manifest.csv (split=='test')
    - data/paired_human_v4/paired_manifest.csv (split=='test')
    - data/imd2020_v5/imd2020_manifest.csv (split=='test')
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
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_paired_portrait_dataset import (
    _applicable_edits,
    _detect_face_with_landmarks,
    _edit_eyes,
    _edit_lips,
    _edit_nose,
    _edit_skin,
)
from scripts.build_weakspot_train_v5 import collect_sacred_exclusions
from src import forensic_explainer as fe

SEED = 2026
MIN_SIDE = 192
MAX_SIDE = 1600
MASK_SIZE = 96

DATA_DIR = REPO_ROOT / "data"
OUT_DIR = DATA_DIR / "v5_training_pack"
CLEAN_DIR = OUT_DIR / "clean_hard_neg"
SPLICE_DIR = OUT_DIR / "fg_splice"
HUMAN_IMG_DIR = OUT_DIR / "human_images"
HUMAN_MASK_DIR = OUT_DIR / "human_masks"

SINGLE_QUALS = (70, 75, 80, 85, 90, 95)
MATCHED_QUALS = (78, 84, 90, 95)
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


def mask_to_96_binary(mask_float: np.ndarray, min_pixels: int = 8) -> np.ndarray:
    m = np.clip(np.asarray(mask_float, dtype=np.float32), 0.0, 1.0)
    if float(m.max()) <= 1e-6:
        return np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
    area_small = cv2.resize(m, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA)
    binary = (area_small >= 0.25).astype(np.uint8) * 255
    if int(np.count_nonzero(binary)) >= min_pixels:
        return binary
    h, w = m.shape[:2]
    max_small = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.float32)
    ys, xs = np.nonzero(m >= 0.20)
    if xs.size > 0:
        gy = np.clip((ys * MASK_SIZE) // h, 0, MASK_SIZE - 1)
        gx = np.clip((xs * MASK_SIZE) // w, 0, MASK_SIZE - 1)
        np.maximum.at(max_small, (gy, gx), m[ys, xs])
    binary = (max_small >= 0.20).astype(np.uint8) * 255
    if int(np.count_nonzero(binary)) < min_pixels and float(max_small.max()) > 0.0:
        binary = cv2.dilate(binary, np.ones((3, 3), dtype=np.uint8), iterations=1)
    return binary


def extend_exclusions_with_imd2020_test(
    excl_sha: set[str], excl_groups: set[str], excl_origins: set[str]
) -> None:
    imd_csv = DATA_DIR / "imd2020_v5" / "imd2020_manifest.csv"
    if imd_csv.is_file():
        df_i = pd.read_csv(imd_csv)
        te_i = df_i[df_i["split"] == "test"]
        excl_sha.update(te_i["sha256"].astype(str).tolist())
        excl_groups.update(te_i["scene_cluster"].astype(str).tolist())
        excl_origins.update(te_i["filename_source_id"].astype(str).tolist())
        print(f"[Exclusions+] Added IMD2020 test: sha_total={len(excl_sha)}, groups_total={len(excl_groups)}", flush=True)


def make_clean_variant(bgr: np.ndarray, mode: str, rng: random.Random) -> tuple[bytes, int, str]:
    if mode == "single":
        q = rng.choice(SINGLE_QUALS)
        return encode_rgb_jpeg(bgr, q), q, f"single_q{q}"
    elif mode == "double":
        if rng.random() < 0.55:
            q1 = rng.choice([88, 92, 95])
            q2 = rng.choice([70, 75, 80, 82])
            mid = decode_bgr(encode_rgb_jpeg(bgr, q1))
            src = mid if mid is not None else bgr
            return encode_rgb_jpeg(src, q2), q2, f"double_q{q1}_q{q2}"
        else:
            h, w = bgr.shape[:2]
            scale = rng.uniform(0.75, 0.92)
            nw, nh = max(192, int(round(w * scale))), max(192, int(round(h * scale)))
            resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            q2 = rng.choice([75, 80, 82, 85, 88])
            return encode_rgb_jpeg(resized, q2), q2, f"resize_{int(scale*100)}_q{q2}"
    else:
        # Mild global HDR/auto-tone adjustment (authentic phone pipeline, NOT local edit)
        alpha = rng.uniform(0.94, 1.06)
        beta = rng.uniform(-8.0, 8.0)
        adj = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if rng.random() < 0.5:
            hsv = cv2.cvtColor(adj, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.94, 1.06), 0, 255)
            adj = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        q = rng.choice([75, 80, 85, 90, 95])
        return encode_rgb_jpeg(adj, q), q, f"autotone_q{q}"


def extract_foreground_mask(donor_bgr: np.ndarray, rng: random.Random) -> tuple[np.ndarray | None, str]:
    h, w = donor_bgr.shape[:2]
    rgb = cv2.cvtColor(donor_bgr, cv2.COLOR_BGR2RGB)
    pm = fe._detect_person_mask(rgb, (h, w))
    if pm is not None:
        frac = float(cv2.countNonZero(pm)) / float(h * w)
        if 0.08 <= frac <= 0.65:
            return pm, "selfie_seg"

    # Fallback: OpenCV GrabCut on central object box (on downscaled copy for speed)
    scale = min(1.0, 320.0 / max(h, w))
    sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    small = cv2.resize(donor_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    mx = int(sw * rng.uniform(0.10, 0.22))
    my = int(sh * rng.uniform(0.08, 0.20))
    rect = (mx, my, max(20, sw - 2 * mx), max(20, sh - 2 * my))
    gc_mask = np.zeros((sh, sw), dtype=np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc_mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg_small = np.where((gc_mask == 1) | (gc_mask == 3), 255, 0).astype(np.uint8)
        fg = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
        frac = float(cv2.countNonZero(fg)) / float(h * w)
        if 0.07 <= frac <= 0.58:
            return fg, "grabcut"
    except Exception:
        return None, "none"
    return None, "none"


def make_fg_splice(
    base_bgr: np.ndarray, donor_bgr: np.ndarray, fg_mask: np.ndarray, rng: random.Random
) -> np.ndarray:
    h, w = base_bgr.shape[:2]
    dh, dw = donor_bgr.shape[:2]
    if (dh, dw) != (h, w):
        donor = cv2.resize(donor_bgr, (w, h), interpolation=cv2.INTER_AREA if dw > w else cv2.INTER_CUBIC)
        mask = cv2.resize(fg_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        donor = donor_bgr.copy()
        mask = fg_mask.copy()

    # Random flip, scale, and shift so foreground sits organically on target background
    if rng.random() < 0.5:
        donor = cv2.flip(donor, 1)
        mask = cv2.flip(mask, 1)
    scale = rng.uniform(0.65, 1.05)
    angle = rng.uniform(-7.0, 7.0)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
    M[0, 2] += rng.uniform(-w * 0.14, w * 0.14)
    M[1, 2] += rng.uniform(-h * 0.08, h * 0.10)
    donor = cv2.warpAffine(donor, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

    # Optional donor JPEG compression mismatch before pasting
    if rng.random() < 0.65:
        dq = rng.choice([68, 75, 82, 90])
        dec = decode_bgr(encode_rgb_jpeg(donor, dq))
        if dec is not None:
            donor = dec

    mode = rng.random()
    m_bool = mask > 127
    if mode < 0.35:
        # Sharp cutout edge
        alpha = (mask.astype(np.float32) / 255.0)[..., None]
    elif mode < 0.72:
        # Feathered alpha edge
        k = rng.choice([5, 9, 13])
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (k, k), k * 0.28)[..., None]
    else:
        # Color-harmonized LAB composite
        if m_bool.sum() >= 80:
            blab = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            dlab = cv2.cvtColor(donor, cv2.COLOR_BGR2LAB).astype(np.float32)
            for c in range(3):
                bm, bs = float(blab[..., c].mean()), float(blab[..., c].std()) + 1e-4
                dm, ds = float(dlab[..., c][m_bool].mean()), float(dlab[..., c][m_bool].std()) + 1e-4
                dlab[..., c] = np.clip((dlab[..., c] - dm) * (0.60 + 0.40 * (bs / ds)) + bm, 0, 255)
            donor = cv2.cvtColor(dlab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (9, 9), 2.5)[..., None]

    return np.clip(donor.astype(np.float32) * alpha + base_bgr.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for d in (CLEAN_DIR, SPLICE_DIR, HUMAN_IMG_DIR, HUMAN_MASK_DIR):
        d.mkdir(parents=True, exist_ok=True)

    excl_sha, excl_groups, excl_origins, excl_stems = collect_sacred_exclusions()
    extend_exclusions_with_imd2020_test(excl_sha, excl_groups, excl_origins)

    # ---- Gather train-safe pools ----
    print("[Pool] Gathering train-safe COCO, CC0, CASIA Au, and IMD2020-train real pools ...", flush=True)
    seen_sha: set[str] = set()
    coco_pool: list[tuple[bytes, str, str]] = []
    shard130 = DATA_DIR / "hf_shards" / "HFCF_small_130.parquet"
    df_c = pq.read_table(shard130, columns=["image_name", "image_data", "label", "nsfw_flag"]).to_pandas()
    df_c = df_c[(df_c["label"] == 0) & (~df_c["nsfw_flag"].fillna(True).astype(bool))]
    c_idx = df_c.index.tolist()
    rng.shuffle(c_idx)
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
        if sha in excl_sha or sha in seen_sha:
            continue
        if decode_bgr(raw_b) is None:
            continue
        seen_sha.add(sha)
        coco_pool.append((raw_b, grp, origin))
    del df_c
    gc.collect()

    cc0_pool: list[tuple[bytes, str, str]] = []
    df10k = pd.read_csv(DATA_DIR / "dataset_10k_v4" / "manifest.csv")
    for _, row in df10k[(df10k["split"] == "train") & (df10k["subcategory"] == "yuksek_kalite_cc0")].iterrows():
        sg, orig, sha = str(row["source_group"]), str(row["source_origin"]), str(row["sha256"])
        if sg in excl_groups or orig in excl_origins or sha in excl_sha or sha in seen_sha:
            continue
        p = DATA_DIR / "dataset_10k_v4" / row["rel_path"]
        if p.is_file():
            raw_b = p.read_bytes()
            if sha256_bytes(raw_b) in excl_sha:
                continue
            seen_sha.add(sha)
            cc0_pool.append((raw_b, sg, orig))

    casia_au_pool: list[tuple[bytes, str, str]] = []
    au_dir = DATA_DIR / "casia2" / "CASIA2.0_revised" / "Au"
    au_all = sorted(au_dir.glob("Au_*.jpg"))
    rng.shuffle(au_all)
    for p in au_all:
        stem_low = p.stem.lower()
        if stem_low in excl_stems:
            continue
        parts = stem_low.split("_")
        sg = f"casia:{parts[1]}_{parts[2]}" if len(parts) == 3 else f"casia:{stem_low}"
        if sg in excl_groups:
            continue
        raw_b = p.read_bytes()
        sha = sha256_bytes(raw_b)
        if sha in excl_sha or sha in seen_sha:
            continue
        if len(casia_au_pool) < 1200 or p.name.startswith("Au_cha_"):
            seen_sha.add(sha)
            casia_au_pool.append((raw_b, sg, p.name))

    imd_real_pool: list[tuple[bytes, str, str]] = []
    imd_csv = DATA_DIR / "imd2020_v5" / "imd2020_manifest.csv"
    if imd_csv.is_file():
        df_i = pd.read_csv(imd_csv)
        for _, row in df_i[(df_i["split"] == "train") & (df_i["label"] == 0)].iterrows():
            p = REPO_ROOT / row["path"]
            if not p.is_file():
                continue
            raw_b = p.read_bytes()
            sha = sha256_bytes(raw_b)
            if sha in excl_sha or sha in seen_sha:
                continue
            seen_sha.add(sha)
            imd_real_pool.append((raw_b, str(row["scene_cluster"]), str(row["filename_source_id"])))

    rng.shuffle(coco_pool)
    rng.shuffle(cc0_pool)
    rng.shuffle(casia_au_pool)
    rng.shuffle(imd_real_pool)
    print(f"[Pool] coco={len(coco_pool)} cc0={len(cc0_pool)} casia_au={len(casia_au_pool)} imd_train_real={len(imd_real_pool)}", flush=True)

    # ==========================================================
    # PART A: 2,000 Clean Hard Negatives (label=0)
    # ==========================================================
    print("\n[Part A] Generating 2,000 clean hard negatives ...", flush=True)
    clean_sources = (
        coco_pool[:1100]
        + cc0_pool[:300]
        + casia_au_pool[:350]
        + imd_real_pool[:250]
    )
    rng.shuffle(clean_sources)
    modes = ["single"] * 1200 + ["double"] * 500 + ["autotone"] * 300
    rng.shuffle(modes)

    clean_rows: list[dict[str, Any]] = []
    cursor = 0
    for mode in modes:
        while True:
            raw_b, grp, orig = clean_sources[cursor % len(clean_sources)]
            cursor += 1
            bgr = decode_bgr(raw_b)
            if bgr is None:
                continue
            out_b, q, tag = make_clean_variant(bgr, mode, rng)
            sha = sha256_bytes(out_b)
            if sha in excl_sha:
                continue
            dec = decode_bgr(out_b)
            if dec is None:
                continue
            h, w = dec.shape[:2]
            idx = len(clean_rows) + 1
            out_p = CLEAN_DIR / f"chn_{idx:04d}.jpg"
            out_p.write_bytes(out_b)
            clean_rows.append(
                {
                    "id": f"v5_chn_{idx:04d}",
                    "path": out_p.relative_to(REPO_ROOT).as_posix(),
                    "label": 0,
                    "edit_type": f"clean_{mode}",
                    "detail": tag,
                    "source_group": f"v5chn:{grp}",
                    "base_group": grp,
                    "origin": orig,
                    "sha256": sha,
                    "jpeg_quality": int(q),
                    "width": int(w),
                    "height": int(h),
                }
            )
            break
        if len(clean_rows) % 500 == 0:
            print(f"  clean_hard_neg: {len(clean_rows)}/2000", flush=True)

    clean_csv = OUT_DIR / "clean_hard_neg_manifest.csv"
    with clean_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(clean_rows[0].keys()))
        w.writeheader()
        w.writerows(clean_rows)

    # ==========================================================
    # PART B: 600 Realistic Foreground-Cutout Splices (label=1)
    # ==========================================================
    print("\n[Part B] Generating 600 foreground-cutout splices ...", flush=True)
    fg_pool = cc0_pool + coco_pool[:900] + casia_au_pool[:300]
    rng.shuffle(fg_pool)
    bg_pool = coco_pool[200:1400] + cc0_pool + imd_real_pool
    rng.shuffle(bg_pool)

    splice_rows: list[dict[str, Any]] = []
    f_cur = 0
    b_cur = 0
    attempts = 0
    while len(splice_rows) < 600 and attempts < 4000:
        attempts += 1
        d_raw, d_grp, d_orig = fg_pool[f_cur % len(fg_pool)]
        f_cur += 1
        donor_bgr = decode_bgr(d_raw)
        if donor_bgr is None:
            continue
        fg_mask, seg_kind = extract_foreground_mask(donor_bgr, rng)
        if fg_mask is None:
            continue
        b_raw, b_grp, b_orig = bg_pool[b_cur % len(bg_pool)]
        b_cur += 1
        if b_grp == d_grp:
            continue
        base_bgr = decode_bgr(b_raw)
        if base_bgr is None:
            continue
        comp_bgr = make_fg_splice(base_bgr, donor_bgr, fg_mask, rng)
        q = MATCHED_QUALS[len(splice_rows) % len(MATCHED_QUALS)]
        out_b = encode_rgb_jpeg(comp_bgr, q)
        sha = sha256_bytes(out_b)
        if sha in excl_sha:
            continue
        h, w = comp_bgr.shape[:2]
        idx = len(splice_rows) + 1
        out_p = SPLICE_DIR / f"fgspl_{idx:04d}.jpg"
        out_p.write_bytes(out_b)
        splice_rows.append(
            {
                "id": f"v5_fgspl_{idx:04d}",
                "path": out_p.relative_to(REPO_ROOT).as_posix(),
                "label": 1,
                "edit_type": f"fg_splice_{seg_kind}",
                "source_group": f"v5fg:{b_grp}",
                "base_group": b_grp,
                "donor_group": d_grp,
                "origin": b_orig,
                "sha256": sha,
                "jpeg_quality": int(q),
                "width": int(w),
                "height": int(h),
            }
        )
        if idx % 150 == 0:
            print(f"  fg_splice: {idx}/600 (attempts={attempts}, seg={seg_kind})", flush=True)

    splice_csv = OUT_DIR / "fg_splice_manifest.csv"
    with splice_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(splice_rows[0].keys()))
        w.writeheader()
        w.writerows(splice_rows)

    # ==========================================================
    # PART C: Balanced Human Organ & Clean Full-Body Pairs
    # ==========================================================
    print("\n[Part C] Scanning train-only portraits & full-body photos for balanced human pack ...", flush=True)
    # Exclude paired_human_v4 test source_groups explicitly
    df_ph = pd.read_csv(DATA_DIR / "paired_human_v4" / "paired_manifest.csv")
    excl_groups.update(df_ph[df_ph["split"] == "test"]["source_group"].astype(str).tolist())

    casia_cha = [x for x in casia_au_pool if x[2].startswith("Au_cha_")]
    human_candidates = list(cc0_pool) + list(coco_pool) + list(casia_cha)
    rng.shuffle(human_candidates)

    target_face = {"eyes": 450, "nose": 450, "lips": 350, "skin": 350, "clean_portrait": 450}
    got_face = {k: 0 for k in target_face}
    target_clean_body = 450
    got_clean_body = 0
    human_rows: list[dict[str, Any]] = []
    face_sources_used = 0
    scanned = 0
    used_body_groups: set[str] = set()
    used_face_groups: set[str] = set()

    for raw_b, grp, orig in human_candidates:
        need_face = any(got_face[k] < target_face[k] for k in target_face)
        need_body = got_clean_body < target_clean_body
        if not need_face and not need_body:
            break
        if grp in excl_groups:
            continue
        scanned += 1
        bgr = decode_bgr(raw_b)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # 1. Check clean full/half-body negative need first
        if need_body and grp not in used_body_groups:
            pose = fe._detect_pose_mediapipe(rgb, (h, w))
            if pose is not None:
                sh_y = 0.5 * (pose.left_shoulder[1] + pose.right_shoulder[1])
                hip_y = 0.5 * (pose.left_hip[1] + pose.right_hip[1])
                if (hip_y - sh_y) >= 0.14 and hip_y <= 0.96 and sh_y >= 0.02:
                    mode = "double" if (got_clean_body % 3 == 0) else "single"
                    cb, q, _ = make_clean_variant(bgr, mode, rng)
                    csha = sha256_bytes(cb)
                    if csha not in excl_sha:
                        got_clean_body += 1
                        used_body_groups.add(grp)
                        pid = f"v5cb_{got_clean_body:04d}"
                        ip = HUMAN_IMG_DIR / f"{pid}.jpg"
                        mp = HUMAN_MASK_DIR / f"{pid}.png"
                        ip.write_bytes(cb)
                        Image.fromarray(np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8), mode="L").save(mp)
                        dec = decode_bgr(cb)
                        dh, dw = dec.shape[:2] if dec is not None else (h, w)
                        human_rows.append(
                            {
                                "pair_id": pid,
                                "img_path": ip.relative_to(REPO_ROOT).as_posix(),
                                "mask_path": mp.relative_to(REPO_ROOT).as_posix(),
                                "is_edited": 0,
                                "edit_type": "",
                                "source_group": f"v5h:{grp}",
                                "split": "train",
                                "jpeg_quality": int(q),
                                "width": int(dw),
                                "height": int(dh),
                                "sha256": csha,
                            }
                        )
                        if got_clean_body % 150 == 0:
                            print(f"  clean_full_body: {got_clean_body}/{target_clean_body} (scanned={scanned})", flush=True)

        # 2. Check face-organ balanced pairs
        if need_face and grp not in used_face_groups:
            fm, lm = _detect_face_with_landmarks(rgb, (h, w))
            if fm is not None and lm is not None:
                applicable, _, _ = _applicable_edits(fm, lm, None, None, (h, w))
                if not applicable:
                    continue
                used_face_groups.add(grp)
                face_sources_used += 1
                tag = f"v5f_{face_sources_used:04d}"

                # Clean portrait twin (matched & double-JPEG)
                if got_face["clean_portrait"] < target_face["clean_portrait"]:
                    mode = "double" if (got_face["clean_portrait"] % 3 == 0) else "single"
                    cb, q, _ = make_clean_variant(bgr, mode, rng)
                    csha = sha256_bytes(cb)
                    if csha not in excl_sha:
                        got_face["clean_portrait"] += 1
                        pid = f"{tag}_clean"
                        ip = HUMAN_IMG_DIR / f"{pid}.jpg"
                        mp = HUMAN_MASK_DIR / f"{pid}.png"
                        ip.write_bytes(cb)
                        Image.fromarray(np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8), mode="L").save(mp)
                        dec = decode_bgr(cb)
                        dh, dw = dec.shape[:2] if dec is not None else (h, w)
                        human_rows.append(
                            {
                                "pair_id": pid,
                                "img_path": ip.relative_to(REPO_ROOT).as_posix(),
                                "mask_path": mp.relative_to(REPO_ROOT).as_posix(),
                                "is_edited": 0,
                                "edit_type": "",
                                "source_group": f"v5h:{grp}",
                                "split": "train",
                                "jpeg_quality": int(q),
                                "width": int(dw),
                                "height": int(dh),
                                "sha256": csha,
                            }
                        )

                # Generate each needed applicable organ edit
                for org in ("eyes", "nose", "lips", "skin"):
                    if org not in applicable or got_face[org] >= target_face[org]:
                        continue
                    try:
                        if org == "eyes":
                            ebgr, mask_f = _edit_eyes(bgr, fm, lm, rng)
                        elif org == "nose":
                            ebgr, mask_f = _edit_nose(bgr, fm, lm, rng)
                        elif org == "lips":
                            ebgr, mask_f = _edit_lips(bgr, fm, lm, rng)
                        else:
                            ebgr, mask_f = _edit_skin(bgr, fm, rng)
                    except Exception:
                        continue
                    mask96 = mask_to_96_binary(mask_f, min_pixels=8)
                    if int(np.count_nonzero(mask96)) < 6:
                        continue
                    q = MATCHED_QUALS[got_face[org] % len(MATCHED_QUALS)]
                    eb = encode_rgb_jpeg(ebgr, q)
                    esha = sha256_bytes(eb)
                    if esha in excl_sha:
                        continue
                    got_face[org] += 1
                    pid = f"{tag}_{org}"
                    ip = HUMAN_IMG_DIR / f"{pid}.jpg"
                    mp = HUMAN_MASK_DIR / f"{pid}.png"
                    ip.write_bytes(eb)
                    Image.fromarray(mask96, mode="L").save(mp)
                    human_rows.append(
                        {
                            "pair_id": pid,
                            "img_path": ip.relative_to(REPO_ROOT).as_posix(),
                            "mask_path": mp.relative_to(REPO_ROOT).as_posix(),
                            "is_edited": 1,
                            "edit_type": org,
                            "source_group": f"v5h:{grp}",
                            "split": "train",
                            "jpeg_quality": int(q),
                            "width": int(w),
                            "height": int(h),
                            "sha256": esha,
                        }
                    )

                if face_sources_used % 100 == 0:
                    print(f"  face_sources={face_sources_used} got_face={got_face} (scanned={scanned})", flush=True)

    human_csv = OUT_DIR / "human_balanced_manifest.csv"
    with human_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(human_rows[0].keys()))
        w.writeheader()
        w.writerows(human_rows)

    # Final strict leakage verification
    all_shas = (
        {r["sha256"] for r in clean_rows}
        | {r["sha256"] for r in splice_rows}
        | {r["sha256"] for r in human_rows}
    )
    assert (all_shas & excl_sha) == set(), "SHA leakage detected in V5 training pack!"
    all_base_groups = (
        {r["base_group"] for r in clean_rows}
        | {r["base_group"] for r in splice_rows}
    )
    assert (all_base_groups & excl_groups) == set(), "Group leakage detected in V5 training pack!"

    print(
        f"\n[V5 TRAINING PACK READY] elapsed={time.time()-t0:.1f}s\n"
        f"  clean_hard_neg: {len(clean_rows)} {dict(Counter(r['edit_type'] for r in clean_rows))}\n"
        f"  fg_splice:      {len(splice_rows)} {dict(Counter(r['edit_type'] for r in splice_rows))}\n"
        f"  human_balanced: {len(human_rows)} | face={got_face} | clean_full_body={got_clean_body}\n"
        f"  leakage:        0 sha / 0 group overlap with all held-out benchmarks & IMD2020 test!"
    )


if __name__ == "__main__":
    main()
