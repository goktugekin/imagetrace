"""Independent 10-category zero-leakage benchmark for ImageTrace Final (5-engine pipeline).

Evaluates the exact live ImageTrace-Final/ImageTrace pipeline:
  - Uzman 1: Random Forest/ET/HGB ensemble (models/rf_model.joblib)
  - Uzman 2: ConvNeXt-Tiny 3-class AI/deepfake detector (models/ai_expert.pt)
  - Uzman 3: ResNet34-FPN+SRM human region localizer (models/region_expert.pt)
  - Göktuğ JPEG Plus: copy-move engine (motor/imagetrace_plus.py)
  - Göktuğ Yerel: nesne silme / bulanıklaştırma / bölgesel renk / montaj (yerel/analiz.py)
  - Policy: src/decision_pipeline.resolve()

Categories (exact N = 200, 20 per category, zero train/demo overlap):
  01_temiz_orijinal            (expected=clean)       10 unseen COCO + 10 unseen CASIA Au
  02_temiz_yeniden_kayit       (expected=clean)       10 casia2_stress_resaved + 10 re-saved unseen COCO
  03_yapay_zeka_uretimi        (expected=ai)          10 unseen SDXL/LatDiff + 5 StyleGAN3/Gansformer + 5 StyleGAN2/VQD
  04_kopyala_yapistir          (expected=manipulated) 10 external_eval_v1/v2 + 10 dataset_10k_v4 test copy_move
  05_montaj_splice             (expected=manipulated) 10 external_eval_v1/v2 + 10 dataset_10k_v4 test splice
  06_nesne_silme_inpainting    (expected=manipulated) 10 TELEA + 10 Navier-Stokes on disjoint unseen real photos
  07_bulaniklastirma_blur      (expected=manipulated) 20 local feathered Gaussian blur on disjoint unseen real photos
  08_bolgesel_renk_degisikligi (expected=manipulated) 20 local feathered HSV color shift on disjoint unseen real photos
  09_yuz_rotusu                (expected=manipulated) 20 paired_human_v4 test (5 eyes, 5 nose, 5 lips, 5 skin)
  10_bel_ve_arkaplan           (expected=manipulated) 20 paired_human_v4 test (10 waist, 10 background)
"""

from __future__ import annotations

import csv
import gc
import hashlib
import io
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

SEED = 2026
MATCHED_QUALS = (78, 84, 90, 95)
CLEAN_RESAVE_QUALS = (75, 82, 90, 95)
MIN_SIDE = 128

WS_ROOT = Path(r"c:\Users\Emir Furkan\OneDrive\Desktop\python.py\imagetrace")
FINAL_ROOT = Path(r"c:\Users\Emir Furkan\OneDrive\Desktop\python.py\ImageTrace-Final\ImageTrace")
PYTHON_EXE = WS_ROOT / ".venv" / "Scripts" / "python.exe"

DATA_DIR = WS_ROOT / "data"
BENCH_DIR = DATA_DIR / "independent_benchmark_v4"
REPORT_PATH = WS_ROOT / "reports" / "independent_benchmark_final_v4.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
STRESS_STEM_RE = re.compile(r"(Au_[a-z]{3}_\d+)", re.IGNORECASE)

CATEGORIES = (
    ("01_temiz_orijinal", "clean"),
    ("02_temiz_yeniden_kayit", "clean"),
    ("03_yapay_zeka_uretimi", "ai"),
    ("04_kopyala_yapistir", "manipulated"),
    ("05_montaj_splice", "manipulated"),
    ("06_nesne_silme_inpainting", "manipulated"),
    ("07_bulaniklastirma_blur", "manipulated"),
    ("08_bolgesel_renk_degisikligi", "manipulated"),
    ("09_yuz_rotusu", "manipulated"),
    ("10_bel_ve_arkaplan", "manipulated"),
)

YEREL_TYPES = ("Nesne silme", "Bulanıklaştırma veya yumuşatma", "Bölgesel renk değişikliği", "Montaj")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_rgb_jpeg(bgr: np.ndarray, quality: int) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(
        buf, format="JPEG", quality=int(quality), subsampling=2, optimize=False
    )
    return buf.getvalue()


def decode_bgr(raw_bytes: bytes) -> np.ndarray | None:
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None or img.size == 0 or img.ndim != 3:
        return None
    h, w = img.shape[:2]
    if min(w, h) < MIN_SIDE:
        return None
    return img


def collect_exclusions() -> tuple[set[str], set[str], set[str]]:
    """Collect ALL training SHA256s, training source_groups, and demo sample SHA256s."""
    train_sha: set[str] = set()
    train_groups: set[str] = set()
    used_v4_origins: set[str] = set()

    # 1) dataset_10k_v4
    m10k_path = DATA_DIR / "dataset_10k_v4" / "manifest.csv"
    df10k = pd.read_csv(m10k_path)
    used_v4_origins.update(df10k["source_origin"].astype(str).tolist())
    tr10k = df10k[df10k["split"] == "train"]
    train_sha.update(tr10k["sha256"].astype(str).tolist())
    train_groups.update(tr10k["source_group"].astype(str).tolist())

    # 2) paired_human_v4
    mpaired_path = DATA_DIR / "paired_human_v4" / "paired_manifest.csv"
    dfpaired = pd.read_csv(mpaired_path)
    trp = dfpaired[dfpaired["split"] == "train"]
    train_groups.update(trp["source_group"].astype(str).tolist())
    for rel in trp["img_path"].tolist():
        p = WS_ROOT / rel
        if p.is_file():
            train_sha.add(sha256_bytes(p.read_bytes()))

    # 3) legacy data/manifest.csv train split
    mleg_path = DATA_DIR / "manifest.csv"
    if mleg_path.is_file():
        dfleg = pd.read_csv(mleg_path)
        trleg = dfleg[dfleg["split"] == "train"]
        train_groups.update(trleg["source_group"].astype(str).tolist())
        for rel in trleg["path"].tolist():
            p = WS_ROOT / rel
            if p.is_file():
                train_sha.add(sha256_bytes(p.read_bytes()))

    # 4) Göktuğ's 12 demo samples in ImageTrace-Final
    demo_dir = FINAL_ROOT / "demo_samples"
    if demo_dir.is_dir():
        for p in demo_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                train_sha.add(sha256_bytes(p.read_bytes()))

    print(
        f"[Exclusions] train+demo_sha={len(train_sha)}, "
        f"train_groups={len(train_groups)}, used_v4_origins={len(used_v4_origins)}"
    )
    return train_sha, train_groups, used_v4_origins


def _organic_mask(h: int, w: int, rng: random.Random, area_lo: float, area_hi: float) -> np.ndarray:
    """Create a smooth organic blob mask covering [area_lo, area_hi] of image area."""
    mask = np.zeros((h, w), dtype=np.uint8)
    target_frac = rng.uniform(area_lo, area_hi)
    # Approximate radius for an ellipse with aspect ratio [0.65, 1.55]
    aspect = rng.uniform(0.65, 1.55)
    area = target_frac * h * w
    rx = max(14, int(round((area * aspect / np.pi) ** 0.5)))
    ry = max(14, int(round((area / (aspect * np.pi)) ** 0.5)))
    rx = min(rx, max(16, int(w * 0.34)))
    ry = min(ry, max(16, int(h * 0.34)))
    cx = rng.randint(int(rx * 0.85), max(int(rx * 0.85), w - int(rx * 0.85)))
    cy = rng.randint(int(ry * 0.85), max(int(ry * 0.85), h - int(ry * 0.85)))
    angle = rng.uniform(0, 180)
    cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 255, -1)
    # Add a small overlapping bump to make it organic rather than pure geometric ellipse
    dx = rng.randint(-rx // 2, rx // 2)
    dy = rng.randint(-ry // 2, ry // 2)
    cx2 = int(np.clip(cx + dx, 12, w - 12))
    cy2 = int(np.clip(cy + dy, 12, h - 12))
    cv2.ellipse(mask, (cx2, cy2), (max(10, int(rx * 0.6)), max(10, int(ry * 0.6))), rng.uniform(0, 180), 0, 360, 255, -1)
    return mask


def _apply_inpaint(bgr: np.ndarray, rng: random.Random, method_name: str) -> tuple[np.ndarray, np.ndarray]:
    h, w = bgr.shape[:2]
    mask = _organic_mask(h, w, rng, 0.06, 0.14)
    flag = cv2.INPAINT_TELEA if method_name == "telea" else cv2.INPAINT_NS
    radius = rng.randint(4, 7)
    out = cv2.inpaint(bgr, mask, radius, flag)
    return out, mask


def _apply_blur(bgr: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    h, w = bgr.shape[:2]
    mask = _organic_mask(h, w, rng, 0.08, 0.18)
    sigma = rng.uniform(3.5, 6.5)
    k = max(5, int(round(sigma * 4)) | 1)
    blurred = cv2.GaussianBlur(bgr, (k, k), sigmaX=sigma, sigmaY=sigma)
    feather = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (15, 15), 4.0)[..., None]
    out = np.clip(blurred.astype(np.float32) * feather + bgr.astype(np.float32) * (1.0 - feather), 0, 255).astype(np.uint8)
    return out, mask


def _apply_color_shift(bgr: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    h, w = bgr.shape[:2]
    mask = _organic_mask(h, w, rng, 0.08, 0.20)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    dh = rng.choice([-1, 1]) * rng.uniform(25.0, 55.0)
    sat_mul = rng.uniform(1.30, 1.65)
    dv = rng.choice([-1, 1]) * rng.uniform(14.0, 30.0)
    hsv_mod = hsv.copy()
    hsv_mod[..., 0] = (hsv_mod[..., 0] + dh) % 180.0
    hsv_mod[..., 1] = np.clip(hsv_mod[..., 1] * sat_mul, 0, 255)
    hsv_mod[..., 2] = np.clip(hsv_mod[..., 2] + dv, 0, 255)
    colored = cv2.cvtColor(hsv_mod.astype(np.uint8), cv2.COLOR_HSV2BGR)
    feather = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (15, 15), 4.0)[..., None]
    out = np.clip(colored.astype(np.float32) * feather + bgr.astype(np.float32) * (1.0 - feather), 0, 255).astype(np.uint8)
    return out, mask


def build_benchmark(rng: random.Random) -> list[dict[str, Any]]:
    if BENCH_DIR.exists():
        shutil.rmtree(BENCH_DIR)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    train_sha, train_groups, used_v4_origins = collect_exclusions()
    seen_sha: set[str] = set(train_sha)
    records: list[dict[str, Any]] = []
    qual_cursor = 0

    def _next_q(quals: tuple[int, ...] = MATCHED_QUALS) -> int:
        nonlocal qual_cursor
        q = quals[qual_cursor % len(quals)]
        qual_cursor += 1
        return q

    def _save_item(
        cat: str,
        expected: str,
        subtype: str,
        raw_bytes: bytes,
        origin: str,
        source_group: str,
        jpeg_q: str,
    ) -> bool:
        sha = sha256_bytes(raw_bytes)
        if sha in seen_sha or source_group in train_groups:
            return False
        bgr = decode_bgr(raw_bytes)
        if bgr is None:
            return False
        h, w = bgr.shape[:2]
        seen_sha.add(sha)
        idx = sum(1 for r in records if r["category"] == cat) + 1
        out_path = BENCH_DIR / cat / f"{idx:02d}_{subtype}.jpg"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw_bytes)
        records.append(
            {
                "id": f"{cat}_{idx:02d}",
                "category": cat,
                "expected": expected,
                "subtype": subtype,
                "path": str(out_path),
                "origin": origin,
                "source_group": source_group,
                "sha256": sha,
                "jpeg_quality": jpeg_q,
                "width": int(w),
                "height": int(h),
            }
        )
        return True

    # Load unused real COCO base photos from cached HFCF_small_130.parquet
    print("[Pool] Reading unseen COCO real photos from HFCF_small_130.parquet ...")
    shard130 = DATA_DIR / "hf_shards" / "HFCF_small_130.parquet"
    t = pq.read_table(shard130, columns=["image_name", "image_data", "label", "nsfw_flag"])
    df_coco = t.to_pandas()
    del t
    df_coco = df_coco[(df_coco["label"] == 0) & (~df_coco["nsfw_flag"].fillna(True).astype(bool))]
    coco_idx = df_coco.index.tolist()
    rng.shuffle(coco_idx)

    unseen_coco: list[tuple[bytes, str, str]] = []
    for idx in coco_idx:
        if len(unseen_coco) >= 120:
            break
        row = df_coco.loc[idx]
        img_name = str(row["image_name"])
        origin = f"HFCF_small_130.parquet::{img_name}"
        if origin in used_v4_origins:
            continue
        raw = row["image_data"]
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            continue
        raw_b = bytes(raw)
        if not raw_b.startswith(b"\xff\xd8\xff"):
            continue
        sha = sha256_bytes(raw_b)
        grp = f"bench_coco:{Path(img_name).stem.lower()}"
        if sha in seen_sha or grp in train_groups:
            continue
        bgr = decode_bgr(raw_b)
        if bgr is None or min(bgr.shape[:2]) < 240:
            continue
        unseen_coco.append((raw_b, origin, grp))
    del df_coco
    gc.collect()
    print(f"[Pool] Collected {len(unseen_coco)} completely unseen COCO real photos")
    assert len(unseen_coco) >= 90, f"Not enough unseen COCO photos: {len(unseen_coco)}"

    # Load unused CASIA Au photos (not in any train_groups / train_sha)
    au_dir = DATA_DIR / "casia2" / "CASIA2.0_revised" / "Au"
    au_candidates = sorted(p for p in au_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
    rng.shuffle(au_candidates)
    stress_stems: set[str] = set()
    for p in (DATA_DIR / "casia2_stress_resaved").glob("*.jpg"):
        m = STRESS_STEM_RE.search(p.stem)
        if m:
            stress_stems.add(m.group(1).lower())
    unseen_casia_au: list[Path] = []
    for p in au_candidates:
        if len(unseen_casia_au) >= 30:
            break
        stem_low = p.stem.lower()
        if stem_low in stress_stems:
            continue
        parts = stem_low.split("_")
        grp_tag = f"casia:{parts[1]}_{parts[2]}" if len(parts) == 3 else f"casia:{stem_low}"
        if grp_tag in train_groups or f"{parts[1]}_{parts[2]}" in train_groups:
            continue
        raw_b = p.read_bytes()
        if sha256_bytes(raw_b) in seen_sha:
            continue
        bgr = decode_bgr(raw_b)
        if bgr is None:
            continue
        unseen_casia_au.append(p)
    print(f"[Pool] Collected {len(unseen_casia_au)} completely unseen CASIA Au photos")
    assert len(unseen_casia_au) >= 10, f"Not enough unseen CASIA Au photos: {len(unseen_casia_au)}"

    coco_pos = 0

    def _take_coco(n: int) -> list[tuple[bytes, str, str]]:
        nonlocal coco_pos
        out = unseen_coco[coco_pos : coco_pos + n]
        coco_pos += n
        assert len(out) == n
        return out

    # --- 01_temiz_orijinal (20: 10 unseen COCO + 10 unseen CASIA Au) ---
    for raw_b, origin, grp in _take_coco(10):
        assert _save_item("01_temiz_orijinal", "clean", "coco_orig", raw_b, origin, grp, "native")
    for p in unseen_casia_au[:10]:
        parts = p.stem.lower().split("_")
        grp = f"casia:{parts[1]}_{parts[2]}" if len(parts) == 3 else f"casia:{p.stem.lower()}"
        assert _save_item("01_temiz_orijinal", "clean", "casia_orig", p.read_bytes(), p.name, grp, "native")

    # --- 02_temiz_yeniden_kayit (20: 10 casia2_stress_resaved + 10 re-saved unseen COCO) ---
    stress_files = sorted((DATA_DIR / "casia2_stress_resaved").glob("*.jpg"))
    rng.shuffle(stress_files)
    s_added = 0
    for p in stress_files:
        if s_added >= 10:
            break
        m = STRESS_STEM_RE.search(p.stem)
        grp = f"stress:{m.group(1).lower()}" if m else f"stress:{p.stem.lower()}"
        if _save_item("02_temiz_yeniden_kayit", "clean", "stress_casia_resave", p.read_bytes(), p.name, grp, "resaved"):
            s_added += 1
    assert s_added == 10
    for raw_b, origin, grp in _take_coco(10):
        q = _next_q(CLEAN_RESAVE_QUALS)
        bgr = decode_bgr(raw_b)
        resaved = encode_rgb_jpeg(bgr, q)
        assert _save_item("02_temiz_yeniden_kayit", "clean", f"coco_resave_q{q}", resaved, origin, grp, str(q))

    # --- 03_yapay_zeka_uretimi (20: 10 SDXL/LatDiff + 5 StyleGAN3/Gansformer + 5 StyleGAN2/VQD from v4 test) ---
    df10k = pd.read_csv(DATA_DIR / "dataset_10k_v4" / "manifest.csv")
    te10k = df10k[df10k["split"] == "test"]
    for sub, quota, short_tag in (
        ("latent_diffusion_sdxl", 10, "sdxl"),
        ("stylegan3_gansformer", 5, "sg3_gan"),
        ("stylegan2_vqdiffusion", 5, "sg2_vqd"),
    ):
        pool = te10k[te10k["subcategory"] == sub].sample(frac=1.0, random_state=SEED)
        got = 0
        for _, row in pool.iterrows():
            if got >= quota:
                break
            p = DATA_DIR / "dataset_10k_v4" / row["rel_path"]
            sub_m = str(row["generator_model"]).split("/")[-1][:12]
            if _save_item("03_yapay_zeka_uretimi", "ai", f"{short_tag}_{sub_m}", p.read_bytes(), str(row["source_origin"]), str(row["source_group"]), str(row["jpeg_quality"])):
                got += 1
        assert got == quota, f"AI {sub}: {got}/{quota}"

    # --- 04_kopyala_yapistir (20: 10 external_eval_v1/v2 copy_move + 10 v4 test copy_move) ---
    ext_cm = sorted(list((DATA_DIR / "external_eval_v1" / "copy_move").glob("*.jpg")) + list((DATA_DIR / "external_eval_v2" / "copy_move").glob("*.jpg")))
    rng.shuffle(ext_cm)
    got = 0
    for p in ext_cm:
        if got >= 10:
            break
        if _save_item("04_kopyala_yapistir", "manipulated", "ext_copy_move", p.read_bytes(), f"{p.parent.parent.name}/{p.name}", f"ext_cm:{p.parent.parent.name}_{p.stem}", "native"):
            got += 1
    assert got == 10
    v4_cm = te10k[te10k["subcategory"] == "kopyala_yapistir"].sample(frac=1.0, random_state=SEED + 1)
    got = 0
    for _, row in v4_cm.iterrows():
        if got >= 10:
            break
        p = DATA_DIR / "dataset_10k_v4" / row["rel_path"]
        if _save_item("04_kopyala_yapistir", "manipulated", "casia_copy_move", p.read_bytes(), str(row["source_origin"]), str(row["source_group"]), str(row["jpeg_quality"])):
            got += 1
    assert got == 10

    # --- 05_montaj_splice (20: 10 external_eval_v1/v2 splice + 10 v4 test splice) ---
    ext_sp = sorted(list((DATA_DIR / "external_eval_v1" / "splice").glob("*.jpg")) + list((DATA_DIR / "external_eval_v2" / "splice").glob("*.jpg")))
    rng.shuffle(ext_sp)
    got = 0
    for p in ext_sp:
        if got >= 10:
            break
        if _save_item("05_montaj_splice", "manipulated", "ext_splice", p.read_bytes(), f"{p.parent.parent.name}/{p.name}", f"ext_sp:{p.parent.parent.name}_{p.stem}", "native"):
            got += 1
    assert got == 10
    v4_sp = te10k[te10k["subcategory"] == "ekleme_splice"].sample(frac=1.0, random_state=SEED + 2)
    got = 0
    for _, row in v4_sp.iterrows():
        if got >= 10:
            break
        p = DATA_DIR / "dataset_10k_v4" / row["rel_path"]
        if _save_item("05_montaj_splice", "manipulated", "casia_splice", p.read_bytes(), str(row["source_origin"]), str(row["source_group"]), str(row["jpeg_quality"])):
            got += 1
    assert got == 10

    # --- 06_nesne_silme_inpainting (20: 10 TELEA + 10 NS on disjoint unseen COCO) ---
    for i, (raw_b, origin, grp) in enumerate(_take_coco(20)):
        method = "telea" if i < 10 else "ns"
        bgr = decode_bgr(raw_b)
        edited, _ = _apply_inpaint(bgr, rng, method)
        q = _next_q()
        assert _save_item("06_nesne_silme_inpainting", "manipulated", f"inpaint_{method}", encode_rgb_jpeg(edited, q), origin, grp, str(q))

    # --- 07_bulaniklastirma_blur (20: local feathered Gaussian blur on disjoint unseen COCO) ---
    for raw_b, origin, grp in _take_coco(20):
        bgr = decode_bgr(raw_b)
        edited, _ = _apply_blur(bgr, rng)
        q = _next_q()
        assert _save_item("07_bulaniklastirma_blur", "manipulated", "local_blur", encode_rgb_jpeg(edited, q), origin, grp, str(q))

    # --- 08_bolgesel_renk_degisikligi (20: local feathered HSV color shift on disjoint unseen COCO) ---
    for raw_b, origin, grp in _take_coco(20):
        bgr = decode_bgr(raw_b)
        edited, _ = _apply_color_shift(bgr, rng)
        q = _next_q()
        assert _save_item("08_bolgesel_renk_degisikligi", "manipulated", "local_color", encode_rgb_jpeg(edited, q), origin, grp, str(q))

    # --- 09_yuz_rotusu (20: 5 eyes + 5 nose + 5 lips + 5 skin from paired_human_v4 test) ---
    dfpaired = pd.read_csv(DATA_DIR / "paired_human_v4" / "paired_manifest.csv")
    tep = dfpaired[dfpaired["split"] == "test"]
    for etype, quota in (("eyes", 5), ("nose", 5), ("lips", 5), ("skin", 5)):
        pool = tep[tep["edit_type"] == etype].sample(frac=1.0, random_state=SEED + 10)
        got = 0
        for _, row in pool.iterrows():
            if got >= quota:
                break
            p = WS_ROOT / row["img_path"]
            if _save_item("09_yuz_rotusu", "manipulated", etype, p.read_bytes(), str(row["img_path"]), str(row["source_group"]), str(row["jpeg_quality"])):
                got += 1
        assert got == quota, f"Face {etype}: {got}/{quota}"

    # --- 10_bel_ve_arkaplan (20: 10 waist + 10 background from paired_human_v4 test) ---
    for etype, quota in (("waist", 10), ("background", 10)):
        pool = tep[tep["edit_type"] == etype].sample(frac=1.0, random_state=SEED + 20)
        got = 0
        for _, row in pool.iterrows():
            if got >= quota:
                break
            p = WS_ROOT / row["img_path"]
            if _save_item("10_bel_ve_arkaplan", "manipulated", etype, p.read_bytes(), str(row["img_path"]), str(row["source_group"]), str(row["jpeg_quality"])):
                got += 1
        assert got == quota, f"Body {etype}: {got}/{quota}"

    assert len(records) == 200, f"Expected 200, got {len(records)}"
    assert len({r["sha256"] for r in records}) == 200
    assert ({r["sha256"] for r in records} & train_sha) == set(), "SHA leakage detected!"
    assert ({r["source_group"] for r in records} & train_groups) == set(), "Group leakage detected!"

    manifest_path = BENCH_DIR / "benchmark_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    print(f"[Benchmark Built] Exact 200 zero-leakage images saved -> {manifest_path}")
    return records


def _extract_feat_worker(args: tuple[str, str]) -> tuple[str, dict[str, float]]:
    item_id, img_path = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if str(FINAL_ROOT) not in sys.path:
        sys.path.insert(0, str(FINAL_ROOT))
    import cv2 as _cv2
    _cv2.setNumThreads(1)
    from src.vision_bridge import extract_features
    return item_id, extract_features(Path(img_path))


def _jpeg_plus_worker(args: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    item_id, img_path = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["IMAGETRACE_PYTHON"] = str(PYTHON_EXE)
    if str(FINAL_ROOT) not in sys.path:
        sys.path.insert(0, str(FINAL_ROOT))
    os.chdir(FINAL_ROOT)
    from motor.imagetrace_plus import analyze_bytes
    raw = Path(img_path).read_bytes()
    res = analyze_bytes(raw)
    return item_id, dict(res["decision"])


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED)
    records = build_benchmark(rng)

    os.environ["IMAGETRACE_PYTHON"] = str(PYTHON_EXE)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    if str(FINAL_ROOT) not in sys.path:
        sys.path.insert(0, str(FINAL_ROOT))
    os.chdir(FINAL_ROOT)

    # Stage A: Classic V3 features (parallel CPU)
    t_a = time.time()
    print("\n[Stage A] Extracting V3 features (workers=12) ...")
    feats_by_id: dict[str, dict[str, float]] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_extract_feat_worker, (r["id"], r["path"])) for r in records]
        done = 0
        for f in as_completed(futs):
            iid, fv = f.result()
            feats_by_id[iid] = fv
            done += 1
            if done % 50 == 0:
                print(f"  features: {done}/200", flush=True)
    print(f"[Stage A DONE] {len(feats_by_id)}/200 in {time.time() - t_a:.1f}s")

    # Stage B: Live Göktuğ JPEG Plus (parallel CPU)
    t_b = time.time()
    print("\n[Stage B] Running live JPEG Plus copy-move engine (workers=8) ...")
    plus_by_id: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_jpeg_plus_worker, (r["id"], r["path"])) for r in records]
        done = 0
        for f in as_completed(futs):
            iid, dec = f.result()
            plus_by_id[iid] = dec
            done += 1
            if done % 25 == 0:
                print(f"  jpeg_plus: {done}/200 ({time.time() - t_b:.1f}s)", flush=True)
    print(f"[Stage B DONE] {len(plus_by_id)}/200 in {time.time() - t_b:.1f}s")

    # Stage C: Uzman 1 RF + Uzman 2 ConvNeXt AI (CUDA) + Uzman 3 Region (CUDA)
    t_c = time.time()
    print("\n[Stage C] Running Uzman 1/2/3 + Yerel + Final decision_pipeline.resolve ...")
    from src.train_rf import load_model_bundle, predict_with_bundle
    from src.ai_detector import load_ai_expert, predict_ai_expert
    from src.region_expert import load_region_expert, predict_region_expert
    from src.forensic_explainer import analyze_image_for_user
    from src.vision_bridge import generate_visuals
    from src import decision_pipeline as policy

    policy.require_files()
    rf_bundle = load_model_bundle(FINAL_ROOT / "models" / "rf_model.joblib")
    rf_thr = float(rf_bundle["decision_threshold"])
    ai_bundle = load_ai_expert(FINAL_ROOT / "models" / "ai_expert.pt")
    reg_bundle = load_region_expert(FINAL_ROOT / "models" / "region_expert.pt")
    assert ai_bundle is not None and reg_bundle is not None

    results: list[dict[str, Any]] = []
    errors = 0
    for i, r in enumerate(records, start=1):
        iid = r["id"]
        img_path = Path(r["path"])
        try:
            feats = feats_by_id[iid]
            plus_dec = plus_by_id[iid]
            visuals = generate_visuals(img_path)
            rgb = visuals["original"]

            rf_lbl, rf_prob = predict_with_bundle(rf_bundle, feats)
            ai_res = predict_ai_expert(rgb, ai_bundle, is_bgr=False)
            reg_res = predict_region_expert(rgb, reg_bundle)

            user_report = analyze_image_for_user(
                img_path,
                feats,
                rf_prob,
                rf_lbl,
                decision_threshold=rf_thr,
                ai_result=ai_res,
                region_result=reg_res,
                jpeg_plus_alert=bool(plus_dec.get("alert")),
                human_only_region=True,
            )
            base_joint, final_joint, local, final_report = policy.resolve(
                user_report, rgb, rf_lbl, rf_prob, rf_thr, plus_dec, ai_res, reg_res
            )
            verdict, note = final_joint
            layers = sorted(int(k) for k in (local.get("layers") or {}).keys())
            layer_names = [YEREL_TYPES[k] for k in layers]
            human = final_report.scene_type in {"portrait", "full_body"}
            results.append(
                {
                    **r,
                    "verdict": verdict,
                    "note": note,
                    "base_verdict": base_joint[0],
                    "scene_type": final_report.scene_type,
                    "rf_label": int(rf_lbl),
                    "rf_prob": round(float(rf_prob), 4),
                    "ai_prob": round(float(ai_res["p_ai"]), 4),
                    "ai_hit": bool(ai_res["p_ai"] >= ai_res["ai_threshold"]),
                    "region_prob": round(float(reg_res["edit_prob"]), 4),
                    "region_hit_human": bool(human and reg_res["edit_prob"] >= 0.58),
                    "plus_alert": bool(plus_dec.get("alert")),
                    "plus_fallback": bool(plus_dec.get("fallback")),
                    "yerel_layers": layer_names,
                    "yerel_hit": bool(layer_names),
                    "error": None,
                }
            )
        except Exception as exc:
            errors += 1
            results.append({**r, "verdict": "HATA", "error": f"{type(exc).__name__}: {exc}"})
            print(f"  [ERR] {iid}: {exc}", flush=True)
        if i % 40 == 0:
            print(f"  final pipeline: {i}/200 ({time.time() - t_c:.1f}s)", flush=True)
    print(f"[Stage C DONE] errors={errors} in {time.time() - t_c:.1f}s")

    # Compute metrics
    per_category: dict[str, Any] = {}
    for cat, expected in CATEGORIES:
        rows = [x for x in results if x["category"] == cat]
        n = len(rows)
        vc = Counter(x["verdict"] for x in rows)
        incomplete = vc.get("İnceleme gerekli", 0) + vc.get("HATA", 0)
        strict_alarm = vc.get("Şüpheli", 0) + vc.get("Yapay Zekâ Üretimi", 0)
        broad_alarm = strict_alarm + vc.get("İncelenmesi Önerilir", 0)
        ai_exact = vc.get("Yapay Zekâ Üretimi", 0)
        clean_exact = vc.get("Alarm yok", 0)

        if expected == "clean":
            strict_acc = (n - strict_alarm - incomplete) / n
            exact_acc = clean_exact / n
        elif expected == "ai":
            strict_acc = strict_alarm / n
            exact_acc = ai_exact / n
        else:
            strict_acc = strict_alarm / n
            exact_acc = strict_alarm / n

        broad_acc = ((n - strict_alarm - incomplete) / n) if expected == "clean" else (broad_alarm / n)
        per_category[cat] = {
            "expected": expected,
            "n": n,
            "verdicts": dict(vc),
            "exact_acc_pct": round(exact_acc * 100, 1),
            "strict_acc_pct": round(strict_acc * 100, 1),
            "broad_acc_pct": round(broad_acc * 100, 1),
            "engine_hits": {
                "rf": sum(1 for x in rows if x.get("rf_label") == 1),
                "ai": sum(1 for x in rows if x.get("ai_hit")),
                "region_human": sum(1 for x in rows if x.get("region_hit_human")),
                "jpeg_plus": sum(1 for x in rows if x.get("plus_alert")),
                "yerel": sum(1 for x in rows if x.get("yerel_hit")),
            },
        }

    # Subtype breakdown for face/body/inpaint/ai
    subtype_stats: dict[str, Any] = {}
    for sub_cat in ("03_yapay_zeka_uretimi", "06_nesne_silme_inpainting", "09_yuz_rotusu", "10_bel_ve_arkaplan"):
        rows = [x for x in results if x["category"] == sub_cat]
        by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for x in rows:
            # Group AI subtypes by prefix (sdxl / sg3_gan / sg2_vqd)
            key = x["subtype"].split("_")[0] if sub_cat == "03_yapay_zeka_uretimi" else x["subtype"]
            by_sub[key].append(x)
        subtype_stats[sub_cat] = {
            k: {
                "n": len(v),
                "verdicts": dict(Counter(z["verdict"] for z in v)),
                "strict_pct": round(sum(1 for z in v if z["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi"}) / len(v) * 100, 1),
                "broad_pct": round(sum(1 for z in v if z["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi", "İncelenmesi Önerilir"}) / len(v) * 100, 1),
            }
            for k, v in sorted(by_sub.items())
        }

    # Overall binary metrics (clean vs any fake/manipulated)
    clean_rows = [x for x in results if x["expected"] == "clean"]
    fake_rows = [x for x in results if x["expected"] != "clean"]
    ai_rows = [x for x in results if x["expected"] == "ai"]

    tn_strict = sum(1 for x in clean_rows if x["verdict"] in {"Alarm yok", "İncelenmesi Önerilir"})
    tn_exact = sum(1 for x in clean_rows if x["verdict"] == "Alarm yok")
    fp_strict = sum(1 for x in clean_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi"})
    tp_strict = sum(1 for x in fake_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi"})
    fn_strict = len(fake_rows) - tp_strict
    tp_broad = sum(1 for x in fake_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi", "İncelenmesi Önerilir"})
    fp_broad = sum(1 for x in clean_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi", "İncelenmesi Önerilir"})
    tn_broad = len(clean_rows) - fp_broad

    prec_s = tp_strict / max(1, tp_strict + fp_strict)
    rec_s = tp_strict / len(fake_rows)
    f1_s = 2 * prec_s * rec_s / max(1e-9, prec_s + rec_s)

    summary = {
        "n_total": len(results),
        "n_clean": len(clean_rows),
        "n_fake_total": len(fake_rows),
        "errors": errors,
        "incomplete_count": sum(1 for x in results if x["verdict"] == "İnceleme gerekli"),
        "clean_exact_alarm_yok_pct": round(tn_exact / len(clean_rows) * 100, 1),
        "clean_strict_no_alarm_pct": round(tn_strict / len(clean_rows) * 100, 1),
        "clean_strict_fp_pct": round(fp_strict / len(clean_rows) * 100, 1),
        "fake_strict_recall_pct": round(rec_s * 100, 1),
        "fake_broad_recall_pct": round(tp_broad / len(fake_rows) * 100, 1),
        "ai_exact_pct": round(sum(1 for x in ai_rows if x["verdict"] == "Yapay Zekâ Üretimi") / len(ai_rows) * 100, 1),
        "overall_strict_acc_pct": round((tp_strict + tn_strict) / len(results) * 100, 1),
        "overall_strict_precision_pct": round(prec_s * 100, 1),
        "overall_strict_f1_pct": round(f1_s * 100, 1),
        "overall_broad_acc_pct": round((tp_broad + tn_broad) / len(results) * 100, 1),
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": SEED,
        "pipeline_root": str(FINAL_ROOT),
        "summary": summary,
        "per_category": per_category,
        "subtype_stats": subtype_stats,
        "items": results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ FINAL 10-CATEGORY BENCHMARK SUMMARY ================")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\nCategory                         | Exp   | Exact% | Strict% | Broad% | Verdicts | Hits (RF/AI/Reg/JP+/Yerel)")
    for cat, st_d in per_category.items():
        eh = st_d["engine_hits"]
        print(
            f"{cat:<32} | {st_d['expected']:<5} | {st_d['exact_acc_pct']:5.1f}% | {st_d['strict_acc_pct']:6.1f}% | "
            f"{st_d['broad_acc_pct']:5.1f}% | {st_d['verdicts']} | {eh['rf']}/{eh['ai']}/{eh['region_human']}/{eh['jpeg_plus']}/{eh['yerel']}"
        )
    print("\nSaved full report ->", REPORT_PATH)


if __name__ == "__main__":
    main()
