"""Build and package the exact 10,000-image ImageTrace v4 dataset into a ZIP archive.

Distribution (total = 10,000 unique valid RGB JPEGs, min side >= 128 px):
  - 01_gercek_3000 (label=0, 3,000 = 30.0%):
      - casia_orijinal/       (1,000: 450 Au_cha_* portraits + 550 balanced other categories)
      - casia_yeniden_kayit/  (300: disjoint unused CASIA Au, re-saved Q in {82, 88, 92, 95})
      - yuksek_kalite_cc0/    (400: native high-Q CC0 clean photos)
      - coco_kamera/          (1,300: SFW COCO real photos from CommunityForensics-Small shard 130)
  - 02_klasik_manipule_4900 (label=1, 4,900 = 49.0% total, 70.0% of fake):
      - ekleme_splice/        (target 1,750: CASIA Tp_D_* splice; native JPG first, then TIF)
      - kopyala_yapistir/     (target 3,150: CASIA Tp_S_* copy-move; native JPG first, then TIF)
  - 03_yapay_zeka_2100 (label=1, 2,100 = 21.0% total, 30.0% of fake):
      - latent_diffusion_sdxl/  (1,000: shard 65 LatDiff round-robin across model_name)
      - stylegan3_gansformer/   (600: shard 66 = 280 StyleGAN3 + 200 Gansformer + 120 Systematic)
      - stylegan2_vqdiffusion/  (500: shard 68 = 250 StyleGAN2 + 200 VQDiffusion + 50 ProjectedGAN)

Note: CASIA v2.0 naming convention (verified against src/dataset_prep.py):
  - Tp_D_* = Different-source (splice / ekleme)
  - Tp_S_* = Same-source (copy_move / kopyala-yapıştır)

Does NOT start any model training or modify models/app code.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import io
import math
import random
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset_prep import _UnionFind, _parse_casia_filename

SEED = 42
MIN_SIDE = 128
MATCHED_QUALS = (78, 84, 90, 95)
CLEAN_RESAVE_QUALS = (82, 88, 92, 95)

HF_BASE_URL = (
    "https://huggingface.co/datasets/OwensLab/CommunityForensics-Small/resolve/main/data/"
)
HF_DATASET_URL = "https://huggingface.co/datasets/OwensLab/CommunityForensics-Small"
CASIA_URL = "https://github.com/namtpham/casia2groundtruth"
PICSUM_URL = "https://picsum.photos"

DATA_DIR = REPO_ROOT / "data"
HF_SHARDS_DIR = DATA_DIR / "hf_shards"
OUT_DIR = DATA_DIR / "dataset_10k_v4"
EXPORTS_DIR = REPO_ROOT / "exports"
ZIP_PATH = EXPORTS_DIR / "imagetrace_10k_30real_70fake_v4.zip"

CASIA_AU_DIR = DATA_DIR / "casia2" / "CASIA2.0_revised" / "Au"
CASIA_TP_DIR = DATA_DIR / "casia2" / "CASIA2.0_revised" / "Tp"
HIGHQ_CC0_DIR = DATA_DIR / "native_highq_clean"
RAW_PILOT_DIR = DATA_DIR / "raw"

EXCLUDED_BENCH_DIRS = (
    DATA_DIR / "external_eval_v1",
    DATA_DIR / "external_eval_v2",
    DATA_DIR / "casia2_stress_resaved",
)

SHARDS_TO_FETCH = (
    "HFCF_small_130.parquet",
    "HFCF_small_68.parquet",
    "HFCF_small_65.parquet",
    "HFCF_small_66.parquet",
)

STRESS_STEM_RE = re.compile(r"(Au_[a-z]{3}_\d+)", re.IGNORECASE)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

MANIFEST_COLS = (
    "image_id",
    "rel_path",
    "label",
    "category",
    "subcategory",
    "source_dataset",
    "source_url",
    "source_origin",
    "generator_model",
    "jpeg_quality",
    "width",
    "height",
    "file_bytes",
    "sha256",
    "source_group",
    "split",
)

PARQUET_COLS = [
    "image_name",
    "format",
    "mode",
    "image_data",
    "model_name",
    "nsfw_flag",
    "real_source",
    "subset",
    "label",
    "architecture",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_valid_cv_jpeg(data: bytes) -> tuple[bool, int, int]:
    if not data or not data.startswith(b"\xff\xd8\xff"):
        return False, 0, 0
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None or img.size == 0 or img.ndim != 3:
        return False, 0, 0
    h, w = img.shape[:2]
    if min(w, h) < MIN_SIDE:
        return False, 0, 0
    return True, int(w), int(h)


def encode_rgb_jpeg(pil_img: Image.Image, quality: int) -> bytes:
    rgb = pil_img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=int(quality), subsampling=2, optimize=False)
    return buf.getvalue()


def decode_pil_bytes(raw_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        return im.copy()


def is_native_rgb_jpeg_bytes(raw_bytes: bytes) -> tuple[bool, int, int]:
    if not raw_bytes or not raw_bytes.startswith(b"\xff\xd8\xff"):
        return False, 0, 0
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            fmt = (im.format or "").upper()
            mode = im.mode
            w, h = im.size
        if fmt != "JPEG" or mode != "RGB" or min(w, h) < MIN_SIDE:
            return False, 0, 0
    except Exception:
        return False, 0, 0
    return is_valid_cv_jpeg(raw_bytes)


def collect_exclusions() -> tuple[set[str], set[str], set[str]]:
    """Return (excluded_sha256, excluded_casia_stems_lower, excluded_casia_tags)."""
    excluded_sha: set[str] = set()
    excluded_stems: set[str] = set()
    excluded_tags: set[str] = set()
    for bench_dir in EXCLUDED_BENCH_DIRS:
        if not bench_dir.is_dir():
            print(f"[WARN] Benchmark dir not found: {bench_dir}")
            continue
        for p in sorted(bench_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            raw = p.read_bytes()
            excluded_sha.add(sha256_bytes(raw))
            if bench_dir.name == "casia2_stress_resaved":
                m = STRESS_STEM_RE.search(p.stem)
                if m:
                    stem_low = m.group(1).lower()
                    excluded_stems.add(stem_low)
                    parts = stem_low.split("_")
                    if len(parts) == 3:
                        excluded_tags.add(f"{parts[1]}_{parts[2]}")
    print(
        f"[Exclusions] sha256={len(excluded_sha)}, "
        f"stress_stems={len(excluded_stems)}, stress_tags={len(excluded_tags)}"
    )
    return excluded_sha, excluded_stems, excluded_tags


def download_shard(filename: str) -> Path:
    HF_SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    target = HF_SHARDS_DIR / filename
    url = HF_BASE_URL + filename
    session = requests.Session()
    session.headers.update({"User-Agent": "ImageTrace-DatasetBuilder/1.0"})

    head = session.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    expected_size = int(head.headers.get("Content-Length", "0") or 0)

    if target.exists() and expected_size > 0 and target.stat().st_size == expected_size:
        print(f"[Shard OK] Cached: {filename} ({expected_size / 1e6:.1f} MB)")
        return target
    if target.exists() and expected_size == 0 and target.stat().st_size > 1_000_000:
        print(f"[Shard OK] Cached (unknown size): {filename} ({target.stat().st_size / 1e6:.1f} MB)")
        return target

    part = HF_SHARDS_DIR / f"{filename}.part"
    for attempt in range(1, 4):
        try:
            print(f"[Download] {filename} ({expected_size / 1e6:.1f} MB) attempt {attempt}/3 ...")
            t0 = time.time()
            downloaded = 0
            last_report = 0.0
            with session.get(url, stream=True, allow_redirects=True, timeout=120) as resp:
                resp.raise_for_status()
                with part.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        now = time.time()
                        if now - last_report >= 5.0:
                            pct = (100.0 * downloaded / expected_size) if expected_size else 0.0
                            print(
                                f"  ... {filename}: {downloaded / 1e6:.1f} / "
                                f"{expected_size / 1e6:.1f} MB ({pct:.1f}%)",
                                flush=True,
                            )
                            last_report = now
            if expected_size > 0 and downloaded != expected_size:
                raise IOError(f"Incomplete download: got {downloaded} != expected {expected_size}")
            if part.stat().st_size < 1_000_000:
                raise IOError(f"Downloaded file unexpectedly small: {part.stat().st_size}")
            part.replace(target)
            dt = max(0.1, time.time() - t0)
            print(
                f"[Download DONE] {filename}: {downloaded / 1e6:.1f} MB in {dt:.1f}s "
                f"({downloaded / 1e6 / dt:.1f} MB/s)",
                flush=True,
            )
            return target
        except Exception as exc:
            print(f"[Download WARN] {filename} attempt {attempt} failed: {exc}", flush=True)
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download {filename}")


class DatasetAssembler:
    def __init__(self, excluded_sha: set[str], seed: int = SEED) -> None:
        self.excluded_sha = excluded_sha
        self.seen_in_sha: set[str] = set(excluded_sha)
        self.seen_out_sha: set[str] = set(excluded_sha)
        self.rng = random.Random(seed)
        self.records: list[dict[str, Any]] = []
        self.qual_cursor: dict[str, int] = defaultdict(int)
        self.out_counters: dict[str, int] = defaultdict(int)

    def _next_quality(self, key: str, quals: tuple[int, ...]) -> int:
        idx = self.qual_cursor[key]
        self.qual_cursor[key] = idx + 1
        return quals[idx % len(quals)]

    def try_add_bytes(
        self,
        raw_bytes: bytes,
        *,
        rel_dir: str,
        filename_stem: str,
        label: int,
        category: str,
        subcategory: str,
        source_dataset: str,
        source_url: str,
        source_origin: str,
        generator_model: str,
        raw_group_tags: list[str],
        prefer_copy_native: bool,
        resave_quals: tuple[int, ...] | None,
        fallback_quals: tuple[int, ...] = MATCHED_QUALS,
        force_resave: bool = False,
    ) -> bool:
        if not raw_bytes:
            return False
        in_sha = sha256_bytes(raw_bytes)
        if in_sha in self.seen_in_sha:
            return False

        out_bytes: bytes
        jpeg_quality: str
        w = h = 0

        if prefer_copy_native and not force_resave:
            ok, w, h = is_native_rgb_jpeg_bytes(raw_bytes)
            if ok:
                out_bytes = raw_bytes
                jpeg_quality = "native"
            else:
                try:
                    im = decode_pil_bytes(raw_bytes)
                    if min(im.size) < MIN_SIDE:
                        return False
                    q = self._next_quality(subcategory, fallback_quals)
                    out_bytes = encode_rgb_jpeg(im, q)
                    jpeg_quality = str(q)
                except Exception:
                    return False
                ok2, w, h = is_valid_cv_jpeg(out_bytes)
                if not ok2:
                    return False
        else:
            quals = resave_quals if resave_quals is not None else fallback_quals
            try:
                im = decode_pil_bytes(raw_bytes)
                if min(im.size) < MIN_SIDE:
                    return False
                q = self._next_quality(subcategory, quals)
                out_bytes = encode_rgb_jpeg(im, q)
                jpeg_quality = str(q)
            except Exception:
                return False
            ok2, w, h = is_valid_cv_jpeg(out_bytes)
            if not ok2:
                return False

        out_sha = sha256_bytes(out_bytes)
        if out_sha in self.seen_out_sha or out_sha in self.excluded_sha:
            return False

        self.seen_in_sha.add(in_sha)
        self.seen_out_sha.add(out_sha)

        seq = self.out_counters[subcategory] + 1
        self.out_counters[subcategory] = seq
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", filename_stem).strip("_")[:60]
        out_name = f"{seq:04d}_{safe_stem}.jpg"
        rel_path = f"{rel_dir}/{out_name}"
        dest = OUT_DIR / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(out_bytes)

        self.records.append(
            {
                "rel_path": rel_path,
                "label": int(label),
                "category": category,
                "subcategory": subcategory,
                "source_dataset": source_dataset,
                "source_url": source_url,
                "source_origin": source_origin,
                "generator_model": generator_model,
                "jpeg_quality": jpeg_quality,
                "width": int(w),
                "height": int(h),
                "file_bytes": len(out_bytes),
                "sha256": out_sha,
                "_raw_tags": list(raw_group_tags),
            }
        )
        return True


def build_casia_real(
    asm: DatasetAssembler,
    excluded_stems: set[str],
    rng: random.Random,
) -> set[str]:
    """Select 1,000 casia_orijinal + 300 disjoint casia_yeniden_kayit."""
    au_by_cat: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(CASIA_AU_DIR.iterdir()):
        if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        if p.stem.lower() in excluded_stems:
            continue
        parts = p.stem.split("_")
        cat = parts[1].lower() if len(parts) >= 3 else "other"
        au_by_cat[cat].append(p)

    for cat in sorted(au_by_cat):
        rng.shuffle(au_by_cat[cat])

    used_au_stems: set[str] = set()
    used_au_paths: set[Path] = set()

    # 1) 1,000 casia_orijinal: 450 portraits (Au_cha_*) + 550 round-robin others
    cha_pool = list(au_by_cat.get("cha", []))
    other_cats = sorted(c for c in au_by_cat if c != "cha")
    other_rr: list[Path] = []
    max_len = max((len(au_by_cat[c]) for c in other_cats), default=0)
    for i in range(max_len):
        for c in other_cats:
            if i < len(au_by_cat[c]):
                other_rr.append(au_by_cat[c][i])

    ori_cha = 0
    for p in cha_pool:
        if ori_cha >= 450:
            break
        _, tags, _ = _parse_casia_filename(p, is_authentic=True)
        raw_tags = [f"casia:{t}" for t in tags]
        ok = asm.try_add_bytes(
            p.read_bytes(),
            rel_dir="01_gercek_3000/casia_orijinal",
            filename_stem=p.stem,
            label=0,
            category="gercek",
            subcategory="casia_orijinal",
            source_dataset="CASIA v2.0 revised (Au)",
            source_url=CASIA_URL,
            source_origin=p.name,
            generator_model="none",
            raw_group_tags=raw_tags,
            prefer_copy_native=True,
            resave_quals=None,
            fallback_quals=MATCHED_QUALS,
        )
        if ok:
            ori_cha += 1
            used_au_stems.add(p.stem.lower())
            used_au_paths.add(p)

    ori_other = 0
    for p in other_rr:
        if ori_cha + ori_other >= 1000:
            break
        _, tags, _ = _parse_casia_filename(p, is_authentic=True)
        raw_tags = [f"casia:{t}" for t in tags]
        ok = asm.try_add_bytes(
            p.read_bytes(),
            rel_dir="01_gercek_3000/casia_orijinal",
            filename_stem=p.stem,
            label=0,
            category="gercek",
            subcategory="casia_orijinal",
            source_dataset="CASIA v2.0 revised (Au)",
            source_url=CASIA_URL,
            source_origin=p.name,
            generator_model="none",
            raw_group_tags=raw_tags,
            prefer_copy_native=True,
            resave_quals=None,
            fallback_quals=MATCHED_QUALS,
        )
        if ok:
            ori_other += 1
            used_au_stems.add(p.stem.lower())
            used_au_paths.add(p)

    print(f"[casia_orijinal] added={ori_cha + ori_other} (cha={ori_cha}, other={ori_other})")

    # 2) 300 casia_yeniden_kayit: strictly disjoint unused Au stems (~120 cha + ~180 others)
    rem_cha = [p for p in cha_pool if p not in used_au_paths and p.stem.lower() not in used_au_stems]
    rem_other = [p for p in other_rr if p not in used_au_paths and p.stem.lower() not in used_au_stems]

    rs_cha = 0
    for p in rem_cha:
        if rs_cha >= 120:
            break
        _, tags, _ = _parse_casia_filename(p, is_authentic=True)
        raw_tags = [f"casia:{t}" for t in tags]
        ok = asm.try_add_bytes(
            p.read_bytes(),
            rel_dir="01_gercek_3000/casia_yeniden_kayit",
            filename_stem=p.stem,
            label=0,
            category="gercek",
            subcategory="casia_yeniden_kayit",
            source_dataset="CASIA v2.0 revised (Au, clean re-save)",
            source_url=CASIA_URL,
            source_origin=p.name,
            generator_model="none",
            raw_group_tags=raw_tags,
            prefer_copy_native=False,
            resave_quals=CLEAN_RESAVE_QUALS,
            force_resave=True,
        )
        if ok:
            rs_cha += 1
            used_au_stems.add(p.stem.lower())
            used_au_paths.add(p)

    rs_other = 0
    for p in rem_other:
        if rs_cha + rs_other >= 300:
            break
        _, tags, _ = _parse_casia_filename(p, is_authentic=True)
        raw_tags = [f"casia:{t}" for t in tags]
        ok = asm.try_add_bytes(
            p.read_bytes(),
            rel_dir="01_gercek_3000/casia_yeniden_kayit",
            filename_stem=p.stem,
            label=0,
            category="gercek",
            subcategory="casia_yeniden_kayit",
            source_dataset="CASIA v2.0 revised (Au, clean re-save)",
            source_url=CASIA_URL,
            source_origin=p.name,
            generator_model="none",
            raw_group_tags=raw_tags,
            prefer_copy_native=False,
            resave_quals=CLEAN_RESAVE_QUALS,
            force_resave=True,
        )
        if ok:
            rs_other += 1
            used_au_stems.add(p.stem.lower())
            used_au_paths.add(p)

    print(f"[casia_yeniden_kayit] added={rs_cha + rs_other} (cha={rs_cha}, other={rs_other})")
    return used_au_stems


def build_highq_cc0(asm: DatasetAssembler) -> None:
    files = sorted(p for p in HIGHQ_CC0_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
    added = 0
    for p in files:
        if added >= 400:
            break
        # Group by picsum photo ID when present (e.g. hq_0001_id650_q82.jpg -> cc0_id650)
        m = re.search(r"_(id\d+)_", p.stem)
        grp = f"cc0:{m.group(1)}" if m else f"cc0:{p.stem.lower()}"
        ok = asm.try_add_bytes(
            p.read_bytes(),
            rel_dir="01_gercek_3000/yuksek_kalite_cc0",
            filename_stem=p.stem,
            label=0,
            category="gercek",
            subcategory="yuksek_kalite_cc0",
            source_dataset="Picsum CC0 High-Q Clean",
            source_url=PICSUM_URL,
            source_origin=p.name,
            generator_model="none",
            raw_group_tags=[grp],
            prefer_copy_native=True,
            resave_quals=None,
            fallback_quals=CLEAN_RESAVE_QUALS,
        )
        if ok:
            added += 1
    print(f"[yuksek_kalite_cc0] added={added}")


def _round_robin_indices(df: pd.DataFrame, group_col: str, rng: random.Random) -> list[int]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, val in zip(df.index.tolist(), df[group_col].fillna("unknown").astype(str).tolist()):
        buckets[val].append(idx)
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    rng.shuffle(keys)
    order: list[int] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_len):
        for k in keys:
            if i < len(buckets[k]):
                order.append(buckets[k][i])
    return order


def build_coco_real(asm: DatasetAssembler, shard_path: Path, rng: random.Random) -> None:
    print(f"[COCO] Reading {shard_path.name} ...")
    table = pq.read_table(shard_path, columns=PARQUET_COLS)
    df = table.to_pandas()
    del table
    mask = (df["label"] == 0) & (~df["nsfw_flag"].fillna(True).astype(bool))
    sub = df.loc[mask]
    indices = sub.index.tolist()
    rng.shuffle(indices)

    added = 0
    for idx in indices:
        if added >= 1300:
            break
        row = sub.loc[idx]
        raw_img = row["image_data"]
        if not isinstance(raw_img, (bytes, bytearray, memoryview)):
            continue
        raw_bytes = bytes(raw_img)
        img_name = str(row["image_name"] or f"coco_{idx}")
        stem = Path(img_name).stem
        ok = asm.try_add_bytes(
            raw_bytes,
            rel_dir="01_gercek_3000/coco_kamera",
            filename_stem=f"coco_{stem}",
            label=0,
            category="gercek",
            subcategory="coco_kamera",
            source_dataset="CommunityForensics-Small (COCO, HFCF_small_130)",
            source_url=HF_DATASET_URL,
            source_origin=f"HFCF_small_130.parquet::{img_name}",
            generator_model="none",
            raw_group_tags=[f"coco:{stem.lower()}"],
            prefer_copy_native=True,
            resave_quals=None,
            fallback_quals=CLEAN_RESAVE_QUALS,
        )
        if ok:
            added += 1
    print(f"[coco_kamera] added={added}")
    del df, sub
    gc.collect()


def build_casia_manipulated(
    asm: DatasetAssembler,
    excluded_tags: set[str],
    rng: random.Random,
) -> None:
    """Build exact 4,900 classic manipulated images:
      - ekleme_splice/     (Tp_D_*, target 1,750)
      - kopyala_yapistir/  (Tp_S_*, target 4,900 - len(splice))
    Prefer native .jpg first, then .tif encoded with MATCHED_QUALS.
    """
    splice_jpg: list[Path] = []
    splice_tif: list[Path] = []
    cm_jpg: list[Path] = []
    cm_tif: list[Path] = []

    for p in sorted(CASIA_TP_DIR.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in {".jpg", ".jpeg", ".tif", ".tiff"}:
            continue
        edit_type, tags, _ = _parse_casia_filename(p, is_authentic=False)
        if any(t in excluded_tags for t in tags):
            continue
        if edit_type == "splice":
            (splice_jpg if ext in {".jpg", ".jpeg"} else splice_tif).append(p)
        else:
            (cm_jpg if ext in {".jpg", ".jpeg"} else cm_tif).append(p)

    # Fallback check: if excluding stress tags pushed total below 4,900, include them
    total_avail = len(splice_jpg) + len(splice_tif) + len(cm_jpg) + len(cm_tif)
    if total_avail < 4950:
        print(
            f"[WARN] Only {total_avail} Tp files after excluding stress tags; "
            "keeping all Tp files (stress originals remain excluded from Au)."
        )
        splice_jpg.clear()
        splice_tif.clear()
        cm_jpg.clear()
        cm_tif.clear()
        for p in sorted(CASIA_TP_DIR.iterdir()):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext not in {".jpg", ".jpeg", ".tif", ".tiff"}:
                continue
            edit_type, _, _ = _parse_casia_filename(p, is_authentic=False)
            if edit_type == "splice":
                (splice_jpg if ext in {".jpg", ".jpeg"} else splice_tif).append(p)
            else:
                (cm_jpg if ext in {".jpg", ".jpeg"} else cm_tif).append(p)

    for lst in (splice_jpg, splice_tif, cm_jpg, cm_tif):
        rng.shuffle(lst)

    splice_order = splice_jpg + splice_tif
    cm_order = cm_jpg + cm_tif
    print(
        f"[CASIA Tp pools] splice={len(splice_order)} (jpg={len(splice_jpg)}, tif={len(splice_tif)}), "
        f"copy_move={len(cm_order)} (jpg={len(cm_jpg)}, tif={len(cm_tif)})"
    )

    splice_added = 0
    for p in splice_order:
        if splice_added >= 1750:
            break
        _, tags, _ = _parse_casia_filename(p, is_authentic=False)
        raw_tags = [f"casia:{t}" for t in tags]
        is_jpg = p.suffix.lower() in {".jpg", ".jpeg"}
        ok = asm.try_add_bytes(
            p.read_bytes(),
            rel_dir="02_klasik_manipule_4900/ekleme_splice",
            filename_stem=p.stem,
            label=1,
            category="klasik_manipule",
            subcategory="ekleme_splice",
            source_dataset="CASIA v2.0 revised (Tp_D splice)",
            source_url=CASIA_URL,
            source_origin=p.name,
            generator_model="none",
            raw_group_tags=raw_tags,
            prefer_copy_native=is_jpg,
            resave_quals=None if is_jpg else MATCHED_QUALS,
            fallback_quals=MATCHED_QUALS,
        )
        if ok:
            splice_added += 1

    # Top up splice from raw pilot only if needed to reach 1,750
    if splice_added < 1750 and (RAW_PILOT_DIR / "splice").is_dir():
        for p in sorted((RAW_PILOT_DIR / "splice").iterdir()):
            if splice_added >= 1750:
                break
            if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            ok = asm.try_add_bytes(
                p.read_bytes(),
                rel_dir="02_klasik_manipule_4900/ekleme_splice",
                filename_stem=f"pilot_{p.stem}",
                label=1,
                category="klasik_manipule",
                subcategory="ekleme_splice",
                source_dataset="Local Pilot (splice)",
                source_url="local://data/raw/splice",
                source_origin=p.name,
                generator_model="none",
                raw_group_tags=[f"pilot:{p.stem.lower()}"],
                prefer_copy_native=True,
                resave_quals=None,
                fallback_quals=MATCHED_QUALS,
            )
            if ok:
                splice_added += 1

    cm_target = 4900 - splice_added
    cm_added = 0
    for p in cm_order:
        if cm_added >= cm_target:
            break
        _, tags, _ = _parse_casia_filename(p, is_authentic=False)
        raw_tags = [f"casia:{t}" for t in tags]
        is_jpg = p.suffix.lower() in {".jpg", ".jpeg"}
        ok = asm.try_add_bytes(
            p.read_bytes(),
            rel_dir="02_klasik_manipule_4900/kopyala_yapistir",
            filename_stem=p.stem,
            label=1,
            category="klasik_manipule",
            subcategory="kopyala_yapistir",
            source_dataset="CASIA v2.0 revised (Tp_S copy_move)",
            source_url=CASIA_URL,
            source_origin=p.name,
            generator_model="none",
            raw_group_tags=raw_tags,
            prefer_copy_native=is_jpg,
            resave_quals=None if is_jpg else MATCHED_QUALS,
            fallback_quals=MATCHED_QUALS,
        )
        if ok:
            cm_added += 1

    # Top up copy_move from raw pilot only if needed to reach cm_target
    if cm_added < cm_target and (RAW_PILOT_DIR / "copy_move").is_dir():
        for p in sorted((RAW_PILOT_DIR / "copy_move").iterdir()):
            if cm_added >= cm_target:
                break
            if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            ok = asm.try_add_bytes(
                p.read_bytes(),
                rel_dir="02_klasik_manipule_4900/kopyala_yapistir",
                filename_stem=f"pilot_{p.stem}",
                label=1,
                category="klasik_manipule",
                subcategory="kopyala_yapistir",
                source_dataset="Local Pilot (copy_move)",
                source_url="local://data/raw/copy_move",
                source_origin=p.name,
                generator_model="none",
                raw_group_tags=[f"pilot:{p.stem.lower()}"],
                prefer_copy_native=True,
                resave_quals=None,
                fallback_quals=MATCHED_QUALS,
            )
            if ok:
                cm_added += 1

    print(f"[ekleme_splice] added={splice_added}, [kopyala_yapistir] added={cm_added}, total={splice_added + cm_added}")


def build_ai_shard_65(asm: DatasetAssembler, shard_path: Path, rng: random.Random) -> None:
    print(f"[AI Shard 65] Reading {shard_path.name} ...")
    table = pq.read_table(shard_path, columns=PARQUET_COLS)
    df = table.to_pandas()
    del table
    mask = (df["label"] == 1) & (~df["nsfw_flag"].fillna(True).astype(bool))
    sub = df.loc[mask]
    indices = _round_robin_indices(sub, "model_name", rng)

    added = 0
    for idx in indices:
        if added >= 1000:
            break
        row = sub.loc[idx]
        raw_img = row["image_data"]
        if not isinstance(raw_img, (bytes, bytearray, memoryview)):
            continue
        model_name = str(row["model_name"] or "unknown_latdiff")
        img_name = str(row["image_name"] or f"cf65_{idx}")
        short_model = model_name.replace("/", "_")[:28]
        ok = asm.try_add_bytes(
            bytes(raw_img),
            rel_dir="03_yapay_zeka_2100/latent_diffusion_sdxl",
            filename_stem=f"ld_{short_model}_{Path(img_name).stem}",
            label=1,
            category="yapay_zeka",
            subcategory="latent_diffusion_sdxl",
            source_dataset="CommunityForensics-Small (HFCF_small_65, LatDiff/SDXL)",
            source_url=HF_DATASET_URL,
            source_origin=f"HFCF_small_65.parquet::{img_name}",
            generator_model=model_name,
            raw_group_tags=[f"cf65_model:{model_name.lower()}"],
            prefer_copy_native=False,
            resave_quals=MATCHED_QUALS,
            force_resave=True,
        )
        if ok:
            added += 1
    print(f"[latent_diffusion_sdxl] added={added}")
    del df, sub
    gc.collect()


def build_ai_shard_66(asm: DatasetAssembler, shard_path: Path, rng: random.Random) -> None:
    print(f"[AI Shard 66] Reading {shard_path.name} ...")
    table = pq.read_table(shard_path, columns=PARQUET_COLS)
    df = table.to_pandas()
    del table
    mask = (df["label"] == 1) & (~df["nsfw_flag"].fillna(True).astype(bool))
    sub = df.loc[mask]

    sg3_idx = sub.index[sub["model_name"] == "StyleGAN3"].tolist()
    gan_idx = sub.index[sub["model_name"] == "Gansformer"].tolist()
    sys_df = sub.loc[sub["subset"] == "Systematic"]
    sys_idx = _round_robin_indices(sys_df, "model_name", rng)
    rng.shuffle(sg3_idx)
    rng.shuffle(gan_idx)

    total_added = 0
    for quota, idx_list, tag_kind in (
        (280, sg3_idx, "stylegan3"),
        (200, gan_idx, "gansformer"),
        (120, sys_idx, "systematic"),
    ):
        bucket_added = 0
        for idx in idx_list:
            if bucket_added >= quota:
                break
            row = sub.loc[idx]
            raw_img = row["image_data"]
            if not isinstance(raw_img, (bytes, bytearray, memoryview)):
                continue
            model_name = str(row["model_name"] or tag_kind)
            img_name = str(row["image_name"] or f"cf66_{idx}")
            grp = (
                f"cf66_model:{model_name.lower()}"
                if tag_kind == "systematic"
                else f"cf66:{idx}"
            )
            ok = asm.try_add_bytes(
                bytes(raw_img),
                rel_dir="03_yapay_zeka_2100/stylegan3_gansformer",
                filename_stem=f"{tag_kind}_{Path(img_name).stem}",
                label=1,
                category="yapay_zeka",
                subcategory="stylegan3_gansformer",
                source_dataset="CommunityForensics-Small (HFCF_small_66)",
                source_url=HF_DATASET_URL,
                source_origin=f"HFCF_small_66.parquet::{img_name}",
                generator_model=model_name,
                raw_group_tags=[grp],
                prefer_copy_native=False,
                resave_quals=MATCHED_QUALS,
                force_resave=True,
            )
            if ok:
                bucket_added += 1
                total_added += 1
        print(f"  [shard 66 / {tag_kind}] added={bucket_added}/{quota}")
    print(f"[stylegan3_gansformer] added={total_added}")
    del df, sub, sys_df
    gc.collect()


def build_ai_shard_68(asm: DatasetAssembler, shard_path: Path, rng: random.Random) -> None:
    print(f"[AI Shard 68] Reading {shard_path.name} ...")
    table = pq.read_table(shard_path, columns=PARQUET_COLS)
    df = table.to_pandas()
    del table
    mask = (df["label"] == 1) & (~df["nsfw_flag"].fillna(True).astype(bool))
    sub = df.loc[mask]

    sg2_idx = sub.index[sub["model_name"] == "StyleGAN2"].tolist()
    vqd_idx = sub.index[sub["model_name"] == "VQDiffusion"].tolist()
    pgn_idx = sub.index[sub["model_name"] == "ProjectedGAN"].tolist()
    for lst in (sg2_idx, vqd_idx, pgn_idx):
        rng.shuffle(lst)

    total_added = 0
    for quota, idx_list, tag_kind in (
        (250, sg2_idx, "stylegan2"),
        (200, vqd_idx, "vqdiffusion"),
        (50, pgn_idx, "projectedgan"),
    ):
        bucket_added = 0
        for idx in idx_list:
            if bucket_added >= quota:
                break
            row = sub.loc[idx]
            raw_img = row["image_data"]
            if not isinstance(raw_img, (bytes, bytearray, memoryview)):
                continue
            model_name = str(row["model_name"] or tag_kind)
            img_name = str(row["image_name"] or f"cf68_{idx}")
            ok = asm.try_add_bytes(
                bytes(raw_img),
                rel_dir="03_yapay_zeka_2100/stylegan2_vqdiffusion",
                filename_stem=f"{tag_kind}_{Path(img_name).stem}",
                label=1,
                category="yapay_zeka",
                subcategory="stylegan2_vqdiffusion",
                source_dataset="CommunityForensics-Small (HFCF_small_68)",
                source_url=HF_DATASET_URL,
                source_origin=f"HFCF_small_68.parquet::{img_name}",
                generator_model=model_name,
                raw_group_tags=[f"cf68:{idx}"],
                prefer_copy_native=False,
                resave_quals=MATCHED_QUALS,
                force_resave=True,
            )
            if ok:
                bucket_added += 1
                total_added += 1
        print(f"  [shard 68 / {tag_kind}] added={bucket_added}/{quota}")
    print(f"[stylegan2_vqdiffusion] added={total_added}")
    del df, sub
    gc.collect()


def assign_leak_free_splits(records: list[dict[str, Any]], seed: int = SEED) -> None:
    """Union-Find merge source_groups across ALL records, then assign ~85% train / ~15% test."""
    uf = _UnionFind()
    for rec in records:
        tags = rec["_raw_tags"]
        for t in tags:
            uf.add(t)
        for t in tags[1:]:
            uf.union(tags[0], t)

    for rec in records:
        tags = rec["_raw_tags"]
        rec["source_group"] = uf.find(tags[0]) if tags else rec["sha256"][:16]

    # Map each canonical source_group to its dominant subcategory for stratified group split
    grp_subcats: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in records:
        grp_subcats[rec["source_group"]][rec["subcategory"]] += 1

    # Assign groups greedily per subcategory (deterministic shuffle) to hit ~15% test
    subcat_target: dict[str, int] = defaultdict(int)
    for rec in records:
        subcat_target[rec["subcategory"]] += 1
    test_quota = {k: max(1, int(round(v * 0.15))) for k, v in subcat_target.items()}
    test_counts: Counter[str] = Counter()

    groups_by_dom: dict[str, list[str]] = defaultdict(list)
    for grp, ctr in grp_subcats.items():
        dom_sub = sorted(ctr.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        groups_by_dom[dom_sub].append(grp)

    rng = random.Random(seed + 101)
    test_groups: set[str] = set()
    # Process manipulated / rarest subcategories first so multi-tag CASIA groups land cleanly
    for dom_sub in sorted(groups_by_dom.keys()):
        g_list = sorted(groups_by_dom[dom_sub])
        rng.shuffle(g_list)
        for g in g_list:
            if test_counts[dom_sub] >= test_quota[dom_sub]:
                break
            g_size = sum(grp_subcats[g].values())
            # Avoid dumping one gigantic connected CASIA component into test (>20% of quota)
            if g_size > max(10, int(test_quota[dom_sub] * 0.35)):
                continue
            test_groups.add(g)
            for sc, c in grp_subcats[g].items():
                test_counts[sc] += c

    # Assign split & index IDs
    for idx, rec in enumerate(records, start=1):
        rec["image_id"] = f"v4_{idx:05d}"
        rec["split"] = "test" if rec["source_group"] in test_groups else "train"

    train_grps = {r["source_group"] for r in records if r["split"] == "train"}
    test_grps = {r["source_group"] for r in records if r["split"] == "test"}
    assert train_grps.isdisjoint(test_grps), f"Leakage detected: {len(train_grps & test_grps)} shared groups!"


def write_manifest(records: list[dict[str, Any]]) -> Path:
    manifest_path = OUT_DIR / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLS)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in MANIFEST_COLS})
    return manifest_path


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_collage(records: list[dict[str, Any]], seed: int = SEED) -> Path:
    """Create a 6x6 visual review collage: 2 rows real, 2 rows classic, 2 rows AI."""
    rng = random.Random(seed + 77)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cat[rec["category"]].append(rec)

    picks: list[tuple[str, dict[str, Any]]] = []
    for cat, count in (("gercek", 12), ("klasik_manipule", 12), ("yapay_zeka", 12)):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        # Try to cover all subcategories nicely
        sub_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            sub_map[r["subcategory"]].append(r)
        selected: list[dict[str, Any]] = []
        sub_keys = sorted(sub_map.keys())
        max_len = max((len(v) for v in sub_map.values()), default=0)
        for i in range(max_len):
            for k in sub_keys:
                if i < len(sub_map[k]) and len(selected) < count:
                    selected.append(sub_map[k][i])
        picks.extend((cat, r) for r in selected[:count])

    cell_w, cell_h = 220, 220
    label_h = 28
    header_h = 44
    cols = 6
    gap = 10
    banner_h = 34
    total_w = gap + cols * (cell_w + gap)
    total_h = header_h + 3 * (banner_h + 2 * (cell_h + label_h + gap)) + gap

    canvas = Image.new("RGB", (total_w, total_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_banner = _load_font(16)
    f_label = _load_font(12)

    draw.text(
        (gap, 11),
        "ImageTrace 10K v4 — Örnek İnceleme Kolajı (%30 Gerçek / %49 Klasik Manipüle / %21 Yapay Zekâ)",
        fill=(15, 23, 42),
        font=f_title,
    )

    sections = [
        ("gercek", "1. GERÇEK / ORİJİNAL (%30 — 3.000 görsel)", (22, 101, 52), (220, 252, 231)),
        ("klasik_manipule", "2. KLASİK MANİPÜLE (%49 — 4.900 görsel)", (180, 83, 9), (254, 243, 199)),
        ("yapay_zeka", "3. YAPAY ZEKÂ ÜRETİMİ (%21 — 2.100 görsel)", (153, 27, 27), (254, 226, 226)),
    ]

    y = header_h
    for sec_idx, (cat_key, banner_text, fg, bg) in enumerate(sections):
        draw.rectangle([gap, y, total_w - gap, y + banner_h - 4], fill=bg, outline=fg, width=1)
        draw.text((gap + 10, y + 6), banner_text, fill=fg, font=f_banner)
        y += banner_h

        sec_items = [r for c, r in picks if c == cat_key]
        for i, rec in enumerate(sec_items[:12]):
            row_i, col_i = divmod(i, cols)
            x0 = gap + col_i * (cell_w + gap)
            y0 = y + row_i * (cell_h + label_h + gap)
            img_path = OUT_DIR / rec["rel_path"]
            with Image.open(img_path) as im:
                thumb = ImageOps.fit(im.convert("RGB"), (cell_w, cell_h), method=Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x0, y0))
            draw.rectangle([x0, y0 + cell_h, x0 + cell_w, y0 + cell_h + label_h], fill=(255, 255, 255), outline=(203, 213, 225))
            tag = rec["subcategory"][:20]
            if rec["generator_model"] != "none":
                short_m = rec["generator_model"].split("/")[-1][:12]
                caption = f"{tag} | {short_m}"
            else:
                caption = f"{tag} | Q={rec['jpeg_quality']}"
            draw.text((x0 + 5, y0 + cell_h + 7), caption, fill=(30, 41, 59), font=f_label)

        y += 2 * (cell_h + label_h + gap)

    collage_path = OUT_DIR / "ornek_kolaj_inceleme.jpg"
    canvas.save(collage_path, format="JPEG", quality=90, subsampling=2)
    return collage_path


def write_summary_md(records: list[dict[str, Any]], zip_size_mb: float | None = None) -> Path:
    cat_counts = Counter(r["category"] for r in records)
    sub_counts = Counter(r["subcategory"] for r in records)
    split_counts = Counter(r["split"] for r in records)
    q_counts = Counter(r["jpeg_quality"] for r in records)
    ai_models = Counter(r["generator_model"] for r in records if r["category"] == "yapay_zeka")
    sub_split = Counter((r["subcategory"], r["split"]) for r in records)

    unique_ai_models = len(ai_models)
    top_ai_lines = "\n".join(f"  - `{m}`: {c}" for m, c in ai_models.most_common(25))

    rows_md = []
    ordered_subs = [
        ("gercek", "casia_orijinal", "CASIA v2.0 revised (`Au/`)", CASIA_URL),
        ("gercek", "casia_yeniden_kayit", "CASIA v2.0 revised (`Au/`, yeniden kayıt)", CASIA_URL),
        ("gercek", "yuksek_kalite_cc0", "Picsum CC0 Yüksek Kalite Temiz", PICSUM_URL),
        ("gercek", "coco_kamera", "CommunityForensics-Small (`HFCF_small_130`, COCO)", HF_DATASET_URL),
        ("klasik_manipule", "ekleme_splice", "CASIA v2.0 revised (`Tp_D_*` splice)", CASIA_URL),
        ("klasik_manipule", "kopyala_yapistir", "CASIA v2.0 revised (`Tp_S_*` copy-move)", CASIA_URL),
        ("yapay_zeka", "latent_diffusion_sdxl", "CommunityForensics-Small (`HFCF_small_65`, LatDiff/SDXL)", HF_DATASET_URL),
        ("yapay_zeka", "stylegan3_gansformer", "CommunityForensics-Small (`HFCF_small_66`)", HF_DATASET_URL),
        ("yapay_zeka", "stylegan2_vqdiffusion", "CommunityForensics-Small (`HFCF_small_68`)", HF_DATASET_URL),
    ]
    for cat, sub, desc, url in ordered_subs:
        tot = sub_counts[sub]
        tr = sub_split[(sub, "train")]
        te = sub_split[(sub, "test")]
        rows_md.append(f"| `{cat}` | `{sub}` | {tot} | {tot / len(records) * 100:.1f}% | {tr} / {te} | [{desc}]({url}) |")

    zip_line = f"- **ZIP Boyutu:** {zip_size_mb:.1f} MB (`ZIP_STORED`, Zip64 uyumlu)\n" if zip_size_mb else ""
    md = f"""# ImageTrace 10.000 Görsellik Veri Seti (`v4` — %30 Gerçek / %70 Sahte)

Bu paket, **eğitim başlatılmadan önce** Emir Furkan'ın kaynakları ve görselleri bizzat inceleyebilmesi için hazırlanmıştır.

## 1. Genel Özet
- **Toplam Görsel:** **{len(records):,}** (tamamı tekil `SHA-256`, geçerli RGB JPEG, en kısa kenar >= {MIN_SIDE} px)
- **Gerçek / Orijinal (`label=0`):** **{cat_counts['gercek']:,}** (`{cat_counts['gercek'] / len(records) * 100:.1f}%`)
- **Toplam Sahte (`label=1`):** **{cat_counts['klasik_manipule'] + cat_counts['yapay_zeka']:,}** (`{(cat_counts['klasik_manipule'] + cat_counts['yapay_zeka']) / len(records) * 100:.1f}%`)
  - **Klasik Manipüle (`02_klasik_manipule_4900`):** **{cat_counts['klasik_manipule']:,}** (`{cat_counts['klasik_manipule'] / len(records) * 100:.1f}%` toplam / `%70.0` sahte içi)
  - **Yapay Zekâ Üretimi (`03_yapay_zeka_2100`):** **{cat_counts['yapay_zeka']:,}** (`{cat_counts['yapay_zeka'] / len(records) * 100:.1f}%` toplam / `%30.0` sahte içi)
- **Bölme (`split`):** `train = {split_counts['train']:,}`, `test = {split_counts['test']:,}` (`source_group` kesişimi = **0**)
{zip_line}
## 2. Alt Klasör ve Kaynak Tablosu

| Kategori | Alt Klasör | Adet | Oran | `train / test` | Kaynak & Bağlantı |
| :--- | :--- | ---: | ---: | :---: | :--- |
{chr(10).join(rows_md)}

## 3. Kaynaklar ve Lisanslar
- **CASIA v2.0 revised:** [github.com/namtpham/casia2groundtruth]({CASIA_URL}) — akademik görüntü adli tıp seti (`Au/` gerçek, `Tp_D_*` dışarıdan ekleme/splice, `Tp_S_*` kopyala-yapıştır/copy-move).
- **CommunityForensics-Small (CVPR 2025):** [huggingface.co/datasets/OwensLab/CommunityForensics-Small]({HF_DATASET_URL}) — lisans `CC-BY-NC-SA-4.0`, açık erişim (gated değil). Kullanılan parçalar:
  - `HFCF_small_130.parquet`: Gerçek günlük fotoğraflar (`COCO`, `label=0`)
  - `HFCF_small_65.parquet`: `LatDiff` / SDXL / DreamBooth (`label=1`, çok modelli round-robin)
  - `HFCF_small_66.parquet`: `StyleGAN3`, `Gansformer`, `Systematic` SDXL (`label=1`)
  - `HFCF_small_68.parquet`: `StyleGAN2`, `VQDiffusion`, `ProjectedGAN` (`label=1`)
- **Picsum CC0 Yüksek Kalite Temiz:** [picsum.photos]({PICSUM_URL}) — doğal akıllı telefon / yüksek kalite (`Q82–Q98`) gerçek fotoğraflar (100 portre varyantı dahil).

## 4. Kalite, Güvenlik ve Sızıntı Önleme Kontrolleri
- **SFW Filtresi:** `CommunityForensics-Small` içinden yalnızca `nsfw_flag == False` satırlar alındı.
- **JPEG Kalite (DQT) Eşleştirme:** PNG/TIFF kaynaklı görüntüler ve AI üretimleri tek bir kaliteye yığılmaması için `{list(MATCHED_QUALS)}` kalitelerinde (4:2:0 RGB JPEG) döngüsel olarak kaydedildi. `casia_yeniden_kayit` alt kümesi `{list(CLEAN_RESAVE_QUALS)}` ile yeniden kaydedilerek sosyal medya/mesajlaşma izlerini taklit eder. Gerçek doğal `.jpg` dosyalarında orijinal sıkıştırma izini korumak için baytlar değiştirilmedi (`jpeg_quality = native`).
  - Dağılım: `{dict(sorted(q_counts.items()))}`
- **Tekilleştirme:** Hem girdi bayt `SHA-256` hem çıktı JPEG `SHA-256` ile tüm tekrarlar elendi (`10.000` benzersiz görsel).
- **Dış Test Sızıntısı = 0:** `data/external_eval_v1`, `data/external_eval_v2` ve `data/casia2_stress_resaved` görsellerinin hash'leri ve `stress_resaved` kaynak `Au_*` isimleri hariç tutuldu.
- **Eğitim/Test Sızıntısı = 0:** CASIA `Au`/`Tp` ortak kaynak etiketleri `_UnionFind` ile birleştirildi; `HFCF_small_65` ve `66/Systematic` model adına göre gruplandı (test seti hiç görülmemiş difüzyon modellerini ölçer).
- **Hızlı Görsel İnceleme:** `ornek_kolaj_inceleme.jpg` (6×6 önizleme: 12 gerçek, 12 klasik manipüle, 12 yapay zekâ).

## 5. Yapay Zekâ Üretici Model Çeşitliliği ({unique_ai_models} farklı model)
En sık yer alan ilk 25 model:
{top_ai_lines}

## 6. Onay Sonrası Yol 1 (İkili Uzman Mimari) Planı
1. **Uzman 1 (Klasik Adli HGB/RF):** `01_gercek_3000` + `02_klasik_manipule_4900` ile eğitilecek; gerçek portre/selfie simetri ve yüksek kalite yanlış alarmları üzerine odaklanılacak.
2. **Uzman 2 (PyTorch AI Dedektörü):** `01_gercek_3000` + `03_yapay_zeka_2100` ile eğitilecek hafif CNN/ViT yapay zekâ üretimi dedektörü.
3. **Ortak Karar (`src/joint_decision.py`):** Göktuğ'un **JPEG Plus** kopyalama motoru, **Uzman 1** klasik düzenleme modeli ve **Uzman 2** AI dedektörünü birbirini bastırmadan birleştirecek.

> Not: Bu aşamada henüz hiçbir model eğitimi başlatılmamıştır.
"""
    md_path = OUT_DIR / "KAYNAKLAR_VE_OZET.md"
    md_path.write_text(md, encoding="utf-8")
    return md_path


def create_zip() -> Path:
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_zip = EXPORTS_DIR / f".{ZIP_PATH.name}.tmp"
    if tmp_zip.exists():
        tmp_zip.unlink()

    files = sorted(p for p in OUT_DIR.rglob("*") if p.is_file())
    t0 = time.time()
    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for i, fpath in enumerate(files, start=1):
            arcname = fpath.relative_to(OUT_DIR).as_posix()
            zf.write(fpath, arcname=arcname)
            if i % 2000 == 0:
                print(f"  [ZIP] packed {i}/{len(files)} files ...", flush=True)
    tmp_zip.replace(ZIP_PATH)
    dt = max(0.1, time.time() - t0)
    print(f"[ZIP DONE] {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB, {len(files)} entries, {dt:.1f}s)")
    return ZIP_PATH


def main() -> None:
    t_start = time.time()
    rng = random.Random(SEED)

    # Clean output directory for deterministic rebuild
    if OUT_DIR.exists():
        print(f"[Clean] Removing previous {OUT_DIR} ...")
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    excluded_sha, excluded_stems, excluded_tags = collect_exclusions()

    # Download/reuse HuggingFace Parquet shards
    shard_paths: dict[str, Path] = {}
    for fname in SHARDS_TO_FETCH:
        shard_paths[fname] = download_shard(fname)

    asm = DatasetAssembler(excluded_sha=excluded_sha, seed=SEED)

    # Class 0 — Real (3,000)
    build_casia_real(asm, excluded_stems, rng)
    build_highq_cc0(asm)
    build_coco_real(asm, shard_paths["HFCF_small_130.parquet"], rng)

    # Class 1a — Classic Manipulated (4,900)
    build_casia_manipulated(asm, excluded_tags, rng)

    # Class 1b — AI-Generated (2,100)
    build_ai_shard_65(asm, shard_paths["HFCF_small_65.parquet"], rng)
    build_ai_shard_66(asm, shard_paths["HFCF_small_66.parquet"], rng)
    build_ai_shard_68(asm, shard_paths["HFCF_small_68.parquet"], rng)

    counts = Counter(r["category"] for r in asm.records)
    sub_counts = Counter(r["subcategory"] for r in asm.records)
    print("\n=== Assembled Counts ===")
    print("Total:", len(asm.records))
    print("By category:", dict(counts))
    print("By subcategory:", dict(sorted(sub_counts.items())))

    assert len(asm.records) == 10000, f"Expected 10000 images, got {len(asm.records)}"
    assert counts["gercek"] == 3000, f"Expected 3000 real, got {counts['gercek']}"
    assert counts["klasik_manipule"] == 4900, f"Expected 4900 classic, got {counts['klasik_manipule']}"
    assert counts["yapay_zeka"] == 2100, f"Expected 2100 AI, got {counts['yapay_zeka']}"

    assign_leak_free_splits(asm.records, seed=SEED)
    write_manifest(asm.records)
    build_collage(asm.records, seed=SEED)
    payload_bytes = sum(p.stat().st_size for p in OUT_DIR.rglob("*") if p.is_file())
    est_zip_mb = (payload_bytes + len(asm.records) * 180) / 1e6
    write_summary_md(asm.records, zip_size_mb=est_zip_mb)

    create_zip()

    print(f"\n[ALL DONE] Total elapsed: {time.time() - t_start:.1f}s")
    print(f"ZIP: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
