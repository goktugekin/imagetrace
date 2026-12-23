"""Incremental DQT-debiasing builder for CASIA v2.0 (Tur 2).

Reuses all 9,505 already-extracted V2 feature rows from ``data/casia_raw_*``,
keeps ``test`` (1,640) and ``stress_test`` (200) untouched for fair before/after
evaluation, and enriches ONLY ``train`` with:
  1. 1,500 randomly sampled CASIA ``train`` Au images re-saved at Q in
     {85, 88, 90, 92, 95} (same ``source_group`` -> zero CV/test leakage), and
  2. All Q-balanced CC0 pilot images in ``data/raw/`` (``pilot_`` group prefix,
     zero overlap with ``data/external_eval_v1`` / ``v2``).

Extracts V2 features in parallel ONLY for the newly added training rows.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import pandas as pd

from src.dataset_prep import FOLDER_SPEC, MANIFEST_COLUMNS, infer_source_group, inspect_jpeg
from src.feature_cache import (
    CACHE_COLUMNS,
    CACHE_META_FILENAME,
    META_COLUMNS,
    STRESS_CACHE_FILENAME,
    TEST_CACHE_FILENAME,
    TRAIN_CACHE_FILENAME,
    _extract_one_feature_row,
    _init_feature_worker,
    _validate_cached_df,
)
from src.vision_bridge import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, get_vision_mode

RAW_MANIFEST = Path("data/casia_raw_manifest.csv")
RAW_FEAT_TRAIN = Path("data/casia_raw_features_train.csv")
RAW_FEAT_TEST = Path("data/casia_raw_features_test.csv")
RAW_FEAT_STRESS = Path("data/casia_raw_features_stress.csv")

RESAVED_AU_DIR = Path("data/casia2_train_resaved_au")
PILOT_RAW_DIR = Path("data/raw")
OUT_MANIFEST = Path("data/manifest.csv")
OUT_CACHE_DIR = Path("data")

RESAVE_QUALITIES: tuple[int, ...] = (85, 88, 90, 92, 95)
RESAVE_AU_COUNT = 1500
RANDOM_SEED = 42
WORKERS = 12


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    if not RAW_MANIFEST.is_file():
        raise FileNotFoundError(f"Eksik yedek manifest: {RAW_MANIFEST}")

    base_manifest = list(csv.DictReader(RAW_MANIFEST.open("r", encoding="utf-8", newline="")))
    train_base = [r for r in base_manifest if r["split"] == "train"]
    test_base = [r for r in base_manifest if r["split"] == "test"]
    stress_base = [r for r in base_manifest if r["split"] == "stress_test"]
    test_groups = {r["source_group"] for r in test_base}
    train_au = [r for r in train_base if int(r["label"]) == 0]

    # 1. Create 1,500 re-saved Au images strictly from train Au (same source_group).
    rng = random.Random(RANDOM_SEED)
    chosen_au = rng.sample(train_au, min(RESAVE_AU_COUNT, len(train_au)))
    chosen_au.sort(key=lambda r: r["image_id"])

    RESAVED_AU_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in RESAVED_AU_DIR.glob("*.jpg"):
        old_f.unlink()

    new_manifest_rows: list[dict[str, str]] = []
    for idx, rec in enumerate(chosen_au, start=1):
        src_path = Path(rec["path"])
        raw_bytes = src_path.read_bytes()
        img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise RuntimeError(f"Görsel çözülemedi: {src_path}")
        q = RESAVE_QUALITIES[(idx - 1) % len(RESAVE_QUALITIES)]
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
        if not ok:
            raise RuntimeError(f"JPEG kodlama başarısız: {src_path}")
        out_path = RESAVED_AU_DIR / f"debias_au_{idx:04d}_q{q}_{src_path.stem}.jpg"
        out_path.write_bytes(buf.tobytes())
        sg = rec["source_group"]
        if sg in test_groups:
            raise RuntimeError(f"Sızıntı tespit edildi: {sg} test içinde var!")
        new_manifest_rows.append(
            {
                "image_id": f"debias_au_{idx:04d}",
                "path": out_path.as_posix(),
                "label": "0",
                "source_group": sg,
                "edit_type": "resaved_au_train",
                "width": str(img.shape[1]),
                "height": str(img.shape[0]),
                "split": "train",
            }
        )
    print(f"1) CASIA train Au yeniden kayıt üretildi: {len(new_manifest_rows)} JPEG (Q={RESAVE_QUALITIES})")

    # 2. Add Q-balanced CC0 pilot dataset (data/raw/) into train with pilot_ group prefix.
    pilot_count = 0
    seen_hashes: set[str] = set()
    for folder_name, (label, edit_type) in FOLDER_SPEC.items():
        subdir = PILOT_RAW_DIR / folder_name
        if not subdir.is_dir():
            continue
        files = sorted(p for p in subdir.rglob("*") if p.is_file() and not p.name.startswith("."))
        for fp in files:
            info = inspect_jpeg(fp)
            if info.sha256 in seen_hashes:
                continue
            seen_hashes.add(info.sha256)
            pilot_count += 1
            sg = f"pilot_{infer_source_group(fp)}"
            if sg in test_groups:
                raise RuntimeError(f"Grup çakışması: {sg}")
            rel = fp.as_posix()
            new_manifest_rows.append(
                {
                    "image_id": f"pilot_{pilot_count:03d}",
                    "path": rel,
                    "label": str(label),
                    "source_group": sg,
                    "edit_type": f"pilot_{edit_type}",
                    "width": str(info.width),
                    "height": str(info.height),
                    "split": "train",
                }
            )
    print(f"2) Q-dengeli CC0 pilot verisi train'e eklendi: {pilot_count} JPEG")

    # Sanity leakage check: train ∩ test groups must be strictly empty.
    all_train_rows = train_base + new_manifest_rows
    train_groups = {r["source_group"] for r in all_train_rows}
    overlap = train_groups & test_groups
    if overlap:
        raise RuntimeError(f"Train/test grup sızıntısı: {sorted(overlap)[:5]}")

    full_manifest = all_train_rows + test_base + stress_base
    with OUT_MANIFEST.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        writer.writerows(full_manifest)

    # 3. Extract V2 features in parallel ONLY for the newly added training rows.
    tasks = [
        ({col: rec[col] for col in META_COLUMNS}, str(Path(rec["path"])))
        for rec in new_manifest_rows
    ]
    total_new = len(tasks)
    print(f"3) Yalnızca yeni eklenen {total_new} görsel için paralel çıkarım ({WORKERS} worker)...")
    t_ext = time.perf_counter()
    new_feat_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_feature_worker) as pool:
        for idx, row in enumerate(pool.map(_extract_one_feature_row, tasks, chunksize=8), start=1):
            new_feat_rows.append(row)
            if idx == 1 or idx % 250 == 0 or idx == total_new:
                elapsed = time.perf_counter() - t_ext
                eta = (total_new - idx) / max(idx / max(elapsed, 1e-6), 1e-6)
                print(f"   [{idx}/{total_new}] {row['image_id']} | {elapsed:.1f}s geçti | ~{eta:.1f}s kaldı")

    raw_train_df = pd.read_csv(RAW_FEAT_TRAIN)
    test_df = pd.read_csv(RAW_FEAT_TEST)
    stress_df = pd.read_csv(RAW_FEAT_STRESS)
    new_train_df = pd.DataFrame(new_feat_rows, columns=CACHE_COLUMNS)
    train_df = pd.concat([raw_train_df, new_train_df], ignore_index=True)

    _validate_cached_df(train_df, "train")
    _validate_cached_df(test_df, "test")
    _validate_cached_df(stress_df, "stress_test")

    train_df.to_csv(OUT_CACHE_DIR / TRAIN_CACHE_FILENAME, index=False, encoding="utf-8")
    test_df.to_csv(OUT_CACHE_DIR / TEST_CACHE_FILENAME, index=False, encoding="utf-8")
    stress_df.to_csv(OUT_CACHE_DIR / STRESS_CACHE_FILENAME, index=False, encoding="utf-8")

    meta_out = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "vision_mode": get_vision_mode(),
        "feature_names": list(FEATURE_NAMES),
        "manifest_sha256": _sha256_file(OUT_MANIFEST),
        "manifest_path": str(OUT_MANIFEST),
        "row_counts": {
            "train": int(len(train_df)),
            "test": int(len(test_df)),
            "stress_test": int(len(stress_df)),
        },
        "debias_info": {
            "resaved_au_added": len(chosen_au),
            "resave_qualities": list(RESAVE_QUALITIES),
            "pilot_raw_added": pilot_count,
            "train_label_counts": {
                str(k): int(v) for k, v in sorted(train_df["label"].value_counts().items())
            },
            "group_overlap_train_test": 0,
        },
    }
    (OUT_CACHE_DIR / CACHE_META_FILENAME).write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    elapsed_total = time.perf_counter() - t0
    print(f"Tamamlandı ({elapsed_total:.1f}s) | row_counts={meta_out['row_counts']} | labels={meta_out['debias_info']['train_label_counts']}")


if __name__ == "__main__":
    main()
