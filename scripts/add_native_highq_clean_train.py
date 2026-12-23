"""Add 400 native high-quality clean CC0 photos (Q=82..98) ONLY to train split.

Keeps ALL existing 11,265 rows of data/manifest.csv and features_*.csv intact
(especially held-out test=1,640 and stress_test=200), excludes pilot (10..299),
external_eval_v1 (300..440), and external_eval_v2 (450..620) Picsum IDs, and
appends 300 brand-new high-Q clean images (IDs 650..1084) + 100 portrait crop
variants (same source_group -> zero CV/test leakage) strictly into train.

Extracts V3 features in parallel ONLY for the newly added ~400 clean photos.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import pandas as pd

from src.dataset_prep import MANIFEST_COLUMNS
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

OUT_DIR = Path("data/native_highq_clean")
MANIFEST_PATH = Path("data/manifest.csv")
CACHE_DIR = Path("data")

ID_START = 650
ID_END = 1084
TARGET_SOURCES = 300
PORTRAIT_VARIANTS = 100
WORKERS = 12

SIZES: tuple[tuple[int, int], ...] = (
    (720, 960),   # portrait phone
    (800, 800),   # square social
    (1024, 768),  # landscape camera
    (640, 853),   # portrait compact
)
BASE_QUALITIES: tuple[int, ...] = (82, 88, 92, 95, 98)
PORTRAIT_QUALITIES: tuple[int, ...] = (90, 94, 96)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _download_photo(photo_id: int) -> tuple[int, np.ndarray] | None:
    url = f"https://picsum.photos/id/{photo_id}/1024/1024"
    req = urllib.request.Request(url, headers={"User-Agent": "ImageTrace-HighQClean/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
    except Exception:
        return None
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        return None
    return photo_id, img


def _encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"JPEG encode başarısız (Q={quality})")
    return buf.tobytes()


def main() -> None:
    t0 = time.perf_counter()

    # Load existing manifest & caches (never touch test/stress_test!)
    existing_manifest = list(csv.DictReader(MANIFEST_PATH.open("r", encoding="utf-8", newline="")))
    existing_manifest = [r for r in existing_manifest if r.get("edit_type") != "native_highq_clean"]
    test_groups = {r["source_group"] for r in existing_manifest if r["split"] == "test"}

    existing_train_df = pd.read_csv(CACHE_DIR / TRAIN_CACHE_FILENAME)
    existing_train_df = existing_train_df[existing_train_df["edit_type"] != "native_highq_clean"].reset_index(drop=True)
    test_df = pd.read_csv(CACHE_DIR / TEST_CACHE_FILENAME)
    stress_df = pd.read_csv(CACHE_DIR / STRESS_CACHE_FILENAME)

    # Guard against any ID overlap with pilot/external sets
    excluded: set[int] = set(range(10, 621))
    candidates = [pid for pid in range(ID_START, ID_END + 1) if pid not in excluded]
    print(f"Yüksek kaliteli temiz CC0 fotoğraflar indiriliyor (hedef={TARGET_SOURCES}, ID={ID_START}..{ID_END})...")

    downloaded: list[tuple[int, np.ndarray]] = []
    batch_size = 32
    with ThreadPoolExecutor(max_workers=12) as pool:
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            futures = [pool.submit(_download_photo, pid) for pid in batch]
            for fut in as_completed(futures):
                res = fut.result()
                if res is not None:
                    downloaded.append(res)
            print(f"  İndirilen geçerli fotoğraf: {len(downloaded)} / {TARGET_SOURCES}")
            if len(downloaded) >= TARGET_SOURCES:
                break

    downloaded.sort(key=lambda pair: pair[0])
    if len(downloaded) < 150:
        raise RuntimeError(f"Yeterli fotoğraf indirilemedi: {len(downloaded)} < 150")
    selected = downloaded[:TARGET_SOURCES]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in OUT_DIR.glob("*.jpg"):
        old_f.unlink()

    new_manifest_rows: list[dict[str, str]] = []
    idx_counter = 0
    for i, (pid, raw_img) in enumerate(selected, start=1):
        sg = f"hq_clean_{pid:04d}"
        if sg in test_groups:
            raise RuntimeError(f"Grup çakışması: {sg}")

        w, h = SIZES[(i - 1) % len(SIZES)]
        q = BASE_QUALITIES[(i - 1) % len(BASE_QUALITIES)]
        resized = cv2.resize(raw_img, (w, h), interpolation=cv2.INTER_AREA)
        idx_counter += 1
        out_path = OUT_DIR / f"hq_{idx_counter:04d}_id{pid}_q{q}.jpg"
        out_path.write_bytes(_encode_jpeg(resized, q))
        new_manifest_rows.append(
            {
                "image_id": f"hq_{idx_counter:04d}",
                "path": out_path.as_posix(),
                "label": "0",
                "source_group": sg,
                "edit_type": "native_highq_clean",
                "width": str(w),
                "height": str(h),
                "split": "train",
            }
        )

        # First 100 sources also get a clean 640x800 portrait high-Q variant (same source_group)
        if i <= PORTRAIT_VARIANTS:
            rh, rw = raw_img.shape[:2]
            # Center crop 4:5 portrait ratio
            cw = int(min(rw, rh * 0.8))
            ch = int(min(rh, cw / 0.8))
            x0 = (rw - cw) // 2
            y0 = (rh - ch) // 2
            cropped = cv2.resize(raw_img[y0 : y0 + ch, x0 : x0 + cw], (640, 800), interpolation=cv2.INTER_AREA)
            pq = PORTRAIT_QUALITIES[(i - 1) % len(PORTRAIT_QUALITIES)]
            idx_counter += 1
            p_path = OUT_DIR / f"hq_{idx_counter:04d}_id{pid}_pq{pq}.jpg"
            p_path.write_bytes(_encode_jpeg(cropped, pq))
            new_manifest_rows.append(
                {
                    "image_id": f"hq_{idx_counter:04d}",
                    "path": p_path.as_posix(),
                    "label": "0",
                    "source_group": sg,
                    "edit_type": "native_highq_clean",
                    "width": "640",
                    "height": "800",
                    "split": "train",
                }
            )

    print(f"Üretilen yüksek kaliteli temiz train görseli: {len(new_manifest_rows)} JPEG (kaynak={len(selected)}, portre varyant={min(PORTRAIT_VARIANTS, len(selected))})")

    # Extract V3 features in parallel ONLY for the new clean train photos
    tasks = [
        ({col: rec[col] for col in META_COLUMNS}, str(Path(rec["path"])))
        for rec in new_manifest_rows
    ]
    new_feat_rows: list[dict[str, Any]] = []
    t_ext = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init_feature_worker) as pool:
        for idx, row in enumerate(pool.map(_extract_one_feature_row, tasks, chunksize=8), start=1):
            new_feat_rows.append(row)
            if idx == 1 or idx % 100 == 0 or idx == len(tasks):
                print(f"  [{idx}/{len(tasks)}] {row['image_id']} | {time.perf_counter()-t_ext:.1f}s")

    new_train_df = pd.DataFrame(new_feat_rows, columns=CACHE_COLUMNS)
    train_df = pd.concat([existing_train_df, new_train_df], ignore_index=True)

    _validate_cached_df(train_df, "train")
    _validate_cached_df(test_df, "test")
    _validate_cached_df(stress_df, "stress_test")

    full_manifest = existing_manifest + new_manifest_rows
    # Final leakage guard
    tr_g = {r["source_group"] for r in full_manifest if r["split"] == "train"}
    te_g = {r["source_group"] for r in full_manifest if r["split"] == "test"}
    assert not (tr_g & te_g), f"Grup sızıntısı: {tr_g & te_g}"

    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        writer.writerows(full_manifest)

    train_df.to_csv(CACHE_DIR / TRAIN_CACHE_FILENAME, index=False, encoding="utf-8")
    test_df.to_csv(CACHE_DIR / TEST_CACHE_FILENAME, index=False, encoding="utf-8")
    stress_df.to_csv(CACHE_DIR / STRESS_CACHE_FILENAME, index=False, encoding="utf-8")

    meta_path = CACHE_DIR / CACHE_META_FILENAME
    meta_out = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "vision_mode": get_vision_mode(),
        "feature_names": list(FEATURE_NAMES),
        "manifest_sha256": _sha256_file(MANIFEST_PATH),
        "manifest_path": str(MANIFEST_PATH),
        "row_counts": {
            "train": int(len(train_df)),
            "test": int(len(test_df)),
            "stress_test": int(len(stress_df)),
        },
        "native_highq_clean_added": len(new_manifest_rows),
        "group_overlap_train_test": 0,
    }
    meta_path.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Tamamlandı ({time.perf_counter()-t0:.1f}s) | row_counts={meta_out['row_counts']} | labels={train_df['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
