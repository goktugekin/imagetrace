"""Download and zero-leakage split real-world ThaneJoss/IMD2020 dataset for ImageTrace V5.0.

Downloads all 8 parquet shards (~2.0 GB) into data/imd2020_v5/shards/, encodes BOTH
real (label=0) and tampered (label=1) identically as matched RGB JPEGs across
Q in (78, 84, 90, 95) to eliminate any PNG-vs-JPEG shortcut, clusters related images
by filename prefix AND 16x16 thumbnail cosine similarity (> 0.94) via Union-Find,
and splits strictly 80% train / 20% test using StratifiedGroupKFold(n_splits=5).

Outputs:
  data/imd2020_v5/images/<split>/<label_name>/<id>.jpg
  data/imd2020_v5/imd2020_manifest.csv
  data/imd2020_v5/imd2020_exam_200.csv  (locked real-world held-out exam strictly from split=='test')
"""

from __future__ import annotations

import csv
import gc
import hashlib
import io
import os
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = DATA_DIR / "imd2020_v5"
SHARDS_DIR = OUT_DIR / "shards"
IMAGES_DIR = OUT_DIR / "images"
MANIFEST_PATH = OUT_DIR / "imd2020_manifest.csv"
EXAM_200_PATH = OUT_DIR / "imd2020_exam_200.csv"
FINAL_DEMOS_DIR = REPO_ROOT.parent / "ImageTrace-Final" / "ImageTrace" / "demo_samples"

BASE_URL = "https://huggingface.co/datasets/ThaneJoss/IMD2020/resolve/refs%2Fconvert%2Fparquet/imd2020/full"
SHARD_NAMES = [f"{i:04d}.parquet" for i in range(8)]
MATCHED_QUALS = (78, 84, 90, 95)
COSINE_THR = 0.94
SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_image_bytes(val: Any) -> bytes | None:
    if val is None:
        return None
    if isinstance(val, dict):
        b = val.get("bytes")
        if isinstance(b, (bytes, bytearray, memoryview)):
            return bytes(b)
        p = val.get("path")
        if p and Path(p).is_file():
            return Path(p).read_bytes()
        return None
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val)
    return None


def download_shards() -> list[Path]:
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name in SHARD_NAMES:
        dest = SHARDS_DIR / name
        if dest.is_file() and dest.stat().st_size > 100_000_000:
            print(f"[Shard HIT] {name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            paths.append(dest)
            continue
        url = f"{BASE_URL}/{name}"
        tmp = dest.with_suffix(".parquet.part")
        print(f"[Shard DL]  {name} <- {url}", flush=True)
        t0 = time.time()
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                existing = tmp.stat().st_size if tmp.is_file() else 0
                headers = {"User-Agent": "Mozilla/5.0"}
                if existing > 0:
                    headers["Range"] = f"bytes={existing}-"
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (existing > 0 and status == 206) else "wb"
                    if mode == "wb":
                        existing = 0
                    total = resp.headers.get("Content-Length")
                    total_bytes = (existing + int(total)) if total and total.isdigit() else None
                    done = existing
                    last_pct = -1
                    with tmp.open(mode) as fh:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            fh.write(chunk)
                            done += len(chunk)
                            if total_bytes:
                                pct = int(done * 100 / total_bytes)
                                if pct >= last_pct + 25:
                                    last_pct = pct
                                    print(f"    {name}: {pct}% ({done/1e6:.1f}/{total_bytes/1e6:.1f} MB)", flush=True)
                if tmp.stat().st_size < 100_000_000:
                    raise RuntimeError(f"Downloaded shard {name} too small: {tmp.stat().st_size} bytes")
                tmp.replace(dest)
                print(f"  [OK] {name} ({dest.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f"  [Retry {attempt}/3] {name}: {exc}", flush=True)
                time.sleep(3 * attempt)
        if last_err is not None:
            raise RuntimeError(f"Failed downloading {name}: {last_err}") from last_err
        paths.append(dest)
    return paths


def collect_external_sacred_shas() -> set[str]:
    shas: set[str] = set()
    bench_csv = DATA_DIR / "independent_benchmark_v4" / "benchmark_manifest.csv"
    if bench_csv.is_file():
        df_b = pd.read_csv(bench_csv)
        shas.update(df_b["sha256"].astype(str).tolist())
    df10k_csv = DATA_DIR / "dataset_10k_v4" / "manifest.csv"
    if df10k_csv.is_file():
        df10k = pd.read_csv(df10k_csv)
        shas.update(df10k[df10k["split"] == "test"]["sha256"].astype(str).tolist())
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
                shas.add(sha256_bytes(p.read_bytes()))
    return shas


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def base_prefix_key(filename_source_id: str) -> str:
    s = str(filename_source_id).strip().lower()
    s = re.sub(r"(_orig|_fake(_\d+)?|_\d+)$", "", s)
    return s


def encode_rgb_jpeg(rgb: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(
        buf, format="JPEG", quality=int(quality), subsampling=2, optimize=False
    )
    return buf.getvalue()


def main() -> None:
    t0 = time.time()
    shard_paths = download_shards()
    sacred_shas = collect_external_sacred_shas()
    print(f"[Exclusions] Loaded {len(sacred_shas)} sacred benchmark/test SHA-256 hashes", flush=True)

    # First pass: load metadata + compute 16x16 normalized RGB vectors and raw JPEG-encoded bytes?
    # To keep RAM modest, store only small thumbnails + metadata first, OR save to staging JPEGs first and move after clustering.
    stage_dir = OUT_DIR / "_staging"
    stage_dir.mkdir(parents=True, exist_ok=True)
    if IMAGES_DIR.exists():
        import shutil
        shutil.rmtree(IMAGES_DIR)

    records: list[dict[str, Any]] = []
    thumbs: list[np.ndarray] = []
    seen_out_shas: set[str] = set()
    qual_cursor = 0
    skipped_sacred = 0
    skipped_dup = 0
    skipped_bad = 0

    print("[Pass 1] Decoding parquet shards, matched-JPEG encoding, and computing 16x16 thumbs ...", flush=True)
    for sp in shard_paths:
        pf = pq.ParquetFile(sp)
        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i, columns=["image", "sample_id", "label", "filename_source_id"])
            df = tbl.to_pandas()
            del tbl
            for _, row in df.iterrows():
                raw = extract_image_bytes(row["image"])
                if raw is None:
                    skipped_bad += 1
                    continue
                if sha256_bytes(raw) in sacred_shas:
                    skipped_sacred += 1
                    continue
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                except Exception:
                    skipped_bad += 1
                    continue
                h, w = rgb.shape[:2]
                if min(h, w) < 128:
                    skipped_bad += 1
                    continue

                label = int(row["label"])
                assert label in (0, 1)
                q = MATCHED_QUALS[qual_cursor % len(MATCHED_QUALS)]
                qual_cursor += 1
                jpg_bytes = encode_rgb_jpeg(rgb, q)
                out_sha = sha256_bytes(jpg_bytes)
                if out_sha in sacred_shas:
                    skipped_sacred += 1
                    continue
                if out_sha in seen_out_shas:
                    skipped_dup += 1
                    continue
                seen_out_shas.add(out_sha)

                idx = len(records)
                fsid = str(row["filename_source_id"])
                safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", fsid)[:48]
                rid = f"imd_{idx:04d}_{safe_id}"
                stage_path = stage_dir / f"{rid}.jpg"
                stage_path.write_bytes(jpg_bytes)

                # Normalized 16x16 RGB thumbnail vector for cross-ID clustering
                th = cv2.resize(rgb, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
                th = th - th.mean()
                norm = float(np.linalg.norm(th))
                th = th / norm if norm > 1e-6 else np.zeros_like(th)
                thumbs.append(th)

                records.append(
                    {
                        "id": rid,
                        "stage_path": str(stage_path),
                        "label": label,
                        "sample_id": str(row["sample_id"]),
                        "filename_source_id": fsid,
                        "prefix_key": base_prefix_key(fsid),
                        "jpeg_quality": int(q),
                        "sha256": out_sha,
                        "width": int(w),
                        "height": int(h),
                    }
                )
            del df
        gc.collect()
        print(f"  parsed {sp.name}: kept={len(records)} bad={skipped_bad} dup={skipped_dup} sacred={skipped_sacred}", flush=True)

    n = len(records)
    print(f"[Clustering] Building Union-Find clusters for {n} images (prefix + cosine>{COSINE_THR}) ...", flush=True)
    uf = UnionFind(n)

    # 1. Merge by filename prefix key
    by_prefix: dict[str, int] = {}
    for i, rec in enumerate(records):
        pk = rec["prefix_key"]
        if pk and pk in by_prefix:
            uf.union(i, by_prefix[pk])
        elif pk:
            by_prefix[pk] = i

    # 2. Merge by normalized 16x16 RGB thumbnail cosine similarity > 0.94
    M = np.stack(thumbs, axis=0).astype(np.float32)  # (N, 768)
    norms = np.linalg.norm(M, axis=1)
    valid = norms > 0.5
    sim_merges = 0
    # Compute in row blocks for clean memory usage
    bs = 512
    for start in range(0, n, bs):
        end = min(n, start + bs)
        S = M[start:end] @ M.T  # (bs, N)
        # Only upper triangle to avoid double work
        for bi in range(end - start):
            i = start + bi
            if not valid[i]:
                continue
            row_s = S[bi]
            hits = np.where((row_s > COSINE_THR) & valid)[0]
            for j in hits:
                if j > i:
                    if uf.find(i) != uf.find(j):
                        uf.union(i, int(j))
                        sim_merges += 1

    roots = [uf.find(i) for i in range(n)]
    unique_roots = {r: f"imd_sc_{k:04d}" for k, r in enumerate(sorted(set(roots)))}
    for i, rec in enumerate(records):
        rec["scene_cluster"] = unique_roots[roots[i]]

    cluster_counts = Counter(r["scene_cluster"] for r in records)
    max_cluster_size = max(cluster_counts.values())
    print(f"  clusters={len(unique_roots)}, visual_sim_merges={sim_merges}, max_cluster={max_cluster_size}", flush=True)

    # StratifiedGroupKFold(5) -> fold 0 = test (~20%), folds 1..4 = train (~80%)
    y = np.array([r["label"] for r in records], dtype=int)
    groups = np.array([r["scene_cluster"] for r in records])

    # Guard against any giant cluster causing extreme imbalance (report top 5 sizes)
    top5 = cluster_counts.most_common(5)
    print(f"  top5 clusters: {top5}", flush=True)
    # Try multiple seeds to pick the cleanest balanced ~20% test split (zero leakage!)
    best_split = None
    best_err = 1e9
    for s in (42, 43, 44, 45, 46):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        tr_i, te_i = next(sgkf.split(np.zeros(n), y, groups))
        te_real = int((y[te_i] == 0).sum())
        te_fake = int((y[te_i] == 1).sum())
        err = abs(te_real - 0.20 * (y == 0).sum()) / max(1, 0.20 * (y == 0).sum()) + abs(te_fake - 0.20 * (y == 1).sum()) / max(1, 0.20 * (y == 1).sum())
        if err < best_err:
            best_err = err
            best_split = (tr_i, te_i, s)

    assert best_split is not None
    tr_i, te_i, chosen_seed = best_split
    split_arr = np.array(["train"] * n, dtype=object)
    split_arr[te_i] = "test"

    # Move staging JPEGs into final structured folders
    manifest_rows: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        sp = str(split_arr[i])
        label_name = "real" if rec["label"] == 0 else "tampered"
        dst_dir = IMAGES_DIR / sp / label_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / f"{rec['id']}.jpg"
        Path(rec["stage_path"]).replace(dst_path)
        manifest_rows.append(
            {
                "id": rec["id"],
                "path": dst_path.relative_to(REPO_ROOT).as_posix(),
                "label": rec["label"],
                "split": sp,
                "scene_cluster": rec["scene_cluster"],
                "filename_source_id": rec["filename_source_id"],
                "jpeg_quality": rec["jpeg_quality"],
                "sha256": rec["sha256"],
                "width": rec["width"],
                "height": rec["height"],
            }
        )

    # Clean empty staging dir
    try:
        stage_dir.rmdir()
    except OSError:
        pass

    df_m = pd.DataFrame(manifest_rows)
    df_m.to_csv(MANIFEST_PATH, index=False)

    # Strict leakage assertions
    tr_clusters = set(df_m[df_m["split"] == "train"]["scene_cluster"])
    te_clusters = set(df_m[df_m["split"] == "test"]["scene_cluster"])
    tr_shas = set(df_m[df_m["split"] == "train"]["sha256"])
    te_shas = set(df_m[df_m["split"] == "test"]["sha256"])
    assert (tr_clusters & te_clusters) == set(), "Cluster leakage between IMD2020 train & test!"
    assert (tr_shas & te_shas) == set(), "SHA leakage between IMD2020 train & test!"
    assert ((tr_shas | te_shas) & sacred_shas) == set(), "SHA leakage with sacred benchmarks!"

    # Build locked balanced 200-image real-world held-out exam strictly from split == 'test'
    rng = random.Random(SEED)
    te_real_df = df_m[(df_m["split"] == "test") & (df_m["label"] == 0)].sort_values("id")
    te_fake_df = df_m[(df_m["split"] == "test") & (df_m["label"] == 1)].sort_values("id")
    n_exam_real = min(80, len(te_real_df))
    n_exam_fake = 200 - n_exam_real
    assert len(te_fake_df) >= n_exam_fake, f"Not enough test tampered rows: {len(te_fake_df)} < {n_exam_fake}"
    exam_real = te_real_df.sample(n=n_exam_real, random_state=SEED) if len(te_real_df) > n_exam_real else te_real_df
    exam_fake = te_fake_df.sample(n=n_exam_fake, random_state=SEED)
    df_exam = pd.concat([exam_real, exam_fake], ignore_index=True).sort_values(["label", "id"]).reset_index(drop=True)
    df_exam.to_csv(EXAM_200_PATH, index=False)

    tr_c = Counter(df_m[df_m["split"] == "train"]["label"])
    te_c = Counter(df_m[df_m["split"] == "test"]["label"])
    ex_c = Counter(df_exam["label"])
    print(
        f"\n[IMD2020 V5 READY] elapsed={time.time()-t0:.1f}s (split_seed={chosen_seed})\n"
        f"  total:    {len(df_m)} images\n"
        f"  train:    real={tr_c[0]}, tampered={tr_c[1]} (total={sum(tr_c.values())})\n"
        f"  test:     real={te_c[0]}, tampered={te_c[1]} (total={sum(te_c.values())})\n"
        f"  exam_200: real={ex_c[0]}, tampered={ex_c[1]} (total={len(df_exam)})\n"
        f"  leakage:  0 cluster / 0 sha overlap with train, test, or sacred benchmarks!\n"
        f"  manifest: {MANIFEST_PATH}\n"
        f"  exam_200: {EXAM_200_PATH}"
    )


if __name__ == "__main__":
    main()
