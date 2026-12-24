"""Remove anime/illustration/suggestive AI checkpoints from dataset_10k_v4 and replace 1-for-1.

Fixes partial rep_* cleanup safely, checks uniqueness via SHA-256 (not non-unique image_name),
replaces flagged rows with photorealistic SFW (nsfw_flag == False) images from cached shards
(HFCF_small_65, HFCF_small_66, HFCF_small_68) encoded at MATCHED_QUALS = (78, 84, 90, 95).
Rebuilds manifest.csv, KAYNAKLAR_VE_OZET.md, ornek_kolaj_inceleme.jpg, and the ZIP.
"""

from __future__ import annotations

import gc
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_10k_dataset_zip import (
    HF_DATASET_URL,
    HF_SHARDS_DIR,
    MATCHED_QUALS,
    OUT_DIR,
    PARQUET_COLS,
    SEED,
    ZIP_PATH,
    _round_robin_indices,
    assign_leak_free_splits,
    build_collage,
    collect_exclusions,
    create_zip,
    decode_pil_bytes,
    encode_rgb_jpeg,
    is_valid_cv_jpeg,
    sha256_bytes,
    write_manifest,
    write_summary_md,
)

BLACKLIST_KEYWORDS: tuple[str, ...] = (
    "hentai",
    "anime",
    "animagine",
    "cartoon",
    "coloring",
    "disney",
    "waifu",
    "manga",
    "logo",
    "chibi",
    "pixel",
    "comic",
    "vector",
    "3d-cartoon",
    "anything",
    "anylora",
    "meina",
    "toonyou",
    "counterfeit",
    "nsfw",
    "porn",
    "explicit",
    "orange",
    "rev-animated",
    "revanimated",
    "sketch",
    "illustration",
    "furry",
    "simpsons",
    "ui-icons",
    "t-shirt",
    "bluepencil",
    "kohaku",
    "oak-good",
    "darksushimix",
    "acorn-is-boning",
    "corneos",
    "7th-heaven",
    "opiate",
)


def is_blacklisted_model(model_name: str) -> bool:
    low = str(model_name or "").lower()
    if low in {"none", "stylegan2", "stylegan3", "gansformer", "vqdiffusion", "projectedgan"}:
        return False
    return any(kw in low for kw in BLACKLIST_KEYWORDS)


def _next_seq(dest_dir: Path) -> int:
    existing_nums = []
    for f in dest_dir.glob("*.jpg"):
        m = re.match(r"^(\d+)_", f.name)
        if m:
            existing_nums.append(int(m.group(1)))
    return max(existing_nums, default=0)


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED + 2026)

    # Remove any partial rep_* files left over from an aborted earlier run
    for old_rep in (OUT_DIR / "03_yapay_zeka_2100").rglob("*_rep_*.jpg"):
        old_rep.unlink(missing_ok=True)

    manifest_path = OUT_DIR / "manifest.csv"
    df = pd.read_csv(manifest_path)
    assert len(df) == 10000, f"Expected 10000 rows, got {len(df)}"

    excluded_sha, _, _ = collect_exclusions()

    ai_mask = df["category"] == "yapay_zeka"
    bad_mask = ai_mask & df["generator_model"].apply(is_blacklisted_model)
    bad_rows = df.loc[bad_mask].copy()
    print(f"[Audit] Found {len(bad_rows)} blacklisted AI rows:")
    for model, cnt in Counter(bad_rows["generator_model"]).most_common():
        print(f"  - {model}: {cnt}")

    need_by_sub = Counter(bad_rows["subcategory"].tolist())
    print("[Need replacement]:", dict(need_by_sub))

    for rel_p in bad_rows["rel_path"].tolist():
        p = OUT_DIR / rel_p
        if p.exists():
            p.unlink()

    kept_df = df.loc[~bad_mask].copy().reset_index(drop=True)
    # Verify all kept files exist
    missing = [r for r in kept_df["rel_path"] if not (OUT_DIR / r).exists()]
    assert not missing, f"Missing kept files: {missing[:5]}"

    seen_sha = set(excluded_sha) | set(kept_df["sha256"].tolist())
    # Track exact (source_origin, model_name) pairs so identical generic filenames across models don't collide
    seen_origin_model = set(zip(kept_df["source_origin"].astype(str), kept_df["generator_model"].astype(str)))
    seen_origin_model |= set(zip(bad_rows["source_origin"].astype(str), bad_rows["generator_model"].astype(str)))

    records: list[dict[str, Any]] = []
    for rec in kept_df.to_dict(orient="records"):
        rec["_raw_tags"] = [str(rec["source_group"])]
        records.append(rec)

    qual_idx = 0
    new_records: list[dict[str, Any]] = []

    def _fill_from_shard(
        shard_name: str,
        subcategory: str,
        rel_dir: str,
        quota: int,
        prefer_models: tuple[str, ...] = (),
        fallback_all_models: bool = False,
    ) -> int:
        nonlocal qual_idx
        if quota <= 0:
            return 0
        shard_path = HF_SHARDS_DIR / shard_name
        print(f"[Replace] Loading {shard_path.name} for up to {quota} {subcategory} ...")
        table = pq.read_table(shard_path, columns=PARQUET_COLS)
        sdf = table.to_pandas()
        del table

        mask = (sdf["label"] == 1) & (~sdf["nsfw_flag"].fillna(True).astype(bool))
        sub = sdf.loc[mask]
        sub = sub.loc[~sub["model_name"].fillna("").apply(is_blacklisted_model)]

        if prefer_models:
            pm_mask = sub["model_name"].isin(prefer_models)
            first = sub.index[pm_mask].tolist()
            rng.shuffle(first)
            if fallback_all_models:
                rest = sub.index[~pm_mask].tolist()
                rng.shuffle(rest)
                ordered = first + rest
            else:
                ordered = first
        else:
            photo_terms = ("realistic", "photo", "real", "epic", "juggernaut", "vision", "protovision", "cyber", "majic", "dreamshaper", "icbinp")
            photo_mask = sub["model_name"].fillna("").str.lower().apply(
                lambda s: any(t in s for t in photo_terms)
            )
            ordered = _round_robin_indices(sub.loc[photo_mask], "model_name", rng) + _round_robin_indices(
                sub.loc[~photo_mask], "model_name", rng
            )

        dest_dir = OUT_DIR / rel_dir
        seq = _next_seq(dest_dir)
        added = 0
        for idx in ordered:
            if added >= quota:
                break
            row = sub.loc[idx]
            model_name = str(row["model_name"] or "unknown")
            if is_blacklisted_model(model_name):
                continue
            img_name = str(row["image_name"] or f"rep_{idx}")
            origin = f"{shard_name}::{img_name}"
            if (origin, model_name) in seen_origin_model:
                continue
            raw_img = row["image_data"]
            if not isinstance(raw_img, (bytes, bytearray, memoryview)):
                continue
            try:
                im = decode_pil_bytes(bytes(raw_img))
                if min(im.size) < 128:
                    continue
                q = MATCHED_QUALS[qual_idx % len(MATCHED_QUALS)]
                qual_idx += 1
                out_bytes = encode_rgb_jpeg(im, q)
            except Exception:
                continue
            ok, w, h = is_valid_cv_jpeg(out_bytes)
            if not ok:
                continue
            out_sha = sha256_bytes(out_bytes)
            if out_sha in seen_sha:
                continue

            seen_sha.add(out_sha)
            seen_origin_model.add((origin, model_name))
            seq += 1
            short_m = model_name.replace("/", "_")[:24]
            safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"rep_{short_m}_{Path(img_name).stem}").strip("_")[:60]
            out_name = f"{seq:04d}_{safe_stem}.jpg"
            rel_path = f"{rel_dir}/{out_name}"
            (OUT_DIR / rel_path).write_bytes(out_bytes)

            if model_name in {"StyleGAN3", "Gansformer", "StyleGAN2", "VQDiffusion", "ProjectedGAN"}:
                grp_tag = f"cf_{shard_name}_{idx}"
            else:
                grp_tag = f"cf_model:{model_name.lower()}"

            new_records.append(
                {
                    "rel_path": rel_path,
                    "label": 1,
                    "category": "yapay_zeka",
                    "subcategory": subcategory,
                    "source_dataset": f"CommunityForensics-Small ({shard_name.replace('.parquet', '')}, photoreal clean)",
                    "source_url": HF_DATASET_URL,
                    "source_origin": origin,
                    "generator_model": model_name,
                    "jpeg_quality": str(q),
                    "width": int(w),
                    "height": int(h),
                    "file_bytes": len(out_bytes),
                    "sha256": out_sha,
                    "_raw_tags": [grp_tag],
                }
            )
            added += 1

        del sdf, sub
        gc.collect()
        print(f"  [Replace DONE] {shard_name} -> {subcategory}: +{added}/{quota}")
        return added

    # Refill latent_diffusion_sdxl (prefer shard 65 photoreal, top up from shard 66 SDXL & shard 68 VQDiffusion)
    need_ld = need_by_sub.get("latent_diffusion_sdxl", 0)
    if need_ld > 0:
        got = _fill_from_shard(
            "HFCF_small_65.parquet",
            "latent_diffusion_sdxl",
            "03_yapay_zeka_2100/latent_diffusion_sdxl",
            need_ld,
        )
        need_ld -= got
        if need_ld > 0:
            got2 = _fill_from_shard(
                "HFCF_small_66.parquet",
                "latent_diffusion_sdxl",
                "03_yapay_zeka_2100/latent_diffusion_sdxl",
                need_ld,
                prefer_models=("stablediffusionapi/dreamshaperxlturbov21fix5", "stablediffusionapi/icbinp-seco", "stablediffusionapi/sdxl-unstable-diffusers-v", "stablediffusionapi/miasmav3", "stablediffusionapi/ultraspice"),
            )
            need_ld -= got2
        if need_ld > 0:
            got3 = _fill_from_shard(
                "HFCF_small_68.parquet",
                "latent_diffusion_sdxl",
                "03_yapay_zeka_2100/latent_diffusion_sdxl",
                need_ld,
                prefer_models=("VQDiffusion", "StyleGAN2"),
            )
            need_ld -= got3
        assert need_ld == 0, f"Still short {need_ld} latent_diffusion_sdxl images!"

    # Refill stylegan3_gansformer using clean StyleGAN3/Gansformer
    need_s66 = need_by_sub.get("stylegan3_gansformer", 0)
    if need_s66 > 0:
        got = _fill_from_shard(
            "HFCF_small_66.parquet",
            "stylegan3_gansformer",
            "03_yapay_zeka_2100/stylegan3_gansformer",
            need_s66,
            prefer_models=("StyleGAN3", "Gansformer"),
        )
        assert got == need_s66, f"Short stylegan3_gansformer: {got}/{need_s66}"

    # Refill stylegan2_vqdiffusion if any
    need_s68 = need_by_sub.get("stylegan2_vqdiffusion", 0)
    if need_s68 > 0:
        got = _fill_from_shard(
            "HFCF_small_68.parquet",
            "stylegan2_vqdiffusion",
            "03_yapay_zeka_2100/stylegan2_vqdiffusion",
            need_s68,
            prefer_models=("StyleGAN2", "VQDiffusion"),
        )
        assert got == need_s68

    records.extend(new_records)
    assert len(records) == 10000, f"Expected 10000 records, got {len(records)}"

    assign_leak_free_splits(records, seed=SEED)

    cats = Counter(r["category"] for r in records)
    assert cats == {"gercek": 3000, "klasik_manipule": 4900, "yapay_zeka": 2100}, cats
    shas = {r["sha256"] for r in records}
    assert len(shas) == 10000, f"Duplicate sha256: {len(shas)}"
    assert len(shas & excluded_sha) == 0
    bad_after = [r["generator_model"] for r in records if r["category"] == "yapay_zeka" and is_blacklisted_model(r["generator_model"])]
    assert not bad_after, f"Remaining blacklisted models: {bad_after}"
    tr_g = {r["source_group"] for r in records if r["split"] == "train"}
    te_g = {r["source_group"] for r in records if r["split"] == "test"}
    assert tr_g.isdisjoint(te_g)

    write_manifest(records)
    build_collage(records, seed=SEED + 1)
    payload_bytes = sum(p.stat().st_size for p in OUT_DIR.rglob("*") if p.is_file())
    est_zip_mb = (payload_bytes + len(records) * 180) / 1e6
    write_summary_md(records, zip_size_mb=est_zip_mb)
    create_zip()

    print(
        f"[CLEAN V4 DONE] Replaced {len(new_records)} non-photo AI rows in {time.time() - t0:.1f}s. "
        f"ZIP={ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)"
    )


if __name__ == "__main__":
    main()
