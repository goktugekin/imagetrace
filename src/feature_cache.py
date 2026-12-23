"""Shared feature caching and schema-validation layer for ImageTrace (Adim 2.1).

Extracts the 21 V2 features once per image from ``manifest.csv`` and persists
``features_train.csv``, ``features_test.csv``, optional ``features_stress.csv``,
and ``features_cache_meta.json``. Automatically invalidates stale caches when
the manifest hash, schema version, feature order, or vision mode changes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import pandas as pd

from src.vision_bridge import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_features,
    get_vision_mode,
)

DEFAULT_MANIFEST_PATH = Path("data/manifest.csv")
DEFAULT_CACHE_DIR = Path("data")
META_COLUMNS: tuple[str, ...] = (
    "image_id",
    "path",
    "label",
    "source_group",
    "edit_type",
    "split",
)
CACHE_COLUMNS: tuple[str, ...] = META_COLUMNS + FEATURE_NAMES
CACHE_META_FILENAME = "features_cache_meta.json"
TRAIN_CACHE_FILENAME = "features_train.csv"
TEST_CACHE_FILENAME = "features_test.csv"
STRESS_CACHE_FILENAME = "features_stress.csv"


@dataclass(frozen=True)
class FeatureCacheBundle:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    stress_df: pd.DataFrame | None
    meta: dict[str, Any]
    rebuilt: bool
    rebuild_reason: str | None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _expected_meta_signature(manifest_path: Path) -> dict[str, Any]:
    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "vision_mode": get_vision_mode(),
        "feature_names": list(FEATURE_NAMES),
        "manifest_sha256": _sha256_file(manifest_path),
    }


def _validate_cached_df(df: pd.DataFrame, split_name: str) -> None:
    if tuple(df.columns) != CACHE_COLUMNS:
        raise ValueError(
            f"'{split_name}' önbellek sütunları beklenen şemayla uyuşmuyor."
        )
    if df.empty:
        return
    labels = set(df["label"].astype(int).unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"'{split_name}' önbelleğinde geçersiz etiketler bulundu: {labels}")
    extract_feature_matrix(df, FEATURE_NAMES)


def extract_feature_matrix(
    df: pd.DataFrame,
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> pd.DataFrame:
    """Return a clean float64 DataFrame containing strictly ordered finite feature columns."""
    names = list(feature_names)
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise ValueError(f"Özellik matrisinde eksik sütunlar: {', '.join(missing)}")

    x_df = df[names].astype(np.float64).copy()
    if not np.isfinite(x_df.to_numpy()).all():
        raise ValueError("Özellik matrisinde sonlu olmayan değer (NaN/Inf) bulundu.")
    return x_df


def _check_cache_status(
    cache_dir: Path,
    expected_sig: dict[str, Any],
    *,
    expect_stress: bool,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    train_path = cache_dir / TRAIN_CACHE_FILENAME
    test_path = cache_dir / TEST_CACHE_FILENAME
    stress_path = cache_dir / STRESS_CACHE_FILENAME
    meta_path = cache_dir / CACHE_META_FILENAME

    if not (train_path.is_file() and test_path.is_file() and meta_path.is_file()):
        return False, "missing_cache", None
    if expect_stress and not stress_path.is_file():
        return False, "missing_cache", None

    try:
        cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "corrupt_cache", None

    if cached_meta.get("schema_version") != expected_sig["schema_version"]:
        return False, "schema_version_changed", cached_meta
    if cached_meta.get("vision_mode") != expected_sig["vision_mode"]:
        return False, "vision_mode_changed", cached_meta
    if cached_meta.get("feature_names") != expected_sig["feature_names"]:
        return False, "feature_names_changed", cached_meta
    if cached_meta.get("manifest_sha256") != expected_sig["manifest_sha256"]:
        return False, "manifest_changed", cached_meta

    return True, None, cached_meta


def _load_manifest(manifest_path: Path) -> pd.DataFrame:
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest dosyası bulunamadı: {manifest_path}. "
            "Önce `python -m src.dataset_prep` çalıştırarak manifest üretin."
        )
    df = pd.read_csv(manifest_path)
    missing = [col for col in META_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Manifest içinde eksik sütunlar: {', '.join(missing)}")
    return df


def _resolve_image_path(raw_path: str, manifest_path: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute() or path.is_file():
        return path
    alt = manifest_path.parent.parent / path
    if alt.is_file():
        return alt
    return path


def _init_feature_worker() -> None:
    """Prevent OpenCV thread oversubscription across worker processes."""
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass


def _extract_one_feature_row(args: tuple[dict[str, Any], str]) -> dict[str, Any]:
    record, img_path_str = args
    feats = extract_features(img_path_str)
    row: dict[str, Any] = {col: record[col] for col in META_COLUMNS}
    row["label"] = int(row["label"])
    row.update(feats)
    return row


def ensure_feature_cache(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    force: bool = False,
    verbose: bool = True,
    workers: int = 1,
) -> FeatureCacheBundle:
    """Load validated cached features or rebuild them from manifest.csv when stale."""
    manifest_df = _load_manifest(manifest_path)
    expected_sig = _expected_meta_signature(manifest_path)
    expect_stress = bool((manifest_df["split"] == "stress_test").any())

    train_path = cache_dir / TRAIN_CACHE_FILENAME
    test_path = cache_dir / TEST_CACHE_FILENAME
    stress_path = cache_dir / STRESS_CACHE_FILENAME
    meta_path = cache_dir / CACHE_META_FILENAME

    if force:
        rebuild_reason: str | None = "force"
    else:
        is_valid, rebuild_reason, cached_meta = _check_cache_status(
            cache_dir, expected_sig, expect_stress=expect_stress
        )
        if is_valid and cached_meta is not None:
            try:
                train_df = pd.read_csv(train_path)
                test_df = pd.read_csv(test_path)
                _validate_cached_df(train_df, "train")
                _validate_cached_df(test_df, "test")
                stress_df: pd.DataFrame | None = None
                if expect_stress:
                    stress_df = pd.read_csv(stress_path)
                    _validate_cached_df(stress_df, "stress_test")
                return FeatureCacheBundle(
                    train_df=train_df,
                    test_df=test_df,
                    stress_df=stress_df,
                    meta=cached_meta,
                    rebuilt=False,
                    rebuild_reason=None,
                )
            except (OSError, ValueError, pd.errors.ParserError):
                rebuild_reason = "corrupt_cache"

    if verbose:
        print(f"Özellik önbelleği yeniden üretiliyor (sebep: {rebuild_reason})...")

    rows: list[dict[str, Any]] = []
    records = manifest_df.to_dict(orient="records")
    total = len(records)
    progress_every = 250 if total >= 500 else 10
    effective_workers = max(1, int(workers))
    tasks = [
        ({col: rec[col] for col in META_COLUMNS}, str(_resolve_image_path(str(rec["path"]), manifest_path)))
        for rec in records
    ]
    t_start = time.perf_counter()

    if effective_workers > 1 and total > 1:
        if verbose:
            print(f"  Paralel çıkarım başlatıldı: {total} görüntü, {effective_workers} worker")
        with ProcessPoolExecutor(
            max_workers=effective_workers,
            initializer=_init_feature_worker,
        ) as executor:
            chunksize = 8 if total >= 500 else 1
            for idx, row in enumerate(
                executor.map(_extract_one_feature_row, tasks, chunksize=chunksize),
                start=1,
            ):
                rows.append(row)
                if verbose and (idx == 1 or idx % progress_every == 0 or idx == total):
                    elapsed = time.perf_counter() - t_start
                    rate = idx / max(elapsed, 1e-6)
                    eta = (total - idx) / max(rate, 1e-6)
                    print(
                        f"  [{idx}/{total}] {row['image_id']} | "
                        f"{elapsed:.1f}s geçti | ~{eta:.1f}s kaldı"
                    )
    else:
        for idx, (rec, img_path_str) in enumerate(tasks, start=1):
            row = _extract_one_feature_row((rec, img_path_str))
            rows.append(row)
            if verbose and (idx == 1 or idx % progress_every == 0 or idx == total):
                print(f"  [{idx}/{total}] {rec['image_id']} -> {rec['path']}")

    full_df = pd.DataFrame(rows, columns=CACHE_COLUMNS)
    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)
    stress_part = full_df[full_df["split"] == "stress_test"].reset_index(drop=True)
    stress_df = stress_part if not stress_part.empty else None

    _validate_cached_df(train_df, "train")
    _validate_cached_df(test_df, "test")
    if stress_df is not None:
        _validate_cached_df(stress_df, "stress_test")

    cache_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")
    if stress_df is not None:
        stress_df.to_csv(stress_path, index=False, encoding="utf-8")

    meta_out: dict[str, Any] = {
        **expected_sig,
        "manifest_path": str(manifest_path),
        "row_counts": {
            "train": int(len(train_df)),
            "test": int(len(test_df)),
            "stress_test": int(len(stress_df)) if stress_df is not None else 0,
        },
    }
    meta_path.write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return FeatureCacheBundle(
        train_df=train_df,
        test_df=test_df,
        stress_df=stress_df,
        meta=meta_out,
        rebuilt=True,
        rebuild_reason=rebuild_reason,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ImageTrace ortak V2 özellik önbelleği üreticisi (Adım 2.1)."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="manifest.csv yolu (varsayılan: data/manifest.csv).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Özellik CSV ve metadata çıkış klasörü (varsayılan: data).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Önbellek geçerli olsa bile özellikleri baştan hesaplar.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Paralel özellik çıkarım worker sayısı (varsayılan: 1).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    bundle = ensure_feature_cache(
        args.manifest,
        args.cache_dir,
        force=args.force,
        verbose=True,
        workers=args.workers,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    status = f"YENİDEN ÜRETİLDİ ({bundle.rebuild_reason})" if bundle.rebuilt else "ÖNBELLEKTEN OKUNDU (HIT)"
    print(f"Durum: {status} | Süre: {elapsed_ms:.1f} ms")
    print(f"Satır sayıları: {bundle.meta['row_counts']} | Şema: v{bundle.meta['schema_version']}")


if __name__ == "__main__":
    main()
