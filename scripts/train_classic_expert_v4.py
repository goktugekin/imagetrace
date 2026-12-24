"""ImageTrace V4 Classical Forensic Expert (Uzman 1) training & evaluation script.

Trains the 50-feature tabular model (``FEATURE_NAMES_V3_ENG``, excluding
``ela_mq_q75_q95_ratio``) on:
  - ``data/dataset_10k_v4`` clean ``gercek`` (3,000) + ``klasik_manipule`` (4,900)
  - Stratified subset of ``data/paired_human_v4`` (~600 clean + ~800 edited portraits)
    preserving exact ``train``/``test`` splits with zero ``source_group`` overlap.

Features are extracted using ``src.vision_bridge.extract_features`` with
``cv2.setNumThreads(1)`` and lean Windows spawn workers (heavy ML imports are kept
inside ``main()`` so worker processes stay small and never trigger OOM). All V3
raw features are persisted in a unified SHA-256 cache under
``data/dataset_10k_v4/feature_cache_v3/`` (seeded from verified existing v3.0
``data/features_*.csv`` rows with live parity checks) and also exported in the
standard ``src.feature_cache`` layout (``features_train.csv``,
``features_test.csv``, ``features_stress.csv``, ``features_cache_meta.json``).

Usage:
  1) Extract 10K classic + stress + external V3 cache only:
       .venv\\Scripts\\python.exe -u scripts/train_classic_expert_v4.py --extract-only
  2) Full training, OOF threshold tuning, chroma audit, backup & bundle write:
       .venv\\Scripts\\python.exe -u scripts/train_classic_expert_v4.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable, Mapping, Sequence

# Limit BLAS/OpenMP thread pools before numpy/cv2 are ever imported.
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_V4_DIR = Path("data/dataset_10k_v4")
DEFAULT_V4_MANIFEST = DEFAULT_V4_DIR / "manifest.csv"
DEFAULT_CACHE_DIR = DEFAULT_V4_DIR / "feature_cache_v3"
DEFAULT_PAIRED_DIR = Path("data/paired_human_v4")
DEFAULT_PAIRED_MANIFEST = DEFAULT_PAIRED_DIR / "paired_manifest.csv"
DEFAULT_STRESS_DIR = Path("data/casia2_stress_resaved")
DEFAULT_LEGACY_CACHE_DIR = Path("data")
DEFAULT_EXT_DIRS: tuple[tuple[str, Path], ...] = (
    ("external_eval_v1", Path("data/external_eval_v1")),
    ("external_eval_v2", Path("data/external_eval_v2")),
)
DEFAULT_MODEL_PATH = Path("models/rf_model.joblib")
DEFAULT_BACKUP_PATH = Path("models/rf_model_v3_1_backup.joblib")
DEFAULT_REPORT_PATH = Path("reports/v4_classic_eval.json")

_SUBCATEGORY_EDIT_MAP: dict[str, str] = {
    "casia_orijinal": "none",
    "casia_yeniden_kayit": "resaved_clean",
    "coco_kamera": "none",
    "yuksek_kalite_cc0": "none",
    "ekleme_splice": "splice",
    "kopyala_yapistir": "copy_move",
}

# Populated lazily inside each spawned worker process only.
_WORKER_EXTRACT_FN: Callable[..., dict[str, float]] | None = None


def _init_lean_worker() -> None:
    """Minimize per-worker memory and thread usage (cv2 + BLAS single-threaded)."""
    global _WORKER_EXTRACT_FN
    for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_var] = "1"
    import cv2

    try:
        cv2.setNumThreads(1)
    except Exception:
        pass
    from src.vision_bridge import extract_features

    _WORKER_EXTRACT_FN = extract_features


def _extract_sha_task(args: tuple[str, str]) -> dict[str, Any]:
    sha, path_str = args
    fn = _WORKER_EXTRACT_FN
    if fn is None:
        _init_lean_worker()
        fn = _WORKER_EXTRACT_FN
    assert fn is not None
    feats = fn(path_str)
    row: dict[str, Any] = {"sha256": sha, "path": path_str}
    row.update(feats)
    return row


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_text_if_changed(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8")


def _main_impl() -> None:
    # Heavy imports live here so Windows spawned workers stay ultra-lightweight.
    import cv2
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
        VotingClassifier,
    )
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import GridSearchCV

    from src.baseline_ip import (
        BASELINE_FEATURE,
        DEFAULT_CV_SPLITS,
        DEFAULT_RANDOM_STATE,
        POSITIVE_CLASS,
        CvSplitPlan,
        predict_baseline,
        select_ela_threshold,
    )
    from src.feature_cache import (
        CACHE_COLUMNS,
        CACHE_META_FILENAME,
        META_COLUMNS,
        STRESS_CACHE_FILENAME,
        TEST_CACHE_FILENAME,
        TRAIN_CACHE_FILENAME,
        extract_feature_matrix,
    )
    from src.train_rf import (
        EXCLUDED_SHORTCUT_FEATURES,
        FEATURE_NAMES_V3_ENG,
        HGB_PARAM_GRID,
        RF_PARAM_GRID,
        RfCvSummary,
        RfTuningResult,
        _make_estimator,
        _model_uses_mdi,
        _positive_class_scores,
        augment_v2_features_df,
        compute_feature_importances,
        load_model_bundle,
        predict_with_bundle,
        save_model_bundle,
    )
    from src.vision_bridge import (
        FEATURE_NAMES,
        FEATURE_SCHEMA_VERSION,
        extract_features,
        get_vision_mode,
    )

    assert len(FEATURE_NAMES_V3_ENG) == 50, f"Expected 50 features, got {len(FEATURE_NAMES_V3_ENG)}"
    assert "ela_mq_q75_q95_ratio" not in FEATURE_NAMES_V3_ENG
    assert "ela_mq_q75_q95_ratio" in EXCLUDED_SHORTCUT_FEATURES

    cv2.setNumThreads(1)

    hgb_v4_grid: dict[str, list[Any]] = {
        "max_iter": [200, 300],
        "max_depth": [6, 10],
        "learning_rate": [0.05],
        "min_samples_leaf": [20, 40],
        "l2_regularization": [1.0, 3.0],
        "max_features": [0.35, 0.7],
        "class_weight": [None, "balanced"],
    }
    rf_v4_grid: dict[str, list[Any]] = {
        "n_estimators": [300],
        "max_depth": [12, None],
        "min_samples_leaf": [1, 3],
        "max_features": ["sqrt", 0.25],
        "class_weight": [None, "balanced"],
    }
    et_v4_grid: dict[str, list[Any]] = {
        "n_estimators": [300],
        "max_depth": [None],
        "min_samples_leaf": [1, 3],
        "class_weight": [None, "balanced"],
    }

    sha_cache_cols = ["sha256", "path", *FEATURE_NAMES]

    def _load_sha_cache(cache_csv: Path) -> pd.DataFrame:
        meta_json = cache_csv.with_suffix(".meta.json")
        expected_sig = {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "vision_mode": get_vision_mode(),
            "feature_names": list(FEATURE_NAMES),
        }
        if cache_csv.is_file() and meta_json.is_file():
            try:
                saved_meta = json.loads(meta_json.read_text(encoding="utf-8"))
                if all(saved_meta.get(k) == v for k, v in expected_sig.items()):
                    loaded = pd.read_csv(cache_csv)
                    if list(loaded.columns) == sha_cache_cols:
                        return loaded.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        return pd.DataFrame(columns=sha_cache_cols)

    def _save_sha_cache(df: pd.DataFrame, cache_csv: Path) -> None:
        meta_json = cache_csv.with_suffix(".meta.json")
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        df = df.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
        tmp_csv = cache_csv.with_suffix(".tmp.csv")
        df.to_csv(tmp_csv, index=False, encoding="utf-8")
        tmp_csv.replace(cache_csv)
        meta_out = {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "vision_mode": get_vision_mode(),
            "feature_names": list(FEATURE_NAMES),
            "row_count": int(len(df)),
        }
        meta_json.write_text(json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _seed_from_legacy_v3_cache(
        existing_df: pd.DataFrame,
        legacy_dir: Path,
        *,
        needed_shas: set[str],
    ) -> tuple[pd.DataFrame, int]:
        """Seed SHA cache from verified byte-identical rows in data/features_*.csv."""
        legacy_meta_path = legacy_dir / CACHE_META_FILENAME
        if not legacy_meta_path.is_file():
            return existing_df, 0
        try:
            lmeta = json.loads(legacy_meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return existing_df, 0
        if (
            lmeta.get("schema_version") != FEATURE_SCHEMA_VERSION
            or lmeta.get("vision_mode") != get_vision_mode()
            or lmeta.get("feature_names") != list(FEATURE_NAMES)
        ):
            return existing_df, 0

        have = set(existing_df["sha256"].astype(str).tolist())
        remaining = needed_shas - have
        if not remaining:
            return existing_df, 0

        seeded_rows: list[dict[str, Any]] = []
        seen_new: set[str] = set()
        for fname in (TRAIN_CACHE_FILENAME, TEST_CACHE_FILENAME, STRESS_CACHE_FILENAME):
            fpath = legacy_dir / fname
            if not fpath.is_file():
                continue
            ldf = pd.read_csv(fpath)
            if not all(c in ldf.columns for c in ("path", *FEATURE_NAMES)):
                continue
            for _, row in ldf.iterrows():
                img_path = Path(str(row["path"]))
                if not img_path.is_file():
                    alt = _REPO_ROOT / img_path
                    if not alt.is_file():
                        continue
                    img_path = alt
                sha = _sha256_file(img_path)
                if sha in remaining and sha not in seen_new:
                    rec = {"sha256": sha, "path": img_path.resolve().as_posix()}
                    for fn in FEATURE_NAMES:
                        rec[fn] = float(row[fn])
                    seeded_rows.append(rec)
                    seen_new.add(sha)

        if not seeded_rows:
            return existing_df, 0

        # Live parity verification on up to 3 seeded rows against current extract_features().
        check_indices = sorted({0, len(seeded_rows) // 2, len(seeded_rows) - 1})
        max_drift = 0.0
        for ci in check_indices:
            sr = seeded_rows[ci]
            live = extract_features(sr["path"])
            drift = max(abs(float(sr[fn]) - float(live[fn])) for fn in FEATURE_NAMES)
            max_drift = max(max_drift, drift)
        if max_drift > 1e-6:
            print(f"[seed] Skipping legacy cache seed (parity drift={max_drift:.3e} > 1e-6)")
            return existing_df, 0

        seed_df = pd.DataFrame(seeded_rows, columns=sha_cache_cols)
        extract_feature_matrix(seed_df, FEATURE_NAMES)
        merged = pd.concat([existing_df, seed_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
        print(f"[seed] Imported {len(seeded_rows)} verified SHA-matched V3 rows from {legacy_dir} (parity max_diff={max_drift:.2e})")
        return merged, len(seeded_rows)

    def _ensure_unified_sha_features(
        items: Sequence[tuple[str, str]],
        cache_csv: Path,
        *,
        workers: int,
        label: str,
        seed_legacy_dir: Path | None = None,
        force: bool = False,
        flush_every: int = 400,
    ) -> pd.DataFrame:
        existing_df = pd.DataFrame(columns=sha_cache_cols) if force else _load_sha_cache(cache_csv)
        unique_items: dict[str, str] = {}
        for sha, p_str in items:
            if sha not in unique_items:
                unique_items[sha] = p_str

        if seed_legacy_dir is not None and not force:
            existing_df, n_seeded = _seed_from_legacy_v3_cache(
                existing_df, seed_legacy_dir, needed_shas=set(unique_items.keys())
            )
            if n_seeded > 0:
                _save_sha_cache(existing_df, cache_csv)

        have_shas = set(existing_df["sha256"].astype(str).tolist())
        missing = [(sha, p_str) for sha, p_str in unique_items.items() if sha not in have_shas]
        if not missing:
            print(f"[cache:{label}] HIT ({len(unique_items)} unique SHA, 0 missing)")
            return existing_df

        print(f"[cache:{label}] Extracting {len(missing)} new / {len(unique_items)} unique SHAs (workers={workers})...")
        t0 = time.perf_counter()
        pending_rows: list[dict[str, Any]] = []
        done = 0
        total = len(missing)
        progress_every = 200 if total >= 400 else 50

        if workers > 1 and total > 1:
            for start in range(0, total, flush_every):
                batch = missing[start : start + flush_every]
                with ProcessPoolExecutor(max_workers=workers, initializer=_init_lean_worker) as pool:
                    chunksize = 8 if len(batch) >= 200 else 2
                    for row in pool.map(_extract_sha_task, batch, chunksize=chunksize):
                        pending_rows.append(row)
                        done += 1
                        if done == 1 or done % progress_every == 0 or done == total:
                            elapsed = time.perf_counter() - t0
                            rate = done / max(elapsed, 1e-6)
                            eta = (total - done) / max(rate, 1e-6)
                            print(f"  [{label} {done}/{total}] {elapsed:.1f}s elapsed | ~{eta:.1f}s ETA")
                batch_df = pd.DataFrame(pending_rows, columns=sha_cache_cols)
                extract_feature_matrix(batch_df, FEATURE_NAMES)
                existing_df = pd.concat([existing_df, batch_df], ignore_index=True)
                _save_sha_cache(existing_df, cache_csv)
                pending_rows.clear()
        else:
            _init_lean_worker()
            for pair in missing:
                pending_rows.append(_extract_sha_task(pair))
                done += 1
                if done == 1 or done % progress_every == 0 or done == total:
                    print(f"  [{label} {done}/{total}] {time.perf_counter() - t0:.1f}s elapsed")
                if len(pending_rows) >= flush_every or done == total:
                    batch_df = pd.DataFrame(pending_rows, columns=sha_cache_cols)
                    extract_feature_matrix(batch_df, FEATURE_NAMES)
                    existing_df = pd.concat([existing_df, batch_df], ignore_index=True)
                    _save_sha_cache(existing_df, cache_csv)
                    pending_rows.clear()

        print(f"[cache:{label}] Total cached rows={len(existing_df)} -> {cache_csv}")
        return _load_sha_cache(cache_csv)

    def _build_classic_manifest_and_stress(
        v4_manifest_path: Path,
        v4_root: Path,
        stress_dir: Path,
        cache_dir: Path,
    ) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
        raw = pd.read_csv(v4_manifest_path)
        sub = raw[raw["category"].isin(["gercek", "klasik_manipule"])].copy()
        if sub.empty:
            raise ValueError(f"No gercek/klasik_manipule rows found in {v4_manifest_path}")

        sub["edit_type"] = sub["subcategory"].map(_SUBCATEGORY_EDIT_MAP)
        if sub["edit_type"].isna().any():
            unknown = sorted(sub.loc[sub["edit_type"].isna(), "subcategory"].unique().tolist())
            raise ValueError(f"Unknown subcategories in v4 manifest: {unknown}")

        sub["path"] = sub["rel_path"].apply(lambda r: (v4_root / str(r)).resolve().as_posix())
        sub["label"] = sub["label"].astype(int)
        sub["source_group"] = sub["source_group"].astype(str)
        sub["split"] = sub["split"].astype(str)
        sub["sha256"] = sub["sha256"].astype(str)
        sub = sub.sort_values("image_id").reset_index(drop=True)

        tr_g = set(sub.loc[sub["split"] == "train", "source_group"])
        te_g = set(sub.loc[sub["split"] == "test", "source_group"])
        if tr_g & te_g:
            raise RuntimeError(f"source_group overlap inside dataset_10k_v4: {len(tr_g & te_g)}")

        stress_files = sorted(stress_dir.glob("*.jpg"))
        if not stress_files:
            raise FileNotFoundError(f"No stress JPEG files found in {stress_dir}")
        stress_df_meta = pd.DataFrame(
            [
                {
                    "image_id": f"stress_{idx:03d}",
                    "path": p.resolve().as_posix(),
                    "label": 0,
                    "source_group": f"stress_casia:{p.stem}",
                    "edit_type": "resaved_clean",
                    "split": "stress_test",
                    "sha256": _sha256_file(p),
                }
                for idx, p in enumerate(stress_files, start=1)
            ]
        )

        combined = pd.concat(
            [sub[list(META_COLUMNS)], stress_df_meta[list(META_COLUMNS)]], ignore_index=True
        )
        out_path = cache_dir / "classic_v4_manifest.csv"
        _write_text_if_changed(out_path, combined.to_csv(index=False, lineterminator="\n"))
        return out_path, sub, stress_df_meta

    def _export_standard_cache_csvs(
        manifest_path: Path,
        v4_sub_df: pd.DataFrame,
        stress_meta: pd.DataFrame,
        sha_feat_df: pd.DataFrame,
        cache_dir: Path,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        lookup = sha_feat_df.drop_duplicates("sha256")[["sha256", *FEATURE_NAMES]]
        full_meta = pd.concat(
            [
                v4_sub_df[[*META_COLUMNS, "sha256"]],
                stress_meta[[*META_COLUMNS, "sha256"]],
            ],
            ignore_index=True,
        )
        full_df = full_meta.merge(lookup, on="sha256", how="left", validate="many_to_one")
        extract_feature_matrix(full_df, FEATURE_NAMES)
        full_df = full_df[list(CACHE_COLUMNS)].copy()

        train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
        test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)
        stress_df = full_df[full_df["split"] == "stress_test"].reset_index(drop=True)

        cache_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(cache_dir / TRAIN_CACHE_FILENAME, index=False, encoding="utf-8")
        test_df.to_csv(cache_dir / TEST_CACHE_FILENAME, index=False, encoding="utf-8")
        stress_df.to_csv(cache_dir / STRESS_CACHE_FILENAME, index=False, encoding="utf-8")
        meta_out = {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "vision_mode": get_vision_mode(),
            "feature_names": list(FEATURE_NAMES),
            "manifest_sha256": _sha256_file(manifest_path),
            "manifest_path": str(manifest_path),
            "row_counts": {
                "train": int(len(train_df)),
                "test": int(len(test_df)),
                "stress_test": int(len(stress_df)),
            },
        }
        (cache_dir / CACHE_META_FILENAME).write_text(
            json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return train_df, test_df, stress_df

    def _collect_external_items(
        ext_dirs: Sequence[tuple[str, Path]],
    ) -> tuple[dict[str, pd.DataFrame], set[str]]:
        packs: dict[str, pd.DataFrame] = {}
        all_shas: set[str] = set()
        for pack_name, pack_dir in ext_dirs:
            meta_path = pack_dir / "meta.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"Missing external eval meta.json: {meta_path}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            rows: list[dict[str, Any]] = []
            for item in meta["items"]:
                img_path = (pack_dir / item["rel_path"]).resolve()
                sha = _sha256_file(img_path)
                all_shas.add(sha)
                rows.append(
                    {
                        "pack": pack_name,
                        "rel_path": item["rel_path"],
                        "path": img_path.as_posix(),
                        "sha256": sha,
                        "label": int(item["label"]),
                        "edit_type": str(item["edit_type"]),
                        "group": str(item["group"]),
                        "split": str(item["split"]),
                    }
                )
            packs[pack_name] = pd.DataFrame(rows)
        return packs, all_shas

    def _sample_stratified_group_safe_paired(
        paired_manifest_path: Path,
        paired_root: Path,
        v4_sub_df: pd.DataFrame,
        ext_shas: set[str],
        *,
        clean_target: int,
        edited_target: int,
        random_state: int,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        pdf = pd.read_csv(paired_manifest_path)
        required = {"pair_id", "img_path", "is_edited", "edit_type", "source_group", "split", "jpeg_quality"}
        missing = sorted(required - set(pdf.columns))
        if missing:
            raise ValueError(f"paired_manifest.csv missing columns: {missing}")

        pdf = pdf.copy()
        pdf["is_edited"] = pdf["is_edited"].astype(int)
        pdf["edit_type"] = pdf["edit_type"].fillna("").astype(str).str.strip()
        pdf["source_group"] = pdf["source_group"].astype(str)
        pdf["split"] = pdf["split"].astype(str)
        pdf["jpeg_quality"] = pdf["jpeg_quality"].astype(str)

        def _resolve_paired_path(raw: str) -> Path:
            p = Path(raw)
            if p.is_absolute() or p.is_file():
                return p.resolve()
            alt = paired_root / p
            if alt.is_file():
                return alt.resolve()
            return (_REPO_ROOT / p).resolve()

        pdf["resolved_path"] = pdf["img_path"].apply(lambda r: _resolve_paired_path(str(r)).as_posix())

        def _clean_subtype(row: pd.Series) -> str:
            pid = str(row["pair_id"]).lower()
            jq = str(row["jpeg_quality"]).lower()
            if "resav" in pid:
                return "resaved_clean"
            if jq != "native" and f"q{jq}" in pid:
                return "resaved_clean"
            return "orig_clean"

        pdf["clean_kind"] = pdf.apply(
            lambda r: _clean_subtype(r) if r["is_edited"] == 0 else f"edited:{r['edit_type']}",
            axis=1,
        )

        # Enforce strict split consistency with dataset_10k_v4 for shared source_groups.
        v4_group_split = (
            v4_sub_df.drop_duplicates("source_group").set_index("source_group")["split"].to_dict()
        )
        mismatch_count = 0
        for idx in pdf.index:
            sg = pdf.at[idx, "source_group"]
            if sg in v4_group_split and v4_group_split[sg] != pdf.at[idx, "split"]:
                mismatch_count += 1
                pdf.at[idx, "split"] = v4_group_split[sg]
        if mismatch_count:
            print(f"[paired] Aligned {mismatch_count} rows' split to match dataset_10k_v4 source_group split.")

        # Compute SHA-256 and exclude exact duplicates already present in dataset_10k_v4
        # so every sampled portrait adds genuinely new signal without double-counting CV/test rows.
        pdf["sha256"] = pdf["resolved_path"].apply(lambda p: _sha256_file(Path(p)))
        v4_all_shas = set(v4_sub_df["sha256"].astype(str))
        dup_mask = pdf["sha256"].isin(v4_all_shas)
        deduped_count = int(dup_mask.sum())
        if deduped_count:
            print(f"[paired] Excluded {deduped_count} rows byte-identical to dataset_10k_v4 (zero duplicate CV/test rows).")
            pdf = pdf[~dup_mask].reset_index(drop=True)

        p_tr_g = set(pdf.loc[pdf["split"] == "train", "source_group"])
        p_te_g = set(pdf.loc[pdf["split"] == "test", "source_group"])
        if p_tr_g & p_te_g:
            raise RuntimeError(f"paired_human_v4 has train/test source_group overlap: {len(p_tr_g & p_te_g)}")

        rng = np.random.default_rng(random_state)

        def _allocate_strata(counts: dict[str, int], target: int) -> dict[str, int]:
            total = sum(counts.values())
            if target >= total:
                return dict(counts)
            keys = sorted(counts.keys())
            eq_share = target / max(len(keys), 1)
            alloc: dict[str, int] = {}
            for k in keys:
                desired = int(round(0.5 * eq_share + 0.5 * target * (counts[k] / max(total, 1))))
                alloc[k] = min(counts[k], max(1, desired))
            while sum(alloc.values()) < target:
                cand = [k for k in keys if alloc[k] < counts[k]]
                if not cand:
                    break
                cand.sort(key=lambda k: (alloc[k] / max(counts[k], 1), alloc[k], k))
                alloc[cand[0]] += 1
            while sum(alloc.values()) > target:
                cand = [k for k in keys if alloc[k] > 1]
                if not cand:
                    break
                cand.sort(key=lambda k: (-alloc[k], k))
                alloc[cand[0]] -= 1
            return alloc

        def _pick_from_split(df_split: pd.DataFrame, target: int, strata_col: str) -> pd.DataFrame:
            if df_split.empty or target <= 0:
                return df_split.iloc[0:0].copy()
            counts = df_split[strata_col].value_counts().to_dict()
            alloc = _allocate_strata(counts, min(target, len(df_split)))
            pieces: list[pd.DataFrame] = []
            for k in sorted(alloc.keys()):
                pool = df_split[df_split[strata_col] == k].sort_values("pair_id").reset_index(drop=True)
                n_pick = alloc[k]
                if n_pick >= len(pool):
                    pieces.append(pool)
                else:
                    q_groups = [g for _, g in pool.groupby("jpeg_quality", sort=True)]
                    q_alloc = _allocate_strata(
                        {str(g["jpeg_quality"].iloc[0]): len(g) for g in q_groups}, n_pick
                    )
                    for g in q_groups:
                        qk = str(g["jpeg_quality"].iloc[0])
                        gn = q_alloc.get(qk, 0)
                        if gn <= 0:
                            continue
                        idx = rng.choice(len(g), size=gn, replace=False)
                        pieces.append(g.iloc[sorted(idx.tolist())])
            return pd.concat(pieces, ignore_index=True) if pieces else df_split.iloc[0:0].copy()

        clean_all = pdf[pdf["is_edited"] == 0].copy()
        edited_all = pdf[pdf["is_edited"] == 1].copy()

        if clean_all["clean_kind"].nunique() == 1 and len(clean_all) > 0:
            clean_all = clean_all.sort_values(["source_group", "pair_id"]).reset_index(drop=True)
            rank = clean_all.groupby("source_group").cumcount()
            clean_all["clean_kind"] = np.where(rank == 0, "orig_clean", "resaved_clean")

        def _split_target(total_target: int, n_train: int, n_test: int) -> tuple[int, int]:
            n_tot = n_train + n_test
            if n_tot == 0:
                return 0, 0
            t_eff = min(total_target, n_tot)
            tr_t = min(n_train, int(round(t_eff * (n_train / n_tot))))
            te_t = min(n_test, t_eff - tr_t)
            if tr_t + te_t < t_eff:
                tr_t = min(n_train, t_eff - te_t)
            return tr_t, te_t

        c_tr_t, c_te_t = _split_target(
            clean_target,
            int((clean_all["split"] == "train").sum()),
            int((clean_all["split"] == "test").sum()),
        )
        e_tr_t, e_te_t = _split_target(
            edited_target,
            int((edited_all["split"] == "train").sum()),
            int((edited_all["split"] == "test").sum()),
        )

        picked = pd.concat(
            [
                _pick_from_split(clean_all[clean_all["split"] == "train"], c_tr_t, "clean_kind"),
                _pick_from_split(clean_all[clean_all["split"] == "test"], c_te_t, "clean_kind"),
                _pick_from_split(edited_all[edited_all["split"] == "train"], e_tr_t, "edit_type"),
                _pick_from_split(edited_all[edited_all["split"] == "test"], e_te_t, "edit_type"),
            ],
            ignore_index=True,
        )

        ext_hits = picked["sha256"].isin(ext_shas)
        if ext_hits.any():
            raise RuntimeError(f"paired_human_v4 overlaps external_eval SHAs: {int(ext_hits.sum())}")

        picked["image_id"] = "paired_" + picked["pair_id"].astype(str)
        picked["path"] = picked["resolved_path"]
        picked["label"] = picked["is_edited"].astype(int)
        picked["edit_type_raw"] = picked["edit_type"]
        picked["edit_type"] = np.where(
            picked["label"] == 0,
            picked["clean_kind"],
            "portrait_" + picked["edit_type_raw"].replace("", "edited"),
        )
        picked["domain"] = "paired_human_v4"

        # Guard against byte-identical SHA leakage across v4 train/test vs paired train/test.
        v4_tr_shas = set(v4_sub_df.loc[v4_sub_df["split"] == "train", "sha256"].astype(str))
        v4_te_shas = set(v4_sub_df.loc[v4_sub_df["split"] == "test", "sha256"].astype(str))
        p_tr_shas = set(picked.loc[picked["split"] == "train", "sha256"].astype(str))
        p_te_shas = set(picked.loc[picked["split"] == "test", "sha256"].astype(str))
        if (v4_tr_shas & p_te_shas) or (v4_te_shas & p_tr_shas) or (p_tr_shas & p_te_shas):
            raise RuntimeError(
                f"Cross-split SHA leakage detected! "
                f"v4tr&pte={len(v4_tr_shas & p_te_shas)}, "
                f"v4te&ptr={len(v4_te_shas & p_tr_shas)}, "
                f"ptr&pte={len(p_tr_shas & p_te_shas)}"
            )

        stats = {
            "manifest_total_rows": int(len(pdf) + deduped_count),
            "deduped_against_v4": int(deduped_count),
            "manifest_unique_groups": int(pdf["source_group"].nunique()),
            "sampled_total_rows": int(len(picked)),
            "sampled_clean": int((picked["label"] == 0).sum()),
            "sampled_edited": int((picked["label"] == 1).sum()),
            "sampled_train": int((picked["split"] == "train").sum()),
            "sampled_test": int((picked["split"] == "test").sum()),
            "split_aligned_to_v4": int(mismatch_count),
            "by_split_edit_type": {
                f"{sp}:{et}": int(cnt)
                for (sp, et), cnt in picked.groupby(["split", "edit_type"]).size().items()
            },
            "by_split_label": {
                f"{sp}:label_{lbl}": int(cnt)
                for (sp, lbl), cnt in picked.groupby(["split", "label"]).size().items()
            },
        }
        return picked, stats

    def _select_constrained_oof_threshold(
        y_true: np.ndarray,
        oof_scores: np.ndarray,
        edit_types: np.ndarray,
        *,
        min_clean_spec: float = 0.85,
        max_resaved_fp: float = 0.10,
    ) -> tuple[float, dict[str, Any]]:
        y_arr = np.asarray(y_true, dtype=np.int64)
        s_arr = np.asarray(oof_scores, dtype=np.float64)
        et_arr = np.asarray(edit_types, dtype=str)
        neg_mask = y_arr == 0
        resaved_mask = neg_mask & (et_arr == "resaved_clean")
        orig_clean_mask = neg_mask & (et_arr != "resaved_clean")

        candidates = np.round(np.arange(0.25, 0.8001, 0.01), 2)
        rows: list[dict[str, Any]] = []
        for t in candidates:
            t_val = float(t)
            preds = (s_arr >= t_val).astype(np.int64)
            f1 = float(f1_score(y_arr, preds, pos_label=POSITIVE_CLASS, zero_division=0))
            macro_f1 = float(f1_score(y_arr, preds, average="macro", zero_division=0))
            prec = float(precision_score(y_arr, preds, pos_label=POSITIVE_CLASS, zero_division=0))
            rec = float(recall_score(y_arr, preds, pos_label=POSITIVE_CLASS, zero_division=0))
            acc = float(accuracy_score(y_arr, preds))
            spec = float((preds[neg_mask] == 0).mean()) if neg_mask.any() else 1.0
            resaved_fp = float((preds[resaved_mask] == 1).mean()) if resaved_mask.any() else 0.0
            orig_spec = float((preds[orig_clean_mask] == 0).mean()) if orig_clean_mask.any() else spec
            bal_acc = 0.5 * (rec + spec)
            feasible = (spec >= min_clean_spec) and (resaved_fp <= max_resaved_fp)
            rows.append(
                {
                    "threshold": t_val,
                    "oof_macro_f1": macro_f1,
                    "oof_f1": f1,
                    "oof_balanced_accuracy": bal_acc,
                    "oof_precision": prec,
                    "oof_recall": rec,
                    "oof_specificity": spec,
                    "oof_orig_clean_specificity": orig_spec,
                    "oof_resaved_fp_rate": resaved_fp,
                    "oof_accuracy": acc,
                    "feasible": feasible,
                }
            )

        feasible_rows = [r for r in rows if r["feasible"]]
        if feasible_rows:
            best = max(
                feasible_rows,
                key=lambda r: (
                    round(r["oof_macro_f1"], 6),
                    round(r["oof_recall"], 6),
                    -abs(r["threshold"] - 0.50),
                ),
            )
            constraint_mode = "strict_spec85_resaved10"
        else:
            spec_only = [r for r in rows if r["oof_specificity"] >= min_clean_spec]
            pool = spec_only if spec_only else rows
            best = max(
                pool,
                key=lambda r: (
                    round(r["oof_macro_f1"], 6),
                    -round(r["oof_resaved_fp_rate"], 6),
                    round(r["oof_balanced_accuracy"], 6),
                ),
            )
            constraint_mode = "relaxed_spec85" if spec_only else "unconstrained_macro_f1"

        out = dict(best)
        out["constraint_mode"] = constraint_mode
        out["oof_roc_auc"] = float(roc_auc_score(y_arr, s_arr))
        out["oof_pr_auc"] = float(average_precision_score(y_arr, s_arr, pos_label=POSITIVE_CLASS))
        return float(best["threshold"]), out

    def _tune_candidate(
        train_eng_df: pd.DataFrame,
        feature_names: Sequence[str],
        cv_plan: CvSplitPlan,
        *,
        name: str,
        estimator_cls: type,
        param_grid: dict[str, list[Any]],
        random_state: int,
        n_jobs: int = -1,
    ) -> RfTuningResult:
        x_all = extract_feature_matrix(train_eng_df, feature_names)
        y_all = train_eng_df["label"].astype(np.int64).to_numpy()
        groups = train_eng_df["source_group"].astype(str).to_numpy()

        base = _make_estimator(estimator_cls, random_state=random_state)
        grid = GridSearchCV(
            estimator=base,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=list(cv_plan.folds),
            refit=True,
            return_train_score=True,
            n_jobs=n_jobs,
        )
        grid.fit(x_all, y_all, groups=groups)
        best_params = dict(grid.best_params_)
        best_train_score = float(grid.cv_results_["mean_train_score"][grid.best_index_])

        oof_scores = np.full(len(train_eng_df), np.nan, dtype=np.float64)
        oof_preds = np.full(len(train_eng_df), -1, dtype=np.int64)
        fold_rows: list[dict[str, float]] = []
        train_f1s: list[float] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(cv_plan.folds):
            x_tr, y_tr = x_all.iloc[tr_idx], y_all[tr_idx]
            x_va, y_va = x_all.iloc[va_idx], y_all[va_idx]
            model = _make_estimator(
                estimator_cls, random_state=random_state, params=best_params, n_jobs=n_jobs
            )
            model.fit(x_tr, y_tr)
            tr_pred = model.predict(x_tr).astype(np.int64)
            train_f1s.append(float(f1_score(y_tr, tr_pred, pos_label=POSITIVE_CLASS, zero_division=0)))
            preds = model.predict(x_va).astype(np.int64)
            scores = _positive_class_scores(model, x_va)
            oof_preds[va_idx] = preds
            oof_scores[va_idx] = scores
            fold_rows.append(
                {
                    "fold": float(fold_idx),
                    "n_val": float(len(va_idx)),
                    "n_pos": float(int((y_va == POSITIVE_CLASS).sum())),
                    "accuracy": float(accuracy_score(y_va, preds)),
                    "precision": float(precision_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)),
                    "recall": float(recall_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)),
                    "f1": float(f1_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)),
                    "roc_auc": float(roc_auc_score(y_va, scores)),
                }
            )

        cv_summary = RfCvSummary(
            name=name,
            feature_names=tuple(feature_names),
            params=best_params,
            mean_cv_f1=float(np.mean([r["f1"] for r in fold_rows])),
            std_cv_f1=float(np.std([r["f1"] for r in fold_rows])),
            mean_cv_precision=float(np.mean([r["precision"] for r in fold_rows])),
            mean_cv_recall=float(np.mean([r["recall"] for r in fold_rows])),
            mean_cv_accuracy=float(np.mean([r["accuracy"] for r in fold_rows])),
            fold_metrics=tuple(fold_rows),
            oof_scores=oof_scores,
            oof_preds=oof_preds,
        )

        thresh, thresh_metrics = _select_constrained_oof_threshold(
            y_all,
            oof_scores,
            train_eng_df["edit_type"].astype(str).to_numpy(),
            max_resaved_fp=args.max_oof_resaved_fp,
        )

        raw_rows: list[dict[str, Any]] = []
        cvr = grid.cv_results_
        for i in range(len(cvr["params"])):
            raw_rows.append(
                {
                    "rank": int(cvr["rank_test_score"][i]),
                    "params": dict(cvr["params"][i]),
                    "mean_test_score": float(cvr["mean_test_score"][i]),
                    "std_test_score": float(cvr["std_test_score"][i]),
                    "mean_train_score": float(cvr["mean_train_score"][i]),
                }
            )
        raw_rows.sort(key=lambda r: (-r["mean_test_score"], r["rank"]))

        final_model = _make_estimator(
            estimator_cls, random_state=random_state, params=best_params, n_jobs=n_jobs
        )
        final_model.fit(x_all, y_all)

        return RfTuningResult(
            name=name,
            feature_names=tuple(feature_names),
            best_params=best_params,
            best_model=final_model,
            best_cv_summary=cv_summary,
            best_train_f1=float(np.mean(train_f1s)),
            grid_best_score=float(grid.best_score_),
            grid_rows=tuple(raw_rows[:12]),
            decision_threshold=thresh,
            oof_threshold_metrics={**thresh_metrics, "grid_best_train_score": best_train_score},
        )

    def _evaluate_voting_candidate(
        train_eng_df: pd.DataFrame,
        feature_names: Sequence[str],
        cv_plan: CvSplitPlan,
        *,
        rf_params: Mapping[str, Any],
        et_params: Mapping[str, Any],
        hgb_params: Mapping[str, Any],
        weights: tuple[float, float, float] | None,
        name: str,
        random_state: int,
    ) -> RfTuningResult:
        x_all = extract_feature_matrix(train_eng_df, feature_names)
        y_all = train_eng_df["label"].astype(np.int64).to_numpy()
        edit_types = train_eng_df["edit_type"].astype(str).to_numpy()

        def _build() -> VotingClassifier:
            return VotingClassifier(
                estimators=[
                    ("rf", _make_estimator(RandomForestClassifier, random_state=random_state, params=rf_params, n_jobs=-1)),
                    ("et", _make_estimator(ExtraTreesClassifier, random_state=random_state, params=et_params, n_jobs=-1)),
                    ("hgb", _make_estimator(HistGradientBoostingClassifier, random_state=random_state, params=hgb_params)),
                ],
                voting="soft",
                weights=list(weights) if weights is not None else None,
            )

        oof_scores = np.full(len(train_eng_df), np.nan, dtype=np.float64)
        oof_preds = np.full(len(train_eng_df), -1, dtype=np.int64)
        fold_rows: list[dict[str, float]] = []
        train_f1s: list[float] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(cv_plan.folds):
            x_tr, y_tr = x_all.iloc[tr_idx], y_all[tr_idx]
            x_va, y_va = x_all.iloc[va_idx], y_all[va_idx]
            ens = _build()
            ens.fit(x_tr, y_tr)
            tr_pred = ens.predict(x_tr).astype(np.int64)
            train_f1s.append(float(f1_score(y_tr, tr_pred, pos_label=POSITIVE_CLASS, zero_division=0)))
            preds = ens.predict(x_va).astype(np.int64)
            scores = _positive_class_scores(ens, x_va)
            oof_preds[va_idx] = preds
            oof_scores[va_idx] = scores
            fold_rows.append(
                {
                    "fold": float(fold_idx),
                    "n_val": float(len(va_idx)),
                    "n_pos": float(int((y_va == POSITIVE_CLASS).sum())),
                    "accuracy": float(accuracy_score(y_va, preds)),
                    "precision": float(precision_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)),
                    "recall": float(recall_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)),
                    "f1": float(f1_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)),
                    "roc_auc": float(roc_auc_score(y_va, scores)),
                }
            )

        best_params: dict[str, Any] = {
            "voting": "soft",
            "weights": list(weights) if weights is not None else None,
            "rf": dict(rf_params),
            "et": dict(et_params),
            "hgb": dict(hgb_params),
        }
        cv_summary = RfCvSummary(
            name=name,
            feature_names=tuple(feature_names),
            params=best_params,
            mean_cv_f1=float(np.mean([r["f1"] for r in fold_rows])),
            std_cv_f1=float(np.std([r["f1"] for r in fold_rows])),
            mean_cv_precision=float(np.mean([r["precision"] for r in fold_rows])),
            mean_cv_recall=float(np.mean([r["recall"] for r in fold_rows])),
            mean_cv_accuracy=float(np.mean([r["accuracy"] for r in fold_rows])),
            fold_metrics=tuple(fold_rows),
            oof_scores=oof_scores,
            oof_preds=oof_preds,
        )
        thresh, thresh_metrics = _select_constrained_oof_threshold(
            y_all, oof_scores, edit_types, max_resaved_fp=args.max_oof_resaved_fp
        )
        final_model = _build()
        final_model.fit(x_all, y_all)

        return RfTuningResult(
            name=name,
            feature_names=tuple(feature_names),
            best_params=best_params,
            best_model=final_model,  # type: ignore[arg-type]
            best_cv_summary=cv_summary,
            best_train_f1=float(np.mean(train_f1s)),
            grid_best_score=float(roc_auc_score(y_all, oof_scores)),
            grid_rows=(),
            decision_threshold=thresh,
            oof_threshold_metrics=thresh_metrics,
        )

    def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
        y_arr = np.asarray(y_true, dtype=np.int64)
        p_arr = np.asarray(y_pred, dtype=np.int64)
        s_arr = np.asarray(scores, dtype=np.float64)
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_arr, p_arr, labels=[0, 1]).ravel())
        spec = float(tn / (tn + fp)) if (tn + fp) else 0.0
        has_both = len(set(y_arr.tolist())) == 2
        return {
            "n": int(len(y_arr)),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "accuracy": float(accuracy_score(y_arr, p_arr)),
            "precision": float(precision_score(y_arr, p_arr, pos_label=POSITIVE_CLASS, zero_division=0)),
            "recall": float(recall_score(y_arr, p_arr, pos_label=POSITIVE_CLASS, zero_division=0)),
            "specificity": spec,
            "f1": float(f1_score(y_arr, p_arr, pos_label=POSITIVE_CLASS, zero_division=0)),
            "macro_f1": float(f1_score(y_arr, p_arr, average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(y_arr, s_arr)) if has_both else None,
            "pr_auc": float(average_precision_score(y_arr, s_arr, pos_label=POSITIVE_CLASS)) if has_both else None,
        }

    def _score_bundle_on_df(bundle: Mapping[str, Any], df_eng: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        feat_names = list(bundle["feature_names"])
        x_df = extract_feature_matrix(df_eng, feat_names)
        model = bundle["model"]
        pos_class = bundle["positive_class"]
        pos_idx = list(model.classes_).index(pos_class)
        scores = model.predict_proba(x_df)[:, pos_idx].astype(np.float64)
        thresh = float(bundle.get("decision_threshold", 0.5))
        preds = (scores >= thresh).astype(np.int64)
        return preds, scores

    def _eval_bundle_suite(
        bundle: Mapping[str, Any],
        *,
        v4_test_eng: pd.DataFrame,
        paired_test_eng: pd.DataFrame | None,
        stress_eng: pd.DataFrame,
        ext_eng_packs: Mapping[str, pd.DataFrame],
        baseline_thresh: float,
    ) -> dict[str, Any]:
        results: dict[str, Any] = {
            "model_name": str(bundle.get("model_name")),
            "feature_count": len(bundle.get("feature_names", [])),
            "decision_threshold": float(bundle.get("decision_threshold", 0.5)),
        }

        preds, scores = _score_bundle_on_df(bundle, v4_test_eng)
        y = v4_test_eng["label"].astype(np.int64).to_numpy()
        et = v4_test_eng["edit_type"].astype(str).to_numpy()
        breakdown: dict[str, Any] = {}
        for et_name in sorted(np.unique(et).tolist()):
            m = et == et_name
            n_et = int(m.sum())
            if int(y[m][0]) == 0:
                fp_et = int((preds[m] == 1).sum())
                breakdown[et_name] = {"n": n_et, "fp": fp_et, "specificity": float((n_et - fp_et) / n_et)}
            else:
                tp_et = int((preds[m] == 1).sum())
                breakdown[et_name] = {"n": n_et, "fn": n_et - tp_et, "recall": float(tp_et / n_et)}
        results["dataset_10k_v4_test"] = {
            "metrics": _binary_metrics(y, preds, scores),
            "by_edit_type": breakdown,
        }

        if paired_test_eng is not None and not paired_test_eng.empty:
            p_preds, p_scores = _score_bundle_on_df(bundle, paired_test_eng)
            py = paired_test_eng["label"].astype(np.int64).to_numpy()
            pet = paired_test_eng["edit_type"].astype(str).to_numpy()
            p_break: dict[str, Any] = {}
            for et_name in sorted(np.unique(pet).tolist()):
                m = pet == et_name
                n_et = int(m.sum())
                if int(py[m][0]) == 0:
                    fp_et = int((p_preds[m] == 1).sum())
                    p_break[et_name] = {"n": n_et, "fp": fp_et, "specificity": float((n_et - fp_et) / n_et)}
                else:
                    tp_et = int((p_preds[m] == 1).sum())
                    p_break[et_name] = {"n": n_et, "fn": n_et - tp_et, "recall": float(tp_et / n_et)}
            results["paired_human_v4_test"] = {
                "metrics": _binary_metrics(py, p_preds, p_scores),
                "by_edit_type": p_break,
            }

        s_preds, s_scores = _score_bundle_on_df(bundle, stress_eng)
        s_n = len(s_preds)
        s_fp = int((s_preds == 1).sum())
        results["casia2_stress_resaved"] = {
            "n": s_n,
            "fp": s_fp,
            "false_alarm_rate": float(s_fp / s_n),
            "specificity": float((s_n - s_fp) / s_n),
            "mean_score": float(s_scores.mean()),
        }

        for pack_name, edf in ext_eng_packs.items():
            main_df = edf[edf["split"] == "main"].reset_index(drop=True)
            rs_df = edf[edf["split"] == "stress"].reset_index(drop=True)
            mp, ms = _score_bundle_on_df(bundle, main_df)
            my = main_df["label"].astype(np.int64).to_numpy()
            met = main_df["edit_type"].astype(str).to_numpy()
            eb: dict[str, Any] = {}
            for et_name in ("none", "splice", "copy_move"):
                m = met == et_name
                n_et = int(m.sum())
                if et_name == "none":
                    fp_et = int((mp[m] == 1).sum())
                    eb[et_name] = {"n": n_et, "fp": fp_et, "specificity": float((n_et - fp_et) / n_et)}
                else:
                    tp_et = int((mp[m] == 1).sum())
                    eb[et_name] = {"n": n_et, "fn": n_et - tp_et, "recall": float(tp_et / n_et)}
            rp, _ = _score_bundle_on_df(bundle, rs_df)
            r_n = len(rp)
            r_fp = int((rp == 1).sum())
            base_m_pred = predict_baseline(main_df[BASELINE_FEATURE].to_numpy(), baseline_thresh)
            results[pack_name] = {
                "metrics": _binary_metrics(my, mp, ms),
                "breakdown": eb,
                "resaved_clean": {
                    "n": r_n,
                    "fp": r_fp,
                    "false_alarm_rate": float(r_fp / r_n),
                    "specificity": float((r_n - r_fp) / r_n),
                },
                "baseline_accuracy": float(accuracy_score(my, base_m_pred)),
            }

        return results

    def _audit_chroma_ela_max_block(
        winner_result: RfTuningResult,
        train_eng_df: pd.DataFrame,
        test_eng_df: pd.DataFrame,
        cv_plan: CvSplitPlan,
        ranked_importances: Sequence[Mapping[str, Any]],
        group_totals: Mapping[str, float],
        *,
        random_state: int,
    ) -> dict[str, Any]:
        target_feat = "chroma_ela_max_block"
        feat_names = list(winner_result.feature_names)
        y_train = train_eng_df["label"].astype(np.int64).to_numpy()
        y_test = test_eng_df["label"].astype(np.int64).to_numpy()
        bundle_entry = next((r for r in ranked_importances if r["feature"] == target_feat), None)

        x_test = extract_feature_matrix(test_eng_df, feat_names)
        perm_test = permutation_importance(
            winner_result.best_model,
            x_test,
            y_test,
            scoring="roc_auc",
            n_repeats=8,
            random_state=random_state,
            n_jobs=1,
        )
        raw_means = np.maximum(np.asarray(perm_test.importances_mean, dtype=np.float64), 0.0)
        raw_total = float(raw_means.sum())
        t_idx = feat_names.index(target_feat)
        test_perm_ranked = sorted(
            [
                {
                    "feature": fn,
                    "auc_drop_mean": float(perm_test.importances_mean[i]),
                    "auc_drop_std": float(perm_test.importances_std[i]),
                    "normalized_share": float(raw_means[i] / raw_total) if raw_total > 0 else 0.0,
                }
                for i, fn in enumerate(feat_names)
            ],
            key=lambda r: (-r["auc_drop_mean"], r["feature"]),
        )
        for rank, item in enumerate(test_perm_ranked, start=1):
            item["rank"] = rank
        chroma_test_entry = next(r for r in test_perm_ranked if r["feature"] == target_feat)

        no_chroma_feats = [f for f in feat_names if f != target_feat]
        x_all_nc = extract_feature_matrix(train_eng_df, no_chroma_feats)
        oof_with = np.asarray(winner_result.best_cv_summary.oof_scores, dtype=np.float64)
        oof_without = np.full(len(train_eng_df), np.nan, dtype=np.float64)

        for tr_idx, va_idx in cv_plan.folds:
            if isinstance(winner_result.best_model, VotingClassifier):
                bp = winner_result.best_params
                m = VotingClassifier(
                    estimators=[
                        ("rf", _make_estimator(RandomForestClassifier, random_state=random_state, params=bp["rf"], n_jobs=-1)),
                        ("et", _make_estimator(ExtraTreesClassifier, random_state=random_state, params=bp["et"], n_jobs=-1)),
                        ("hgb", _make_estimator(HistGradientBoostingClassifier, random_state=random_state, params=bp["hgb"])),
                    ],
                    voting="soft",
                    weights=bp.get("weights"),
                )
            else:
                m = _make_estimator(
                    type(winner_result.best_model),
                    random_state=random_state,
                    params=winner_result.best_params,
                    n_jobs=-1,
                )
            m.fit(x_all_nc.iloc[tr_idx], y_train[tr_idx])
            oof_without[va_idx] = _positive_class_scores(m, x_all_nc.iloc[va_idx])

        auc_with = float(roc_auc_score(y_train, oof_with))
        auc_without = float(roc_auc_score(y_train, oof_without))
        return {
            "feature": target_feat,
            "bundle_importance_method": "mdi" if _model_uses_mdi(winner_result.best_model) else "permutation",
            "bundle_entry": bundle_entry,
            "group_totals": {str(k): float(v) for k, v in group_totals.items()},
            "test_permutation_roc_auc": chroma_test_entry,
            "test_permutation_top10": test_perm_ranked[:10],
            "oof_roc_auc_with_chroma": auc_with,
            "oof_roc_auc_without_chroma": auc_without,
            "oof_roc_auc_delta_without_chroma": float(auc_without - auc_with),
            "raw_test_auc_drop_chroma": float(perm_test.importances_mean[t_idx]),
            "note": "Diagnostic only: production bundle retains exact 50-feature FEATURE_NAMES_V3_ENG schema.",
        }

    def _check_compat(bundle: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        if bundle.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
            issues.append(f"schema mismatch: {bundle.get('feature_schema_version')} != {FEATURE_SCHEMA_VERSION}")
        if bundle.get("vision_mode") != get_vision_mode():
            issues.append(f"vision_mode mismatch: {bundle.get('vision_mode')} != {get_vision_mode()}")
        if list(bundle.get("feature_names", [])) != list(FEATURE_NAMES_V3_ENG):
            issues.append("feature_names mismatch vs FEATURE_NAMES_V3_ENG")
        if "ela_mq_q75_q95_ratio" in bundle.get("feature_names", []):
            issues.append("excluded shortcut feature present")
        return issues

    def _serialize_candidate_summary(res: RfTuningResult) -> dict[str, Any]:
        cs = res.best_cv_summary
        om = res.oof_threshold_metrics or {}
        return {
            "name": res.name,
            "feature_count": len(res.feature_names),
            "best_params": dict(res.best_params),
            "oof_roc_auc": float(om.get("oof_roc_auc", res.grid_best_score)),
            "oof_pr_auc": float(om.get("oof_pr_auc", 0.0)),
            "decision_threshold": float(res.decision_threshold),
            "oof_threshold_metrics": dict(om),
            "default_threshold_cv": {
                "mean_cv_f1": float(cs.mean_cv_f1),
                "std_cv_f1": float(cs.std_cv_f1),
                "mean_cv_precision": float(cs.mean_cv_precision),
                "mean_cv_recall": float(cs.mean_cv_recall),
                "mean_cv_accuracy": float(cs.mean_cv_accuracy),
                "mean_train_f1": float(res.best_train_f1),
            },
            "fold_metrics": [dict(r) for r in cs.fold_metrics],
            "top_grid_rows": [dict(r) for r in res.grid_rows[:5]],
        }

    parser = argparse.ArgumentParser(description="ImageTrace V4 Classical Expert (Uzman 1) trainer.")
    parser.add_argument("--v4-manifest", type=Path, default=DEFAULT_V4_MANIFEST)
    parser.add_argument("--v4-root", type=Path, default=DEFAULT_V4_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--paired-manifest", type=Path, default=DEFAULT_PAIRED_MANIFEST)
    parser.add_argument("--paired-root", type=Path, default=DEFAULT_PAIRED_DIR)
    parser.add_argument("--stress-dir", type=Path, default=DEFAULT_STRESS_DIR)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cv-jobs", type=int, default=6)
    parser.add_argument("--paired-clean-target", type=int, default=600)
    parser.add_argument("--paired-edited-target", type=int, default=800)
    parser.add_argument("--no-debias-au", action="store_true")
    parser.add_argument("--max-oof-resaved-fp", type=float, default=0.10)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_CV_SPLITS)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--backup-out", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--no-write-model", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"=== ImageTrace V4 Classical Expert (schema=v{FEATURE_SCHEMA_VERSION}, mode={get_vision_mode()}) ===")
    print(f"Features: {len(FEATURE_NAMES_V3_ENG)} (excluded: {EXCLUDED_SHORTCUT_FEATURES}) | workers={args.workers}")

    sha_cache_path = args.cache_dir / "features_by_sha_v3.csv"

    # 1. Build deterministic manifest for 10K classic (7,900) + stress (200) and cache by SHA-256.
    classic_manifest_path, v4_sub_df, stress_meta = _build_classic_manifest_and_stress(
        args.v4_manifest, args.v4_root, args.stress_dir, args.cache_dir
    )
    classic_items = [
        (str(r["sha256"]), str(r["path"]))
        for _, r in pd.concat(
            [v4_sub_df[["sha256", "path"]], stress_meta[["sha256", "path"]]], ignore_index=True
        ).iterrows()
    ]
    sha_feat_df = _ensure_unified_sha_features(
        classic_items,
        sha_cache_path,
        workers=args.workers,
        label="classic_10k+stress",
        seed_legacy_dir=DEFAULT_LEGACY_CACHE_DIR,
        force=args.force_cache,
    )
    v4_train_df, v4_test_df, stress_df = _export_standard_cache_csvs(
        classic_manifest_path, v4_sub_df, stress_meta, sha_feat_df, args.cache_dir
    )
    print(
        f"[cache:classic_10k] Exported standard CSVs -> train={len(v4_train_df)}, "
        f"test={len(v4_test_df)}, stress={len(stress_df)}"
    )

    # 2. Load and cache external_eval_v1 & external_eval_v2.
    ext_packs, ext_shas = _collect_external_items(DEFAULT_EXT_DIRS)
    v4_ext_overlap = set(v4_sub_df["sha256"].astype(str)) & ext_shas
    if v4_ext_overlap:
        raise RuntimeError(f"dataset_10k_v4 overlaps external_eval SHAs: {len(v4_ext_overlap)}")

    ext_sha_items = [
        (str(r["sha256"]), str(r["path"])) for pdf in ext_packs.values() for _, r in pdf.iterrows()
    ]
    sha_feat_df = _ensure_unified_sha_features(
        ext_sha_items,
        sha_cache_path,
        workers=args.workers,
        label="external_eval",
        force=args.force_cache,
    )

    if args.extract_only:
        print(f"Extract-only finished cleanly in {time.perf_counter() - t_start:.1f}s.")
        return

    # 3. Load stratified paired_human_v4 portrait augmentation.
    if not args.paired_manifest.is_file():
        raise FileNotFoundError(
            f"Paired portrait manifest not found: {args.paired_manifest}. Wait for PAIRED_DATA_READY."
        )
    paired_sample_df, paired_stats = _sample_stratified_group_safe_paired(
        args.paired_manifest,
        args.paired_root,
        v4_sub_df,
        ext_shas,
        clean_target=args.paired_clean_target,
        edited_target=args.paired_edited_target,
        random_state=args.random_state,
    )
    print(f"[paired] Sampled {paired_stats['sampled_total_rows']} rows: {paired_stats['by_split_label']}")

    paired_sha_items = [(str(r["sha256"]), str(r["path"])) for _, r in paired_sample_df.iterrows()]
    sha_feat_df = _ensure_unified_sha_features(
        paired_sha_items,
        sha_cache_path,
        workers=args.workers,
        label="paired_human_v4",
        force=args.force_cache,
    )
    feat_lookup = sha_feat_df.drop_duplicates("sha256")[["sha256", *FEATURE_NAMES]]
    paired_merged = paired_sample_df.merge(
        feat_lookup, on="sha256", how="left", validate="many_to_one"
    )
    extract_feature_matrix(paired_merged, FEATURE_NAMES)

    # 4. Assemble leak-free combined train/test tables (+ optional leak-free debias_au).
    v4_train_df = v4_train_df.copy()
    v4_train_df["domain"] = "dataset_10k_v4"
    v4_test_df = v4_test_df.copy()
    v4_test_df["domain"] = "dataset_10k_v4"

    keep_cols = [*CACHE_COLUMNS, "domain"]
    paired_train_df = paired_merged[paired_merged["split"] == "train"][keep_cols].reset_index(drop=True)
    paired_test_df = paired_merged[paired_merged["split"] == "test"][keep_cols].reset_index(drop=True)

    debias_stats: dict[str, Any] = {"enabled": False, "rows_added": 0}
    train_parts: list[pd.DataFrame] = [v4_train_df[keep_cols], paired_train_df]
    if not args.no_debias_au:
        legacy_meta_path = DEFAULT_LEGACY_CACHE_DIR / CACHE_META_FILENAME
        legacy_train_path = DEFAULT_LEGACY_CACHE_DIR / TRAIN_CACHE_FILENAME
        if legacy_meta_path.is_file() and legacy_train_path.is_file():
            lmeta = json.loads(legacy_meta_path.read_text(encoding="utf-8"))
            if (
                lmeta.get("schema_version") == FEATURE_SCHEMA_VERSION
                and lmeta.get("vision_mode") == get_vision_mode()
                and lmeta.get("feature_names") == list(FEATURE_NAMES)
            ):
                import re

                ft_legacy = pd.read_csv(legacy_train_path)
                deb = ft_legacy[ft_legacy["image_id"].astype(str).str.startswith("debias_au_")].copy()
                v4_m_full = pd.read_csv(args.v4_manifest)
                v4_test_stems = {
                    re.sub(r"\.jpg$", "", str(x))
                    for x in v4_m_full.loc[v4_m_full["split"] == "test", "source_origin"]
                }
                stress_stems = {p.stem.split("_", 3)[-1] for p in args.stress_dir.glob("*.jpg")}
                paired_test_sg = set(paired_test_df["source_group"].astype(str))
                bad_shas = (
                    set(v4_m_full.loc[v4_m_full["split"] == "test", "sha256"].astype(str))
                    | set(paired_merged.loc[paired_merged["split"] == "test", "sha256"].astype(str))
                    | set(stress_meta["sha256"].astype(str))
                    | set(ext_shas)
                )
                deb["stem"] = deb["path"].apply(lambda p: Path(str(p)).stem.split("_", 4)[-1])
                deb = deb[
                    (~deb["stem"].isin(v4_test_stems))
                    & (~deb["stem"].isin(stress_stems))
                    & (~deb["source_group"].astype(str).isin(paired_test_sg))
                ].copy()
                deb["resolved_path"] = deb["path"].apply(
                    lambda p: (Path(str(p)) if Path(str(p)).is_file() else (_REPO_ROOT / str(p))).resolve().as_posix()
                )
                deb["sha256"] = deb["resolved_path"].apply(lambda p: _sha256_file(Path(p)))
                deb = deb[~deb["sha256"].isin(bad_shas)].copy()
                # Also exclude any byte-identical duplicate already in v4_train/paired_train.
                existing_tr_shas = set(v4_sub_df["sha256"].astype(str)) | set(
                    paired_merged.loc[paired_merged["split"] == "train", "sha256"].astype(str)
                )
                deb = deb[~deb["sha256"].isin(existing_tr_shas)].drop_duplicates("sha256").reset_index(drop=True)
                if not deb.empty:
                    # Live parity sanity check on 2 rows.
                    max_d = 0.0
                    for ci in (0, len(deb) - 1):
                        live = extract_features(str(deb.iloc[ci]["resolved_path"]))
                        max_d = max(max_d, max(abs(float(deb.iloc[ci][fn]) - float(live[fn])) for fn in FEATURE_NAMES))
                    if max_d > 1e-6:
                        raise RuntimeError(f"debias_au live parity drift: {max_d:.3e}")
                    deb["path"] = deb["resolved_path"]
                    deb["label"] = 0
                    deb["edit_type"] = "resaved_clean"
                    deb["split"] = "train"
                    deb["domain"] = "casia2_train_resaved_au"
                    extract_feature_matrix(deb, FEATURE_NAMES)
                    train_parts.append(deb[keep_cols].reset_index(drop=True))
                    debias_stats = {
                        "enabled": True,
                        "rows_added": int(len(deb)),
                        "parity_max_diff": float(max_d),
                        "test_stem_overlap": 0,
                        "stress_stem_overlap": 0,
                        "external_sha_overlap": 0,
                    }
                    print(f"[debias_au] Added {len(deb)} leak-free CASIA resaved_clean train rows (parity={max_d:.2e}, overlap=0)")

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat([v4_test_df[keep_cols], paired_test_df], ignore_index=True)

    tr_groups = set(train_df["source_group"].astype(str))
    te_groups = set(test_df["source_group"].astype(str))
    if tr_groups & te_groups:
        raise RuntimeError(f"COMBINED train/test source_group leakage detected: {len(tr_groups & te_groups)}")

    print(
        f"[data] Combined train={len(train_df)} (pos={int((train_df['label']==1).sum())}, "
        f"neg={int((train_df['label']==0).sum())}, groups={len(tr_groups)}) | "
        f"test={len(test_df)} (v4={len(v4_test_df)}, paired={len(paired_test_df)}, overlap=0)"
    )

    # 5. Engineer derived features (exact 50-feature FEATURE_NAMES_V3_ENG).
    train_eng_df = augment_v2_features_df(train_df)
    v4_test_eng = augment_v2_features_df(v4_test_df)
    paired_test_eng = augment_v2_features_df(paired_test_df)
    combined_test_eng = augment_v2_features_df(test_df)
    stress_eng = augment_v2_features_df(stress_df)
    ext_eng_packs = {
        name: augment_v2_features_df(
            pdf.merge(feat_lookup, on="sha256", how="left", validate="many_to_one")
        )
        for name, pdf in ext_packs.items()
    }

    def _parse_casia_primary_stem(origin: str) -> str | None:
        import re

        s = str(origin)
        m_au = re.match(r"^Au_([a-z]{3})_(\d{5})", s)
        if m_au:
            return f"casia_stem:{m_au.group(1)}_{m_au.group(2)}"
        m_tp = re.match(r"^Tp_[DS]_[A-Z]+_[A-Z]+_[A-Z]+_([a-z]{3})(\d{5})_", s)
        if m_tp:
            return f"casia_stem:{m_tp.group(1)}_{m_tp.group(2)}"
        return None

    def _build_balanced_cv_groups(
        train_df_in: pd.DataFrame,
        v4_sub_df: pd.DataFrame,
        paired_orig_df: pd.DataFrame,
    ) -> tuple[pd.Series, dict[str, Any]]:
        """Keep all train/test source_groups intact; break only mega-group ``casia:ani_00001``
        inside ``train`` into primary CASIA target stems so all 5 CV folds stay balanced.
        """
        counts = train_df_in["source_group"].astype(str).value_counts()
        mega_groups = set(counts[counts > 500].index.tolist())
        if not mega_groups:
            return train_df_in["source_group"].astype(str).copy(), {"mega_groups_split": []}

        # Map v4 image_id -> parsed primary stem for rows in mega_groups.
        v4_id_to_stem: dict[str, str] = {}
        v4_sha_to_stem: dict[str, str] = {}
        for _, r in v4_sub_df[v4_sub_df["source_group"].isin(mega_groups)].iterrows():
            stem = _parse_casia_primary_stem(str(r["source_origin"]))
            if stem is not None:
                v4_id_to_stem[str(r["image_id"])] = stem
                v4_sha_to_stem[str(r["sha256"])] = stem

        # Map paired person prefix (e.g. "p0031") -> matching v4 casia_stem via clean_orig SHA.
        paired_person_to_stem: dict[str, str] = {}
        for _, r in paired_orig_df[paired_orig_df["source_group"].isin(mega_groups)].iterrows():
            pid = str(r["pair_id"])
            prefix = pid.split("_", 1)[0]
            if prefix not in paired_person_to_stem:
                p_path = Path(str(r["img_path"]))
                if not p_path.is_file():
                    p_path = _REPO_ROOT / p_path
                if p_path.is_file() and "clean_orig" in pid:
                    sha = _sha256_file(p_path)
                    if sha in v4_sha_to_stem:
                        paired_person_to_stem[prefix] = v4_sha_to_stem[sha]

        cv_groups: list[str] = []
        for _, r in train_df_in.iterrows():
            sg = str(r["source_group"])
            if sg not in mega_groups:
                cv_groups.append(sg)
                continue
            iid = str(r["image_id"])
            if iid in v4_id_to_stem:
                cv_groups.append(v4_id_to_stem[iid])
            elif iid.startswith("debias_au_"):
                stem = _parse_casia_primary_stem(Path(str(r["path"])).stem.split("_", 4)[-1] + ".jpg")
                cv_groups.append(stem if stem is not None else f"{sg}:{iid}")
            elif iid.startswith("paired_"):
                prefix = iid[len("paired_") :].split("_", 1)[0]
                cv_groups.append(paired_person_to_stem.get(prefix, f"paired_person:{prefix}"))
            else:
                cv_groups.append(f"{sg}:{iid}")

        s = pd.Series(cv_groups, index=train_df_in.index, name="cv_group")
        info = {
            "mega_groups_split": sorted(mega_groups),
            "original_unique_groups": int(train_df_in["source_group"].nunique()),
            "balanced_unique_cv_groups": int(s.nunique()),
            "max_original_group_size": int(counts.max()),
            "max_cv_group_size": int(s.value_counts().max()),
            "note": (
                "dataset_10k_v4 train/test split keeps original source_group with 0 leakage; "
                "inside train only, transitive donor mega-group casia:ani_00001 (3,047 rows) is "
                "split by primary CASIA target stem (paired variants mapped to same stem) for "
                "balanced 5-fold StratifiedGroupKFold."
            ),
        }
        return s, info

    # 6. Shared StratifiedGroupKFold (5 balanced splits strictly inside train) + ELA baseline.
    paired_raw_for_cv = pd.read_csv(args.paired_manifest)
    cv_group_series, cv_group_info = _build_balanced_cv_groups(train_df, v4_sub_df, paired_raw_for_cv)
    train_for_cv = train_df.copy()
    train_for_cv["source_group"] = cv_group_series.to_numpy()
    train_eng_df["source_group"] = cv_group_series.to_numpy()
    baseline_res = select_ela_threshold(
        train_for_cv,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )
    cv_plan = baseline_res.cv_plan
    fold_summary = [
        f"f{i}:{len(va)}(pos={int((train_df['label'].iloc[va]==1).sum())},neg={int((train_df['label'].iloc[va]==0).sum())})"
        for i, (_, va) in enumerate(cv_plan.folds)
    ]
    print(
        f"[cv] Balanced StratifiedGroupKFold n_splits={cv_plan.n_splits_used} | "
        f"groups={cv_group_info.get('original_unique_groups')}->{cv_group_info.get('balanced_unique_cv_groups')} | "
        f"folds={' '.join(fold_summary)}"
    )
    print(
        f"[cv] ELA baseline T={baseline_res.best_threshold:.6f}, F1={baseline_res.best_metrics.mean_cv_f1:.4f}"
    )

    # 7. Compare HGB, RF, ExtraTrees, and Voting candidates strictly on OOF ROC-AUC.
    feat_list = list(FEATURE_NAMES_V3_ENG)
    t_cv = time.perf_counter()
    print("[tune] HGB V4 (50)...")
    cand_hgb = _tune_candidate(
        train_eng_df, feat_list, cv_plan,
        name="Tuned HGB V4 (50)",
        estimator_cls=HistGradientBoostingClassifier,
        param_grid=hgb_v4_grid,
        random_state=args.random_state,
        n_jobs=args.cv_jobs,
    )
    print(
        f"  -> HGB OOF ROC-AUC={cand_hgb.oof_threshold_metrics['oof_roc_auc']:.4f} "
        f"MF1={cand_hgb.oof_threshold_metrics['oof_macro_f1']:.4f} "
        f"Rec={cand_hgb.oof_threshold_metrics['oof_recall']:.4f} "
        f"Spec={cand_hgb.oof_threshold_metrics['oof_specificity']:.4f} "
        f"RsFP={cand_hgb.oof_threshold_metrics['oof_resaved_fp_rate']:.4f} "
        f"t={cand_hgb.decision_threshold:.2f} | {cand_hgb.best_params}"
    )

    print("[tune] RF V4 (50)...")
    cand_rf = _tune_candidate(
        train_eng_df, feat_list, cv_plan,
        name="Tuned RF V4 (50)",
        estimator_cls=RandomForestClassifier,
        param_grid=rf_v4_grid,
        random_state=args.random_state,
        n_jobs=args.cv_jobs,
    )
    print(
        f"  -> RF  OOF ROC-AUC={cand_rf.oof_threshold_metrics['oof_roc_auc']:.4f} "
        f"MF1={cand_rf.oof_threshold_metrics['oof_macro_f1']:.4f} "
        f"Rec={cand_rf.oof_threshold_metrics['oof_recall']:.4f} "
        f"Spec={cand_rf.oof_threshold_metrics['oof_specificity']:.4f} "
        f"RsFP={cand_rf.oof_threshold_metrics['oof_resaved_fp_rate']:.4f} "
        f"t={cand_rf.decision_threshold:.2f} | {cand_rf.best_params}"
    )

    print("[tune] ExtraTrees V4 (50)...")
    cand_et = _tune_candidate(
        train_eng_df, feat_list, cv_plan,
        name="Tuned ET V4 (50)",
        estimator_cls=ExtraTreesClassifier,
        param_grid=et_v4_grid,
        random_state=args.random_state,
        n_jobs=args.cv_jobs,
    )
    print(
        f"  -> ET  OOF ROC-AUC={cand_et.oof_threshold_metrics['oof_roc_auc']:.4f} "
        f"MF1={cand_et.oof_threshold_metrics['oof_macro_f1']:.4f} "
        f"Rec={cand_et.oof_threshold_metrics['oof_recall']:.4f} "
        f"Spec={cand_et.oof_threshold_metrics['oof_specificity']:.4f} "
        f"RsFP={cand_et.oof_threshold_metrics['oof_resaved_fp_rate']:.4f} "
        f"t={cand_et.decision_threshold:.2f} | {cand_et.best_params}"
    )

    print("[tune] Voting RF+ET+HGB V4 (50) equal weights...")
    cand_vote_eq = _evaluate_voting_candidate(
        train_eng_df, feat_list, cv_plan,
        rf_params=cand_rf.best_params,
        et_params=cand_et.best_params,
        hgb_params=cand_hgb.best_params,
        weights=None,
        name="Voting RF+ET+HGB V4 (50)",
        random_state=args.random_state,
    )
    print(
        f"  -> Vote(1,1,1) OOF ROC-AUC={cand_vote_eq.oof_threshold_metrics['oof_roc_auc']:.4f} "
        f"MF1={cand_vote_eq.oof_threshold_metrics['oof_macro_f1']:.4f} "
        f"t={cand_vote_eq.decision_threshold:.2f}"
    )

    print("[tune] Voting RF+ET+HGB V4 (50) RF-weighted (2,1,1)...")
    cand_vote_rf = _evaluate_voting_candidate(
        train_eng_df, feat_list, cv_plan,
        rf_params=cand_rf.best_params,
        et_params=cand_et.best_params,
        hgb_params=cand_hgb.best_params,
        weights=(2.0, 1.0, 1.0),
        name="Voting Weighted 2xRF+ET+HGB V4 (50)",
        random_state=args.random_state,
    )
    print(
        f"  -> Vote(2,1,1) OOF ROC-AUC={cand_vote_rf.oof_threshold_metrics['oof_roc_auc']:.4f} "
        f"MF1={cand_vote_rf.oof_threshold_metrics['oof_macro_f1']:.4f} "
        f"Rec={cand_vote_rf.oof_threshold_metrics['oof_recall']:.4f} "
        f"RsFP={cand_vote_rf.oof_threshold_metrics['oof_resaved_fp_rate']:.4f} "
        f"t={cand_vote_rf.decision_threshold:.2f}"
    )

    print("[tune] Voting RF+ET+HGB V4 (50) HGB-weighted (1,1,2)...")
    cand_vote_w = _evaluate_voting_candidate(
        train_eng_df, feat_list, cv_plan,
        rf_params=cand_rf.best_params,
        et_params=cand_et.best_params,
        hgb_params=cand_hgb.best_params,
        weights=(1.0, 1.0, 2.0),
        name="Voting Weighted RF+ET+2xHGB V4 (50)",
        random_state=args.random_state,
    )
    print(
        f"  -> Vote(1,1,2) OOF ROC-AUC={cand_vote_w.oof_threshold_metrics['oof_roc_auc']:.4f} "
        f"MF1={cand_vote_w.oof_threshold_metrics['oof_macro_f1']:.4f} "
        f"Rec={cand_vote_w.oof_threshold_metrics['oof_recall']:.4f} "
        f"RsFP={cand_vote_w.oof_threshold_metrics['oof_resaved_fp_rate']:.4f} "
        f"t={cand_vote_w.decision_threshold:.2f}"
    )
    print(f"[tune] All candidates completed in {time.perf_counter() - t_cv:.1f}s.")

    candidates = [
        ("hgb_v4", cand_hgb),
        ("rf_v4", cand_rf),
        ("et_v4", cand_et),
        ("voting_v4", cand_vote_eq),
        ("voting_rf_heavy_v4", cand_vote_rf),
        ("voting_weighted_v4", cand_vote_w),
    ]
    winner_key, winner_res = max(
        candidates,
        key=lambda item: (
            int(bool((item[1].oof_threshold_metrics or {}).get("feasible", False))),
            round(float((item[1].oof_threshold_metrics or {}).get("oof_roc_auc", 0.0)), 4),
            round(float((item[1].oof_threshold_metrics or {}).get("oof_macro_f1", 0.0)), 4),
        ),
    )
    print(
        f"\n[winner] {winner_key} -> {winner_res.name} | "
        f"OOF ROC-AUC={winner_res.oof_threshold_metrics['oof_roc_auc']:.4f}, "
        f"PR-AUC={winner_res.oof_threshold_metrics['oof_pr_auc']:.4f}, "
        f"MF1={winner_res.oof_threshold_metrics['oof_macro_f1']:.4f}, "
        f"t={winner_res.decision_threshold:.2f} "
        f"({winner_res.oof_threshold_metrics['constraint_mode']})"
    )

    # 8. Feature importances & chroma_ela_max_block audit.
    y_train = train_df["label"].astype(np.int64).to_numpy()
    ranked_imps, group_totals = compute_feature_importances(
        winner_res.best_model,
        winner_res.feature_names,
        x_eval=train_eng_df[feat_list],
        y_eval=y_train,
        random_state=args.random_state,
    )
    print("[audit] Auditing chroma_ela_max_block permutation importance + CV ablation...")
    chroma_audit = _audit_chroma_ela_max_block(
        winner_res,
        train_eng_df,
        combined_test_eng,
        cv_plan,
        ranked_imps,
        group_totals,
        random_state=args.random_state,
    )
    print(
        f"  chroma_ela_max_block: bundle_rank={chroma_audit['bundle_entry']['rank']} "
        f"({chroma_audit['bundle_entry']['importance']*100:.1f}%), "
        f"test_perm_rank={chroma_audit['test_permutation_roc_auc']['rank']} "
        f"({chroma_audit['test_permutation_roc_auc']['normalized_share']*100:.1f}%), "
        f"OOF AUC with={chroma_audit['oof_roc_auc_with_chroma']:.4f} vs without={chroma_audit['oof_roc_auc_without_chroma']:.4f}"
    )

    combined_sha = hashlib.sha256(
        (
            f"v4:{_sha256_file(args.v4_manifest)}|"
            f"paired:{_sha256_file(args.paired_manifest)}|"
            f"clean:{args.paired_clean_target}|edited:{args.paired_edited_target}|seed:{args.random_state}"
        ).encode("utf-8")
    ).hexdigest()

    # 9. Evaluate previous v3.1 bundle before overwriting.
    prev_model_path = args.backup_out if args.backup_out.is_file() else args.model_out
    prev_eval: dict[str, Any] | None = None
    if prev_model_path.is_file():
        prev_bundle = load_model_bundle(prev_model_path)
        prev_eval = _eval_bundle_suite(
            prev_bundle,
            v4_test_eng=v4_test_eng,
            paired_test_eng=paired_test_eng,
            stress_eng=stress_eng,
            ext_eng_packs=ext_eng_packs,
            baseline_thresh=baseline_res.best_threshold,
        )

    # 10. Backup existing models/rf_model.joblib -> models/rf_model_v3_1_backup.joblib, save winner.
    backup_created = False
    if not args.no_write_model:
        if args.model_out.is_file() and not args.backup_out.is_file():
            args.backup_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.model_out, args.backup_out)
            backup_created = True
            print(f"[backup] {args.model_out} -> {args.backup_out}")
        elif args.backup_out.is_file():
            print(f"[backup] Keeping existing backup: {args.backup_out}")

        saved_path = save_model_bundle(
            winner_res,
            args.model_out,
            baseline_threshold=baseline_res.best_threshold,
            manifest_sha256=combined_sha,
            train_row_count=len(train_df),
            n_splits_used=cv_plan.n_splits_used,
            random_state=args.random_state,
            feature_importances=ranked_imps,
        )
        new_bundle = load_model_bundle(saved_path)
        print(f"[save] Wrote new bundle -> {saved_path} ({saved_path.stat().st_size / 1024:.1f} KB)")
    else:
        new_bundle = {
            "model": winner_res.best_model,
            "model_name": winner_res.name,
            "feature_names": list(winner_res.feature_names),
            "positive_class": POSITIVE_CLASS,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "vision_mode": get_vision_mode(),
            "uses_derived_features": True,
            "decision_threshold": float(winner_res.decision_threshold),
            "baseline_threshold": float(baseline_res.best_threshold),
            "manifest_sha256": combined_sha,
            "train_row_count": len(train_df),
        }

    # 11. Compatibility + single-row predict_with_bundle parity verification.
    compat_issues = _check_compat(new_bundle)
    if compat_issues:
        raise RuntimeError(f"Bundle compatibility errors: {compat_issues}")

    sample_check = test_df.iloc[:10]
    sample_eng = augment_v2_features_df(sample_check)
    _, batch_scores = _score_bundle_on_df(new_bundle, sample_eng)
    max_parity_diff = 0.0
    for i in range(len(sample_check)):
        raw_feats = {col: float(sample_check.iloc[i][col]) for col in FEATURE_NAMES}
        _, single_score = predict_with_bundle(new_bundle, raw_feats)
        max_parity_diff = max(max_parity_diff, abs(single_score - float(batch_scores[i])))
    if max_parity_diff > 1e-12:
        raise RuntimeError(f"predict_with_bundle parity drift: {max_parity_diff:.3e}")
    print(f"[verify] compat_issues=[] | predict_with_bundle max_diff={max_parity_diff:.2e}")

    new_eval = _eval_bundle_suite(
        new_bundle,
        v4_test_eng=v4_test_eng,
        paired_test_eng=paired_test_eng,
        stress_eng=stress_eng,
        ext_eng_packs=ext_eng_packs,
        baseline_thresh=baseline_res.best_threshold,
    )

    # Audit-only comparison across all 6 candidates (never used for selection).
    candidate_eval_audit: dict[str, Any] = {}
    for ck, cres in candidates:
        cb = {
            "model": cres.best_model,
            "model_name": cres.name,
            "feature_names": list(cres.feature_names),
            "positive_class": POSITIVE_CLASS,
            "decision_threshold": float(cres.decision_threshold),
        }
        ce = _eval_bundle_suite(
            cb,
            v4_test_eng=v4_test_eng,
            paired_test_eng=paired_test_eng,
            stress_eng=stress_eng,
            ext_eng_packs=ext_eng_packs,
            baseline_thresh=baseline_res.best_threshold,
        )
        candidate_eval_audit[ck] = {
            "t": float(cres.decision_threshold),
            "v4_auc": ce["dataset_10k_v4_test"]["metrics"]["roc_auc"],
            "v4_rec": ce["dataset_10k_v4_test"]["metrics"]["recall"],
            "v4_spec": ce["dataset_10k_v4_test"]["metrics"]["specificity"],
            "pair_auc": ce["paired_human_v4_test"]["metrics"]["roc_auc"],
            "pair_rec": ce["paired_human_v4_test"]["metrics"]["recall"],
            "pair_spec": ce["paired_human_v4_test"]["metrics"]["specificity"],
            "stress_fp": ce["casia2_stress_resaved"]["fp"],
            "stress_fp_rate": ce["casia2_stress_resaved"]["false_alarm_rate"],
            "ext1_spec": ce["external_eval_v1"]["metrics"]["specificity"],
            "ext1_rec": ce["external_eval_v1"]["metrics"]["recall"],
            "ext1_rs_fp": ce["external_eval_v1"]["resaved_clean"]["fp"],
            "ext2_spec": ce["external_eval_v2"]["metrics"]["specificity"],
            "ext2_rec": ce["external_eval_v2"]["metrics"]["recall"],
            "ext2_rs_fp": ce["external_eval_v2"]["resaved_clean"]["fp"],
        }
    print("\n=== ALL CANDIDATES AUDIT (POST-HOC, NOT USED FOR SELECTION) ===")
    for ck, ca in candidate_eval_audit.items():
        print(
            f"  {ck:<20} t={ca['t']:.2f} | v4(AUC={ca['v4_auc']:.4f} R={ca['v4_rec']:.3f} S={ca['v4_spec']:.3f}) | "
            f"pair(AUC={ca['pair_auc']:.4f} R={ca['pair_rec']:.3f} S={ca['pair_spec']:.3f}) | "
            f"STRESS={ca['stress_fp']}/200({ca['stress_fp_rate']*100:.1f}%) | "
            f"e1(S={ca['ext1_spec']:.2f} R={ca['ext1_rec']:.2f} Rs={ca['ext1_rs_fp']}/10) | "
            f"e2(S={ca['ext2_spec']:.2f} R={ca['ext2_rec']:.2f} Rs={ca['ext2_rs_fp']}/10)"
        )

    report: dict[str, Any] = {
        "version": "v4_classic_expert",
        "schema_version": FEATURE_SCHEMA_VERSION,
        "vision_mode": get_vision_mode(),
        "feature_count": len(FEATURE_NAMES_V3_ENG),
        "feature_names": list(FEATURE_NAMES_V3_ENG),
        "excluded_features": list(EXCLUDED_SHORTCUT_FEATURES),
        "manifest_sha256": combined_sha,
        "random_state": int(args.random_state),
        "n_splits_used": int(cv_plan.n_splits_used),
        "cv_grouping": cv_group_info,
        "baseline": {
            "feature_name": BASELINE_FEATURE,
            "best_threshold": float(baseline_res.best_threshold),
            "mean_cv_f1": float(baseline_res.best_metrics.mean_cv_f1),
        },
        "datasets": {
            "dataset_10k_v4_train_rows": int(len(v4_train_df)),
            "dataset_10k_v4_test_rows": int(len(v4_test_df)),
            "paired_human_v4_stats": paired_stats,
            "debias_au_stats": debias_stats,
            "combined_train_rows": int(len(train_df)),
            "combined_train_positive": int((train_df["label"] == 1).sum()),
            "combined_train_negative": int((train_df["label"] == 0).sum()),
            "combined_train_groups": int(len(tr_groups)),
            "combined_test_rows": int(len(test_df)),
            "train_test_group_overlap": 0,
            "external_sha_overlap": 0,
        },
        "candidates": {k: _serialize_candidate_summary(res) for k, res in candidates},
        "selected_winner": winner_key,
        "winner_bundle_path": str(args.model_out) if not args.no_write_model else None,
        "backup_bundle_path": str(args.backup_out),
        "backup_created_now": backup_created,
        "compat_issues": compat_issues,
        "predict_with_bundle_max_parity_diff": float(max_parity_diff),
        "chroma_ela_max_block_audit": chroma_audit,
        "feature_importances_top15": ranked_imps[:15],
        "feature_group_totals": {str(k): float(v) for k, v in group_totals.items()},
        "evaluation_v4_winner": new_eval,
        "candidate_eval_audit": candidate_eval_audit,
        "evaluation_v3_1_previous": prev_eval,
        "elapsed_seconds": float(time.perf_counter() - t_start),
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== HELD-OUT EVALUATION SUMMARY (V4 WINNER) ===")
    print(f"  v4_test     : {new_eval['dataset_10k_v4_test']['metrics']}")
    print(f"  v4_breakdown: {new_eval['dataset_10k_v4_test']['by_edit_type']}")
    if "paired_human_v4_test" in new_eval:
        print(f"  paired_test : {new_eval['paired_human_v4_test']['metrics']}")
        print(f"  paired_brk  : {new_eval['paired_human_v4_test']['by_edit_type']}")
    print(f"  stress_200  : {new_eval['casia2_stress_resaved']}")
    print(f"  ext_v1      : {new_eval['external_eval_v1']['metrics']} | brk={new_eval['external_eval_v1']['breakdown']} | rs={new_eval['external_eval_v1']['resaved_clean']}")
    print(f"  ext_v2      : {new_eval['external_eval_v2']['metrics']} | brk={new_eval['external_eval_v2']['breakdown']} | rs={new_eval['external_eval_v2']['resaved_clean']}")
    if prev_eval is not None:
        print("\n=== PREVIOUS V3.1 COMPARISON ===")
        print(f"  v3.1 v4_test: {prev_eval['dataset_10k_v4_test']['metrics']}")
        if "paired_human_v4_test" in prev_eval:
            print(f"  v3.1 paired : {prev_eval['paired_human_v4_test']['metrics']}")
        print(f"  v3.1 stress : {prev_eval['casia2_stress_resaved']}")
        print(f"  v3.1 ext_v1 : {prev_eval['external_eval_v1']['metrics']} | rs={prev_eval['external_eval_v1']['resaved_clean']}")
        print(f"  v3.1 ext_v2 : {prev_eval['external_eval_v2']['metrics']} | rs={prev_eval['external_eval_v2']['resaved_clean']}")
    print(f"\nReport saved -> {args.report_out} | Total elapsed={time.perf_counter() - t_start:.1f}s")


def main() -> None:
    _main_impl()


if __name__ == "__main__":
    main()
