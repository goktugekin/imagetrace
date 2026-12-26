"""Train Uzman 1 V5.0 (balanced classical forensic ensemble, exact 50 FEATURE_NAMES_V3_ENG).

Adds cached V3 features from:
  - data/imd2020_v5/imd2020_manifest.csv (split == 'train', REAL Photoshop edits + originals!)
  - data/v5_training_pack/clean_hard_neg_manifest.csv (2,000 single/double-JPEG/autotone clean)
  - data/v5_training_pack/fg_splice_manifest.csv (600 real foreground-cutout splices)
to existing cached V4 train + weakspot_train_v5 caches.

Balances clean vs manipulated 1.0 : 1.0 via sample_weight during fitting (eliminating the
V4.5 2.15:1 positive skew!), evaluates 3 candidates (voting_weighted_v5, voting_calibrated_v5,
hgb_calibrated_v5), calibrates threshold strictly on 5-fold group-safe OOF folds requiring
OOF clean Spec >= 0.93 AND OOF resaved_clean FP <= 0.05.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train_rf import (
    FEATURE_NAMES_V3_ENG,
    augment_v2_features_df,
    load_model_bundle,
)
from src.vision_bridge import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, get_vision_mode

SEED = 42
DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "rf_model.joblib"
BACKUP_PATH = MODELS_DIR / "rf_model_v4_0_backup.joblib"
REPORT_PATH = REPORTS_DIR / "v5_classic_eval.json"


def _extract_worker(args: tuple[str, str]) -> dict[str, Any]:
    iid, abs_path = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import cv2
    cv2.setNumThreads(1)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.vision_bridge import extract_features
    fv = extract_features(Path(abs_path))
    fv["id"] = iid
    return fv


def extract_or_load_cache(manifest_df: pd.DataFrame, cache_path: Path, tag: str) -> pd.DataFrame:
    if cache_path.is_file():
        cached = pd.read_csv(cache_path)
        if len(cached) == len(manifest_df) and set(FEATURE_NAMES).issubset(cached.columns):
            print(f"[Cache HIT] {tag}: {cache_path.name} ({len(cached)} rows)")
            return cached

    print(f"[Extract] {tag}: extracting V3 features for {len(manifest_df)} images (workers=12) ...", flush=True)
    t0 = time.time()
    tasks = [(str(r["id"]), str(REPO_ROOT / r["path"])) for _, r in manifest_df.iterrows()]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_extract_worker, t) for t in tasks]
        done = 0
        for f in as_completed(futs):
            rows.append(f.result())
            done += 1
            if done % 500 == 0:
                print(f"  {tag}: {done}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)
    feat_df = pd.DataFrame(rows)
    merged = manifest_df.merge(feat_df, on="id", how="inner")
    assert len(merged) == len(manifest_df), f"Row mismatch for {tag}: {len(merged)} vs {len(manifest_df)}"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(cache_path, index=False)
    print(f"[Cache SAVED] {tag}: {len(merged)} rows in {time.time() - t0:.1f}s", flush=True)
    return merged


def _eval_binary(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, float]:
    pred = (p >= thr).astype(int)
    is_neg = y == 0
    return {
        "n": int(len(y)),
        "acc": round(float(accuracy_score(y, pred)), 4),
        "prec": round(float(precision_score(y, pred, zero_division=0)), 4),
        "rec": round(float(recall_score(y, pred, zero_division=0)), 4),
        "spec": round(float(np.mean(pred[is_neg] == 0)) if is_neg.any() else 0.0, 4),
        "fp_rate": round(float(np.mean(pred[is_neg] == 1)) if is_neg.any() else 0.0, 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
    }


def _select_threshold_strict(y: np.ndarray, p: np.ndarray, is_resaved: np.ndarray) -> tuple[float, bool]:
    is_neg = y == 0
    best_thr, best_f1 = 0.78, -1.0
    for thr in np.linspace(0.45, 0.92, 95):
        spec = float(np.mean(p[is_neg] < thr))
        rs_fp = float(np.mean(p[is_resaved] >= thr)) if is_resaved.any() else 0.0
        f1 = f1_score(y, (p >= thr).astype(int), zero_division=0)
        if spec >= 0.93 and rs_fp <= 0.05 and f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    if best_f1 >= 0:
        return round(best_thr, 4), True
    # Slight fallback while staying conservative
    for thr in np.linspace(0.50, 0.94, 89):
        spec = float(np.mean(p[is_neg] < thr))
        rs_fp = float(np.mean(p[is_resaved] >= thr)) if is_resaved.any() else 0.0
        f1 = f1_score(y, (p >= thr).astype(int), zero_division=0)
        if spec >= 0.91 and rs_fp <= 0.07 and f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return round(best_thr, 4), False


def _make_base_voting() -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=220, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample", random_state=SEED, n_jobs=1)),
            ("et", ExtraTreesClassifier(n_estimators=220, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample", random_state=SEED + 1, n_jobs=1)),
            ("hgb", HistGradientBoostingClassifier(max_iter=360, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.2, random_state=SEED + 2)),
        ],
        voting="soft",
        weights=[1, 1, 2],
    )


def _make_candidates() -> dict[str, Any]:
    return {
        "voting_weighted_v5": _make_base_voting(),
        "voting_calibrated_v5": CalibratedClassifierCV(
            estimator=_make_base_voting(), method="isotonic", cv=3, n_jobs=1
        ),
        "hgb_calibrated_v5": CalibratedClassifierCV(
            estimator=HistGradientBoostingClassifier(
                max_iter=380, learning_rate=0.045, max_leaf_nodes=31, min_samples_leaf=22,
                l2_regularization=1.5, random_state=SEED,
            ),
            method="isotonic", cv=3, n_jobs=1,
        ),
    }


def _compute_balanced_weights(y: np.ndarray) -> np.ndarray:
    n = len(y)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    w_pos = n / (2.0 * max(1, n_pos))
    w_neg = n / (2.0 * max(1, n_neg))
    return np.where(y == 1, w_pos, w_neg).astype(np.float64)


def main() -> None:
    t0 = time.time()
    raw_cols = list(FEATURE_NAMES)

    # 1. Extract/load new V5 caches
    imd_df = pd.read_csv(DATA_DIR / "imd2020_v5" / "imd2020_manifest.csv")
    imd_tr_df = imd_df[imd_df["split"] == "train"].copy().reset_index(drop=True)
    imd_te_df = imd_df[imd_df["split"] == "test"].copy().reset_index(drop=True)
    chn_df = pd.read_csv(DATA_DIR / "v5_training_pack" / "clean_hard_neg_manifest.csv")
    fg_df = pd.read_csv(DATA_DIR / "v5_training_pack" / "fg_splice_manifest.csv")

    f_imd_tr = extract_or_load_cache(imd_tr_df, DATA_DIR / "imd2020_v5" / "feature_cache_v3" / "features_imd2020_train.csv", "imd2020_train")
    f_imd_te = extract_or_load_cache(imd_te_df, DATA_DIR / "imd2020_v5" / "feature_cache_v3" / "features_imd2020_test.csv", "imd2020_test")
    f_chn = extract_or_load_cache(chn_df, DATA_DIR / "v5_training_pack" / "feature_cache_v3" / "features_clean_hard_neg.csv", "clean_hard_neg")
    f_fg = extract_or_load_cache(fg_df, DATA_DIR / "v5_training_pack" / "feature_cache_v3" / "features_fg_splice.csv", "fg_splice")

    # 2. Load existing cached V4 + weakspot_v5 matrices
    tr_v4 = pd.read_csv(DATA_DIR / "dataset_10k_v4" / "feature_cache_v3" / "features_train.csv")
    te_v4 = pd.read_csv(DATA_DIR / "dataset_10k_v4" / "feature_cache_v3" / "features_test.csv")
    st_v4 = pd.read_csv(DATA_DIR / "dataset_10k_v4" / "feature_cache_v3" / "features_stress.csv")
    ws_feat = pd.read_csv(DATA_DIR / "weakspot_train_v5" / "feature_cache_v3" / "features_ws_general.csv")

    def _pack(df: pd.DataFrame, lbl_col: str, grp_col: str, is_rs: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({
            **{c: df[c].astype(np.float64) for c in raw_cols},
            "label": df[lbl_col].astype(int),
            "cv_group": df[grp_col].astype(str),
            "is_resaved": is_rs.astype(int).to_numpy(),
        })

    tr_edit_col = tr_v4["edit_type"].astype(str) if "edit_type" in tr_v4.columns else pd.Series("", index=tr_v4.index)
    tr_grp_col = "cv_group" if "cv_group" in tr_v4.columns else "source_group"
    parts = [
        _pack(tr_v4, "label", tr_grp_col, tr_edit_col.str.contains("resave|debias|yeniden", case=False, na=False)),
        _pack(ws_feat, "label", "source_group", ws_feat["edit_type"] == "clean_hard_neg"),
        _pack(f_imd_tr, "label", "scene_cluster", f_imd_tr["label"] == 0),
        _pack(f_chn, "label", "source_group", pd.Series(True, index=f_chn.index)),
        _pack(f_fg, "label", "source_group", pd.Series(False, index=f_fg.index)),
    ]
    train_all = pd.concat(parts, ignore_index=True)

    feat_cols = list(FEATURE_NAMES_V3_ENG)
    X_tr = augment_v2_features_df(train_all[raw_cols])[feat_cols]
    y_tr = train_all["label"].to_numpy(dtype=int)
    g_tr = train_all["cv_group"].to_numpy()
    rs_tr = train_all["is_resaved"].to_numpy(dtype=bool)

    X_te = augment_v2_features_df(te_v4[raw_cols])[feat_cols]
    y_te = te_v4["label"].to_numpy(dtype=int)
    X_st = augment_v2_features_df(st_v4[raw_cols])[feat_cols]
    X_imd_te = augment_v2_features_df(f_imd_te[raw_cols])[feat_cols]
    y_imd_te = f_imd_te["label"].to_numpy(dtype=int)

    print(f"[Train] rows={len(X_tr)} pos={int(y_tr.sum())} neg={int((y_tr==0).sum())} resaved_neg={int(rs_tr.sum())} ratio={y_tr.sum()/max(1,(y_tr==0).sum()):.2f}:1")

    grp_vc = pd.Series(g_tr).value_counts()
    mega = set(grp_vc[grp_vc > 250].index.tolist())
    cv_groups = np.array([f"{g}_b{i%5}" if g in mega else g for i, g in enumerate(g_tr)])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(X_tr, y_tr, cv_groups))

    cand_results: dict[str, Any] = {}
    for name, est in _make_candidates().items():
        tc = time.time()
        oof = np.zeros(len(X_tr), dtype=np.float64)
        for tr_i, va_i in splits:
            clf = clone(est)
            sw = _compute_balanced_weights(y_tr[tr_i])
            clf.fit(X_tr.iloc[tr_i], y_tr[tr_i], sample_weight=sw)
            oof[va_i] = clf.predict_proba(X_tr.iloc[va_i])[:, 1]
        thr, strict_ok = _select_threshold_strict(y_tr, oof, rs_tr)
        m = _eval_binary(y_tr, oof, thr)
        m["threshold"] = thr
        m["strict_gate_met"] = bool(strict_ok)
        m["resaved_fp"] = round(float(np.mean(oof[rs_tr] >= thr)), 4) if rs_tr.any() else 0.0
        m["sec"] = round(time.time() - tc, 1)
        cand_results[name] = m
        print(
            f"  [CV {name}] AUC={m['roc_auc']:.4f} F1={m['f1']:.4f} Spec={m['spec']:.4f} "
            f"RsFP={m['resaved_fp']:.4f} gate={strict_ok} t={thr:.3f} ({m['sec']}s)",
            flush=True,
        )

    # Pick winner: prefer candidates meeting strict gate, highest ROC-AUC, tie-break lowest resaved_fp
    ranked = sorted(
        cand_results.items(),
        key=lambda kv: (kv[1]["strict_gate_met"], kv[1]["roc_auc"], -kv[1]["resaved_fp"]),
        reverse=True,
    )
    best_name = ranked[0][0]
    best_thr = cand_results[best_name]["threshold"]

    winner = _make_candidates()[best_name]
    sw_full = _compute_balanced_weights(y_tr)
    winner.fit(X_tr, y_tr, sample_weight=sw_full)

    te_p = winner.predict_proba(X_te)[:, 1]
    st_p = winner.predict_proba(X_st)[:, 1]
    imd_p = winner.predict_proba(X_imd_te)[:, 1]
    te_m = _eval_binary(y_te, te_p, best_thr)
    imd_m = _eval_binary(y_imd_te, imd_p, best_thr)
    st_fp = float(np.mean(st_p >= best_thr))
    print(f"[WINNER {best_name}] t={best_thr:.3f} | test_10k={te_m}")
    print(f"  test_imd2020={imd_m} | stress_FP={st_fp:.4f} ({int((st_p>=best_thr).sum())}/{len(st_p)})")

    old_bundle = joblib.load(BACKUP_PATH if BACKUP_PATH.exists() else MODEL_PATH)
    new_bundle = dict(old_bundle)
    new_bundle["model"] = winner
    new_bundle["model_name"] = f"{best_name} V5.0 (50)"
    new_bundle["feature_names"] = tuple(feat_cols)
    new_bundle["feature_schema_version"] = FEATURE_SCHEMA_VERSION
    new_bundle["vision_mode"] = get_vision_mode()
    new_bundle["decision_threshold"] = float(best_thr)
    new_bundle["cv_metrics"] = cand_results[best_name]

    tmp = MODEL_PATH.with_suffix(".joblib.tmp")
    joblib.dump(new_bundle, tmp, compress=3)
    tmp.replace(MODEL_PATH)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"[Saved] {MODEL_PATH} ({size_mb:.2f} MiB, n_jobs=1, compress=3)")

    reloaded = load_model_bundle(MODEL_PATH)
    from app import check_bundle_compatibility
    issues = check_bundle_compatibility(reloaded)
    assert not issues, f"Bundle compatibility issues: {issues}"

    report = {
        "version": "v5.0",
        "winner": best_name,
        "decision_threshold": best_thr,
        "model_size_mb": round(size_mb, 2),
        "candidates": cand_results,
        "test_10k_metrics": te_m,
        "test_imd2020_metrics": imd_m,
        "stress_fp_rate": round(st_fp, 4),
        "stress_fp_count": int((st_p >= best_thr).sum()),
        "stress_n": int(len(st_p)),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved {REPORT_PATH} in {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
