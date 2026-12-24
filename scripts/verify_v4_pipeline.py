"""End-to-end verification suite for the ImageTrace V4 pipeline.

Evaluates the live combined pipeline:
  - Uzman 1: Classical forensic tabular model (``models/rf_model.joblib``)
  - Uzman 2: 3-class ConvNeXt-Tiny deep visual detector (``models/ai_expert.pt``)
  - Uzman 3: Human face/body region edit localizer (``models/region_expert.pt``)
  - JPEG Plus copy-move detector (``motor.imagetrace_plus.analyze_bytes``)
  - Fusion: ``src.joint_decision.joint_decision``
  - Dynamic Turkish diagnostics: ``src.forensic_explainer.analyze_image_for_user``

Evaluated splits (all held-out / external, zero training tuning):
  1. ``data/dataset_10k_v4/manifest.csv`` -> ``split == "test"``
  2. ``data/paired_human_v4/paired_manifest.csv`` -> ``split == "test"``
  3. ``data/external_eval_v1`` (50 main + 10 resaved_clean)
  4. ``data/external_eval_v2`` (50 main + 10 resaved_clean)
  5. ``data/casia2_stress_resaved`` (200 resaved clean CASIA images)

Also prints 6 distinct qualitative Turkish diagnosis samples and writes the
structured report to ``reports/v4_pipeline_verification.json``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from motor.imagetrace_plus import analyze_bytes as jpeg_plus_analyze_bytes
from src.forensic_explainer import UserAnalysisReport, analyze_image_for_user
from src.joint_decision import joint_decision
from src.train_rf import DEFAULT_MODEL_PATH, load_model_bundle, predict_with_bundle
from src.vision_bridge import (
    FEATURE_SCHEMA_VERSION,
    extract_features,
    get_vision_mode,
)

try:
    from src.ai_detector import load_ai_expert, predict_ai_expert
except ImportError:
    load_ai_expert = None  # type: ignore[assignment]
    predict_ai_expert = None  # type: ignore[assignment]

try:
    from src.region_expert import load_region_expert, predict_region_expert
except ImportError:
    load_region_expert = None  # type: ignore[assignment]
    predict_region_expert = None  # type: ignore[assignment]


DEFAULT_DATASET_10K = _REPO_ROOT / "data" / "dataset_10k_v4"
DEFAULT_PAIRED_HUMAN = _REPO_ROOT / "data" / "paired_human_v4"
DEFAULT_EXT_V1 = _REPO_ROOT / "data" / "external_eval_v1"
DEFAULT_EXT_V2 = _REPO_ROOT / "data" / "external_eval_v2"
DEFAULT_STRESS_DIR = _REPO_ROOT / "data" / "casia2_stress_resaved"
DEFAULT_RF_MODEL = _REPO_ROOT / DEFAULT_MODEL_PATH
DEFAULT_AI_MODEL = _REPO_ROOT / "models" / "ai_expert.pt"
DEFAULT_REGION_MODEL = _REPO_ROOT / "models" / "region_expert.pt"
DEFAULT_REPORT_OUT = _REPO_ROOT / "reports" / "v4_pipeline_verification.json"

_FLAGGED_TITLES = frozenset({"Şüpheli", "Yapay Zekâ Üretimi"})
_BROAD_FLAGGED_TITLES = frozenset({"Şüpheli", "Yapay Zekâ Üretimi", "İncelenmesi Önerilir"})
_FORBIDDEN_JARGON_RE = re.compile(
    r"\b("
    r"ELA|ORB|SIFT|DQT|RANSAC|HSV|MediaPipe|Laplacian|Gaussian|"
    r"Ensemble|V2|V3|V4|EXIF|Random Forest|BAG|SRM|"
    r"ConvNeXt|ResNet|UNet|U-Net|FPN|PyTorch|Torch|CUDA"
    r")\b",
    re.IGNORECASE,
)


def _init_cv_worker() -> None:
    cv2.setNumThreads(1)


def _extract_features_worker(path_str: str) -> tuple[str, dict[str, float] | None, str | None]:
    try:
        feats = extract_features(Path(path_str))
        return path_str, {k: float(v) for k, v in feats.items()}, None
    except Exception as exc:
        return path_str, None, f"{type(exc).__name__}: {exc}"


def _jpeg_plus_worker(path_str: str) -> tuple[str, dict[str, Any]]:
    try:
        raw_bytes = Path(path_str).read_bytes()
        res = jpeg_plus_analyze_bytes(raw_bytes)
        dec = dict(res.get("decision") or {})
        heat = res.get("heat")
        heat_nonzero = int(np.count_nonzero(heat)) if heat is not None else 0
        return path_str, {
            "decision": dec,
            "heat_nonzero": heat_nonzero,
            "error": None,
        }
    except Exception as exc:
        return path_str, {
            "decision": {"alert": None, "fallback": True},
            "heat_nonzero": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _resolve_path(raw_str: str, base_dir: Path) -> Path:
    p = Path(raw_str)
    if p.is_absolute():
        return p
    cand_repo = _REPO_ROOT / p
    if cand_repo.is_file():
        return cand_repo
    cand_base = base_dir / p
    if cand_base.is_file():
        return cand_base
    return cand_base


def _read_bgr(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError(f"Görsel çözülemedi: {path}")
    return img


def _read_gray(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        raise ValueError(f"Maske çözülemedi: {path}")
    return img


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_div(num: int | float, den: int | float) -> float:
    return float(num / den) if den else 0.0


def _binary_metrics(y_true: list[int], y_pred: list[int], scores: list[float] | None = None) -> dict[str, Any]:
    if not y_true:
        return {"n": 0}
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(yt, yp, labels=[0, 1]).ravel())
    out: dict[str, Any] = {
        "n": int(len(yt)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, pos_label=1, zero_division=0)),
        "recall": float(recall_score(yt, yp, pos_label=1, zero_division=0)),
        "specificity": _safe_div(tn, tn + fp),
        "fp_rate": _safe_div(fp, tn + fp),
        "f1": float(f1_score(yt, yp, pos_label=1, zero_division=0)),
    }
    if scores is not None and len(set(y_true)) == 2:
        sc = np.asarray(scores, dtype=np.float64)
        if np.all(np.isfinite(sc)):
            out["roc_auc"] = float(roc_auc_score(yt, sc))
            out["pr_auc"] = float(average_precision_score(yt, sc, pos_label=1))
    return out


def _select_region_edits(region_res: Mapping[str, Any] | None, edit_threshold: float) -> tuple[str, ...]:
    """Mirror app.py::_extract_region_edits verbatim for joint_decision parity."""
    _ = edit_threshold
    if not isinstance(region_res, Mapping) or not bool(region_res.get("available")):
        return ()
    raw_prob = region_res.get("edit_prob")
    region_prob = float(raw_prob) if isinstance(raw_prob, (int, float)) and not isinstance(raw_prob, bool) else None
    top_edits = region_res.get("top_edits") or ()
    picked: list[str] = []
    for item in top_edits:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            name, score = str(item[0]).strip().lower(), item[1]
            if isinstance(score, (int, float)) and not isinstance(score, bool) and float(score) >= 0.45:
                picked.append(name)
    if not picked and region_prob is not None and region_prob >= 0.45:
        edit_types = region_res.get("edit_types") or {}
        if isinstance(edit_types, Mapping) and edit_types:
            best_name = max(
                edit_types.items(),
                key=lambda kv: float(kv[1]) if isinstance(kv[1], (int, float)) and not isinstance(kv[1], bool) else -1.0,
            )[0]
            picked.append(str(best_name).strip().lower())
    return tuple(picked)


def _call_joint_decision(
    rf_label: int | None,
    plus_decision: Mapping[str, Any],
    *,
    rf_score: float | None,
    ml_threshold: float,
    ai_res: Mapping[str, Any] | None,
    region_res: Mapping[str, Any] | None,
    region_threshold: float,
) -> tuple[str, str]:
    ai_prob = float(ai_res["p_ai"]) if ai_res and ai_res.get("available") else None
    ai_thresh = float(ai_res["ai_threshold"]) if ai_res and ai_res.get("available") else 0.60
    region_prob = float(region_res["edit_prob"]) if region_res and region_res.get("available") else None
    region_edits = _select_region_edits(region_res, region_threshold)
    return joint_decision(
        rf_label,
        dict(plus_decision),
        ml_prob=rf_score,
        ml_threshold=ml_threshold,
        ai_prob=ai_prob,
        ai_threshold=ai_thresh,
        region_prob=region_prob,
        region_edits=region_edits,
    )


def _call_explainer(
    image_path: Path,
    features: Mapping[str, float],
    rf_score: float | None,
    rf_label: int | None,
    *,
    ml_threshold: float,
    ai_res: Mapping[str, Any] | None,
    region_res: Mapping[str, Any] | None,
    plus_decision: Mapping[str, Any] | None,
) -> UserAnalysisReport:
    plus_alert = bool(plus_decision.get("alert")) if plus_decision and plus_decision.get("alert") is not None else False
    return analyze_image_for_user(
        image_path,
        features,
        rf_score,
        rf_label,
        decision_threshold=ml_threshold,
        ai_result=dict(ai_res) if ai_res is not None else None,
        region_result=dict(region_res) if region_res is not None else None,
        jpeg_plus_alert=plus_alert,
    )


def _extract_features_batch(
    paths: list[Path],
    workers: int,
    label: str,
) -> tuple[dict[str, dict[str, float]], list[str]]:
    unique = sorted({str(p.resolve()) for p in paths})
    out: dict[str, dict[str, float]] = {}
    errors: list[str] = []
    if not unique:
        return out, errors
    t0 = time.perf_counter()
    print(f"[Uzman 1 features] {label}: {len(unique)} unique images (workers={workers})...")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_cv_worker) as pool:
        futures = [pool.submit(_extract_features_worker, p) for p in unique]
        done = 0
        for fut in as_completed(futures):
            path_str, feats, err = fut.result()
            done += 1
            if feats is not None:
                out[path_str] = feats
            else:
                errors.append(f"{path_str}: {err}")
            if done % 250 == 0 or done == len(unique):
                print(f"  features {done}/{len(unique)} ({time.perf_counter() - t0:.1f}s)")
    return out, errors


def _run_jpeg_plus_batch(
    paths: list[Path],
    workers: int,
    label: str,
) -> tuple[dict[str, dict[str, Any]], int]:
    unique = sorted({str(p.resolve()) for p in paths})
    out: dict[str, dict[str, Any]] = {}
    errors = 0
    if not unique:
        return out, 0
    t0 = time.perf_counter()
    print(f"[JPEG Plus] {label}: {len(unique)} unique images (workers={workers})...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_jpeg_plus_worker, p) for p in unique]
        done = 0
        for fut in as_completed(futures):
            path_str, res = fut.result()
            done += 1
            out[path_str] = res
            if res.get("error"):
                errors += 1
            if done % 100 == 0 or done == len(unique):
                rate = done / max(time.perf_counter() - t0, 1e-6)
                print(f"  jpeg_plus {done}/{len(unique)} ({time.perf_counter() - t0:.1f}s, {rate:.2f} img/s, errs={errors})")
    return out, errors


def _run_gpu_experts_batch(
    paths: list[Path],
    ai_bundle: Any,
    region_bundle: Any,
    *,
    run_region_set: set[str],
    label: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    unique = sorted({str(p.resolve()) for p in paths})
    ai_out: dict[str, dict[str, Any]] = {}
    reg_out: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    if not unique:
        return ai_out, reg_out, errors
    t0 = time.perf_counter()
    ai_dev = ai_bundle.get("device", "unknown") if isinstance(ai_bundle, Mapping) else "none"
    reg_dev = region_bundle.get("device", "unknown") if isinstance(region_bundle, Mapping) else "none"
    print(
        f"[Uzman 2/3 GPU] {label}: {len(unique)} unique images "
        f"(region on {len(run_region_set)}, ai_dev={ai_dev}, reg_dev={reg_dev})..."
    )
    for idx, path_str in enumerate(unique, start=1):
        try:
            bgr = _read_bgr(Path(path_str))
            if ai_bundle is not None and predict_ai_expert is not None:
                ai_out[path_str] = dict(predict_ai_expert(bgr, ai_bundle, is_bgr=True))
            if region_bundle is not None and predict_region_expert is not None and path_str in run_region_set:
                reg_out[path_str] = dict(predict_region_expert(bgr, region_bundle))
        except Exception as exc:
            errors.append(f"{path_str}: {type(exc).__name__}: {exc}")
        if idx % 300 == 0 or idx == len(unique):
            print(f"  gpu {idx}/{len(unique)} ({time.perf_counter() - t0:.1f}s)")
    return ai_out, reg_out, errors


def _strip_mask_for_json(reg_res: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if reg_res is None:
        return None
    out = {k: v for k, v in reg_res.items() if k != "mask_map"}
    if "edit_prob" in out:
        out["edit_prob"] = float(out["edit_prob"])
    if "top_edits" in out:
        out["top_edits"] = [[str(n), round(float(s), 4)] for n, s in out["top_edits"]]
    if "edit_types" in out:
        out["edit_types"] = {str(k): round(float(v), 4) for k, v in out["edit_types"].items()}
    return out


def _compute_localization_metrics(
    mask_map: np.ndarray,
    gt_mask_gray: np.ndarray,
    report: UserAnalysisReport,
    *,
    prob_thresh: float = 0.45,
) -> dict[str, Any]:
    gt_bin = gt_mask_gray > 127
    gh, gw = gt_bin.shape[:2]
    pred_resized = cv2.resize(
        np.asarray(mask_map, dtype=np.float32),
        (gw, gh),
        interpolation=cv2.INTER_LINEAR,
    )
    pred_bin = pred_resized >= prob_thresh
    gt_area = int(gt_bin.sum())
    pred_area = int(pred_bin.sum())
    inter = int((pred_bin & gt_bin).sum())
    union = int((pred_bin | gt_bin).sum())
    iou = _safe_div(inter, union) if union > 0 else 0.0

    py, px = np.unravel_index(int(np.argmax(pred_resized)), pred_resized.shape)
    peak_val = float(pred_resized[py, px])
    gt_dilated = cv2.dilate(gt_bin.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    peak_hit = bool(gt_area > 0 and gt_dilated[py, px] and peak_val >= prob_thresh)
    peak_raw_hit = bool(gt_area > 0 and gt_dilated[py, px])

    ring_hit = False
    if report.is_localized and report.regions and gt_area > 0:
        for reg in report.regions:
            rx = int(np.clip(round(reg.cx * (gw - 1)), 0, gw - 1))
            ry = int(np.clip(round(reg.cy * (gh - 1)), 0, gh - 1))
            if gt_dilated[ry, rx]:
                ring_hit = True
                break
    return {
        "iou": float(iou),
        "peak_val": peak_val,
        "peak_hit": peak_hit,
        "peak_raw_hit": peak_raw_hit,
        "ring_hit": ring_hit,
        "pred_area": pred_area,
        "gt_area": gt_area,
    }


def _find_jargon(texts: list[str]) -> list[str]:
    hits: list[str] = []
    for text in texts:
        for match in _FORBIDDEN_JARGON_RE.finditer(text or ""):
            hits.append(f"{match.group(0)} in: {text[:80]}")
    return hits


def _eval_dataset_10k(
    rows: list[dict[str, str]],
    base_dir: Path,
    *,
    rf_bundle: Mapping[str, Any],
    ml_threshold: float,
    region_threshold: float,
    feat_map: Mapping[str, dict[str, float]],
    ai_map: Mapping[str, dict[str, Any]],
    reg_map: Mapping[str, dict[str, Any]],
    plus_map: Mapping[str, dict[str, Any]],
    plus_enabled: bool,
) -> dict[str, Any]:
    class_map = {"gercek": "real", "klasik_manipule": "classic_manipulated", "yapay_zeka": "ai_generated"}
    confusion: dict[str, Counter[str]] = {c: Counter() for c in ("real", "classic_manipulated", "ai_generated")}
    per_class: dict[str, dict[str, int]] = {
        c: {
            "n": 0,
            "rf_pos": 0,
            "ai_pred_ai": 0,
            "ai_pred_classic": 0,
            "ai_pred_real": 0,
            "plus_alert": 0,
            "plus_fallback": 0,
            "joint_ai": 0,
            "joint_suspicious": 0,
            "joint_review": 0,
            "joint_clean": 0,
            "joint_incomplete": 0,
        }
        for c in ("real", "classic_manipulated", "ai_generated")
    }
    subcat_stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    y_bin: list[int] = []
    rf_preds: list[int] = []
    rf_scores: list[float] = []
    ai_fake_scores: list[float] = []
    ai_true_ai: list[int] = []
    ai_pred_ai_bin: list[int] = []
    ai_scores_only: list[float] = []
    joint_strict_preds: list[int] = []
    joint_broad_preds: list[int] = []
    missing_features = 0

    for row in rows:
        p = str(_resolve_path(row["rel_path"], base_dir).resolve())
        feats = feat_map.get(p)
        ai_res = ai_map.get(p)
        reg_res = reg_map.get(p)
        plus_entry = plus_map.get(p) if plus_enabled else None
        plus_dec = plus_entry["decision"] if plus_entry else {"alert": False, "fallback": False}

        if feats is None:
            missing_features += 1
            rf_label, rf_score = None, None
        else:
            rf_label, rf_score = predict_with_bundle(rf_bundle, feats)

        title, _note = _call_joint_decision(
            rf_label,
            plus_dec,
            rf_score=rf_score,
            ml_threshold=ml_threshold,
            ai_res=ai_res,
            region_res=reg_res,
            region_threshold=region_threshold,
        )

        cls = class_map[row["category"]]
        sub = row["subcategory"]
        st = per_class[cls]
        st["n"] += 1
        confusion[cls][title] += 1
        subcat_stats[sub]["n"] += 1
        subcat_stats[sub][f"joint:{title}"] += 1

        if rf_label == 1:
            st["rf_pos"] += 1
            subcat_stats[sub]["rf_pos"] += 1
        if plus_dec.get("alert"):
            st["plus_alert"] += 1
            subcat_stats[sub]["plus_alert"] += 1
        if plus_dec.get("fallback"):
            st["plus_fallback"] += 1

        ai_p_ai = float(ai_res["p_ai"]) if ai_res and ai_res.get("available") else 0.0
        ai_p_real = float(ai_res["p_real"]) if ai_res and ai_res.get("available") else 1.0
        ai_thresh = float(ai_res["ai_threshold"]) if ai_res and ai_res.get("available") else 0.60
        if ai_res and ai_res.get("available"):
            pc = ai_res["pred_class"]
            if pc == "ai_generated":
                st["ai_pred_ai"] += 1
                subcat_stats[sub]["ai_pred_ai"] += 1
            elif pc == "classic_manipulated":
                st["ai_pred_classic"] += 1
            else:
                st["ai_pred_real"] += 1

        if title == "Yapay Zekâ Üretimi":
            st["joint_ai"] += 1
        elif title == "Şüpheli":
            st["joint_suspicious"] += 1
        elif title == "İncelenmesi Önerilir":
            st["joint_review"] += 1
        elif title == "Alarm yok":
            st["joint_clean"] += 1
        else:
            st["joint_incomplete"] += 1

        lbl = int(row["label"])
        y_bin.append(lbl)
        if rf_label is not None and rf_score is not None:
            rf_preds.append(int(rf_label))
            rf_scores.append(float(rf_score))
        else:
            rf_preds.append(0)
            rf_scores.append(0.0)
        ai_fake_scores.append(1.0 - ai_p_real)
        ai_true_ai.append(1 if cls == "ai_generated" else 0)
        ai_pred_ai_bin.append(1 if (ai_res and ai_res.get("available") and ai_p_ai >= ai_thresh) else 0)
        ai_scores_only.append(ai_p_ai)
        joint_strict_preds.append(1 if title in _FLAGGED_TITLES else 0)
        joint_broad_preds.append(1 if title in _BROAD_FLAGGED_TITLES else 0)

    def _rates(cls_name: str) -> dict[str, Any]:
        s = per_class[cls_name]
        n = s["n"]
        out = dict(s)
        out["rf_pos_rate"] = _safe_div(s["rf_pos"], n)
        out["ai_model_ai_rate"] = _safe_div(s["ai_pred_ai"], n)
        out["plus_alert_rate"] = _safe_div(s["plus_alert"], n)
        out["joint_ai_rate"] = _safe_div(s["joint_ai"], n)
        out["joint_suspicious_rate"] = _safe_div(s["joint_suspicious"], n)
        out["joint_review_rate"] = _safe_div(s["joint_review"], n)
        out["joint_clean_rate"] = _safe_div(s["joint_clean"], n)
        out["joint_strict_flag_rate"] = _safe_div(s["joint_ai"] + s["joint_suspicious"], n)
        out["joint_broad_flag_rate"] = _safe_div(s["joint_ai"] + s["joint_suspicious"] + s["joint_review"], n)
        if cls_name == "real":
            out["specificity_strict"] = _safe_div(n - s["joint_ai"] - s["joint_suspicious"], n)
            out["specificity_clean_only"] = _safe_div(s["joint_clean"], n)
            out["false_ai_rate_joint"] = _safe_div(s["joint_ai"], n)
            out["false_ai_rate_model"] = _safe_div(s["ai_pred_ai"], n)
        elif cls_name == "classic_manipulated":
            out["recall_strict_any_fake"] = _safe_div(s["joint_ai"] + s["joint_suspicious"], n)
            out["recall_broad_incl_review"] = _safe_div(s["joint_ai"] + s["joint_suspicious"] + s["joint_review"], n)
            out["recall_as_suspicious"] = _safe_div(s["joint_suspicious"], n)
        else:
            out["recall_as_ai_joint"] = _safe_div(s["joint_ai"], n)
            out["recall_strict_any_fake"] = _safe_div(s["joint_ai"] + s["joint_suspicious"], n)
            out["recall_broad_incl_review"] = _safe_div(s["joint_ai"] + s["joint_suspicious"] + s["joint_review"], n)
        return out

    ai_binary = _binary_metrics(ai_true_ai, ai_pred_ai_bin, ai_scores_only)
    return {
        "n_test": len(rows),
        "missing_features": missing_features,
        "plus_evaluated": plus_enabled,
        "binary_uzman1_rf": _binary_metrics(y_bin, rf_preds, rf_scores),
        "binary_uzman2_ai_vs_rest": ai_binary,
        "binary_uzman2_fake_score_roc": float(roc_auc_score(y_bin, ai_fake_scores)) if len(set(y_bin)) == 2 else None,
        "binary_combined_strict": _binary_metrics(y_bin, joint_strict_preds),
        "binary_combined_broad_incl_review": _binary_metrics(y_bin, joint_broad_preds),
        "per_class": {c: _rates(c) for c in ("real", "classic_manipulated", "ai_generated")},
        "subcategories": {k: dict(v) for k, v in sorted(subcat_stats.items())},
        "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
    }


def _eval_paired_human(
    all_rows: list[dict[str, str]],
    base_dir: Path,
    *,
    rf_bundle: Mapping[str, Any],
    ml_threshold: float,
    region_threshold: float,
    feat_map: Mapping[str, dict[str, float]],
    ai_map: Mapping[str, dict[str, Any]],
    reg_map: Mapping[str, dict[str, Any]],
    plus_map: Mapping[str, dict[str, Any]],
    plus_enabled: bool,
) -> dict[str, Any]:
    train_groups = {r["source_group"] for r in all_rows if r["split"] == "train"}
    test_rows = [r for r in all_rows if r["split"] == "test"]
    test_groups = {r["source_group"] for r in test_rows}
    group_overlap = len(train_groups & test_groups)

    y_edit: list[int] = []
    reg_preds: list[int] = []
    reg_scores: list[float] = []
    rf_preds: list[int] = []
    joint_strict_preds: list[int] = []
    joint_broad_preds: list[int] = []

    clean_n = 0
    clean_reg_fp = 0
    clean_rf_fp = 0
    clean_ai_fp = 0
    clean_plus_fp = 0
    clean_joint_strict_fp = 0
    clean_joint_broad_fp = 0
    clean_bogus_ring = 0

    edit_n = 0
    edit_reg_tp = 0
    edit_joint_strict_tp = 0
    edit_joint_broad_tp = 0
    edit_ious: list[float] = []
    edit_peak_hits = 0
    edit_peak_raw_hits = 0
    edit_ring_hits = 0
    per_edit_type: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "n": 0,
            "reg_tp": 0,
            "top1_match": 0,
            "joint_strict_tp": 0,
            "joint_broad_tp": 0,
            "peak_hits": 0,
            "ring_hits": 0,
            "ious": [],
        }
    )

    for row in test_rows:
        img_path = _resolve_path(row["img_path"], base_dir)
        p = str(img_path.resolve())
        mask_path = _resolve_path(row["mask_path"], base_dir)
        is_edited = int(row["is_edited"])
        edit_type = (row.get("edit_type") or "").strip()

        feats = feat_map.get(p)
        ai_res = ai_map.get(p)
        reg_res = reg_map.get(p)
        plus_entry = plus_map.get(p) if plus_enabled else None
        plus_dec = plus_entry["decision"] if plus_entry else {"alert": False, "fallback": False}

        if feats is not None:
            rf_label, rf_score = predict_with_bundle(rf_bundle, feats)
        else:
            rf_label, rf_score = None, None

        title, _note = _call_joint_decision(
            rf_label,
            plus_dec,
            rf_score=rf_score,
            ml_threshold=ml_threshold,
            ai_res=ai_res,
            region_res=reg_res,
            region_threshold=region_threshold,
        )
        report = _call_explainer(
            img_path,
            feats or {},
            rf_score,
            rf_label,
            ml_threshold=ml_threshold,
            ai_res=ai_res,
            region_res=reg_res,
            plus_decision=plus_dec,
        )

        reg_prob = float(reg_res["edit_prob"]) if reg_res and reg_res.get("available") else 0.0
        reg_flag = 1 if reg_prob >= region_threshold else 0
        ai_flag = 1 if (ai_res and ai_res.get("available") and float(ai_res["p_ai"]) >= float(ai_res["ai_threshold"])) else 0
        plus_flag = 1 if plus_dec.get("alert") else 0
        j_strict = 1 if title in _FLAGGED_TITLES else 0
        j_broad = 1 if title in _BROAD_FLAGGED_TITLES else 0

        y_edit.append(is_edited)
        reg_preds.append(reg_flag)
        reg_scores.append(reg_prob)
        rf_preds.append(1 if rf_label == 1 else 0)
        joint_strict_preds.append(j_strict)
        joint_broad_preds.append(j_broad)

        if is_edited == 0:
            clean_n += 1
            clean_reg_fp += reg_flag
            clean_rf_fp += 1 if rf_label == 1 else 0
            clean_ai_fp += ai_flag
            clean_plus_fp += plus_flag
            clean_joint_strict_fp += j_strict
            clean_joint_broad_fp += j_broad
            if report.is_localized and report.regions:
                clean_bogus_ring += 1
        else:
            edit_n += 1
            edit_reg_tp += reg_flag
            edit_joint_strict_tp += j_strict
            edit_joint_broad_tp += j_broad

            gt_mask = _read_gray(mask_path)
            mask_map = reg_res["mask_map"] if reg_res and reg_res.get("available") and reg_res.get("mask_map") is not None else np.zeros_like(gt_mask, dtype=np.float32)
            loc = _compute_localization_metrics(mask_map, gt_mask, report)
            edit_ious.append(loc["iou"])
            edit_peak_hits += int(loc["peak_hit"])
            edit_peak_raw_hits += int(loc["peak_raw_hit"])
            edit_ring_hits += int(loc["ring_hit"])

            bucket = per_edit_type[edit_type or "unknown"]
            bucket["n"] += 1
            bucket["reg_tp"] += reg_flag
            top_edits = reg_res.get("top_edits") if reg_res else ()
            if top_edits and str(top_edits[0][0]) == edit_type:
                bucket["top1_match"] += 1
            bucket["joint_strict_tp"] += j_strict
            bucket["joint_broad_tp"] += j_broad
            bucket["peak_hits"] += int(loc["peak_hit"])
            bucket["ring_hits"] += int(loc["ring_hit"])
            bucket["ious"].append(loc["iou"])

    per_type_summary: dict[str, Any] = {}
    for et, b in sorted(per_edit_type.items()):
        n = b["n"]
        per_type_summary[et] = {
            "n": n,
            "region_recall": _safe_div(b["reg_tp"], n),
            "top1_type_match_rate": _safe_div(b["top1_match"], n),
            "joint_strict_recall": _safe_div(b["joint_strict_tp"], n),
            "joint_broad_recall": _safe_div(b["joint_broad_tp"], n),
            "mean_mask_iou": float(np.mean(b["ious"])) if b["ious"] else 0.0,
            "peak_in_mask_hit_rate": _safe_div(b["peak_hits"], n),
            "ring_in_mask_hit_rate": _safe_div(b["ring_hits"], n),
        }

    return {
        "n_test": len(test_rows),
        "train_test_source_group_overlap": group_overlap,
        "plus_evaluated": plus_enabled,
        "uzman3_binary": _binary_metrics(y_edit, reg_preds, reg_scores),
        "uzman1_rf_binary": _binary_metrics(y_edit, rf_preds),
        "combined_strict_binary": _binary_metrics(y_edit, joint_strict_preds),
        "combined_broad_binary": _binary_metrics(y_edit, joint_broad_preds),
        "clean_portraits": {
            "n": clean_n,
            "uzman3_fp": clean_reg_fp,
            "uzman3_fp_rate": _safe_div(clean_reg_fp, clean_n),
            "uzman1_rf_fp": clean_rf_fp,
            "uzman1_rf_fp_rate": _safe_div(clean_rf_fp, clean_n),
            "uzman2_false_ai": clean_ai_fp,
            "uzman2_false_ai_rate": _safe_div(clean_ai_fp, clean_n),
            "plus_fp": clean_plus_fp,
            "plus_fp_rate": _safe_div(clean_plus_fp, clean_n),
            "joint_strict_fp": clean_joint_strict_fp,
            "joint_strict_fp_rate": _safe_div(clean_joint_strict_fp, clean_n),
            "joint_broad_fp": clean_joint_broad_fp,
            "joint_broad_fp_rate": _safe_div(clean_joint_broad_fp, clean_n),
            "explainer_bogus_ring_count": clean_bogus_ring,
            "explainer_bogus_ring_rate": _safe_div(clean_bogus_ring, clean_n),
        },
        "local_edits": {
            "n": edit_n,
            "uzman3_recall": _safe_div(edit_reg_tp, edit_n),
            "joint_strict_recall": _safe_div(edit_joint_strict_tp, edit_n),
            "joint_broad_recall": _safe_div(edit_joint_broad_tp, edit_n),
            "mean_mask_iou": float(np.mean(edit_ious)) if edit_ious else 0.0,
            "peak_in_mask_hit_rate": _safe_div(edit_peak_hits, edit_n),
            "peak_raw_in_mask_hit_rate": _safe_div(edit_peak_raw_hits, edit_n),
            "ring_in_mask_hit_rate": _safe_div(edit_ring_hits, edit_n),
            "per_edit_type": per_type_summary,
        },
    }


def _eval_external_pack(
    ext_dir: Path,
    *,
    rf_bundle: Mapping[str, Any],
    ml_threshold: float,
    region_threshold: float,
    feat_map: Mapping[str, dict[str, float]],
    ai_map: Mapping[str, dict[str, Any]],
    reg_map: Mapping[str, dict[str, Any]],
    plus_map: Mapping[str, dict[str, Any]],
    plus_enabled: bool,
) -> dict[str, Any]:
    meta = json.loads((ext_dir / "meta.json").read_text(encoding="utf-8"))
    main_y: list[int] = []
    main_et: list[str] = []
    main_rf_p: list[int] = []
    main_rf_s: list[float] = []
    main_ai_fake_s: list[float] = []
    main_ai_flag: list[int] = []
    main_plus_p: list[int] = []
    main_joint_strict: list[int] = []
    main_joint_broad: list[int] = []
    main_joint_ai: list[int] = []

    stress_n = 0
    stress_rf_fp = 0
    stress_ai_fp = 0
    stress_plus_fp = 0
    stress_joint_strict_fp = 0
    stress_joint_broad_fp = 0

    for item in meta["items"]:
        p = str((ext_dir / item["rel_path"]).resolve())
        feats = feat_map.get(p)
        ai_res = ai_map.get(p)
        reg_res = reg_map.get(p)
        plus_entry = plus_map.get(p) if plus_enabled else None
        plus_dec = plus_entry["decision"] if plus_entry else {"alert": False, "fallback": False}

        if feats is not None:
            rf_label, rf_score = predict_with_bundle(rf_bundle, feats)
        else:
            rf_label, rf_score = None, None

        title, _note = _call_joint_decision(
            rf_label,
            plus_dec,
            rf_score=rf_score,
            ml_threshold=ml_threshold,
            ai_res=ai_res,
            region_res=reg_res,
            region_threshold=region_threshold,
        )
        ai_flag = 1 if (ai_res and ai_res.get("available") and float(ai_res["p_ai"]) >= float(ai_res["ai_threshold"])) else 0
        ai_p_real = float(ai_res["p_real"]) if ai_res and ai_res.get("available") else 1.0
        plus_flag = 1 if plus_dec.get("alert") else 0
        j_strict = 1 if title in _FLAGGED_TITLES else 0
        j_broad = 1 if title in _BROAD_FLAGGED_TITLES else 0
        j_ai = 1 if title == "Yapay Zekâ Üretimi" else 0

        if item["split"] == "main":
            main_y.append(int(item["label"]))
            main_et.append(str(item["edit_type"]))
            main_rf_p.append(1 if rf_label == 1 else 0)
            main_rf_s.append(float(rf_score) if rf_score is not None else 0.0)
            main_ai_fake_s.append(1.0 - ai_p_real)
            main_ai_flag.append(ai_flag)
            main_plus_p.append(plus_flag)
            main_joint_strict.append(j_strict)
            main_joint_broad.append(j_broad)
            main_joint_ai.append(j_ai)
        else:
            stress_n += 1
            stress_rf_fp += 1 if rf_label == 1 else 0
            stress_ai_fp += ai_flag
            stress_plus_fp += plus_flag
            stress_joint_strict_fp += j_strict
            stress_joint_broad_fp += j_broad

    et_arr = np.asarray(main_et)

    def _breakdown(preds: list[int]) -> dict[str, dict[str, Any]]:
        pa = np.asarray(preds, dtype=np.int64)
        out: dict[str, dict[str, Any]] = {}
        for et in ("none", "splice", "copy_move"):
            m = et_arr == et
            total = int(m.sum())
            if et == "none":
                fp = int((pa[m] == 1).sum())
                out[et] = {"n": total, "fp": fp, "specificity": _safe_div(total - fp, total)}
            else:
                tp = int((pa[m] == 1).sum())
                out[et] = {"n": total, "tp": tp, "fn": total - tp, "recall": _safe_div(tp, total)}
        return out

    none_mask = et_arr == "none"
    none_n = int(none_mask.sum())
    false_ai_on_none = int((np.asarray(main_joint_ai)[none_mask] == 1).sum())
    false_ai_on_classic = int((np.asarray(main_joint_ai)[~none_mask] == 1).sum())
    model_false_ai_on_none = int((np.asarray(main_ai_flag)[none_mask] == 1).sum())

    return {
        "external_dir": str(ext_dir),
        "total_images": int(meta.get("total_images", len(meta["items"]))),
        "plus_evaluated": plus_enabled,
        "uzman1_rf": {
            "metrics": _binary_metrics(main_y, main_rf_p, main_rf_s),
            "breakdown": _breakdown(main_rf_p),
        },
        "uzman2_ai_fake_roc_auc": float(roc_auc_score(main_y, main_ai_fake_s)) if len(set(main_y)) == 2 else None,
        "jpeg_plus": {
            "metrics": _binary_metrics(main_y, main_plus_p),
            "breakdown": _breakdown(main_plus_p),
        },
        "combined_strict": {
            "metrics": _binary_metrics(main_y, main_joint_strict),
            "breakdown": _breakdown(main_joint_strict),
            "false_ai_on_none": false_ai_on_none,
            "false_ai_on_none_rate": _safe_div(false_ai_on_none, none_n),
            "model_false_ai_on_none": model_false_ai_on_none,
            "false_ai_on_classic": false_ai_on_classic,
        },
        "combined_broad_incl_review": {
            "metrics": _binary_metrics(main_y, main_joint_broad),
            "breakdown": _breakdown(main_joint_broad),
        },
        "resaved_clean_stress": {
            "n": stress_n,
            "uzman1_rf_fp": stress_rf_fp,
            "uzman1_rf_fp_rate": _safe_div(stress_rf_fp, stress_n),
            "uzman2_false_ai_fp": stress_ai_fp,
            "uzman2_false_ai_fp_rate": _safe_div(stress_ai_fp, stress_n),
            "plus_fp": stress_plus_fp,
            "plus_fp_rate": _safe_div(stress_plus_fp, stress_n),
            "joint_strict_fp": stress_joint_strict_fp,
            "joint_strict_fp_rate": _safe_div(stress_joint_strict_fp, stress_n),
            "joint_broad_fp": stress_joint_broad_fp,
            "joint_broad_fp_rate": _safe_div(stress_joint_broad_fp, stress_n),
        },
    }


def _eval_stress_casia(
    stress_paths: list[Path],
    *,
    rf_bundle: Mapping[str, Any],
    ml_threshold: float,
    region_threshold: float,
    feat_map: Mapping[str, dict[str, float]],
    ai_map: Mapping[str, dict[str, Any]],
    reg_map: Mapping[str, dict[str, Any]],
    plus_map: Mapping[str, dict[str, Any]],
    plus_enabled: bool,
) -> dict[str, Any]:
    n = 0
    rf_fp = 0
    ai_model_fp = 0
    plus_fp = 0
    j_ai_fp = 0
    j_susp_fp = 0
    j_rev_fp = 0
    j_clean = 0
    explainer_ring_fp = 0
    by_q: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for sp in stress_paths:
        p = str(sp.resolve())
        m_q = re.search(r"_q(\d+)_", sp.name)
        q_key = f"q{m_q.group(1)}" if m_q else "unknown"
        feats = feat_map.get(p)
        ai_res = ai_map.get(p)
        reg_res = reg_map.get(p)
        plus_entry = plus_map.get(p) if plus_enabled else None
        plus_dec = plus_entry["decision"] if plus_entry else {"alert": False, "fallback": False}

        if feats is not None:
            rf_label, rf_score = predict_with_bundle(rf_bundle, feats)
        else:
            rf_label, rf_score = None, None

        title, _note = _call_joint_decision(
            rf_label,
            plus_dec,
            rf_score=rf_score,
            ml_threshold=ml_threshold,
            ai_res=ai_res,
            region_res=reg_res,
            region_threshold=region_threshold,
        )
        report = _call_explainer(
            sp,
            feats or {},
            rf_score,
            rf_label,
            ml_threshold=ml_threshold,
            ai_res=ai_res,
            region_res=reg_res,
            plus_decision=plus_dec,
        )

        n += 1
        by_q[q_key]["n"] += 1
        if rf_label == 1:
            rf_fp += 1
            by_q[q_key]["rf_fp"] += 1
        if ai_res and ai_res.get("available") and float(ai_res["p_ai"]) >= float(ai_res["ai_threshold"]):
            ai_model_fp += 1
            by_q[q_key]["ai_fp"] += 1
        if plus_dec.get("alert"):
            plus_fp += 1
            by_q[q_key]["plus_fp"] += 1
        if title == "Yapay Zekâ Üretimi":
            j_ai_fp += 1
            by_q[q_key]["joint_strict_fp"] += 1
        elif title == "Şüpheli":
            j_susp_fp += 1
            by_q[q_key]["joint_strict_fp"] += 1
        elif title == "İncelenmesi Önerilir":
            j_rev_fp += 1
        elif title == "Alarm yok":
            j_clean += 1
        if report.is_localized and report.regions:
            explainer_ring_fp += 1

    strict_fp = j_ai_fp + j_susp_fp
    broad_fp = strict_fp + j_rev_fp
    return {
        "n": n,
        "plus_evaluated": plus_enabled,
        "uzman1_rf_fp": rf_fp,
        "uzman1_rf_fp_rate": _safe_div(rf_fp, n),
        "uzman2_false_ai_fp": ai_model_fp,
        "uzman2_false_ai_fp_rate": _safe_div(ai_model_fp, n),
        "plus_fp": plus_fp,
        "plus_fp_rate": _safe_div(plus_fp, n),
        "joint_ai_fp": j_ai_fp,
        "joint_suspicious_fp": j_susp_fp,
        "joint_review_count": j_rev_fp,
        "joint_clean_count": j_clean,
        "joint_strict_fp": strict_fp,
        "joint_strict_fp_rate": _safe_div(strict_fp, n),
        "joint_strict_specificity": _safe_div(n - strict_fp, n),
        "joint_broad_fp": broad_fp,
        "joint_broad_fp_rate": _safe_div(broad_fp, n),
        "explainer_bogus_ring_count": explainer_ring_fp,
        "explainer_bogus_ring_rate": _safe_div(explainer_ring_fp, n),
        "by_quality": {k: dict(v) for k, v in sorted(by_q.items())},
    }


def _pick_qualitative_samples(
    ds10k_test: list[dict[str, str]],
    ds10k_dir: Path,
    paired_test: list[dict[str, str]],
    paired_dir: Path,
    *,
    rf_bundle: Mapping[str, Any],
    ml_threshold: float,
    region_threshold: float,
    feat_map: Mapping[str, dict[str, float]],
    ai_map: Mapping[str, dict[str, Any]],
    reg_map: Mapping[str, dict[str, Any]],
    plus_map: Mapping[str, dict[str, Any]],
    plus_enabled: bool,
) -> dict[str, Any]:
    """Select 6 distinct held-out test samples and audit Turkish diagnosis quality."""
    def _score_candidate(path: Path, category_tag: str, ground_truth: str) -> dict[str, Any]:
        p = str(path.resolve())
        feats = feat_map.get(p)
        if feats is None:
            feats = extract_features(path)
        rf_label, rf_score = predict_with_bundle(rf_bundle, feats)
        ai_res = ai_map.get(p)
        reg_res = reg_map.get(p)
        plus_entry = plus_map.get(p) if plus_enabled else None
        if plus_entry is not None:
            plus_dec = plus_entry["decision"]
        else:
            _, plus_entry = _jpeg_plus_worker(p)
            plus_dec = plus_entry["decision"]
        title, note = _call_joint_decision(
            rf_label,
            plus_dec,
            rf_score=rf_score,
            ml_threshold=ml_threshold,
            ai_res=ai_res,
            region_res=reg_res,
            region_threshold=region_threshold,
        )
        report = _call_explainer(
            path,
            feats,
            rf_score,
            rf_label,
            ml_threshold=ml_threshold,
            ai_res=ai_res,
            region_res=reg_res,
            plus_decision=plus_dec,
        )
        return {
            "sample_slot": category_tag,
            "ground_truth": ground_truth,
            "path": str(path.relative_to(_REPO_ROOT)),
            "uzman1_rf": {"label": int(rf_label), "prob": round(float(rf_score), 4)},
            "uzman2_ai": {
                k: (round(float(v), 4) if isinstance(v, float) else v)
                for k, v in (ai_res or {"available": False}).items()
            },
            "uzman3_region": _strip_mask_for_json(reg_res) or {"available": False},
            "jpeg_plus": {
                "alert": plus_dec.get("alert"),
                "support": plus_dec.get("support"),
                "threshold": plus_dec.get("threshold"),
                "fallback": bool(plus_dec.get("fallback", False)),
            },
            "joint_decision": {"title": title, "note": note},
            "report": {
                "verdict_level": report.verdict_level,
                "verdict_title": report.verdict_title,
                "verdict_summary": report.verdict_summary,
                "risk_percent": int(report.risk_percent),
                "scene_type": report.scene_type,
                "scene_label": report.scene_label,
                "diagnosis_kind": getattr(report, "diagnosis_kind", "unknown"),
                "is_localized": bool(report.is_localized),
                "regions": [asdict(r) for r in report.regions],
                "findings": [asdict(f) for f in report.findings],
            },
        }

    def _choose_first(candidates: list[Path], prefer_fn) -> Path | None:
        if not candidates:
            return None
        for cand in candidates:
            p = str(cand.resolve())
            if prefer_fn(p):
                return cand
        return candidates[0]

    # 1. Clean portrait
    clean_cands = [_resolve_path(r["img_path"], paired_dir) for r in paired_test if int(r["is_edited"]) == 0]
    if not clean_cands:
        clean_cands = [_resolve_path(r["rel_path"], ds10k_dir) for r in ds10k_test if r["category"] == "gercek" and "cha" in r["rel_path"]]
    clean_pick = _choose_first(
        clean_cands,
        lambda p: (
            (not ai_map.get(p) or float(ai_map[p].get("p_ai", 0.0)) < float(ai_map[p].get("ai_threshold", 0.6)))
            and (not reg_map.get(p) or float(reg_map[p].get("edit_prob", 0.0)) < 0.30)
            and (not plus_map.get(p) or not plus_map[p]["decision"].get("alert"))
        ),
    )

    # 2. AI-generated face (prefer photorealistic StyleGAN3 / SDXL with strong p_ai)
    ai_cands = [
        _resolve_path(r["rel_path"], ds10k_dir)
        for r in ds10k_test
        if r["category"] == "yapay_zeka" and r["subcategory"] in ("stylegan3_gansformer", "latent_diffusion_sdxl")
    ]
    if not ai_cands:
        ai_cands = [_resolve_path(r["rel_path"], ds10k_dir) for r in ds10k_test if r["category"] == "yapay_zeka"]
    ai_pick = _choose_first(
        sorted(
            ai_cands,
            key=lambda c: float((ai_map.get(str(c.resolve())) or {}).get("p_ai", 0.0)),
            reverse=True,
        ),
        lambda p: bool(ai_map.get(p) and float(ai_map[p].get("p_ai", 0.0)) >= float(ai_map[p].get("ai_threshold", 0.6))),
    )

    # 3. Eye-edited portrait
    eye_cands = [_resolve_path(r["img_path"], paired_dir) for r in paired_test if r.get("edit_type") == "eyes"]
    eye_pick = _choose_first(
        sorted(
            eye_cands,
            key=lambda c: float(((reg_map.get(str(c.resolve())) or {}).get("edit_types") or {}).get("eyes", 0.0)),
            reverse=True,
        ),
        lambda p: bool(
            reg_map.get(p)
            and float(reg_map[p].get("edit_prob", 0.0)) >= region_threshold
            and (reg_map[p].get("top_edits") and reg_map[p]["top_edits"][0][0] == "eyes")
        ),
    )

    # 4. Waist or nose-edited person
    waist_cands = [_resolve_path(r["img_path"], paired_dir) for r in paired_test if r.get("edit_type") == "waist"]
    nose_cands = [_resolve_path(r["img_path"], paired_dir) for r in paired_test if r.get("edit_type") == "nose"]
    body_type = "waist" if waist_cands else "nose"
    body_cands = waist_cands if waist_cands else nose_cands
    body_pick = _choose_first(
        sorted(
            body_cands,
            key=lambda c: float(((reg_map.get(str(c.resolve())) or {}).get("edit_types") or {}).get(body_type, 0.0)),
            reverse=True,
        ),
        lambda p: bool(
            reg_map.get(p)
            and float(reg_map[p].get("edit_prob", 0.0)) >= region_threshold
            and (reg_map[p].get("top_edits") and reg_map[p]["top_edits"][0][0] == body_type)
        ),
    )

    # 5. Copy-move
    cm_cands = [_resolve_path(r["rel_path"], ds10k_dir) for r in ds10k_test if r["subcategory"] == "kopyala_yapistir"]
    cm_in_plus = [c for c in cm_cands if str(c.resolve()) in plus_map]
    cm_pick = _choose_first(
        cm_in_plus + [c for c in cm_cands if c not in cm_in_plus],
        lambda p: bool(plus_map.get(p) and plus_map[p]["decision"].get("alert")),
    )

    # 6. Splice
    sp_cands = [_resolve_path(r["rel_path"], ds10k_dir) for r in ds10k_test if r["subcategory"] == "ekleme_splice"]
    sp_pick = _choose_first(
        sp_cands,
        lambda p: bool(
            (feat_map.get(p) and predict_with_bundle(rf_bundle, feat_map[p])[0] == 1)
            and (not ai_map.get(p) or float(ai_map[p].get("p_ai", 0.0)) < float(ai_map[p].get("ai_threshold", 0.6)))
        ),
    )

    picks = [
        ("clean_portrait", "gercek_portre", clean_pick),
        ("ai_generated_face", "yapay_zeka", ai_pick),
        ("eye_edited_portrait", "eyes_edit", eye_pick),
        (f"{body_type}_edited_person", f"{body_type}_edit", body_pick),
        ("copy_move", "kopyala_yapistir", cm_pick),
        ("splice", "ekleme_splice", sp_pick),
    ]

    samples: list[dict[str, Any]] = []
    all_texts: list[str] = []
    finding_sets: list[set[tuple[str, str]]] = []
    ai_has_bogus_rings = False

    print("\n" + "=" * 76)
    print("QUALITATIVE TURKISH DIAGNOSTIC SAMPLES (6 HELD-OUT TEST IMAGES)")
    print("=" * 76)
    for slot, gt, path in picks:
        if path is None:
            print(f"\n[{slot}] MISSING candidate!")
            continue
        item = _score_candidate(path, slot, gt)
        samples.append(item)
        rep = item["report"]
        jd = item["joint_decision"]
        if slot == "ai_generated_face" and (rep["is_localized"] or rep["regions"]):
            ai_has_bogus_rings = True

        slot_texts = [
            jd["title"],
            jd["note"],
            rep["verdict_title"],
            rep["verdict_summary"],
            *[r["label"] for r in rep["regions"]],
            *[f["title"] for f in rep["findings"]],
            *[f["summary"] for f in rep["findings"]],
        ]
        all_texts.extend(slot_texts)
        finding_sets.append({(f["title"], f["summary"]) for f in rep["findings"]})

        print(f"\n[{slot}] gt={gt} | path={item['path']}")
        print(
            f"  Experts: RF={item['uzman1_rf']['label']} ({item['uzman1_rf']['prob']:.3f}) | "
            f"AI={item['uzman2_ai'].get('p_ai', 'N/A')} ({item['uzman2_ai'].get('pred_class', 'N/A')}) | "
            f"Region={item['uzman3_region'].get('edit_prob', 'N/A')} {item['uzman3_region'].get('top_edits', [])} | "
            f"JPEG+={item['jpeg_plus']['alert']}"
        )
        print(f"  joint_decision : {jd['title']} — {jd['note']}")
        print(
            f"  diagnosis_kind : {rep['diagnosis_kind']} | verdict={rep['verdict_level']} "
            f"({rep['verdict_title']}) | scene={rep['scene_type']} | is_localized={rep['is_localized']}"
        )
        print(f"  regions        : {rep['regions']}")
        print("  findings       :")
        for f in rep["findings"]:
            print(f"    - [{f['status']}] {f['title']}: {f['summary']}")

    jargon_hits = _find_jargon(all_texts)
    distinct_kinds = sorted({s["report"]["diagnosis_kind"] for s in samples})
    distinct_jd_titles = sorted({s["joint_decision"]["title"] for s in samples})
    distinct_verdict_titles = sorted({s["report"]["verdict_title"] for s in samples})
    all_pairs = [(f["title"], f["summary"]) for s in samples for f in s["report"]["findings"]]
    unique_pairs = set(all_pairs)
    jaccards: list[float] = []
    for i in range(len(finding_sets)):
        for j in range(i + 1, len(finding_sets)):
            u = finding_sets[i] | finding_sets[j]
            jaccards.append(_safe_div(len(finding_sets[i] & finding_sets[j]), len(u)) if u else 0.0)

    audit = {
        "n_samples": len(samples),
        "distinct_diagnosis_kinds": distinct_kinds,
        "distinct_diagnosis_kind_count": len(distinct_kinds),
        "distinct_joint_decision_titles": distinct_jd_titles,
        "distinct_verdict_titles": distinct_verdict_titles,
        "total_finding_cards": len(all_pairs),
        "unique_finding_cards": len(unique_pairs),
        "unique_finding_ratio": _safe_div(len(unique_pairs), len(all_pairs)),
        "mean_pairwise_finding_jaccard": float(np.mean(jaccards)) if jaccards else 0.0,
        "max_pairwise_finding_jaccard": float(np.max(jaccards)) if jaccards else 0.0,
        "jargon_hits": jargon_hits,
        "ai_sample_has_bogus_rings": ai_has_bogus_rings,
    }
    print("\n--- Qualitative Diversity & Jargon Audit ---")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return {"samples": samples, "audit": audit}


def _check_cross_leakage(
    ds10k_rows: list[dict[str, str]],
    ds10k_dir: Path,
    ext_dirs: list[Path],
    stress_paths: list[Path],
) -> dict[str, Any]:
    train_groups = {r["source_group"] for r in ds10k_rows if r["split"] == "train"}
    test_groups = {r["source_group"] for r in ds10k_rows if r["split"] == "test"}
    test_shas = {r["sha256"] for r in ds10k_rows if r["split"] == "test" and r.get("sha256")}
    train_shas = {r["sha256"] for r in ds10k_rows if r["split"] == "train" and r.get("sha256")}

    ext_shas: set[str] = set()
    for ed in ext_dirs:
        if (ed / "meta.json").is_file():
            meta = json.loads((ed / "meta.json").read_text(encoding="utf-8"))
            for item in meta["items"]:
                ext_shas.add(_sha256_file(ed / item["rel_path"]))
    stress_shas = {_sha256_file(p) for p in stress_paths}
    return {
        "ds10k_train_test_group_overlap": len(train_groups & test_groups),
        "ds10k_train_test_sha_overlap": len(train_shas & test_shas),
        "ds10k_train_vs_external_sha_overlap": len(train_shas & ext_shas),
        "ds10k_train_vs_stress_sha_overlap": len(train_shas & stress_shas),
        "ds10k_test_rows": sum(1 for r in ds10k_rows if r["split"] == "test"),
    }


def _collect_warnings(report: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    ds10 = report.get("dataset_10k_v4_test") or {}
    real = ((ds10.get("per_class") or {}).get("real")) or {}
    ai_cls = ((ds10.get("per_class") or {}).get("ai_generated")) or {}
    if real.get("false_ai_rate_joint", 0.0) > 0.05:
        warnings.append(f"dataset_10k_v4 real false-AI rate > 5%: {real['false_ai_rate_joint']:.4f}")
    if ai_cls.get("recall_as_ai_joint", 0.0) < 0.85:
        warnings.append(f"dataset_10k_v4 AI recall < 85%: {ai_cls.get('recall_as_ai_joint', 0.0):.4f}")

    paired = report.get("paired_human_v4_test") or {}
    cp = paired.get("clean_portraits") or {}
    le = paired.get("local_edits") or {}
    if paired.get("train_test_source_group_overlap", 0) > 0:
        warnings.append(f"paired_human_v4 source_group leakage: {paired['train_test_source_group_overlap']}")
    if cp.get("joint_strict_fp_rate", 0.0) > 0.12:
        warnings.append(f"paired clean portrait strict FP > 12%: {cp['joint_strict_fp_rate']:.4f}")
    if cp.get("explainer_bogus_ring_rate", 0.0) > 0.08:
        warnings.append(f"paired clean portrait bogus ring rate > 8%: {cp['explainer_bogus_ring_rate']:.4f}")
    if le.get("peak_in_mask_hit_rate", 0.0) < 0.50:
        warnings.append(f"paired local edit peak-in-mask hit rate < 50%: {le['peak_in_mask_hit_rate']:.4f}")

    stress = report.get("casia2_stress_resaved") or {}
    if stress.get("joint_strict_fp_rate", 0.0) > 0.15:
        warnings.append(f"casia2_stress_resaved strict FP > 15%: {stress['joint_strict_fp_rate']:.4f}")

    q_audit = (report.get("qualitative") or {}).get("audit") or {}
    if q_audit.get("jargon_hits"):
        warnings.append(f"Technical jargon detected in qualitative output: {len(q_audit['jargon_hits'])}")
    if q_audit.get("ai_sample_has_bogus_rings"):
        warnings.append("AI-generated qualitative sample unexpectedly rendered localized rings!")
    if q_audit.get("distinct_diagnosis_kind_count", 0) < 4:
        warnings.append(f"Low diagnosis_kind diversity: {q_audit.get('distinct_diagnosis_kind_count')}")

    leak = report.get("leakage_checks") or {}
    for k, v in leak.items():
        if "overlap" in k and v > 0:
            warnings.append(f"Leakage detected: {k}={v}")
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ImageTrace V4 combined pipeline end-to-end.")
    parser.add_argument("--ds10k-dir", type=Path, default=DEFAULT_DATASET_10K)
    parser.add_argument("--paired-dir", type=Path, default=DEFAULT_PAIRED_HUMAN)
    parser.add_argument("--ext-v1-dir", type=Path, default=DEFAULT_EXT_V1)
    parser.add_argument("--ext-v2-dir", type=Path, default=DEFAULT_EXT_V2)
    parser.add_argument("--stress-dir", type=Path, default=DEFAULT_STRESS_DIR)
    parser.add_argument("--rf-model", type=Path, default=DEFAULT_RF_MODEL)
    parser.add_argument("--ai-model", type=Path, default=DEFAULT_AI_MODEL)
    parser.add_argument("--region-model", type=Path, default=DEFAULT_REGION_MODEL)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--feat-workers", type=int, default=min(12, os.cpu_count() or 4))
    parser.add_argument("--plus-workers", type=int, default=4)
    parser.add_argument(
        "--plus-scope",
        choices=("all", "benchmarks", "none"),
        default="benchmarks",
        help="Run live JPEG Plus on all eval sets, external/stress benchmarks (+ optional stratified ds10k sample), or none (qualitative always runs JPEG Plus).",
    )
    parser.add_argument(
        "--plus-ds10k-per-group",
        type=int,
        default=25,
        help="When --plus-scope=benchmarks, also run live JPEG Plus on N deterministic ds10k test images per group (real, copy_move, splice, ai_generated). 0 disables.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=== ImageTrace V4 End-to-End Pipeline Verification ===")

    # 1. Load all 3 experts
    rf_bundle = load_model_bundle(args.rf_model)
    rf_compat_issues: list[str] = []
    if rf_bundle.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        rf_compat_issues.append(
            f"schema mismatch: {rf_bundle.get('feature_schema_version')} != {FEATURE_SCHEMA_VERSION}"
        )
    if rf_bundle.get("vision_mode") != get_vision_mode():
        rf_compat_issues.append(f"vision_mode mismatch: {rf_bundle.get('vision_mode')} != {get_vision_mode()}")
    ml_threshold = float(rf_bundle.get("decision_threshold", 0.40))

    ai_bundle = load_ai_expert(args.ai_model) if load_ai_expert is not None else None
    region_bundle = load_region_expert(args.region_model) if load_region_expert is not None else None
    region_threshold = float(region_bundle.get("edit_threshold", 0.50)) if isinstance(region_bundle, Mapping) else 0.50
    ai_threshold = float(ai_bundle.get("ai_threshold", 0.60)) if isinstance(ai_bundle, Mapping) else 0.60

    print(f"Uzman 1 (RF/HGB)  : {args.rf_model.name} | t={ml_threshold:.2f} | compat_issues={rf_compat_issues}")
    print(f"Uzman 2 (AI)      : {'LOADED' if ai_bundle is not None else 'MISSING'} ({args.ai_model.name}) | t_ai={ai_threshold:.2f}")
    print(f"Uzman 3 (Region)  : {'LOADED' if region_bundle is not None else 'MISSING'} ({args.region_model.name}) | t_edit={region_threshold:.2f}")
    if rf_compat_issues:
        raise RuntimeError(f"Uzman 1 compatibility failure: {rf_compat_issues}")

    # 2. Gather manifests and paths
    ds10k_rows = list(csv.DictReader((args.ds10k_dir / "manifest.csv").open(encoding="utf-8", newline="")))
    ds10k_test = [r for r in ds10k_rows if r["split"] == "test"]
    ds10k_paths = [_resolve_path(r["rel_path"], args.ds10k_dir) for r in ds10k_test]

    paired_manifest = args.paired_dir / "paired_manifest.csv"
    paired_rows = list(csv.DictReader(paired_manifest.open(encoding="utf-8", newline=""))) if paired_manifest.is_file() else []
    paired_test = [r for r in paired_rows if r["split"] == "test"]
    paired_paths = [_resolve_path(r["img_path"], args.paired_dir) for r in paired_test]

    ext_v1_meta = json.loads((args.ext_v1_dir / "meta.json").read_text(encoding="utf-8"))
    ext_v1_paths = [args.ext_v1_dir / item["rel_path"] for item in ext_v1_meta["items"]]
    ext_v2_meta = json.loads((args.ext_v2_dir / "meta.json").read_text(encoding="utf-8"))
    ext_v2_paths = [args.ext_v2_dir / item["rel_path"] for item in ext_v2_meta["items"]]
    stress_paths = sorted(args.stress_dir.glob("*.jpg"))

    print(
        f"Eval sizes: ds10k_test={len(ds10k_paths)}, paired_test={len(paired_paths)}, "
        f"ext_v1={len(ext_v1_paths)}, ext_v2={len(ext_v2_paths)}, stress={len(stress_paths)}"
    )

    leakage = _check_cross_leakage(ds10k_rows, args.ds10k_dir, [args.ext_v1_dir, args.ext_v2_dir], stress_paths)
    print(f"Leakage checks: {leakage}")

    # 3. Run Uzman 1 features, Uzman 2/3 GPU inference, and JPEG Plus on unique paths
    all_paths = ds10k_paths + paired_paths + ext_v1_paths + ext_v2_paths + stress_paths
    feat_map, feat_errors = _extract_features_batch(all_paths, args.feat_workers, "all eval sets")

    region_set = {str(p.resolve()) for p in (paired_paths + ext_v1_paths + ext_v2_paths + stress_paths)}
    # Also run region expert on real/classic subset of ds10k_test so joint_decision matches live app.py.
    region_set.update(str(p.resolve()) for p in ds10k_paths)
    ai_map, reg_map, gpu_errors = _run_gpu_experts_batch(
        all_paths,
        ai_bundle,
        region_bundle,
        run_region_set=region_set,
        label="all eval sets",
    )

    plus_map: dict[str, dict[str, Any]] = {}
    plus_errors = 0
    ds10k_plus_subset: list[dict[str, str]] = []
    if args.plus_scope == "all":
        plus_map, plus_errors = _run_jpeg_plus_batch(all_paths, args.plus_workers, "all eval sets")
    elif args.plus_scope == "benchmarks":
        plus_targets = list(ext_v1_paths + ext_v2_paths + stress_paths)
        if args.plus_ds10k_per_group > 0:
            import random as _random

            rng = _random.Random(42)
            groups: dict[str, list[dict[str, str]]] = {
                "real": [r for r in ds10k_test if r["category"] == "gercek"],
                "copy_move": [r for r in ds10k_test if r["subcategory"] == "kopyala_yapistir"],
                "splice": [r for r in ds10k_test if r["subcategory"] == "ekleme_splice"],
                "ai_generated": [r for r in ds10k_test if r["category"] == "yapay_zeka"],
            }
            for grp_rows in groups.values():
                ordered = sorted(grp_rows, key=lambda r: r["image_id"])
                k = min(args.plus_ds10k_per_group, len(ordered))
                chosen = rng.sample(ordered, k)
                ds10k_plus_subset.extend(chosen)
                plus_targets.extend(_resolve_path(r["rel_path"], args.ds10k_dir) for r in chosen)
        plus_map, plus_errors = _run_jpeg_plus_batch(
            plus_targets,
            args.plus_workers,
            f"external + stress benchmarks + {len(ds10k_plus_subset)} stratified ds10k test",
        )
    plus_on_ds10k = args.plus_scope == "all"
    plus_on_paired = args.plus_scope == "all"
    plus_on_bench = args.plus_scope in ("all", "benchmarks")

    # 4. Evaluate each benchmark
    ds10k_res = _eval_dataset_10k(
        ds10k_test,
        args.ds10k_dir,
        rf_bundle=rf_bundle,
        ml_threshold=ml_threshold,
        region_threshold=region_threshold,
        feat_map=feat_map,
        ai_map=ai_map,
        reg_map=reg_map,
        plus_map=plus_map,
        plus_enabled=plus_on_ds10k,
    )
    ds10k_4engine_subset_res = (
        _eval_dataset_10k(
            ds10k_plus_subset,
            args.ds10k_dir,
            rf_bundle=rf_bundle,
            ml_threshold=ml_threshold,
            region_threshold=region_threshold,
            feat_map=feat_map,
            ai_map=ai_map,
            reg_map=reg_map,
            plus_map=plus_map,
            plus_enabled=True,
        )
        if ds10k_plus_subset
        else None
    )
    paired_res = (
        _eval_paired_human(
            paired_rows,
            args.paired_dir,
            rf_bundle=rf_bundle,
            ml_threshold=ml_threshold,
            region_threshold=region_threshold,
            feat_map=feat_map,
            ai_map=ai_map,
            reg_map=reg_map,
            plus_map=plus_map,
            plus_enabled=plus_on_paired,
        )
        if paired_test
        else {"n_test": 0, "error": "paired_manifest.csv missing or empty"}
    )
    ext_v1_res = _eval_external_pack(
        args.ext_v1_dir,
        rf_bundle=rf_bundle,
        ml_threshold=ml_threshold,
        region_threshold=region_threshold,
        feat_map=feat_map,
        ai_map=ai_map,
        reg_map=reg_map,
        plus_map=plus_map,
        plus_enabled=plus_on_bench,
    )
    ext_v2_res = _eval_external_pack(
        args.ext_v2_dir,
        rf_bundle=rf_bundle,
        ml_threshold=ml_threshold,
        region_threshold=region_threshold,
        feat_map=feat_map,
        ai_map=ai_map,
        reg_map=reg_map,
        plus_map=plus_map,
        plus_enabled=plus_on_bench,
    )
    stress_res = _eval_stress_casia(
        stress_paths,
        rf_bundle=rf_bundle,
        ml_threshold=ml_threshold,
        region_threshold=region_threshold,
        feat_map=feat_map,
        ai_map=ai_map,
        reg_map=reg_map,
        plus_map=plus_map,
        plus_enabled=plus_on_bench,
    )

    # 5. Print summary tables
    print("\n" + "=" * 76)
    print("DATASET 10K V4 HELD-OUT TEST SUMMARY")
    print("=" * 76)
    for cls_name in ("real", "classic_manipulated", "ai_generated"):
        c = ds10k_res["per_class"][cls_name]
        print(
            f"  {cls_name:<20} n={c['n']:>3} | RF+={c['rf_pos']:>3} ({c['rf_pos_rate']*100:5.1f}%) | "
            f"AI={c['ai_pred_ai']:>3} ({c['ai_model_ai_rate']*100:5.1f}%) | "
            f"Plus={c['plus_alert']:>3} ({c['plus_alert_rate']*100:5.1f}%) | "
            f"Joint[AI={c['joint_ai']}, Sup={c['joint_suspicious']}, Inc={c['joint_review']}, Tem={c['joint_clean']}]"
        )
    print(f"  Binary Uzman1 RF   : {ds10k_res['binary_uzman1_rf']}")
    print(f"  Binary AI vs Rest  : {ds10k_res['binary_uzman2_ai_vs_rest']}")
    print(f"  Combined Strict    : {ds10k_res['binary_combined_strict']}")
    print(f"  Combined Broad     : {ds10k_res['binary_combined_broad_incl_review']}")
    if ds10k_4engine_subset_res is not None:
        print(f"\n--- Stratified 4-Engine Subset (incl. live JPEG Plus, n={ds10k_4engine_subset_res['n_test']}) ---")
        for cls_name in ("real", "classic_manipulated", "ai_generated"):
            c = ds10k_4engine_subset_res["per_class"][cls_name]
            print(
                f"  {cls_name:<20} n={c['n']:>3} | RF+={c['rf_pos']:>3} | AI={c['ai_pred_ai']:>3} | "
                f"Plus={c['plus_alert']:>3} | Joint[AI={c['joint_ai']}, Sup={c['joint_suspicious']}, Inc={c['joint_review']}, Tem={c['joint_clean']}]"
            )
        for sub_name, sub_v in ds10k_4engine_subset_res["subcategories"].items():
            print(f"    sub={sub_name}: {sub_v}")

    print("\n" + "=" * 76)
    print("PAIRED HUMAN V4 HELD-OUT TEST SUMMARY")
    print("=" * 76)
    if paired_res.get("n_test", 0) > 0:
        cp = paired_res["clean_portraits"]
        le = paired_res["local_edits"]
        print(
            f"  Clean (n={cp['n']}): Uzman3 FP={cp['uzman3_fp']} ({cp['uzman3_fp_rate']*100:.1f}%) | "
            f"RF FP={cp['uzman1_rf_fp']} ({cp['uzman1_rf_fp_rate']*100:.1f}%) | "
            f"FalseAI={cp['uzman2_false_ai']} | PlusFP={cp['plus_fp']} | "
            f"JointStrictFP={cp['joint_strict_fp']} ({cp['joint_strict_fp_rate']*100:.1f}%) | "
            f"BogusRing={cp['explainer_bogus_ring_count']} ({cp['explainer_bogus_ring_rate']*100:.1f}%)"
        )
        print(
            f"  Edits (n={le['n']}): Uzman3 Rec={le['uzman3_recall']*100:.1f}% | "
            f"JointStrict Rec={le['joint_strict_recall']*100:.1f}% | "
            f"JointBroad Rec={le['joint_broad_recall']*100:.1f}% | "
            f"MeanIoU={le['mean_mask_iou']:.3f} | "
            f"PeakHit={le['peak_in_mask_hit_rate']*100:.1f}% | "
            f"RingHit={le['ring_in_mask_hit_rate']*100:.1f}%"
        )
        for et, m in le["per_edit_type"].items():
            print(
                f"    - {et:<11} n={m['n']:>3} | RegRec={m['region_recall']*100:5.1f}% | "
                f"Top1={m['top1_type_match_rate']*100:5.1f}% | "
                f"IoU={m['mean_mask_iou']:.3f} | PeakHit={m['peak_in_mask_hit_rate']*100:5.1f}% | "
                f"RingHit={m['ring_in_mask_hit_rate']*100:5.1f}%"
            )

    print("\n" + "=" * 76)
    print("EXTERNAL BENCHMARKS & CASIA2 STRESS SUMMARY")
    print("=" * 76)
    for label, res in (("external_eval_v1", ext_v1_res), ("external_eval_v2", ext_v2_res)):
        cm = res["combined_strict"]["metrics"]
        cb = res["combined_strict"]["breakdown"]
        sr = res["resaved_clean_stress"]
        print(
            f"  {label}: Acc={cm['accuracy']:.4f} Prec={cm['precision']:.4f} Rec={cm['recall']:.4f} "
            f"F1={cm['f1']:.4f} | CleanSpec={cb['none']['specificity']*100:.1f}% "
            f"FalseAI_clean={res['combined_strict']['false_ai_on_none']} | "
            f"StressFP={sr['joint_strict_fp']}/{sr['n']} (RF={sr['uzman1_rf_fp']}, Plus={sr['plus_fp']}, AI={sr['uzman2_false_ai_fp']})"
        )
    print(
        f"  casia2_stress_resaved (n={stress_res['n']}): "
        f"RF_FP={stress_res['uzman1_rf_fp']} ({stress_res['uzman1_rf_fp_rate']*100:.1f}%) | "
        f"AI_FP={stress_res['uzman2_false_ai_fp']} | "
        f"Plus_FP={stress_res['plus_fp']} | "
        f"JointStrict_FP={stress_res['joint_strict_fp']} ({stress_res['joint_strict_fp_rate']*100:.1f}%) | "
        f"JointBroad_FP={stress_res['joint_broad_fp']} ({stress_res['joint_broad_fp_rate']*100:.1f}%) | "
        f"BogusRing={stress_res['explainer_bogus_ring_count']}"
    )

    # 6. Qualitative 6-sample Turkish diagnostic check
    qualitative = _pick_qualitative_samples(
        ds10k_test,
        args.ds10k_dir,
        paired_test,
        args.paired_dir,
        rf_bundle=rf_bundle,
        ml_threshold=ml_threshold,
        region_threshold=region_threshold,
        feat_map=feat_map,
        ai_map=ai_map,
        reg_map=reg_map,
        plus_map=plus_map,
        plus_enabled=bool(plus_map),
    )

    elapsed = round(time.perf_counter() - t_start, 2)
    final_report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": elapsed,
        "plus_scope": args.plus_scope,
        "errors": {
            "feature_errors": len(feat_errors),
            "gpu_errors": len(gpu_errors),
            "jpeg_plus_errors": plus_errors,
            "feature_error_samples": feat_errors[:5],
            "gpu_error_samples": gpu_errors[:5],
        },
        "models": {
            "uzman1_rf_path": str(args.rf_model),
            "uzman1_model_name": rf_bundle.get("model_name"),
            "uzman1_schema_version": rf_bundle.get("feature_schema_version"),
            "uzman1_threshold": ml_threshold,
            "uzman1_compat_issues": rf_compat_issues,
            "uzman2_ai_path": str(args.ai_model),
            "uzman2_loaded": ai_bundle is not None,
            "uzman2_threshold": ai_threshold,
            "uzman3_region_path": str(args.region_model),
            "uzman3_loaded": region_bundle is not None,
            "uzman3_threshold": region_threshold,
        },
        "leakage_checks": leakage,
        "dataset_10k_v4_test": ds10k_res,
        "dataset_10k_v4_test_4engine_subset": ds10k_4engine_subset_res,
        "paired_human_v4_test": paired_res,
        "external_eval_v1": ext_v1_res,
        "external_eval_v2": ext_v2_res,
        "casia2_stress_resaved": stress_res,
        "qualitative": qualitative,
    }
    final_report["warnings_or_regressions"] = _collect_warnings(final_report)

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(final_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved verification report -> {args.report_out} (elapsed={elapsed:.1f}s)")
    if final_report["warnings_or_regressions"]:
        print("Warnings / Regressions:")
        for w in final_report["warnings_or_regressions"]:
            print(f"  - {w}")
    else:
        print("Warnings / Regressions: NONE")


if __name__ == "__main__":
    main()
