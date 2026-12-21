"""ELA threshold baseline and shared group-safe CV fold builder (Faz 2).

Defines ``build_training_cv_folds`` so both the single-feature ELA baseline
and Faz 3 Random Forest models evaluate on the exact same validation folds,
strictly inside the training split without touching the held-out test set.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from src.feature_cache import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MANIFEST_PATH,
    ensure_feature_cache,
)

BASELINE_FEATURE = "ela_max_block"
POSITIVE_CLASS = 1
DEFAULT_CV_SPLITS = 5
DEFAULT_RANDOM_STATE = 42
DEFAULT_BASELINE_REPORT_PATH = Path("reports/baseline_cv.json")


@dataclass(frozen=True)
class CvSplitPlan:
    n_splits_requested: int
    n_splits_used: int
    random_state: int
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ThresholdCandidate:
    threshold: float
    mean_cv_f1: float
    std_cv_f1: float
    mean_cv_precision: float
    mean_cv_recall: float
    mean_cv_accuracy: float


@dataclass(frozen=True)
class BaselineCvResult:
    feature_name: str
    positive_class: int
    best_threshold: float
    best_metrics: ThresholdCandidate
    cv_plan: CvSplitPlan
    fold_metrics: tuple[dict[str, float], ...]
    candidates: tuple[ThresholdCandidate, ...]


def build_training_cv_folds(
    y: np.ndarray,
    groups: np.ndarray,
    *,
    max_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> CvSplitPlan:
    """Build deterministic StratifiedGroupKFold splits strictly on training data.

    Tries ``k`` from ``min(max_splits, n_unique_groups)`` down to ``2``, picking
    the largest ``k`` where every train and validation fold contains both classes.
    """
    y_arr = np.asarray(y, dtype=np.int64)
    g_arr = np.asarray(groups, dtype=object)
    if y_arr.shape[0] != g_arr.shape[0]:
        raise ValueError("y ve groups uzunlukları eşit olmalıdır.")

    unique_groups = np.unique(g_arr)
    if len(unique_groups) < 2:
        raise ValueError(
            "Grup korumalı CV için en az 2 farklı source_group gereklidir "
            f"(bulunan: {len(unique_groups)})."
        )
    if max_splits < 2:
        raise ValueError("max_splits en az 2 olmalıdır.")

    upper_k = min(max_splits, len(unique_groups))
    x_dummy = np.zeros(len(y_arr), dtype=np.int8)
    warnings: list[str] = []

    selected_k: int | None = None
    selected_folds: list[tuple[np.ndarray, np.ndarray]] | None = None

    for k in range(upper_k, 1, -1):
        splitter = StratifiedGroupKFold(
            n_splits=k,
            shuffle=True,
            random_state=random_state,
        )
        candidate_folds = [(tr.copy(), va.copy()) for tr, va in splitter.split(x_dummy, y_arr, g_arr)]
        all_balanced = all(
            {0, 1}.issubset(set(y_arr[tr].tolist())) and {0, 1}.issubset(set(y_arr[va].tolist()))
            for tr, va in candidate_folds
        )
        if all_balanced:
            selected_k = k
            selected_folds = candidate_folds
            break

    if selected_k is None or selected_folds is None:
        selected_k = upper_k
        splitter = StratifiedGroupKFold(
            n_splits=selected_k,
            shuffle=True,
            random_state=random_state,
        )
        selected_folds = [(tr.copy(), va.copy()) for tr, va in splitter.split(x_dummy, y_arr, g_arr)]
        warnings.append(
            "Tüm doğrulama katlarında iki sınıf birden temsil edilemedi; "
            f"k={selected_k} ile devam edildi."
        )
    elif selected_k < max_splits:
        warnings.append(
            f"İki sınıfı her katta temsil etmek için kat sayısı {max_splits} yerine "
            f"{selected_k} olarak ayarlandı."
        )

    for fold_idx, (tr_idx, va_idx) in enumerate(selected_folds):
        overlap = set(g_arr[tr_idx].tolist()) & set(g_arr[va_idx].tolist())
        if overlap:
            raise RuntimeError(
                f"CV kat {fold_idx} içinde grup sızıntısı tespit edildi: {sorted(overlap)}"
            )

    return CvSplitPlan(
        n_splits_requested=max_splits,
        n_splits_used=selected_k,
        random_state=random_state,
        folds=tuple(selected_folds),
        warnings=tuple(warnings),
    )


def generate_candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Generate all distinct threshold cuts for strict rule ``scores > T``."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Aday eşik üretmek için skorlar boş olmamalı ve sonlu olmalıdır.")

    uniq = np.unique(arr)
    if uniq.size == 1:
        val = float(uniq[0])
        return np.array([val - 1e-6, val], dtype=np.float64)

    midpoints = (uniq[:-1] + uniq[1:]) / 2.0
    return np.concatenate(([uniq[0] - 1e-6], midpoints, [uniq[-1]]))


def predict_baseline(scores: np.ndarray | pd.Series, threshold: float) -> np.ndarray:
    """Predict label 1 strictly when ``ela_max_block > threshold``, else 0."""
    arr = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Tahmin skorlarında sonlu olmayan değer (NaN/Inf) bulundu.")
    return (arr > float(threshold)).astype(np.int64)


def _evaluate_threshold_on_folds(
    scores: np.ndarray,
    y: np.ndarray,
    folds: tuple[tuple[np.ndarray, np.ndarray], ...],
    threshold: float,
) -> tuple[ThresholdCandidate, list[dict[str, float]]]:
    fold_rows: list[dict[str, float]] = []
    for fold_idx, (_, va_idx) in enumerate(folds):
        y_true = y[va_idx]
        y_pred = predict_baseline(scores[va_idx], threshold)
        fold_rows.append(
            {
                "fold": float(fold_idx),
                "n_val": float(len(va_idx)),
                "n_pos": float(int((y_true == POSITIVE_CLASS).sum())),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(
                    precision_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)
                ),
                "recall": float(
                    recall_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)
                ),
                "f1": float(
                    f1_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)
                ),
            }
        )

    f1s = np.array([r["f1"] for r in fold_rows], dtype=np.float64)
    precs = np.array([r["precision"] for r in fold_rows], dtype=np.float64)
    recs = np.array([r["recall"] for r in fold_rows], dtype=np.float64)
    accs = np.array([r["accuracy"] for r in fold_rows], dtype=np.float64)

    candidate = ThresholdCandidate(
        threshold=float(threshold),
        mean_cv_f1=float(f1s.mean()),
        std_cv_f1=float(f1s.std()),
        mean_cv_precision=float(precs.mean()),
        mean_cv_recall=float(recs.mean()),
        mean_cv_accuracy=float(accs.mean()),
    )
    return candidate, fold_rows


def select_ela_threshold(
    train_df: pd.DataFrame,
    *,
    n_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> BaselineCvResult:
    """Select optimal ``T`` for ``ela_max_block > T`` strictly inside training CV folds."""
    required = {BASELINE_FEATURE, "label", "source_group"}
    missing = sorted(required - set(train_df.columns))
    if missing:
        raise ValueError(f"Eğitim tablosunda eksik sütunlar: {', '.join(missing)}")
    if train_df.empty:
        raise ValueError("Eşik seçimi için eğitim tablosu boş olamaz.")

    scores = train_df[BASELINE_FEATURE].astype(np.float64).to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError(f"'{BASELINE_FEATURE}' sütununda sonlu olmayan değer (NaN/Inf) bulundu.")
    y = train_df["label"].astype(np.int64).to_numpy()
    groups = train_df["source_group"].to_numpy()

    cv_plan = build_training_cv_folds(
        y,
        groups,
        max_splits=n_splits,
        random_state=random_state,
    )
    thresholds = generate_candidate_thresholds(scores)

    candidates: list[ThresholdCandidate] = []
    fold_details: dict[float, list[dict[str, float]]] = {}
    for t_val in thresholds:
        cand, rows = _evaluate_threshold_on_folds(scores, y, cv_plan.folds, float(t_val))
        candidates.append(cand)
        fold_details[cand.threshold] = rows

    best_key = max(
        (round(c.mean_cv_f1, 12), round(c.mean_cv_accuracy, 12), round(c.mean_cv_precision, 12))
        for c in candidates
    )
    tied = [
        c
        for c in candidates
        if (round(c.mean_cv_f1, 12), round(c.mean_cv_accuracy, 12), round(c.mean_cv_precision, 12))
        == best_key
    ]
    tied.sort(key=lambda c: c.threshold)
    # Pick the middle candidate of the tied plateau for maximum margin.
    best_candidate = tied[len(tied) // 2]

    return BaselineCvResult(
        feature_name=BASELINE_FEATURE,
        positive_class=POSITIVE_CLASS,
        best_threshold=best_candidate.threshold,
        best_metrics=best_candidate,
        cv_plan=cv_plan,
        fold_metrics=tuple(fold_details[best_candidate.threshold]),
        candidates=tuple(candidates),
    )


def build_baseline_report(
    result: BaselineCvResult,
    *,
    cache_meta: dict[str, Any] | None = None,
    manifest_path: Path | None = None,
    top_k_candidates: int = 10,
) -> dict[str, Any]:
    """Serialize baseline CV results and provenance metadata to a JSON-ready dict."""
    ranked = sorted(
        result.candidates,
        key=lambda c: (
            -round(c.mean_cv_f1, 12),
            -round(c.mean_cv_accuracy, 12),
            c.threshold,
        ),
    )
    top_candidates = [
        {
            "threshold": round(c.threshold, 6),
            "mean_f1": round(c.mean_cv_f1, 6),
            "std_f1": round(c.std_cv_f1, 6),
            "mean_precision": round(c.mean_cv_precision, 6),
            "mean_recall": round(c.mean_cv_recall, 6),
            "mean_accuracy": round(c.mean_cv_accuracy, 6),
        }
        for c in ranked[:top_k_candidates]
    ]

    report: dict[str, Any] = {
        "method": "ela_threshold_baseline",
        "rule": f"{result.feature_name} > T",
        "feature_name": result.feature_name,
        "positive_class": result.positive_class,
        "best_threshold": round(result.best_threshold, 6),
        "random_state": result.cv_plan.random_state,
        "cv": {
            "n_splits_requested": result.cv_plan.n_splits_requested,
            "n_splits_used": result.cv_plan.n_splits_used,
            "warnings": list(result.cv_plan.warnings),
        },
        "cv_metrics": {
            "mean_f1": round(result.best_metrics.mean_cv_f1, 6),
            "std_f1": round(result.best_metrics.std_cv_f1, 6),
            "mean_precision": round(result.best_metrics.mean_cv_precision, 6),
            "mean_recall": round(result.best_metrics.mean_cv_recall, 6),
            "mean_accuracy": round(result.best_metrics.mean_cv_accuracy, 6),
        },
        "fold_metrics": [
            {
                "fold": int(row["fold"]),
                "n_val": int(row["n_val"]),
                "n_pos": int(row["n_pos"]),
                "accuracy": round(row["accuracy"], 6),
                "precision": round(row["precision"], 6),
                "recall": round(row["recall"], 6),
                "f1": round(row["f1"], 6),
            }
            for row in result.fold_metrics
        ],
        "candidate_count": len(result.candidates),
        "top_candidates": top_candidates,
    }

    if cache_meta is not None:
        report["schema_version"] = cache_meta.get("schema_version")
        report["vision_mode"] = cache_meta.get("vision_mode")
        report["manifest_sha256"] = cache_meta.get("manifest_sha256")
        report["train_row_count"] = cache_meta.get("row_counts", {}).get("train")
    if manifest_path is not None:
        report["manifest_path"] = str(manifest_path)

    return report


def write_baseline_report(
    report: dict[str, Any],
    output_path: Path = DEFAULT_BASELINE_REPORT_PATH,
) -> Path:
    """Write the baseline CV JSON report using UTF-8 encoding."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


def load_baseline_threshold(report_path: Path = DEFAULT_BASELINE_REPORT_PATH) -> float:
    """Load the locked baseline threshold ``T`` from a saved baseline CV report."""
    if not report_path.is_file():
        raise FileNotFoundError(
            f"Baseline raporu bulunamadı: {report_path}. "
            "Önce `python -m src.baseline_ip` komutunu çalıştırın."
        )
    data = json.loads(report_path.read_text(encoding="utf-8"))
    try:
        value = float(data["best_threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Geçersiz baseline eşik değeri: {report_path}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Baseline eşik değeri sonlu değil: {value}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ImageTrace ELA eşik yöntemi (baseline) CV seçimi ve raporlama (Faz 2)."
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
        help="Özellik önbelleği klasörü (varsayılan: data).",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=DEFAULT_BASELINE_REPORT_PATH,
        help="Baseline CV JSON raporu çıkış yolu (varsayılan: reports/baseline_cv.json).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=DEFAULT_CV_SPLITS,
        help="StratifiedGroupKFold kat sayısı (varsayılan: 5).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Rastgelelik tohumu (varsayılan: 42).",
    )
    parser.add_argument(
        "--force-cache",
        action="store_true",
        help="Özellik önbelleğini zorla yeniden üretir.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    bundle = ensure_feature_cache(
        args.manifest,
        args.cache_dir,
        force=args.force_cache,
        verbose=True,
    )
    result = select_ela_threshold(
        bundle.train_df,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )
    report = build_baseline_report(
        result,
        cache_meta=bundle.meta,
        manifest_path=args.manifest,
    )
    write_baseline_report(report, args.report_out)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    cache_status = (
        f"YENİDEN ÜRETİLDİ ({bundle.rebuild_reason})"
        if bundle.rebuilt
        else "ÖNBELLEKTEN OKUNDU (HIT)"
    )
    print(f"\nÖnbellek durumu: {cache_status} | Toplam süre: {elapsed_ms:.1f} ms")
    print(
        f"Seçilen kural: {report['rule']} | En iyi T = {report['best_threshold']:.6f} "
        f"(n_splits={report['cv']['n_splits_used']}, seed={report['random_state']})"
    )
    m = report["cv_metrics"]
    print(
        f"CV metrikleri: F1={m['mean_f1']:.4f} (+/-{m['std_f1']:.4f}) | "
        f"Precision={m['mean_precision']:.4f} | Recall={m['mean_recall']:.4f} | "
        f"Accuracy={m['mean_accuracy']:.4f}"
    )
    if report["cv"]["warnings"]:
        for warning in report["cv"]["warnings"]:
            print(f"  [UYARI] {warning}")

    print("\nEn iyi 5 aday eşik (duyarlılık tablosu):")
    print(f"  {'T':>10}  {'F1':>7}  {'Prec':>7}  {'Recall':>7}  {'Acc':>7}")
    for cand in report["top_candidates"][:5]:
        print(
            f"  {cand['threshold']:>10.4f}  {cand['mean_f1']:>7.4f}  "
            f"{cand['mean_precision']:>7.4f}  {cand['mean_recall']:>7.4f}  "
            f"{cand['mean_accuracy']:>7.4f}"
        )
    print(f"\nBaseline CV raporu yazıldı: {args.report_out}")


if __name__ == "__main__":
    main()
