"""Random Forest / Ensemble training, CV ablation, GridSearchCV tuning, curves, and bundling.

Evaluates default and group-safe GridSearchCV-tuned tree-ensemble candidates
across V1 (13), V2 (21), V3 (33 raw), and V3+Eng (51 engineered) features on the
exact same StratifiedGroupKFold validation folds produced by
``src.baseline_ip.select_ela_threshold``, selects the winner strictly by
training OOF ROC-AUC (tie-break: OOF Macro-F1), generates Feature Importance and
OOF ROC/PR plots, exports ``rf_cv_results.json``, and packages the winning model
with metadata into a ``joblib`` bundle.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedShuffleSplit

from src.baseline_ip import (
    BASELINE_FEATURE,
    DEFAULT_CV_SPLITS,
    DEFAULT_RANDOM_STATE,
    POSITIVE_CLASS,
    BaselineCvResult,
    CvSplitPlan,
    select_ela_threshold,
)
from src.feature_cache import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MANIFEST_PATH,
    ensure_feature_cache,
    extract_feature_matrix,
)
import src.vision_bridge as _vision_bridge
from src.vision_bridge import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    FEATURE_NAMES_V1,
    FEATURE_SCHEMA_VERSION,
    get_vision_mode,
)

FEATURE_NAMES_V2: tuple[str, ...] = tuple(
    getattr(_vision_bridge, "FEATURE_NAMES_V2", FEATURE_NAMES[:21])
)

DEFAULT_MODEL_PATH = Path("models/rf_model.joblib")
DEFAULT_RF_REPORT_PATH = Path("reports/rf_cv_results.json")
DEFAULT_IMPORTANCE_PLOT_PATH = Path("reports/feature_importance.png")
DEFAULT_ROC_PR_PLOT_PATH = Path("reports/roc_pr_curves.png")
_GROUP_COLORS: dict[str, str] = {
    "ELA": "#d95f02",
    "Gürültü": "#7570b3",
    "Yapısal": "#1b9e77",
    "ORB": "#e7298a",
    "SIFT": "#2b8cbe",
    "Çoklu-ELA": "#f97316",
    "Kromatik": "#a855f7",
    "JPEG-BAG": "#14b8a6",
    "SRM": "#ef4444",
    "Kümelenme": "#ec4899",
    "Türetilmiş": "#e6ab02",
}
_DEFAULT_GROUP_COLOR = "#666666"
DERIVED_FEATURE_NAMES: tuple[str, ...] = (
    "ela_peak_to_mean",
    "ela_peak_to_p95",
    "ela_peak_zscore",
    "ela_gap_to_mean",
    "ela_gap_per_edge",
    "noise_cv",
    "noise_log_ratio",
    "kp_inlier_ratio_max",
    "kp_inlier_count_sum",
    "kp_inlier_ratio_prod",
    "ela_cv",
    "ela_p95_to_mean",
    "ela_block_cv",
    "ela_std_to_block_std",
    "noise_log_var",
    "noise_log_std",
    "ela_mean_per_edge",
    "kp_match_to_kp_max",
)
EXCLUDED_SHORTCUT_FEATURES: tuple[str, ...] = ("ela_mq_q75_q95_ratio",)
FEATURE_NAMES_V3_TRAIN: tuple[str, ...] = tuple(
    name for name in FEATURE_NAMES if name not in EXCLUDED_SHORTCUT_FEATURES
)
FEATURE_NAMES_V3_ENG: tuple[str, ...] = tuple(
    name for name in (FEATURE_NAMES + DERIVED_FEATURE_NAMES) if name not in EXCLUDED_SHORTCUT_FEATURES
)
FEATURE_NAMES_V2_ENG: tuple[str, ...] = FEATURE_NAMES_V3_ENG
ALL_FEATURE_GROUPS: dict[str, str] = {
    **FEATURE_GROUPS,
    **{name: "Türetilmiş" for name in DERIVED_FEATURE_NAMES},
}


def augment_v2_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Append 18 deterministic ML-side derived features to a V2/V3 feature DataFrame."""
    out = df.copy()
    eps = 1e-6
    ela_mean = out["ela_mean"].astype(np.float64)
    ela_std = out["ela_std"].astype(np.float64)
    ela_p95 = out["ela_p95"].astype(np.float64)
    ela_block_std = out["ela_block_std"].astype(np.float64)
    ela_max_block = out["ela_max_block"].astype(np.float64)
    ela_gap = out["ela_max_minus_median"].astype(np.float64)
    noise_var = out["noise_var"].astype(np.float64)
    noise_std = out["noise_block_var_std"].astype(np.float64)
    noise_ratio = out["noise_block_var_ratio"].astype(np.float64)
    edge_density = out["edge_density"].astype(np.float64)
    orb_kp = out["orb_keypoint_count"].astype(np.float64)
    orb_m = out["orb_match_count"].astype(np.float64)
    orb_inl = out["orb_inlier_count"].astype(np.float64)
    sift_kp = out["sift_keypoint_count"].astype(np.float64)
    sift_m = out["sift_match_count"].astype(np.float64)
    sift_inl = out["sift_inlier_count"].astype(np.float64)
    orb_r = out["orb_inlier_ratio"].astype(np.float64)
    sift_r = out["sift_inlier_ratio"].astype(np.float64)

    out["ela_peak_to_mean"] = ela_max_block / (ela_mean + eps)
    out["ela_peak_to_p95"] = ela_max_block / (ela_p95 + eps)
    out["ela_peak_zscore"] = ela_gap / (ela_block_std + eps)
    out["ela_gap_to_mean"] = ela_gap / (ela_mean + eps)
    out["ela_gap_per_edge"] = ela_gap / (edge_density + 1e-3)
    out["noise_cv"] = noise_std / (noise_var + eps)
    out["noise_log_ratio"] = np.log1p(np.maximum(noise_ratio, 0.0))
    out["kp_inlier_ratio_max"] = np.maximum(orb_r, sift_r)
    out["kp_inlier_count_sum"] = orb_inl + sift_inl
    out["kp_inlier_ratio_prod"] = orb_r * sift_r
    out["ela_cv"] = ela_std / (ela_mean + eps)
    out["ela_p95_to_mean"] = ela_p95 / (ela_mean + eps)
    out["ela_block_cv"] = ela_block_std / (ela_mean + eps)
    out["ela_std_to_block_std"] = ela_std / (ela_block_std + eps)
    out["noise_log_var"] = np.log1p(np.maximum(noise_var, 0.0))
    out["noise_log_std"] = np.log1p(np.maximum(noise_std, 0.0))
    out["ela_mean_per_edge"] = ela_mean / (edge_density + 1e-3)
    out["kp_match_to_kp_max"] = np.maximum(
        orb_m / (orb_kp + 1.0),
        sift_m / (sift_kp + 1.0),
    )

    derived_vals = out[list(DERIVED_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if not np.isfinite(derived_vals).all():
        raise ValueError("Türetilmiş özelliklerde sonlu olmayan değer (NaN/Inf) oluştu.")
    return out


def augment_v2_features_dict(features: Mapping[str, Any]) -> dict[str, float]:
    """Append the exact same 18 derived features to a single-image feature mapping."""
    out: dict[str, float] = {k: float(v) for k, v in features.items()}
    eps = 1e-6
    ela_mean = float(out["ela_mean"])
    ela_std = float(out["ela_std"])
    ela_p95 = float(out["ela_p95"])
    ela_block_std = float(out["ela_block_std"])
    ela_max_block = float(out["ela_max_block"])
    ela_gap = float(out["ela_max_minus_median"])
    noise_var = float(out["noise_var"])
    noise_std = float(out["noise_block_var_std"])
    noise_ratio = float(out["noise_block_var_ratio"])
    edge_density = float(out["edge_density"])
    orb_kp = float(out["orb_keypoint_count"])
    orb_m = float(out["orb_match_count"])
    orb_inl = float(out["orb_inlier_count"])
    sift_kp = float(out["sift_keypoint_count"])
    sift_m = float(out["sift_match_count"])
    sift_inl = float(out["sift_inlier_count"])
    orb_r = float(out["orb_inlier_ratio"])
    sift_r = float(out["sift_inlier_ratio"])

    derived: dict[str, float] = {
        "ela_peak_to_mean": ela_max_block / (ela_mean + eps),
        "ela_peak_to_p95": ela_max_block / (ela_p95 + eps),
        "ela_peak_zscore": ela_gap / (ela_block_std + eps),
        "ela_gap_to_mean": ela_gap / (ela_mean + eps),
        "ela_gap_per_edge": ela_gap / (edge_density + 1e-3),
        "noise_cv": noise_std / (noise_var + eps),
        "noise_log_ratio": float(math.log1p(max(noise_ratio, 0.0))),
        "kp_inlier_ratio_max": max(orb_r, sift_r),
        "kp_inlier_count_sum": orb_inl + sift_inl,
        "kp_inlier_ratio_prod": orb_r * sift_r,
        "ela_cv": ela_std / (ela_mean + eps),
        "ela_p95_to_mean": ela_p95 / (ela_mean + eps),
        "ela_block_cv": ela_block_std / (ela_mean + eps),
        "ela_std_to_block_std": ela_std / (ela_block_std + eps),
        "noise_log_var": float(math.log1p(max(noise_var, 0.0))),
        "noise_log_std": float(math.log1p(max(noise_std, 0.0))),
        "ela_mean_per_edge": ela_mean / (edge_density + 1e-3),
        "kp_match_to_kp_max": max(
            orb_m / (orb_kp + 1.0),
            sift_m / (sift_kp + 1.0),
        ),
    }
    for k, v in derived.items():
        if not math.isfinite(v):
            raise ValueError(f"Türetilmiş '{k}' özelliği sonlu değil: {v!r}")
    out.update(derived)
    return out
RF_PARAM_GRID: dict[str, list[Any]] = {
    "n_estimators": [150, 300],
    "max_depth": [10, None],
    "min_samples_leaf": [1, 3],
    "class_weight": [None, "balanced"],
}
HGB_PARAM_GRID: dict[str, list[Any]] = {
    "max_iter": [200, 400],
    "max_depth": [6, None],
    "learning_rate": [0.05, 0.1],
    "min_samples_leaf": [20, 40],
    "class_weight": [None, "balanced"],
}


def _supports_n_jobs(estimator_cls: type) -> bool:
    try:
        return "n_jobs" in inspect.signature(estimator_cls.__init__).parameters
    except (TypeError, ValueError):
        return False


def _make_estimator(
    estimator_cls: type,
    *,
    random_state: int,
    params: Mapping[str, Any] | None = None,
    n_jobs: int | None = None,
) -> Any:
    kwargs: dict[str, Any] = dict(params or {})
    kwargs["random_state"] = random_state
    if n_jobs is not None and _supports_n_jobs(estimator_cls):
        kwargs["n_jobs"] = n_jobs
    return estimator_cls(**kwargs)
_REQUIRED_BUNDLE_KEYS: tuple[str, ...] = (
    "model",
    "model_name",
    "feature_names",
    "positive_class",
    "feature_schema_version",
    "vision_mode",
)


@dataclass(frozen=True)
class RfCvSummary:
    name: str
    feature_names: tuple[str, ...]
    params: dict[str, Any]
    mean_cv_f1: float
    std_cv_f1: float
    mean_cv_precision: float
    mean_cv_recall: float
    mean_cv_accuracy: float
    fold_metrics: tuple[dict[str, float], ...]
    oof_scores: np.ndarray
    oof_preds: np.ndarray


@dataclass(frozen=True)
class RfTuningResult:
    name: str
    feature_names: tuple[str, ...]
    best_params: dict[str, Any]
    best_model: RandomForestClassifier
    best_cv_summary: RfCvSummary
    best_train_f1: float
    grid_best_score: float
    grid_rows: tuple[dict[str, Any], ...]
    decision_threshold: float = 0.5
    oof_threshold_metrics: dict[str, float] | None = None


def select_oof_decision_threshold(
    y_true: np.ndarray,
    oof_scores: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Select decision threshold strictly on training OOF scores (0.30..0.70)."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(oof_scores, dtype=np.float64)
    if y_arr.shape[0] != s_arr.shape[0]:
        raise ValueError("y_true ve oof_scores uzunlukları eşit olmalıdır.")
    if not np.isfinite(s_arr).all():
        raise ValueError("oof_scores içinde sonlu olmayan değer (NaN/Inf) bulundu.")

    candidates = np.round(np.arange(0.30, 0.7001, 0.02), 2)
    best_key: tuple[float, float, float] | None = None
    best_threshold = 0.5
    best_metrics: dict[str, float] = {}

    for t in candidates:
        t_val = float(t)
        preds = (s_arr >= t_val).astype(np.int64)
        f1 = float(f1_score(y_arr, preds, pos_label=POSITIVE_CLASS, zero_division=0))
        macro_f1 = float(f1_score(y_arr, preds, average="macro", zero_division=0))
        prec = float(precision_score(y_arr, preds, pos_label=POSITIVE_CLASS, zero_division=0))
        rec = float(recall_score(y_arr, preds, pos_label=POSITIVE_CLASS, zero_division=0))
        acc = float(accuracy_score(y_arr, preds))
        neg_mask = y_arr == 0
        spec = float((preds[neg_mask] == 0).mean()) if neg_mask.any() else 0.0
        bal_acc = 0.5 * (rec + spec)
        key = (round(macro_f1, 6), round(bal_acc, 6), -abs(t_val - 0.50))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = t_val
            best_metrics = {
                "threshold": t_val,
                "oof_macro_f1": macro_f1,
                "oof_f1": f1,
                "oof_balanced_accuracy": bal_acc,
                "oof_precision": prec,
                "oof_recall": rec,
                "oof_specificity": spec,
                "oof_accuracy": acc,
            }
    return best_threshold, best_metrics


def _positive_class_scores(model: RandomForestClassifier, x_df: pd.DataFrame) -> np.ndarray:
    """Safely locate the positive-class probability column via ``model.classes_``."""
    classes = list(model.classes_)
    if POSITIVE_CLASS not in classes:
        raise ValueError(f"Pozitif sınıf ({POSITIVE_CLASS}) model.classes_ içinde bulunamadı: {classes}")
    pos_idx = classes.index(POSITIVE_CLASS)
    return model.predict_proba(x_df)[:, pos_idx].astype(np.float64)


def evaluate_rf_cv(
    train_df: pd.DataFrame,
    feature_names: Sequence[str],
    cv_plan: CvSplitPlan,
    *,
    name: str,
    params: dict[str, Any] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    estimator_cls: type = RandomForestClassifier,
) -> RfCvSummary:
    """Evaluate a tree-ensemble configuration strictly inside ``cv_plan.folds``."""
    if train_df.empty:
        raise ValueError("Eğitim tablosu boş olamaz.")

    x_all = extract_feature_matrix(train_df, feature_names)
    y_all = train_df["label"].astype(np.int64).to_numpy()
    effective_params: dict[str, Any] = dict(params or {})

    oof_scores = np.full(len(train_df), np.nan, dtype=np.float64)
    oof_preds = np.full(len(train_df), -1, dtype=np.int64)
    fold_rows: list[dict[str, float]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_plan.folds):
        x_tr, y_tr = x_all.iloc[tr_idx], y_all[tr_idx]
        x_va, y_va = x_all.iloc[va_idx], y_all[va_idx]

        model = _make_estimator(
            estimator_cls,
            random_state=random_state,
            params=effective_params,
            n_jobs=-1,
        )
        model.fit(x_tr, y_tr)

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
                "precision": float(
                    precision_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)
                ),
                "recall": float(
                    recall_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)
                ),
                "f1": float(
                    f1_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)
                ),
            }
        )

    f1s = np.array([r["f1"] for r in fold_rows], dtype=np.float64)
    precs = np.array([r["precision"] for r in fold_rows], dtype=np.float64)
    recs = np.array([r["recall"] for r in fold_rows], dtype=np.float64)
    accs = np.array([r["accuracy"] for r in fold_rows], dtype=np.float64)

    return RfCvSummary(
        name=name,
        feature_names=tuple(feature_names),
        params=effective_params,
        mean_cv_f1=float(f1s.mean()),
        std_cv_f1=float(f1s.std()),
        mean_cv_precision=float(precs.mean()),
        mean_cv_recall=float(recs.mean()),
        mean_cv_accuracy=float(accs.mean()),
        fold_metrics=tuple(fold_rows),
        oof_scores=oof_scores,
        oof_preds=oof_preds,
    )


def run_default_rf_comparison(
    train_df: pd.DataFrame,
    *,
    n_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[BaselineCvResult, RfCvSummary, RfCvSummary]:
    """Compare ELA baseline, default RF V1 (13), and default RF V2 (21) on shared CV folds."""
    baseline_res = select_ela_threshold(
        train_df,
        n_splits=n_splits,
        random_state=random_state,
    )
    cv_plan = baseline_res.cv_plan

    rf_v1 = evaluate_rf_cv(
        train_df,
        FEATURE_NAMES_V1,
        cv_plan,
        name="Random Forest V1 (13)",
        random_state=random_state,
    )
    rf_v2 = evaluate_rf_cv(
        train_df,
        FEATURE_NAMES_V2,
        cv_plan,
        name=f"Random Forest V2 ({len(FEATURE_NAMES_V2)})",
        random_state=random_state,
    )
    return baseline_res, rf_v1, rf_v2


def tune_rf_with_grid_search(
    train_df: pd.DataFrame,
    feature_names: Sequence[str],
    cv_plan: CvSplitPlan,
    *,
    name: str,
    param_grid: dict[str, list[Any]] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    estimator_cls: type = RandomForestClassifier,
) -> RfTuningResult:
    """Tune a tree-ensemble classifier strictly inside ``cv_plan.folds`` using GridSearchCV."""
    if train_df.empty:
        raise ValueError("Eğitim tablosu boş olamaz.")

    x_all = extract_feature_matrix(train_df, feature_names)
    y_all = train_df["label"].astype(np.int64).to_numpy()
    groups = train_df["source_group"].astype(str).to_numpy()
    effective_grid = dict(param_grid or RF_PARAM_GRID)

    scorer = make_scorer(f1_score, pos_label=POSITIVE_CLASS, zero_division=0)
    base_estimator = _make_estimator(estimator_cls, random_state=random_state)
    grid = GridSearchCV(
        estimator=base_estimator,
        param_grid=effective_grid,
        scoring=scorer,
        cv=list(cv_plan.folds),
        refit=True,
        return_train_score=True,
        n_jobs=-1,
    )
    grid.fit(x_all, y_all, groups=groups)

    best_params: dict[str, Any] = dict(grid.best_params_)
    best_model: RandomForestClassifier = grid.best_estimator_
    grid_best_score = float(grid.best_score_)

    best_cv_summary = evaluate_rf_cv(
        train_df,
        feature_names,
        cv_plan,
        name=name,
        params=best_params,
        random_state=random_state,
        estimator_cls=estimator_cls,
    )
    if abs(best_cv_summary.mean_cv_f1 - grid_best_score) >= 1e-9:
        raise RuntimeError(
            f"GridSearchCV ve manuel CV F1 skorları uyuşmuyor ({name}): "
            f"evaluate_rf_cv={best_cv_summary.mean_cv_f1:.12f}, "
            f"grid.best_score_={grid_best_score:.12f}"
        )

    cv_results = grid.cv_results_
    best_train_f1 = float(cv_results["mean_train_score"][grid.best_index_])

    raw_rows: list[dict[str, Any]] = []
    for idx in range(len(cv_results["params"])):
        raw_rows.append(
            {
                "rank": int(cv_results["rank_test_score"][idx]),
                "params": dict(cv_results["params"][idx]),
                "mean_test_f1": float(cv_results["mean_test_score"][idx]),
                "std_test_f1": float(cv_results["std_test_score"][idx]),
                "mean_train_f1": float(cv_results["mean_train_score"][idx]),
            }
        )
    raw_rows.sort(key=lambda row: (-row["mean_test_f1"], row["rank"], row["std_test_f1"]))
    decision_threshold, oof_threshold_metrics = select_oof_decision_threshold(
        y_all,
        best_cv_summary.oof_scores,
    )

    return RfTuningResult(
        name=name,
        feature_names=tuple(feature_names),
        best_params=best_params,
        best_model=best_model,
        best_cv_summary=best_cv_summary,
        best_train_f1=best_train_f1,
        grid_best_score=grid_best_score,
        grid_rows=tuple(raw_rows),
        decision_threshold=decision_threshold,
        oof_threshold_metrics=oof_threshold_metrics,
    )


def save_model_bundle(
    tuning_result: RfTuningResult,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    *,
    baseline_threshold: float | None = None,
    manifest_sha256: str | None = None,
    train_row_count: int = 0,
    n_splits_used: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    feature_importances: list[dict[str, Any]] | None = None,
) -> Path:
    """Persist a trained model together with schema and provenance metadata via joblib."""
    out_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = tuning_result.best_cv_summary
    ranked_importances = (
        feature_importances
        if feature_importances is not None
        else compute_feature_importances(
            tuning_result.best_model,
            tuning_result.feature_names,
        )[0]
    )
    payload: dict[str, Any] = {
        "model": tuning_result.best_model,
        "model_name": tuning_result.name,
        "feature_names": list(tuning_result.feature_names),
        "positive_class": POSITIVE_CLASS,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "vision_mode": get_vision_mode(),
        "random_state": int(random_state),
        "best_params": dict(tuning_result.best_params),
        "cv_summary": {
            "mean_cv_f1": summary.mean_cv_f1,
            "std_cv_f1": summary.std_cv_f1,
            "mean_cv_precision": summary.mean_cv_precision,
            "mean_cv_recall": summary.mean_cv_recall,
            "mean_cv_accuracy": summary.mean_cv_accuracy,
            "mean_train_f1": tuning_result.best_train_f1,
            "n_splits_used": int(n_splits_used),
        },
        "feature_importances": ranked_importances,
        "uses_derived_features": any(
            name in DERIVED_FEATURE_NAMES for name in tuning_result.feature_names
        ),
        "decision_threshold": float(tuning_result.decision_threshold),
        "oof_threshold_metrics": (
            None
            if tuning_result.oof_threshold_metrics is None
            else dict(tuning_result.oof_threshold_metrics)
        ),
        "baseline_threshold": (
            None if baseline_threshold is None else float(baseline_threshold)
        ),
        "manifest_sha256": manifest_sha256,
        "train_row_count": int(train_row_count),
    }
    joblib.dump(payload, out_path)
    return out_path


def load_model_bundle(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load and validate a persisted ImageTrace model bundle."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model paketi bulunamadı: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Geçersiz model paketi biçimi (dict bekleniyordu): {type(payload)}")
    missing = [key for key in _REQUIRED_BUNDLE_KEYS if key not in payload]
    if missing:
        raise ValueError(f"Model paketinde eksik anahtarlar: {', '.join(missing)}")
    feature_names = payload["feature_names"]
    if not isinstance(feature_names, (list, tuple)) or not feature_names:
        raise ValueError("Model paketindeki 'feature_names' boş olmayan bir liste olmalıdır.")
    if not all(isinstance(name, str) and name for name in feature_names):
        raise ValueError("Model paketindeki 'feature_names' öğeleri metin olmalıdır.")
    return payload


def predict_with_bundle(
    bundle: Mapping[str, Any],
    features: Mapping[str, Any],
) -> tuple[int, float]:
    """Predict ``(label, positive_score)`` for one image using exact bundle feature order."""
    source_features: Mapping[str, Any] = (
        augment_v2_features_dict(features)
        if bundle.get("uses_derived_features", False)
        else features
    )
    feature_names = list(bundle["feature_names"])
    missing = [name for name in feature_names if name not in source_features]
    if missing:
        raise ValueError(f"Tahmin için eksik özellikler: {', '.join(missing)}")

    ordered_values: dict[str, list[float]] = {}
    for name in feature_names:
        raw_val = source_features[name]
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{name}' özelliği sayısal olmalıdır: {raw_val!r}") from exc
        if not math.isfinite(num_val):
            raise ValueError(f"'{name}' özelliği sonlu bir sayı olmalıdır: {raw_val!r}")
        ordered_values[name] = [num_val]

    x_one = pd.DataFrame(ordered_values, columns=feature_names, dtype=np.float64)
    model = bundle["model"]
    pos_class = bundle["positive_class"]
    classes = list(model.classes_)
    if pos_class not in classes:
        raise ValueError(
            f"Pozitif sınıf ({pos_class}) model.classes_ içinde bulunamadı: {classes}"
        )
    pos_idx = classes.index(pos_class)
    score = float(model.predict_proba(x_one)[0, pos_idx])
    threshold = float(bundle.get("decision_threshold", 0.5))
    pred_label = int(pos_class) if score >= threshold else 0
    return pred_label, score


def evaluate_soft_voting_ensemble(
    train_df: pd.DataFrame,
    feature_names: Sequence[str],
    cv_plan: CvSplitPlan,
    *,
    rf_params: Mapping[str, Any],
    et_params: Mapping[str, Any],
    hgb_params: Mapping[str, Any],
    name: str = "Ensemble RF+ET+HGB V3+Eng (51)",
    random_state: int = DEFAULT_RANDOM_STATE,
) -> RfTuningResult:
    """Evaluate and refit a leak-free soft-voting ensemble strictly on ``cv_plan.folds``."""
    x_all = extract_feature_matrix(train_df, feature_names)
    y_all = train_df["label"].astype(np.int64).to_numpy()

    def _build_ensemble(seed: int) -> VotingClassifier:
        return VotingClassifier(
            estimators=[
                (
                    "rf",
                    _make_estimator(
                        RandomForestClassifier,
                        random_state=seed,
                        params=rf_params,
                        n_jobs=-1,
                    ),
                ),
                (
                    "et",
                    _make_estimator(
                        ExtraTreesClassifier,
                        random_state=seed,
                        params=et_params,
                        n_jobs=-1,
                    ),
                ),
                (
                    "hgb",
                    _make_estimator(
                        HistGradientBoostingClassifier,
                        random_state=seed,
                        params=hgb_params,
                    ),
                ),
            ],
            voting="soft",
        )

    oof_scores = np.full(len(train_df), np.nan, dtype=np.float64)
    oof_preds = np.full(len(train_df), -1, dtype=np.int64)
    fold_rows: list[dict[str, float]] = []
    train_f1s: list[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_plan.folds):
        x_tr, y_tr = x_all.iloc[tr_idx], y_all[tr_idx]
        x_va, y_va = x_all.iloc[va_idx], y_all[va_idx]

        ens = _build_ensemble(random_state)
        ens.fit(x_tr, y_tr)

        tr_preds = ens.predict(x_tr).astype(np.int64)
        train_f1s.append(float(f1_score(y_tr, tr_preds, pos_label=POSITIVE_CLASS, zero_division=0)))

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
                "precision": float(
                    precision_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)
                ),
                "recall": float(
                    recall_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)
                ),
                "f1": float(
                    f1_score(y_va, preds, pos_label=POSITIVE_CLASS, zero_division=0)
                ),
            }
        )

    f1s = np.array([r["f1"] for r in fold_rows], dtype=np.float64)
    precs = np.array([r["precision"] for r in fold_rows], dtype=np.float64)
    recs = np.array([r["recall"] for r in fold_rows], dtype=np.float64)
    accs = np.array([r["accuracy"] for r in fold_rows], dtype=np.float64)
    best_params: dict[str, Any] = {
        "voting": "soft",
        "rf": dict(rf_params),
        "et": dict(et_params),
        "hgb": dict(hgb_params),
    }
    cv_summary = RfCvSummary(
        name=name,
        feature_names=tuple(feature_names),
        params=best_params,
        mean_cv_f1=float(f1s.mean()),
        std_cv_f1=float(f1s.std()),
        mean_cv_precision=float(precs.mean()),
        mean_cv_recall=float(recs.mean()),
        mean_cv_accuracy=float(accs.mean()),
        fold_metrics=tuple(fold_rows),
        oof_scores=oof_scores,
        oof_preds=oof_preds,
    )
    decision_threshold, oof_threshold_metrics = select_oof_decision_threshold(y_all, oof_scores)
    final_model = _build_ensemble(random_state)
    final_model.fit(x_all, y_all)

    return RfTuningResult(
        name=name,
        feature_names=tuple(feature_names),
        best_params=best_params,
        best_model=final_model,  # type: ignore[arg-type]
        best_cv_summary=cv_summary,
        best_train_f1=float(np.mean(train_f1s)),
        grid_best_score=float(f1s.mean()),
        grid_rows=(),
        decision_threshold=decision_threshold,
        oof_threshold_metrics=oof_threshold_metrics,
    )


def _model_uses_mdi(model: Any) -> bool:
    """Return True when ``model`` exposes forest-level MDI ``feature_importances_``."""
    return (
        hasattr(model, "feature_importances_")
        and hasattr(model, "estimators_")
        and all(hasattr(est, "feature_importances_") for est in model.estimators_)
    )


def compute_feature_importances(
    model: Any,
    feature_names: Sequence[str],
    *,
    x_eval: pd.DataFrame | None = None,
    y_eval: np.ndarray | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Compute ranked feature importances (MDI for tree forests, permutation otherwise)."""
    names = list(feature_names)
    if _model_uses_mdi(model):
        importances = np.asarray(model.feature_importances_, dtype=np.float64)
        if importances.shape[0] != len(names):
            raise ValueError(
                f"feature_importances_ uzunluğu ({importances.shape[0]}) "
                f"özellik sayısıyla ({len(names)}) uyuşmuyor."
            )
        tree_imps = np.array(
            [est.feature_importances_ for est in model.estimators_],
            dtype=np.float64,
        )
        stds = tree_imps.std(axis=0)
    elif x_eval is not None and y_eval is not None:
        x_sub = x_eval[names]
        y_sub = np.asarray(y_eval, dtype=np.int64)
        max_samples = 1500
        if len(x_sub) > max_samples and len(set(y_sub.tolist())) == 2:
            splitter = StratifiedShuffleSplit(
                n_splits=1,
                train_size=max_samples,
                random_state=random_state,
            )
            idx, _ = next(splitter.split(x_sub, y_sub))
            x_sub = x_sub.iloc[idx]
            y_sub = y_sub[idx]
        perm = permutation_importance(
            model,
            x_sub,
            y_sub,
            scoring="roc_auc",
            n_repeats=5,
            random_state=random_state,
            n_jobs=-1,
        )
        raw_imp = np.maximum(np.asarray(perm.importances_mean, dtype=np.float64), 0.0)
        raw_std = np.asarray(perm.importances_std, dtype=np.float64)
        total_imp = float(raw_imp.sum())
        if total_imp > 0.0:
            importances = raw_imp / total_imp
            stds = raw_std / total_imp
        else:
            importances = np.full(len(names), 1.0 / len(names), dtype=np.float64)
            stds = np.zeros(len(names), dtype=np.float64)
    else:
        importances = np.full(len(names), 1.0 / len(names), dtype=np.float64)
        stds = np.zeros(len(names), dtype=np.float64)

    items: list[dict[str, Any]] = []
    group_acc: dict[str, float] = {}
    for name, imp, std in zip(names, importances, stds):
        group = ALL_FEATURE_GROUPS.get(name, "Diğer")
        imp_f = float(imp)
        items.append(
            {
                "feature": name,
                "group": group,
                "importance": imp_f,
                "importance_std": float(std),
            }
        )
        group_acc[group] = group_acc.get(group, 0.0) + imp_f

    items.sort(key=lambda item: (-item["importance"], item["feature"]))
    for rank, item in enumerate(items, start=1):
        item["rank"] = rank

    group_totals = {
        group: float(total)
        for group, total in sorted(
            group_acc.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
    }
    return items, group_totals


def plot_feature_importances(
    ranked_importances: Sequence[Mapping[str, Any]],
    out_path: Path | str,
    *,
    title: str = "Özellik Önemi Sıralaması (Tuned RF V2 — 21 Özellik)",
    x_label: str = "Ortalama Safsızlık Azaltma Önemi (MDI / Gini)",
    footer_text: str = "Random Forest MDI (Gini) Önemi — Eğitim Seti (toplam = 1.000; nedensellik değil karar payıdır)",
) -> Path:
    """Render a horizontal group-colored bar chart of Random Forest importances."""
    if not ranked_importances:
        raise ValueError("Çizilecek özellik önemi listesi boş olamaz.")

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ordered = list(reversed(ranked_importances))
    labels = [str(item["feature"]) for item in ordered]
    values = [float(item["importance"]) for item in ordered]
    groups = [str(item.get("group", "Diğer")) for item in ordered]
    colors = [_GROUP_COLORS.get(group, _DEFAULT_GROUP_COLOR) for group in groups]

    max_val = max(values) if values else 0.0
    x_limit = max_val * 1.18 if max_val > 0.0 else 1.0
    offset = x_limit * 0.012

    fig_h = max(7.2, len(labels) * 0.27)
    fig, ax = plt.subplots(figsize=(10.0, fig_h), dpi=150)
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=colors, edgecolor="white", linewidth=0.6)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0.0, x_limit)
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, values):
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=8,
            color="#222222",
        )

    present_groups = [g for g in _GROUP_COLORS if g in groups]
    if any(g not in _GROUP_COLORS for g in groups):
        present_groups.append("Diğer")
    legend_handles = [
        Patch(facecolor=_GROUP_COLORS.get(g, _DEFAULT_GROUP_COLOR), label=g)
        for g in present_groups
    ]
    ax.legend(
        handles=legend_handles,
        title="Özellik Grubu",
        loc="lower right",
        frameon=True,
        fontsize=8.5,
        title_fontsize=9,
    )
    fig.text(
        0.01,
        0.005,
        footer_text,
        fontsize=8,
        color="#555555",
    )

    fig.tight_layout(rect=(0.0, 0.025, 1.0, 1.0))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def compute_oof_curve_metrics(
    train_df: pd.DataFrame,
    tuned_v1: RfTuningResult,
    tuned_v2: RfTuningResult,
    extra_candidates: Sequence[tuple[str, RfTuningResult, str]] = (),
) -> dict[str, Any]:
    """Compute ROC and Precision-Recall curves and AUCs from OOF training scores."""
    y_true = train_df["label"].astype(np.int64).to_numpy()
    classes = set(y_true.tolist())
    if not {0, 1}.issubset(classes):
        raise ValueError(
            f"ROC/PR eğrileri için her iki sınıf (0 ve 1) gereklidir, bulunan: {sorted(classes)}"
        )

    score_specs: list[tuple[str, str, str, np.ndarray]] = [
        (
            "baseline_ela",
            f"ELA ({BASELINE_FEATURE})",
            "#d95f02",
            train_df[BASELINE_FEATURE].astype(np.float64).to_numpy(),
        ),
        (
            "tuned_rf_v1",
            "Tuned RF V1 (13) — OOF",
            "#7570b3",
            np.asarray(tuned_v1.best_cv_summary.oof_scores, dtype=np.float64),
        ),
        (
            "tuned_rf_v2",
            "Tuned RF V2 (21) — OOF",
            "#1b9e77",
            np.asarray(tuned_v2.best_cv_summary.oof_scores, dtype=np.float64),
        ),
    ]
    for key, res, color in extra_candidates:
        score_specs.append(
            (
                key,
                f"{res.name} — OOF",
                color,
                np.asarray(res.best_cv_summary.oof_scores, dtype=np.float64),
            )
        )

    series: dict[str, dict[str, Any]] = {}
    summary: dict[str, dict[str, float]] = {}

    for key, label, color, scores in score_specs:
        if scores.shape[0] != y_true.shape[0]:
            raise ValueError(
                f"'{key}' skor uzunluğu ({scores.shape[0]}) etiket uzunluğuyla ({y_true.shape[0]}) uyuşmuyor."
            )
        if not np.isfinite(scores).all():
            raise ValueError(f"'{key}' skorlarında sonlu olmayan değer (NaN/Inf) bulundu.")

        fpr, tpr, _ = roc_curve(y_true, scores, pos_label=POSITIVE_CLASS)
        roc_auc = float(roc_auc_score(y_true, scores))
        precision, recall, _ = precision_recall_curve(y_true, scores, pos_label=POSITIVE_CLASS)
        pr_auc = float(average_precision_score(y_true, scores, pos_label=POSITIVE_CLASS))

        series[key] = {
            "label": label,
            "color": color,
            "fpr": fpr,
            "tpr": tpr,
            "roc_auc": roc_auc,
            "precision": precision,
            "recall": recall,
            "pr_auc": pr_auc,
        }
        summary[key] = {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        }

    return {
        "positive_prevalence": float(y_true.mean()),
        "n_samples": int(len(y_true)),
        "n_positive": int((y_true == POSITIVE_CLASS).sum()),
        "n_negative": int((y_true == 0).sum()),
        "series": series,
        "summary": summary,
    }


def plot_oof_roc_pr_curves(
    curve_data: Mapping[str, Any],
    out_path: Path | str,
) -> Path:
    """Render side-by-side OOF ROC and Precision-Recall curves."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    prevalence = float(curve_data["positive_prevalence"])
    series: Mapping[str, Mapping[str, Any]] = curve_data["series"]

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12.4, 5.2), dpi=150)

    # Left: ROC Curve
    ax_roc.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        color="#888888",
        linewidth=1.1,
        label="Rastgele tahmin (AUC = 0.50)",
    )
    for item in series.values():
        ax_roc.plot(
            item["fpr"],
            item["tpr"],
            color=item["color"],
            linewidth=1.9,
            label=f"{item['label']} (AUC = {item['roc_auc']:.3f})",
        )
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.set_xlabel("Yanlış Pozitif Oranı (FPR)", fontsize=10)
    ax_roc.set_ylabel("Doğru Pozitif Oranı (TPR / Recall)", fontsize=10)
    ax_roc.set_title("ROC Eğrisi (OOF — Eğitim CV)", fontsize=11.5, fontweight="bold")
    ax_roc.grid(True, linestyle="--", alpha=0.3)
    ax_roc.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Right: Precision-Recall Curve
    ax_pr.axhline(
        y=prevalence,
        linestyle="--",
        color="#888888",
        linewidth=1.1,
        label=f"Taban oran (prevalence = {prevalence:.2f})",
    )
    for item in series.values():
        ax_pr.plot(
            item["recall"],
            item["precision"],
            color=item["color"],
            linewidth=1.9,
            label=f"{item['label']} (AP = {item['pr_auc']:.3f})",
        )
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.02)
    ax_pr.set_xlabel("Recall (Duyarlılık)", fontsize=10)
    ax_pr.set_ylabel("Precision (Kesinlik)", fontsize=10)
    ax_pr.set_title("Precision–Recall Eğrisi (OOF — Eğitim CV)", fontsize=11.5, fontweight="bold")
    ax_pr.grid(True, linestyle="--", alpha=0.3)
    ax_pr.legend(loc="lower left", fontsize=7.6, frameon=True)

    fig.text(
        0.01,
        0.005,
        f"Eğitim CV OOF değerlendirmesi (n={curve_data['n_samples']}, "
        f"pozitif={curve_data['n_positive']}, negatif={curve_data['n_negative']}) — "
        "Test setine dokunulmadı.",
        fontsize=8,
        color="#555555",
    )

    fig.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _serialize_cv_summary(summary: RfCvSummary) -> dict[str, Any]:
    return {
        "name": summary.name,
        "feature_count": len(summary.feature_names),
        "feature_names": list(summary.feature_names),
        "params": dict(summary.params),
        "mean_cv_f1": float(summary.mean_cv_f1),
        "std_cv_f1": float(summary.std_cv_f1),
        "mean_cv_precision": float(summary.mean_cv_precision),
        "mean_cv_recall": float(summary.mean_cv_recall),
        "mean_cv_accuracy": float(summary.mean_cv_accuracy),
        "fold_metrics": [dict(row) for row in summary.fold_metrics],
    }


def build_rf_cv_report(
    *,
    baseline_res: BaselineCvResult,
    rf_v1: RfCvSummary,
    rf_v2: RfCvSummary,
    tuned_v1: RfTuningResult,
    tuned_v2: RfTuningResult,
    ranked_importances: Sequence[Mapping[str, Any]],
    group_totals: Mapping[str, float],
    curve_data: Mapping[str, Any],
    manifest_path: Path | str,
    manifest_sha256: str | None,
    train_row_count: int,
    positive_count: int,
    negative_count: int,
    artifacts: Mapping[str, str],
    extra_tuned: Mapping[str, tuple[RfTuningResult, str]] | None = None,
    selected_winner: str = "rf_v2",
    importance_method: str | None = None,
) -> dict[str, Any]:
    """Assemble the complete JSON-serializable CV, tuning, curve, and importance report."""
    cv_plan = baseline_res.cv_plan
    bm = baseline_res.best_metrics
    curve_summary = curve_data["summary"]

    def _tuned_entry(tuned: RfTuningResult, curve_key: str) -> dict[str, Any]:
        cs = tuned.best_cv_summary
        return {
            "name": tuned.name,
            "feature_count": len(tuned.feature_names),
            "feature_names": list(tuned.feature_names),
            "best_params": dict(tuned.best_params),
            "decision_threshold": float(tuned.decision_threshold),
            "oof_threshold_metrics": (
                None
                if tuned.oof_threshold_metrics is None
                else dict(tuned.oof_threshold_metrics)
            ),
            "best_train_f1": float(tuned.best_train_f1),
            "overfitting_gap": float(tuned.best_train_f1 - cs.mean_cv_f1),
            "grid_best_score": float(tuned.grid_best_score),
            "mean_cv_f1": float(cs.mean_cv_f1),
            "std_cv_f1": float(cs.std_cv_f1),
            "mean_cv_precision": float(cs.mean_cv_precision),
            "mean_cv_recall": float(cs.mean_cv_recall),
            "mean_cv_accuracy": float(cs.mean_cv_accuracy),
            "roc_auc": float(curve_summary[curve_key]["roc_auc"]),
            "pr_auc": float(curve_summary[curve_key]["pr_auc"]),
            "fold_metrics": [dict(row) for row in cs.fold_metrics],
            "grid_rows": [dict(row) for row in tuned.grid_rows],
        }

    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "vision_mode": get_vision_mode(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "random_state": int(cv_plan.random_state),
        "n_splits_used": int(cv_plan.n_splits_used),
        "train_row_count": int(train_row_count),
        "positive_count": int(positive_count),
        "negative_count": int(negative_count),
        "cv_warnings": list(cv_plan.warnings),
        "baseline": {
            "feature_name": baseline_res.feature_name,
            "rule": f"{baseline_res.feature_name} > T",
            "best_threshold": float(baseline_res.best_threshold),
            "mean_cv_f1": float(bm.mean_cv_f1),
            "std_cv_f1": float(bm.std_cv_f1),
            "mean_cv_precision": float(bm.mean_cv_precision),
            "mean_cv_recall": float(bm.mean_cv_recall),
            "mean_cv_accuracy": float(bm.mean_cv_accuracy),
            "roc_auc": float(curve_summary["baseline_ela"]["roc_auc"]),
            "pr_auc": float(curve_summary["baseline_ela"]["pr_auc"]),
            "fold_metrics": [dict(row) for row in baseline_res.fold_metrics],
        },
        "default_models": {
            "rf_v1": _serialize_cv_summary(rf_v1),
            "rf_v2": _serialize_cv_summary(rf_v2),
        },
        "tuned_models": {
            "rf_v1": _tuned_entry(tuned_v1, "tuned_rf_v1"),
            "rf_v2": _tuned_entry(tuned_v2, "tuned_rf_v2"),
            **{
                k: _tuned_entry(res, curve_key)
                for k, (res, curve_key) in (extra_tuned or {}).items()
            },
        },
        "selected_winner": selected_winner,
        "importance_method": importance_method,
        "feature_importances_v2": {
            "method": importance_method,
            "ranked": [dict(item) for item in ranked_importances],
            "group_totals": {str(k): float(v) for k, v in group_totals.items()},
        },
        "artifacts": {str(k): str(v) for k, v in artifacts.items()},
    }


def write_rf_cv_report(report: Mapping[str, Any], out_path: Path | str) -> Path:
    """Write the RF CV report dictionary as UTF-8 formatted JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _print_comparison(
    baseline_res: BaselineCvResult,
    rf_v1: RfCvSummary,
    rf_v2: RfCvSummary,
    tuned_v1: RfTuningResult | None = None,
    tuned_v2: RfTuningResult | None = None,
    curve_data: Mapping[str, Any] | None = None,
    ranked_importances: Sequence[Mapping[str, Any]] | None = None,
    group_totals: Mapping[str, float] | None = None,
    winner_label: str = "Tuned RF V2",
    importance_method_label: str = "MDI / Gini",
) -> None:
    cv_plan = baseline_res.cv_plan
    print(
        f"\nOrtak CV katları: n_splits={cv_plan.n_splits_used}, seed={cv_plan.random_state} "
        "(test setine dokunulmadı)"
    )
    for warning in cv_plan.warnings:
        print(f"  [UYARI] {warning}")

    bm = baseline_res.best_metrics
    print("\nYöntem Karşılaştırması (Varsayılan Random Forest — Eğitim CV):")
    print(f"  {'Yöntem':<26} {'F1 (std)':>16}  {'Prec':>7}  {'Recall':>7}  {'Acc':>7}")
    print(
        f"  {'ELA Eşiği (T=' + f'{baseline_res.best_threshold:.3f})':<26} "
        f"{bm.mean_cv_f1:>6.4f} (+/-{bm.std_cv_f1:.3f})  "
        f"{bm.mean_cv_precision:>7.4f}  {bm.mean_cv_recall:>7.4f}  {bm.mean_cv_accuracy:>7.4f}"
    )
    for model_res in (rf_v1, rf_v2):
        print(
            f"  {model_res.name:<26} "
            f"{model_res.mean_cv_f1:>6.4f} (+/-{model_res.std_cv_f1:.3f})  "
            f"{model_res.mean_cv_precision:>7.4f}  {model_res.mean_cv_recall:>7.4f}  "
            f"{model_res.mean_cv_accuracy:>7.4f}"
        )

    if tuned_v1 is not None and tuned_v2 is not None:
        print("\nGridSearchCV Ayarlı Modeller (Train F1 vs CV F1 — Ezberleme Kontrolü):")
        print(
            f"  {'Yöntem':<26} {'Train F1':>8}  {'CV F1 (std)':>16}  "
            f"{'Prec':>7}  {'Recall':>7}  {'Acc':>7}"
        )
        for tuned in (tuned_v1, tuned_v2):
            cs = tuned.best_cv_summary
            gap = tuned.best_train_f1 - cs.mean_cv_f1
            print(
                f"  {tuned.name:<26} {tuned.best_train_f1:>8.4f}  "
                f"{cs.mean_cv_f1:>6.4f} (+/-{cs.std_cv_f1:.3f})  "
                f"{cs.mean_cv_precision:>7.4f}  {cs.mean_cv_recall:>7.4f}  "
                f"{cs.mean_cv_accuracy:>7.4f}"
            )
            print(
                f"    -> En iyi parametreler: {tuned.best_params} | "
                f"OOF Eşik: {tuned.decision_threshold:.2f} | Fark (Train-CV): {gap:+.4f}"
            )
            if tuned.oof_threshold_metrics:
                om = tuned.oof_threshold_metrics
                print(
                    f"    -> OOF (t={om['threshold']:.2f}): MacroF1={om['oof_macro_f1']:.4f}, "
                    f"F1={om['oof_f1']:.4f}, BalAcc={om['oof_balanced_accuracy']:.4f}, "
                    f"Spec={om['oof_specificity']:.4f}, Rec={om['oof_recall']:.4f}"
                )
            if gap > 0.20:
                print(
                    "    -> [NOT] Train-CV farkı yüksek: küçük örneklemde ezberleme (overfitting) riski var."
                )

    if curve_data is not None:
        print("\nOOF Sıralama Metrikleri (ROC-AUC ve PR-AUC / Average Precision):")
        print(f"  {'Yöntem':<28} {'ROC-AUC':>8}  {'PR-AUC':>8}")
        for item in curve_data["series"].values():
            print(f"  {item['label']:<28} {item['roc_auc']:>8.4f}  {item['pr_auc']:>8.4f}")

    if ranked_importances:
        print(f"\nEn Önemli 10 Özellik ({winner_label} — {importance_method_label}):")
        for item in ranked_importances[:10]:
            print(
                f"  {item['rank']}. {item['feature']:<26} "
                f"[{item['group']:<10}]  {item['importance']:.4f} (+/-{item['importance_std']:.4f})"
            )

    if group_totals:
        print(f"\nGrup Bazlı Toplam Önem ({winner_label}):")
        for group, total in group_totals.items():
            print(f"  {group:<12}: {total:.4f} ({total * 100:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "ImageTrace Random Forest V1/V2 CV karşılaştırması, GridSearchCV, "
            "Feature Importance, OOF ROC/PR eğrileri ve joblib paketleme (Adım 3.1-3.3)."
        )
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
        "--model-out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Kaydedilecek joblib model paketi yolu (varsayılan: models/rf_model.joblib).",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=DEFAULT_RF_REPORT_PATH,
        help="Kaydedilecek CV JSON raporu yolu (varsayılan: reports/rf_cv_results.json).",
    )
    parser.add_argument(
        "--importance-plot",
        type=Path,
        default=DEFAULT_IMPORTANCE_PLOT_PATH,
        help="Kaydedilecek Feature Importance PNG yolu (varsayılan: reports/feature_importance.png).",
    )
    parser.add_argument(
        "--roc-pr-plot",
        type=Path,
        default=DEFAULT_ROC_PR_PLOT_PATH,
        help="Kaydedilecek OOF ROC/PR PNG yolu (varsayılan: reports/roc_pr_curves.png).",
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
    baseline_res, rf_v1, rf_v2 = run_default_rf_comparison(
        bundle.train_df,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )
    tuned_v1 = tune_rf_with_grid_search(
        bundle.train_df,
        FEATURE_NAMES_V1,
        baseline_res.cv_plan,
        name="Tuned RF V1 (13)",
        random_state=args.random_state,
    )
    tuned_v2 = tune_rf_with_grid_search(
        bundle.train_df,
        FEATURE_NAMES_V2,
        baseline_res.cv_plan,
        name=f"Tuned RF V2 ({len(FEATURE_NAMES_V2)})",
        random_state=args.random_state,
    )
    tuned_v3 = tune_rf_with_grid_search(
        bundle.train_df,
        FEATURE_NAMES_V3_TRAIN,
        baseline_res.cv_plan,
        name=f"Tuned RF V3 ({len(FEATURE_NAMES_V3_TRAIN)})",
        random_state=args.random_state,
    )
    train_eng_df = augment_v2_features_df(bundle.train_df)
    tuned_rf_v3_eng = tune_rf_with_grid_search(
        train_eng_df,
        FEATURE_NAMES_V3_ENG,
        baseline_res.cv_plan,
        name=f"Tuned RF V3+Eng ({len(FEATURE_NAMES_V3_ENG)})",
        random_state=args.random_state,
    )
    tuned_et_v3_eng = tune_rf_with_grid_search(
        train_eng_df,
        FEATURE_NAMES_V3_ENG,
        baseline_res.cv_plan,
        name=f"Tuned ET V3+Eng ({len(FEATURE_NAMES_V3_ENG)})",
        random_state=args.random_state,
        estimator_cls=ExtraTreesClassifier,
    )
    tuned_hgb_v3_eng = tune_rf_with_grid_search(
        train_eng_df,
        FEATURE_NAMES_V3_ENG,
        baseline_res.cv_plan,
        name=f"Tuned HGB V3+Eng ({len(FEATURE_NAMES_V3_ENG)})",
        param_grid=HGB_PARAM_GRID,
        random_state=args.random_state,
        estimator_cls=HistGradientBoostingClassifier,
    )
    tuned_ens_v3_eng = evaluate_soft_voting_ensemble(
        train_eng_df,
        FEATURE_NAMES_V3_ENG,
        baseline_res.cv_plan,
        rf_params=tuned_rf_v3_eng.best_params,
        et_params=tuned_et_v3_eng.best_params,
        hgb_params=tuned_hgb_v3_eng.best_params,
        name=f"Ensemble RF+ET+HGB V3+Eng ({len(FEATURE_NAMES_V3_ENG)})",
        random_state=args.random_state,
    )
    curve_data = compute_oof_curve_metrics(
        bundle.train_df,
        tuned_v1,
        tuned_v2,
        extra_candidates=[
            ("tuned_rf_v3", tuned_v3, "#14b8a6"),
            ("tuned_rf_v3_eng", tuned_rf_v3_eng, "#2b8cbe"),
            ("tuned_et_v3_eng", tuned_et_v3_eng, "#e7298a"),
            ("tuned_hgb_v3_eng", tuned_hgb_v3_eng, "#e6ab02"),
            ("tuned_ens_v3_eng", tuned_ens_v3_eng, "#111827"),
        ],
    )

    # Select winner strictly on training OOF ROC-AUC (tie-break: Macro-F1).
    candidates: list[tuple[str, RfTuningResult, str]] = [
        ("rf_v2", tuned_v2, "tuned_rf_v2"),
        ("rf_v3", tuned_v3, "tuned_rf_v3"),
        ("rf_v3_eng", tuned_rf_v3_eng, "tuned_rf_v3_eng"),
        ("et_v3_eng", tuned_et_v3_eng, "tuned_et_v3_eng"),
        ("hgb_v3_eng", tuned_hgb_v3_eng, "tuned_hgb_v3_eng"),
        ("ensemble_v3_eng", tuned_ens_v3_eng, "tuned_ens_v3_eng"),
    ]
    winner_key, winner_result, _winner_curve_key = max(
        candidates,
        key=lambda item: (
            round(float(curve_data["summary"][item[2]]["roc_auc"]), 4),
            round(float((item[1].oof_threshold_metrics or {}).get("oof_macro_f1", 0.0)), 4),
        ),
    )

    y_train = bundle.train_df["label"].astype(np.int64).to_numpy()
    winner_x_eval = (
        train_eng_df[list(winner_result.feature_names)]
        if any(name in DERIVED_FEATURE_NAMES for name in winner_result.feature_names)
        else bundle.train_df[list(winner_result.feature_names)]
    )
    ranked_importances, group_totals = compute_feature_importances(
        winner_result.best_model,
        winner_result.feature_names,
        x_eval=winner_x_eval,
        y_eval=y_train,
        random_state=args.random_state,
    )

    saved_model = save_model_bundle(
        winner_result,
        args.model_out,
        baseline_threshold=baseline_res.best_threshold,
        manifest_sha256=bundle.meta.get("manifest_sha256"),
        train_row_count=len(bundle.train_df),
        n_splits_used=baseline_res.cv_plan.n_splits_used,
        random_state=args.random_state,
        feature_importances=ranked_importances,
    )
    uses_mdi = _model_uses_mdi(winner_result.best_model)
    imp_method_key = "mdi" if uses_mdi else "permutation"
    imp_method_label = "MDI / Gini" if uses_mdi else "Permutation / ROC-AUC"
    imp_xlabel = (
        "Ortalama Safsızlık Azaltma Önemi (MDI / Gini)"
        if uses_mdi
        else "Normalize Permütasyon Önemi (ROC-AUC düşüş payı)"
    )
    imp_footer = (
        f"{type(winner_result.best_model).__name__} MDI (Gini) Önemi — Eğitim Seti "
        "(toplam = 1.000; nedensellik değil karar payıdır)"
        if uses_mdi
        else "Permutation Importance (ROC-AUC, n_repeats=5) — Eğitim Alt Örneği "
        "(toplam = 1.000; nedensellik değil karar payıdır)"
    )
    saved_imp_plot = plot_feature_importances(
        ranked_importances,
        args.importance_plot,
        title=f"Özellik Önemi Sıralaması ({winner_result.name})",
        x_label=imp_xlabel,
        footer_text=imp_footer,
    )
    saved_curve_plot = plot_oof_roc_pr_curves(curve_data, args.roc_pr_plot)

    report = build_rf_cv_report(
        baseline_res=baseline_res,
        rf_v1=rf_v1,
        rf_v2=rf_v2,
        tuned_v1=tuned_v1,
        tuned_v2=tuned_v2,
        ranked_importances=ranked_importances,
        group_totals=group_totals,
        curve_data=curve_data,
        manifest_path=args.manifest,
        manifest_sha256=bundle.meta.get("manifest_sha256"),
        train_row_count=len(bundle.train_df),
        positive_count=int((y_train == POSITIVE_CLASS).sum()),
        negative_count=int((y_train == 0).sum()),
        artifacts={
            "model_path": str(saved_model),
            "report_path": str(args.report_out),
            "importance_plot": str(saved_imp_plot),
            "roc_pr_plot": str(saved_curve_plot),
        },
        extra_tuned={
            "rf_v3": (tuned_v3, "tuned_rf_v3"),
            "rf_v3_eng": (tuned_rf_v3_eng, "tuned_rf_v3_eng"),
            "et_v3_eng": (tuned_et_v3_eng, "tuned_et_v3_eng"),
            "hgb_v3_eng": (tuned_hgb_v3_eng, "tuned_hgb_v3_eng"),
            "ensemble_v3_eng": (tuned_ens_v3_eng, "tuned_ens_v3_eng"),
        },
        selected_winner=winner_key,
        importance_method=imp_method_key,
    )
    saved_report = write_rf_cv_report(report, args.report_out)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cache_status = (
        f"YENİDEN ÜRETİLDİ ({bundle.rebuild_reason})"
        if bundle.rebuilt
        else "ÖNBELLEKTEN OKUNDU (HIT)"
    )
    print(f"Önbellek durumu: {cache_status} | Toplam süre: {elapsed_ms:.1f} ms")
    _print_comparison(
        baseline_res,
        rf_v1,
        rf_v2,
        tuned_v1=tuned_v1,
        tuned_v2=tuned_v2,
        curve_data=curve_data,
        ranked_importances=ranked_importances,
        group_totals=group_totals,
        winner_label=winner_result.name,
        importance_method_label=imp_method_label,
    )
    print("\nV3 Özellik Mühendisliği & Model Ailesi Kıyası (OOF):")
    for c_key, c_res, c_curve in candidates:
        m = curve_data["summary"][c_curve]
        om = c_res.oof_threshold_metrics or {}
        tag = "  <-- KAZANAN" if c_key == winner_key else ""
        print(
            f"  {c_res.name:<32} ROC={m['roc_auc']:.4f}  PR={m['pr_auc']:.4f}  "
            f"t={c_res.decision_threshold:.2f}  MF1={om.get('oof_macro_f1', 0.0):.4f}  "
            f"BalAcc={om.get('oof_balanced_accuracy', 0.0):.4f}  params={c_res.best_params}{tag}"
        )
    print("\nÜretilen çıktılar:")
    print(f"  Model paketi       : {saved_model}")
    print(f"  CV JSON raporu     : {saved_report}")
    print(f"  Feature Importance : {saved_imp_plot}")
    print(f"  OOF ROC/PR eğrileri: {saved_curve_plot}")


if __name__ == "__main__":
    main()
