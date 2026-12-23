"""One-time held-out test and re-saved clean stress-test evaluation (Faz 5).

Evaluates the locked ELA baseline threshold, Tuned RF V1 (13), and Tuned RF V2
(21, loaded directly from ``models/rf_model.joblib``) strictly without tuning
any threshold or hyperparameter on ``test`` or ``stress_test``.

Outputs:
- ``reports/confusion_matrices.png``
- ``reports/final_test_evaluation.json``
- ``reports/error_analysis.md``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.baseline_ip import (
    BASELINE_FEATURE,
    DEFAULT_BASELINE_REPORT_PATH,
    POSITIVE_CLASS,
    load_baseline_threshold,
    predict_baseline,
)
from src.feature_cache import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MANIFEST_PATH,
    ensure_feature_cache,
    extract_feature_matrix,
)
from src.train_rf import (
    DEFAULT_MODEL_PATH,
    DEFAULT_RF_REPORT_PATH,
    _positive_class_scores,
    augment_v2_features_df,
    load_model_bundle,
)
from src.vision_bridge import FEATURE_NAMES_V1, FEATURE_SCHEMA_VERSION, get_vision_mode

DEFAULT_FINAL_JSON_PATH = Path("reports/final_test_evaluation.json")
DEFAULT_CONFUSION_PLOT_PATH = Path("reports/confusion_matrices.png")
DEFAULT_ERROR_MD_PATH = Path("reports/error_analysis.md")


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    roc_auc = float(roc_auc_score(y_true, scores)) if len(set(y_true.tolist())) == 2 else None
    pr_auc = (
        float(average_precision_score(y_true, scores, pos_label=POSITIVE_CLASS))
        if len(set(y_true.tolist())) == 2
        else None
    )
    return {
        "n_test": int(len(y_true)),
        "n_pos": int((y_true == POSITIVE_CLASS).sum()),
        "n_neg": int((y_true == 0).sum()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def _compute_edit_type_breakdown(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, Any]]:
    breakdown: dict[str, dict[str, Any]] = {}
    edit_types = sorted(df["edit_type"].astype(str).unique().tolist())
    for et in edit_types:
        mask = df["edit_type"].astype(str).to_numpy() == et
        yt = y_true[mask]
        yp = y_pred[mask]
        total = int(mask.sum())
        if int(yt[0]) == 0:
            tn = int(((yt == 0) & (yp == 0)).sum())
            fp = int(((yt == 0) & (yp == 1)).sum())
            breakdown[et] = {
                "n": total,
                "true_label": 0,
                "tn": tn,
                "fp": fp,
                "specificity": float(tn / total) if total else 0.0,
                "false_alarm_rate": float(fp / total) if total else 0.0,
            }
        else:
            tp = int(((yt == 1) & (yp == 1)).sum())
            fn = int(((yt == 1) & (yp == 0)).sum())
            breakdown[et] = {
                "n": total,
                "true_label": 1,
                "tp": tp,
                "fn": fn,
                "recall": float(tp / total) if total else 0.0,
            }
    return breakdown


def _compute_stress_metrics(
    stress_df: pd.DataFrame,
    y_pred: np.ndarray,
    scores: np.ndarray | None,
) -> dict[str, Any]:
    total = int(len(stress_df))
    fp_mask = y_pred == POSITIVE_CLASS
    fp = int(fp_mask.sum())
    tn = total - fp
    fp_ids = stress_df.loc[fp_mask, "image_id"].astype(str).tolist()
    entry: dict[str, Any] = {
        "n_total": total,
        "tn": tn,
        "fp": fp,
        "false_alarm_rate": float(fp / total) if total else 0.0,
        "specificity": float(tn / total) if total else 0.0,
        "false_alarm_ids": fp_ids,
    }
    if scores is not None and total > 0:
        entry["mean_score"] = float(np.mean(scores))
        entry["max_score"] = float(np.max(scores))
    return entry


def _extract_error_rows(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rf_scores: np.ndarray,
    *,
    split_tag: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(len(df)):
        yt = int(y_true[idx])
        yp = int(y_pred[idx])
        if yt == yp:
            continue
        err_kind = "FP" if (yt == 0 and yp == 1) else "FN"
        rec = df.iloc[idx]
        ela_max = float(rec["ela_max_block"])
        noise_ratio = float(rec["noise_block_var_ratio"])
        orb_inl = float(rec["orb_inlier_count"])
        sift_inl = float(rec["sift_inlier_count"])
        edit_type = str(rec["edit_type"])

        if err_kind == "FP":
            if edit_type == "resaved_clean":
                note = "Yeniden kayıt izi (ELA/gürültü farkı) manipülasyon sanıldı."
            elif orb_inl >= 4 or sift_inl >= 4:
                note = "Doğal tekrar dokusu sahte anahtar nokta eşleşmesi üretmiş olabilir."
            else:
                note = "Yüksek doku/kenar gürültüsü veya doğal ELA sıçraması yanlış alarm verdi."
        else:
            if edit_type == "copy_move" and orb_inl < 4 and sift_inl < 4:
                note = "Kopya bölge yeterince RANSAC inlier üretemedi (küçük/düz/dönük yama olabilir)."
            elif edit_type == "splice":
                note = "Yumuşak kenarlı veya düşük kontrastlı splice sinyali zayıf kaldı."
            else:
                note = "Manipülasyon özellikleri temiz sınıf dağılımıyla örtüştü."

        rows.append(
            {
                "split": split_tag,
                "error_type": err_kind,
                "image_id": str(rec["image_id"]),
                "path": str(rec["path"]),
                "source_group": str(rec["source_group"]),
                "edit_type": edit_type,
                "true_label": yt,
                "pred_label": yp,
                "rf_score": float(rf_scores[idx]),
                "ela_max_block": ela_max,
                "noise_block_var_ratio": noise_ratio,
                "orb_inlier_count": orb_inl,
                "sift_inlier_count": sift_inl,
                "note": note,
            }
        )
    return rows


def plot_confusion_matrices(
    method_entries: Sequence[Mapping[str, Any]],
    out_path: Path | str,
    *,
    n_test: int,
) -> Path:
    """Render 1x3 side-by-side confusion matrices for Baseline, RF V1, and RF V2."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(method_entries), figsize=(max(13.5, 4.6 * len(method_entries)), 4.4), dpi=150)
    if len(method_entries) == 1:
        axes = [axes]

    class_labels = ["Temiz (0)", "Manipüle (1)"]
    for ax, entry in zip(axes, method_entries):
        m = entry["test_metrics"]
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=np.int64)
        row_sums = mat.sum(axis=1, keepdims=True)
        pct_mat = np.where(row_sums > 0, (mat / np.maximum(row_sums, 1)) * 100.0, 0.0)

        ax.imshow(pct_mat, cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_labels, fontsize=9)
        ax.set_yticklabels(class_labels, fontsize=9)
        ax.set_xlabel("Tahmin Edilen", fontsize=9.5)
        ax.set_ylabel("Gerçek Etiket", fontsize=9.5)
        ax.set_title(
            f"{entry['label']}\nF1 = {m['f1']:.3f}  |  Acc = {m['accuracy']:.3f}",
            fontsize=10.5,
            fontweight="bold",
            pad=8,
        )

        for r in range(2):
            for c in range(2):
                val = int(mat[r, c])
                pct = float(pct_mat[r, c])
                text_color = "white" if pct >= 55.0 else "#1a1a1a"
                tag = ("TN", "FP", "FN", "TP")[r * 2 + c]
                ax.text(
                    c,
                    r,
                    f"{tag}\n{val}\n(%{pct:.1f})",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color=text_color,
                )

    fig.text(
        0.01,
        0.01,
        f"Tek seferlik held-out test değerlendirmesi (n={n_test}) — "
        "Hiçbir eşik veya hiperparametre test setine bakılarak seçilmedi.",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def build_error_analysis_markdown(report: Mapping[str, Any]) -> str:
    """Create a concise Turkish Markdown error-analysis report for Goktug & project docs."""
    winner_entry = report["methods"].get("tuned_rf_v2", {})
    winner_label = str(winner_entry.get("label", "Kazanan Model"))
    lines: list[str] = [
        "# ImageTrace — Final Test ve Hata Analizi Raporu (Faz 5)",
        "",
        "Bu rapor, **tek seferlik held-out `test` bölmesi** ve **`resaved_clean` stres testi** "
        "üzerinde üretilmiştir. Hiçbir eşik veya hiperparametre bu görsellere bakılarak ayarlanmamıştır.",
        "",
        f"- **Şema Sürümü:** `v{report['schema_version']}` | **Görüntü İşleme Modu:** `{report['vision_mode']}`",
        f"- **Manifest SHA-256:** `{report['manifest_sha256']}`",
        f"- **Test Örnek Sayısı:** `{report['n_test']}` (`pozitif={report['n_pos']}`, `negatif={report['n_neg']}`)",
        f"- **Baseline Eşiği (Kilitli CV):** `ela_max_block > {report['baseline_threshold']:.6f}`",
        f"- **Kazanan Model ({winner_label}) Karar Eşiği (Kilitli OOF):** `score >= {report.get('v2_decision_threshold', 0.5):.2f}`",
        "",
        "## 1. Yöntem Karşılaştırması (Held-Out `test`)",
        "",
        "| Yöntem | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN / FP / FN / TP |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for entry in report["methods"].values():
        m = entry["test_metrics"]
        roc_s = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "—"
        pr_s = f"{m['pr_auc']:.4f}" if m["pr_auc"] is not None else "—"
        lines.append(
            f"| **{entry['label']}** | `{m['accuracy']:.4f}` | `{m['precision']:.4f}` | "
            f"`{m['recall']:.4f}` | **`{m['f1']:.4f}`** | `{roc_s}` | `{pr_s}` | "
            f"`{m['tn']} / {m['fp']} / {m['fn']} / {m['tp']}` |"
        )

    lines.extend(["", "## 2. Düzenleme Türü (`edit_type`) Kırılımı — Held-Out `test`", ""])
    lines.append("| Yöntem | `none` Specificity (FP) | `splice` Recall (FN) | `copy_move` Recall (FN) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for entry in report["methods"].values():
        bd = entry["edit_type_breakdown"]
        n_str = (
            f"`{bd['none']['specificity']:.3f}` (FP={bd['none']['fp']}/{bd['none']['n']})"
            if "none" in bd
            else "—"
        )
        s_str = (
            f"`{bd['splice']['recall']:.3f}` (FN={bd['splice']['fn']}/{bd['splice']['n']})"
            if "splice" in bd
            else "—"
        )
        c_str = (
            f"`{bd['copy_move']['recall']:.3f}` (FN={bd['copy_move']['fn']}/{bd['copy_move']['n']})"
            if "copy_move" in bd
            else "—"
        )
        lines.append(f"| **{entry['label']}** | {n_str} | {s_str} | {c_str} |")

    lines.extend(["", "## 3. `resaved_clean` Stres Testi (Yeniden Kaydedilmiş Temiz Fotoğraflar)", ""])
    lines.append("| Yöntem | Toplam | Doğru Temiz (TN) | Yanlış Alarm (FP) | Yanlış Alarm Oranı | Specificity |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for entry in report["methods"].values():
        st_m = entry["stress_test"]
        if st_m is None:
            continue
        lines.append(
            f"| **{entry['label']}** | `{st_m['n_total']}` | `{st_m['tn']}` | `{st_m['fp']}` | "
            f"`{st_m['false_alarm_rate'] * 100:.1f}%` | `{st_m['specificity'] * 100:.1f}%` |"
        )

    lines.extend(["", f"## 4. Göktuğ İçin FP / FN Hata Listesi ({winner_label})", ""])
    v2_errors = report["v2_errors"]
    test_errs = [e for e in v2_errors if e["split"] == "test"]
    stress_errs = [e for e in v2_errors if e["split"] == "stress_test"]

    lines.append(f"### 4.1 Held-Out `test` Hataları ({len(test_errs)} adet)")
    if not test_errs:
        lines.append("")
        lines.append(f"{winner_label}, held-out `test` bölmesinde **sıfır hata** yaptı.")
    else:
        lines.extend(
            [
                "",
                "| Hata | `image_id` | Grup | Tür | RF Skor | `ela_max` | `noise_ratio` | `orb_inl` | `sift_inl` | Olası Neden |",
                "| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for e in test_errs:
            lines.append(
                f"| **{e['error_type']}** | `{e['image_id']}` | `{e['source_group']}` | `{e['edit_type']}` | "
                f"`{e['rf_score']:.3f}` | `{e['ela_max_block']:.3f}` | `{e['noise_block_var_ratio']:.1f}` | "
                f"`{e['orb_inlier_count']:.0f}` | `{e['sift_inlier_count']:.0f}` | {e['note']} |"
            )

    lines.extend(["", f"### 4.2 `resaved_clean` Stres Testi Yanlış Alarmları ({len(stress_errs)} adet)"])
    if not stress_errs:
        lines.append("")
        lines.append(f"{winner_label}, `resaved_clean` stres testinde **sıfır yanlış alarm** verdi.")
    else:
        lines.extend(
            [
                "",
                "| Hata | `image_id` | Grup | RF Skor | `ela_max` | `noise_ratio` | `orb_inl` | `sift_inl` | Olası Neden |",
                "| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for e in stress_errs:
            lines.append(
                f"| **{e['error_type']}** | `{e['image_id']}` | `{e['source_group']}` | "
                f"`{e['rf_score']:.3f}` | `{e['ela_max_block']:.3f}` | `{e['noise_block_var_ratio']:.1f}` | "
                f"`{e['orb_inlier_count']:.0f}` | `{e['sift_inlier_count']:.0f}` | {e['note']} |"
            )

    lines.append("")
    return "\n".join(lines)


def _validate_provenance(
    cache_meta: Mapping[str, Any],
    model_bundle: Mapping[str, Any],
    rf_report: Mapping[str, Any],
) -> None:
    expected_sha = cache_meta.get("manifest_sha256")
    bundle_sha = model_bundle.get("manifest_sha256")
    report_sha = rf_report.get("manifest_sha256")
    if bundle_sha and expected_sha and bundle_sha != expected_sha:
        raise ValueError(
            f"manifest_sha256 uyuşmazlığı: önbellek={expected_sha}, model={bundle_sha}"
        )
    if report_sha and expected_sha and report_sha != expected_sha:
        raise ValueError(
            f"manifest_sha256 uyuşmazlığı: önbellek={expected_sha}, rf_cv_results={report_sha}"
        )
    if model_bundle.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"Şema sürümü uyuşmazlığı: model={model_bundle.get('feature_schema_version')}, aktif={FEATURE_SCHEMA_VERSION}"
        )
    if model_bundle.get("vision_mode") != get_vision_mode():
        raise ValueError(
            f"Vision mod uyuşmazlığı: model={model_bundle.get('vision_mode')}, aktif={get_vision_mode()}"
        )


def run_final_evaluation(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    baseline_report_path: Path = DEFAULT_BASELINE_REPORT_PATH,
    rf_report_path: Path = DEFAULT_RF_REPORT_PATH,
    json_out: Path = DEFAULT_FINAL_JSON_PATH,
    confusion_plot_out: Path = DEFAULT_CONFUSION_PLOT_PATH,
    error_md_out: Path = DEFAULT_ERROR_MD_PATH,
) -> dict[str, Any]:
    cache = ensure_feature_cache(manifest_path, cache_dir, force=False, verbose=False)
    model_bundle = load_model_bundle(model_path)
    rf_report = json.loads(Path(rf_report_path).read_text(encoding="utf-8"))
    _validate_provenance(cache.meta, model_bundle, rf_report)

    baseline_threshold = (
        float(model_bundle["baseline_threshold"])
        if model_bundle.get("baseline_threshold") is not None
        else load_baseline_threshold(baseline_report_path)
    )

    train_df = cache.train_df
    test_df = cache.test_df
    stress_df = cache.stress_df
    if test_df.empty:
        raise ValueError("Held-out test bölmesi boş!")

    y_train = train_df["label"].astype(np.int64).to_numpy()
    y_test = test_df["label"].astype(np.int64).to_numpy()
    y_stress = (
        stress_df["label"].astype(np.int64).to_numpy()
        if (stress_df is not None and not stress_df.empty)
        else None
    )

    # 1. ELA Baseline
    base_scores_test = test_df[BASELINE_FEATURE].astype(np.float64).to_numpy()
    base_preds_test = predict_baseline(base_scores_test, baseline_threshold)
    base_stress = None
    if stress_df is not None and not stress_df.empty:
        bs_scores = stress_df[BASELINE_FEATURE].astype(np.float64).to_numpy()
        bs_preds = predict_baseline(bs_scores, baseline_threshold)
        base_stress = _compute_stress_metrics(stress_df, bs_preds, bs_scores)

    # 2. Tuned RF V1 (13) — refit strictly on train_df with CV-chosen best_params
    v1_cfg = rf_report["tuned_models"]["rf_v1"]
    v1_params = dict(v1_cfg["best_params"])
    v1_threshold = float(v1_cfg.get("decision_threshold", 0.5))
    v1_features = list(v1_cfg.get("feature_names", FEATURE_NAMES_V1))
    v1_seed = int(rf_report.get("random_state", 42))
    rf_v1_model = RandomForestClassifier(random_state=v1_seed, **v1_params)
    rf_v1_model.fit(extract_feature_matrix(train_df, v1_features), y_train)
    x_test_v1 = extract_feature_matrix(test_df, v1_features)
    v1_scores_test = _positive_class_scores(rf_v1_model, x_test_v1)
    v1_preds_test = (v1_scores_test >= v1_threshold).astype(np.int64)
    v1_stress = None
    if stress_df is not None and not stress_df.empty:
        x_stress_v1 = extract_feature_matrix(stress_df, v1_features)
        v1_scores_stress = _positive_class_scores(rf_v1_model, x_stress_v1)
        v1_preds_stress = (v1_scores_stress >= v1_threshold).astype(np.int64)
        v1_stress = _compute_stress_metrics(stress_df, v1_preds_stress, v1_scores_stress)

    # 3. Winner V2 model — directly from locked models/rf_model.joblib
    rf_v2_model = model_bundle["model"]
    v2_features = list(model_bundle["feature_names"])
    v2_label_name = str(model_bundle.get("model_name", "Tuned RF V2 (21)"))
    v2_threshold = float(model_bundle.get("decision_threshold", 0.5))
    uses_derived = bool(model_bundle.get("uses_derived_features", False))
    test_v2_src = augment_v2_features_df(test_df) if uses_derived else test_df
    x_test_v2 = extract_feature_matrix(test_v2_src, v2_features)
    v2_scores_test = _positive_class_scores(rf_v2_model, x_test_v2)
    v2_preds_test = (v2_scores_test >= v2_threshold).astype(np.int64)
    v2_stress = None
    v2_errors = _extract_error_rows(
        test_df, y_test, v2_preds_test, v2_scores_test, split_tag="test"
    )
    if stress_df is not None and not stress_df.empty and y_stress is not None:
        stress_v2_src = augment_v2_features_df(stress_df) if uses_derived else stress_df
        x_stress_v2 = extract_feature_matrix(stress_v2_src, v2_features)
        v2_scores_stress = _positive_class_scores(rf_v2_model, x_stress_v2)
        v2_preds_stress = (v2_scores_stress >= v2_threshold).astype(np.int64)
        v2_stress = _compute_stress_metrics(stress_df, v2_preds_stress, v2_scores_stress)
        v2_errors.extend(
            _extract_error_rows(
                stress_df, y_stress, v2_preds_stress, v2_scores_stress, split_tag="stress_test"
            )
        )

    methods: dict[str, dict[str, Any]] = {
        "baseline_ela": {
            "label": f"ELA Eşiği (T={baseline_threshold:.3f})",
            "test_metrics": _compute_binary_metrics(y_test, base_preds_test, base_scores_test),
            "edit_type_breakdown": _compute_edit_type_breakdown(test_df, y_test, base_preds_test),
            "stress_test": base_stress,
        },
        "tuned_rf_v1": {
            "label": "Tuned RF V1 (13)",
            "best_params": v1_params,
            "decision_threshold": v1_threshold,
            "test_metrics": _compute_binary_metrics(y_test, v1_preds_test, v1_scores_test),
            "edit_type_breakdown": _compute_edit_type_breakdown(test_df, y_test, v1_preds_test),
            "stress_test": v1_stress,
        },
        "tuned_rf_v2": {
            "label": v2_label_name,
            "best_params": dict(model_bundle.get("best_params", {})),
            "decision_threshold": v2_threshold,
            "test_metrics": _compute_binary_metrics(y_test, v2_preds_test, v2_scores_test),
            "edit_type_breakdown": _compute_edit_type_breakdown(test_df, y_test, v2_preds_test),
            "stress_test": v2_stress,
        },
    }

    report: dict[str, Any] = {
        "evaluation_type": "one_time_held_out_test_and_stress",
        "schema_version": FEATURE_SCHEMA_VERSION,
        "vision_mode": get_vision_mode(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": cache.meta.get("manifest_sha256"),
        "baseline_threshold": baseline_threshold,
        "v1_decision_threshold": v1_threshold,
        "v2_decision_threshold": v2_threshold,
        "n_test": int(len(test_df)),
        "n_pos": int((y_test == POSITIVE_CLASS).sum()),
        "n_neg": int((y_test == 0).sum()),
        "methods": methods,
        "v2_errors": v2_errors,
        "artifacts": {
            "json_report": str(json_out),
            "confusion_matrices_plot": str(confusion_plot_out),
            "error_analysis_md": str(error_md_out),
        },
    }

    plot_confusion_matrices(list(methods.values()), confusion_plot_out, n_test=len(test_df))
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    error_md_out.parent.mkdir(parents=True, exist_ok=True)
    error_md_out.write_text(build_error_analysis_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ImageTrace tek seferlik held-out test ve stres testi değerlendirmesi (Faz 5)."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--baseline-report", type=Path, default=DEFAULT_BASELINE_REPORT_PATH)
    parser.add_argument("--rf-report", type=Path, default=DEFAULT_RF_REPORT_PATH)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_FINAL_JSON_PATH)
    parser.add_argument("--confusion-plot", type=Path, default=DEFAULT_CONFUSION_PLOT_PATH)
    parser.add_argument("--error-md", type=Path, default=DEFAULT_ERROR_MD_PATH)
    args = parser.parse_args()

    report = run_final_evaluation(
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
        model_path=args.model,
        baseline_report_path=args.baseline_report,
        rf_report_path=args.rf_report,
        json_out=args.json_out,
        confusion_plot_out=args.confusion_plot,
        error_md_out=args.error_md,
    )

    print(
        f"\nTek Seferlik Held-Out Test Özeti (n={report['n_test']}, "
        f"pozitif={report['n_pos']}, negatif={report['n_neg']}):"
    )
    print(f"  {'Yöntem':<32} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'ROC-AUC':>8} {'PR-AUC':>8}")
    for entry in report["methods"].values():
        m = entry["test_metrics"]
        print(
            f"  {entry['label']:<32} {m['accuracy']:>7.4f} {m['precision']:>7.4f} "
            f"{m['recall']:>7.4f} {m['f1']:>7.4f} "
            f"{(m['roc_auc'] or 0.0):>8.4f} {(m['pr_auc'] or 0.0):>8.4f}"
        )

    print("\nresaved_clean Stres Testi:")
    for entry in report["methods"].values():
        st_m = entry["stress_test"]
        if st_m is None:
            continue
        print(
            f"  {entry['label']:<32} FP={st_m['fp']}/{st_m['n_total']} "
            f"(yanlış alarm={st_m['false_alarm_rate']*100:.1f}%, specificity={st_m['specificity']*100:.1f}%)"
        )

    print("\nÜretilen raporlar:")
    for key, path_str in report["artifacts"].items():
        print(f"  {key:<24}: {path_str}")
    print(f"  Kazanan model hata sayısı (test+stress): {len(report['v2_errors'])}")


if __name__ == "__main__":
    main()
