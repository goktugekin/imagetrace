"""Locked 200-image 10-category comparison runner: V4.0 -> V4.5 -> V5.0.

Reuses:
  - Exact locked 200 zero-leakage images (data/independent_benchmark_v4/benchmark_manifest.csv)
  - Cached live JPEG Plus decisions from V4.0 report (motor/ was untouched)

Re-runs fresh:
  - Stage A V3 features (workers=12)
  - Stage C: Uzman 1 (RF V5.0) + Uzman 2 (ConvNeXt V5.0) + Uzman 3 (Region 384px Platt V5.0)
    + Göktuğ yerel/ + updated decision_pipeline.resolve()

Saves reports/independent_benchmark_final_v5.json and prints full V4.0 -> V4.5 -> V5.0 table.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

WS_ROOT = Path(r"c:\Users\Emir Furkan\OneDrive\Desktop\python.py\imagetrace")
FINAL_ROOT = Path(r"c:\Users\Emir Furkan\OneDrive\Desktop\python.py\ImageTrace-Final\ImageTrace")
PYTHON_EXE = WS_ROOT / ".venv" / "Scripts" / "python.exe"
MANIFEST_PATH = WS_ROOT / "data" / "independent_benchmark_v4" / "benchmark_manifest.csv"
V4_REPORT_PATH = WS_ROOT / "reports" / "independent_benchmark_final_v4.json"
V45_REPORT_PATH = WS_ROOT / "reports" / "independent_benchmark_final_v45.json"
V5_REPORT_PATH = WS_ROOT / "reports" / "independent_benchmark_final_v5.json"

CATEGORIES = (
    ("01_temiz_orijinal", "clean"),
    ("02_temiz_yeniden_kayit", "clean"),
    ("03_yapay_zeka_uretimi", "ai"),
    ("04_kopyala_yapistir", "manipulated"),
    ("05_montaj_splice", "manipulated"),
    ("06_nesne_silme_inpainting", "manipulated"),
    ("07_bulaniklastirma_blur", "manipulated"),
    ("08_bolgesel_renk_degisikligi", "manipulated"),
    ("09_yuz_rotusu", "manipulated"),
    ("10_bel_ve_arkaplan", "manipulated"),
)
YEREL_TYPES = ("Nesne silme", "Bulanıklaştırma veya yumuşatma", "Bölgesel renk değişikliği", "Montaj")


def _extract_feat_worker(args: tuple[str, str]) -> tuple[str, dict[str, float]]:
    iid, img_path = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if str(FINAL_ROOT) not in sys.path:
        sys.path.insert(0, str(FINAL_ROOT))
    import cv2
    cv2.setNumThreads(1)
    from src.vision_bridge import extract_features
    return iid, extract_features(Path(img_path))


def main() -> None:
    t0 = time.time()
    v4 = json.loads(V4_REPORT_PATH.read_text(encoding="utf-8"))
    v45 = json.loads(V45_REPORT_PATH.read_text(encoding="utf-8"))
    plus_cache: dict[str, dict[str, Any]] = {
        it["id"]: {"alert": bool(it["plus_alert"]), "fallback": bool(it["plus_fallback"])}
        for it in v4["items"]
    }
    records = pd.read_csv(MANIFEST_PATH).to_dict(orient="records")
    assert len(records) == 200

    os.environ["IMAGETRACE_PYTHON"] = str(PYTHON_EXE)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    if str(FINAL_ROOT) not in sys.path:
        sys.path.insert(0, str(FINAL_ROOT))
    os.chdir(FINAL_ROOT)

    print("[Stage A] Extracting fresh V3 features (200 images, workers=12) ...", flush=True)
    feats_by_id: dict[str, dict[str, float]] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for iid, fv in ex.map(_extract_feat_worker, [(r["id"], r["path"]) for r in records]):
            feats_by_id[iid] = fv

    print("[Stage C] Running live V5.0 5-engine pipeline ...", flush=True)
    from src.train_rf import load_model_bundle, predict_with_bundle
    from src.ai_detector import load_ai_expert, predict_ai_expert
    from src.region_expert import load_region_expert, predict_region_expert
    from src.forensic_explainer import analyze_image_for_user
    from src.vision_bridge import generate_visuals
    from src import decision_pipeline as policy

    policy.require_files()
    rf_bundle = load_model_bundle(FINAL_ROOT / "models" / "rf_model.joblib")
    rf_thr = float(rf_bundle["decision_threshold"])
    ai_bundle = load_ai_expert(FINAL_ROOT / "models" / "ai_expert.pt")
    reg_bundle = load_region_expert(FINAL_ROOT / "models" / "region_expert.pt")
    assert ai_bundle is not None and reg_bundle is not None
    print(
        f"  Loaded RF ({rf_bundle.get('model_name')}, t={rf_thr}) | "
        f"AI (ai_t={ai_bundle['ai_threshold']}, cl_t={ai_bundle.get('classic_threshold')}) | "
        f"Region (img={reg_bundle['img_size']}, e_t={reg_bundle['edit_threshold']}, "
        f"temp={reg_bundle.get('global_logit_temp')}, bias={reg_bundle.get('global_logit_bias')})",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    errors = 0
    for i, r in enumerate(records, start=1):
        iid = r["id"]
        img_path = Path(r["path"])
        try:
            feats = feats_by_id[iid]
            plus_dec = plus_cache[iid]
            rgb = generate_visuals(img_path)["original"]
            rf_lbl, rf_prob = predict_with_bundle(rf_bundle, feats)
            ai_res = predict_ai_expert(rgb, ai_bundle, is_bgr=False)
            reg_res = predict_region_expert(rgb, reg_bundle)
            rep = analyze_image_for_user(
                img_path, feats, rf_prob, rf_lbl,
                decision_threshold=rf_thr,
                ai_result=ai_res,
                region_result=reg_res,
                jpeg_plus_alert=bool(plus_dec.get("alert")),
                human_only_region=True,
            )
            base_joint, final_joint, local, final_rep = policy.resolve(
                rep, rgb, rf_lbl, rf_prob, rf_thr, plus_dec, ai_res, reg_res
            )
            verdict, note = final_joint
            layers = sorted(int(k) for k in (local.get("layers") or {}).keys())
            layer_names = [YEREL_TYPES[k] for k in layers]
            human = final_rep.scene_type in {"portrait", "full_body"}
            results.append({
                **r,
                "verdict": verdict,
                "note": note,
                "base_verdict": base_joint[0],
                "scene_type": final_rep.scene_type,
                "rf_label": int(rf_lbl),
                "rf_prob": round(float(rf_prob), 4),
                "ai_prob": round(float(ai_res["p_ai"]), 4),
                "p_classic": round(float(ai_res["p_classic"]), 4),
                "ai_hit": bool(ai_res["p_ai"] >= ai_res["ai_threshold"]),
                "classic_ai_hit": bool(ai_res["p_classic"] >= ai_res.get("classic_threshold", 0.80)),
                "region_prob": round(float(reg_res["edit_prob"]), 4),
                "region_hit_human": bool(human and reg_res["edit_prob"] >= reg_bundle["edit_threshold"]),
                "plus_alert": bool(plus_dec.get("alert")),
                "plus_fallback": bool(plus_dec.get("fallback")),
                "yerel_layers": layer_names,
                "yerel_hit": bool(layer_names),
                "error": None,
            })
        except Exception as exc:
            errors += 1
            results.append({**r, "verdict": "HATA", "error": f"{type(exc).__name__}: {exc}"})
            print(f"  [ERR] {iid}: {exc}", flush=True)
        if i % 50 == 0:
            print(f"  evaluated: {i}/200 ({time.time()-t0:.1f}s)", flush=True)

    per_category: dict[str, Any] = {}
    for cat, expected in CATEGORIES:
        rows = [x for x in results if x["category"] == cat]
        n = len(rows)
        vc = Counter(x["verdict"] for x in rows)
        inc = vc.get("İnceleme gerekli", 0) + vc.get("HATA", 0)
        strict_alarm = vc.get("Şüpheli", 0) + vc.get("Yapay Zekâ Üretimi", 0)
        broad_alarm = strict_alarm + vc.get("İncelenmesi Önerilir", 0)
        if expected == "clean":
            strict_acc = (n - strict_alarm - inc) / n
            exact_acc = vc.get("Alarm yok", 0) / n
            broad_acc = strict_acc
        elif expected == "ai":
            strict_acc = strict_alarm / n
            exact_acc = vc.get("Yapay Zekâ Üretimi", 0) / n
            broad_acc = broad_alarm / n
        else:
            strict_acc = strict_alarm / n
            exact_acc = strict_acc
            broad_acc = broad_alarm / n
        per_category[cat] = {
            "expected": expected,
            "n": n,
            "verdicts": dict(vc),
            "exact_acc_pct": round(exact_acc * 100, 1),
            "strict_acc_pct": round(strict_acc * 100, 1),
            "broad_acc_pct": round(broad_acc * 100, 1),
            "engine_hits": {
                "rf": sum(1 for x in rows if x.get("rf_label") == 1),
                "ai": sum(1 for x in rows if x.get("ai_hit")),
                "p_classic": sum(1 for x in rows if x.get("classic_ai_hit")),
                "region_human": sum(1 for x in rows if x.get("region_hit_human")),
                "jpeg_plus": sum(1 for x in rows if x.get("plus_alert")),
                "yerel": sum(1 for x in rows if x.get("yerel_hit")),
            },
        }

    subtype_stats: dict[str, Any] = {}
    for sub_cat in ("03_yapay_zeka_uretimi", "06_nesne_silme_inpainting", "09_yuz_rotusu", "10_bel_ve_arkaplan"):
        rows = [x for x in results if x["category"] == sub_cat]
        by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for x in rows:
            key = x["subtype"].split("_")[0] if sub_cat == "03_yapay_zeka_uretimi" else x["subtype"]
            by_sub[key].append(x)
        subtype_stats[sub_cat] = {
            k: {
                "n": len(v),
                "verdicts": dict(Counter(z["verdict"] for z in v)),
                "strict_pct": round(sum(1 for z in v if z["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi"}) / len(v) * 100, 1),
                "broad_pct": round(sum(1 for z in v if z["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi", "İncelenmesi Önerilir"}) / len(v) * 100, 1),
            }
            for k, v in sorted(by_sub.items())
        }

    clean_rows = [x for x in results if x["expected"] == "clean"]
    fake_rows = [x for x in results if x["expected"] != "clean"]
    ai_rows = [x for x in results if x["expected"] == "ai"]
    tn_s = sum(1 for x in clean_rows if x["verdict"] in {"Alarm yok", "İncelenmesi Önerilir"})
    tn_ex = sum(1 for x in clean_rows if x["verdict"] == "Alarm yok")
    fp_s = sum(1 for x in clean_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi"})
    tp_s = sum(1 for x in fake_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi"})
    tp_b = sum(1 for x in fake_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi", "İncelenmesi Önerilir"})
    fp_b = sum(1 for x in clean_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi", "İncelenmesi Önerilir"})
    tn_b = len(clean_rows) - fp_b
    prec_s = tp_s / max(1, tp_s + fp_s)
    rec_s = tp_s / len(fake_rows)
    f1_s = 2 * prec_s * rec_s / max(1e-9, prec_s + rec_s)

    summary = {
        "n_total": len(results),
        "errors": errors,
        "clean_exact_alarm_yok_pct": round(tn_ex / len(clean_rows) * 100, 1),
        "clean_strict_no_alarm_pct": round(tn_s / len(clean_rows) * 100, 1),
        "clean_strict_fp_pct": round(fp_s / len(clean_rows) * 100, 1),
        "fake_strict_recall_pct": round(rec_s * 100, 1),
        "fake_broad_recall_pct": round(tp_b / len(fake_rows) * 100, 1),
        "ai_exact_pct": round(sum(1 for x in ai_rows if x["verdict"] == "Yapay Zekâ Üretimi") / len(ai_rows) * 100, 1),
        "overall_strict_acc_pct": round((tp_s + tn_s) / len(results) * 100, 1),
        "overall_strict_precision_pct": round(prec_s * 100, 1),
        "overall_strict_f1_pct": round(f1_s * 100, 1),
        "overall_broad_acc_pct": round((tp_b + tn_b) / len(results) * 100, 1),
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    report = {
        "version": "v5.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": summary,
        "per_category": per_category,
        "subtype_stats": subtype_stats,
        "items": results,
    }
    V5_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ V4.0 -> V4.5 -> V5.0 SUMMARY ================")
    for k in (
        "clean_strict_fp_pct", "clean_exact_alarm_yok_pct", "fake_strict_recall_pct",
        "fake_broad_recall_pct", "ai_exact_pct", "overall_strict_acc_pct",
        "overall_strict_precision_pct", "overall_strict_f1_pct", "overall_broad_acc_pct",
    ):
        a, b, c = v4["summary"][k], v45["summary"][k], summary[k]
        print(f"  {k:<30s}: {a:5.1f}% -> {b:5.1f}% -> {c:5.1f}% (vs45:{c-b:+5.1f} vs40:{c-a:+5.1f})")

    print("\nCategory                         | Strict V4.0 -> V4.5 -> V5.0      | Broad V4.5 -> V5.0 | Hits (RF/AI/pCl/Reg/JP+/Yerel)")
    for cat, _ in CATEGORIES:
        o4 = v4["per_category"][cat]
        o45 = v45["per_category"][cat]
        n = per_category[cat]
        eh = n["engine_hits"]
        print(
            f"{cat:<32} | {o4['strict_acc_pct']:5.1f}% -> {o45['strict_acc_pct']:5.1f}% -> {n['strict_acc_pct']:5.1f}% | "
            f"{o45['broad_acc_pct']:5.1f}% -> {n['broad_acc_pct']:5.1f}% | "
            f"{eh['rf']}/{eh['ai']}/{eh['p_classic']}/{eh['region_human']}/{eh['jpeg_plus']}/{eh['yerel']}"
        )

    print("\n--- Subtype Breakdown V4.0 -> V4.5 -> V5.0 ---")
    for sc in ("03_yapay_zeka_uretimi", "06_nesne_silme_inpainting", "09_yuz_rotusu", "10_bel_ve_arkaplan"):
        for k in sorted(subtype_stats[sc].keys()):
            o4 = v4["subtype_stats"][sc][k]
            o45 = v45["subtype_stats"][sc][k]
            n = subtype_stats[sc][k]
            print(f"  {sc}/{k:<14s}: Strict {o4['strict_pct']:5.1f}% -> {o45['strict_pct']:5.1f}% -> {n['strict_pct']:5.1f}% | Broad {o45['broad_pct']:5.1f}% -> {n['broad_pct']:5.1f}%")
    print("\nSaved ->", V5_REPORT_PATH)


if __name__ == "__main__":
    main()
