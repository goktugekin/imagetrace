"""Brand-new 200-image 100% REAL third-party IMD2020 held-out exam runner.

Runs the FULL live 5-engine ImageTrace-Final pipeline (including live motor/ JPEG Plus)
on data/imd2020_v5/imd2020_exam_200.csv (~80 real camera originals + 120 real human
Photoshop edits, ZERO synthetic images!) and compares V4.0 backups vs V5.0 active models.

Saves reports/imd2020_heldout_eval_v5.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

WS_ROOT = Path(r"c:\Users\Emir Furkan\OneDrive\Desktop\python.py\imagetrace")
FINAL_ROOT = Path(r"c:\Users\Emir Furkan\OneDrive\Desktop\python.py\ImageTrace-Final\ImageTrace")
PYTHON_EXE = WS_ROOT / ".venv" / "Scripts" / "python.exe"
EXAM_CSV = WS_ROOT / "data" / "imd2020_v5" / "imd2020_exam_200.csv"
REPORT_PATH = WS_ROOT / "reports" / "imd2020_heldout_eval_v5.json"


def _extract_feat_worker(args: tuple[str, str]) -> tuple[str, dict[str, float]]:
    iid, abs_path = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if str(FINAL_ROOT) not in sys.path:
        sys.path.insert(0, str(FINAL_ROOT))
    import cv2
    cv2.setNumThreads(1)
    from src.vision_bridge import extract_features
    return iid, extract_features(Path(abs_path))


def _jpeg_plus_worker(args: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    iid, abs_path = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["IMAGETRACE_PYTHON"] = str(PYTHON_EXE)
    if str(FINAL_ROOT) not in sys.path:
        sys.path.insert(0, str(FINAL_ROOT))
    os.chdir(FINAL_ROOT)
    from motor.imagetrace_plus import analyze_bytes
    try:
        raw = Path(abs_path).read_bytes()
        res = analyze_bytes(raw)
        dec = dict(res["decision"])
        return iid, dec
    except Exception:
        return iid, {"alert": False, "fallback": True}


def _score_models(
    tag: str,
    records: list[dict[str, Any]],
    feats_by_id: dict[str, dict[str, float]],
    plus_by_id: dict[str, dict[str, Any]],
    rf_path: Path,
    ai_path: Path,
    reg_path: Path,
    local_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    from src.train_rf import load_model_bundle, predict_with_bundle
    from src.ai_detector import load_ai_expert, predict_ai_expert
    from src.region_expert import load_region_expert, predict_region_expert
    from src.forensic_explainer import analyze_image_for_user
    from src.vision_bridge import generate_visuals
    from src import decision_pipeline as policy

    rf_bundle = load_model_bundle(rf_path)
    rf_thr = float(rf_bundle["decision_threshold"])
    ai_bundle = load_ai_expert(ai_path)
    reg_bundle = load_region_expert(reg_path)
    assert ai_bundle is not None and reg_bundle is not None
    print(
        f"[{tag}] RF t={rf_thr} ({rf_bundle.get('model_name')}) | "
        f"AI ai_t={ai_bundle['ai_threshold']} cl_t={ai_bundle.get('classic_threshold')} | "
        f"Reg img={reg_bundle['img_size']} e_t={reg_bundle['edit_threshold']}",
        flush=True,
    )

    items: list[dict[str, Any]] = []
    errors = 0
    for r in records:
        iid = r["id"]
        abs_path = Path(WS_ROOT / r["path"])
        try:
            feats = feats_by_id[iid]
            plus_dec = plus_by_id[iid]
            if plus_dec.get("fallback"):
                errors += 1
                items.append({**r, "verdict": "İnceleme gerekli", "error": "jpeg_plus_fallback"})
                continue
            rgb = generate_visuals(abs_path)["original"]
            rf_lbl, rf_prob = predict_with_bundle(rf_bundle, feats)
            ai_res = predict_ai_expert(rgb, ai_bundle, is_bgr=False)
            reg_res = predict_region_expert(rgb, reg_bundle)
            rep = analyze_image_for_user(
                abs_path, feats, rf_prob, rf_lbl,
                decision_threshold=rf_thr,
                ai_result=ai_res,
                region_result=reg_res,
                jpeg_plus_alert=bool(plus_dec.get("alert")),
                human_only_region=True,
            )
            reader = (lambda _rgb, _iid=iid: local_cache[_iid]) if iid in local_cache else None
            base_j, final_j, local_out, final_rep = policy.resolve(
                rep, rgb, rf_lbl, rf_prob, rf_thr, plus_dec, ai_res, reg_res, local_reader=reader
            )
            if iid not in local_cache and not local_out.get("skipped"):
                local_cache[iid] = local_out
            verdict = final_j[0]
            human = final_rep.scene_type in {"portrait", "full_body"}
            items.append({
                "id": iid,
                "label": int(r["label"]),
                "scene_cluster": str(r["scene_cluster"]),
                "verdict": verdict,
                "scene_type": final_rep.scene_type,
                "rf_label": int(rf_lbl),
                "rf_prob": round(float(rf_prob), 4),
                "ai_prob": round(float(ai_res["p_ai"]), 4),
                "p_classic": round(float(ai_res["p_classic"]), 4),
                "region_prob": round(float(reg_res["edit_prob"]), 4),
                "region_hit_human": bool(human and reg_res["edit_prob"] >= reg_bundle["edit_threshold"]),
                "plus_alert": bool(plus_dec.get("alert")),
                "yerel_hit": bool(local_out.get("layers")),
                "error": None,
            })
        except Exception as exc:
            errors += 1
            items.append({"id": iid, "label": int(r["label"]), "verdict": "HATA", "error": f"{type(exc).__name__}: {exc}"})

    real_rows = [x for x in items if x["label"] == 0]
    fake_rows = [x for x in items if x["label"] == 1]
    tn_s = sum(1 for x in real_rows if x["verdict"] in {"Alarm yok", "İncelenmesi Önerilir"})
    tn_ex = sum(1 for x in real_rows if x["verdict"] == "Alarm yok")
    fp_s = sum(1 for x in real_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi"})
    tp_s = sum(1 for x in fake_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi"})
    tp_b = sum(1 for x in fake_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi", "İncelenmesi Önerilir"})
    fp_b = sum(1 for x in real_rows if x["verdict"] in {"Şüpheli", "Yapay Zekâ Üretimi", "İncelenmesi Önerilir"})
    tn_b = len(real_rows) - fp_b
    prec_s = tp_s / max(1, tp_s + fp_s)
    rec_s = tp_s / max(1, len(fake_rows))
    f1_s = 2 * prec_s * rec_s / max(1e-9, prec_s + rec_s)

    summary = {
        "n_total": len(items),
        "n_real": len(real_rows),
        "n_tampered": len(fake_rows),
        "errors": errors,
        "real_verdicts": dict(Counter(x["verdict"] for x in real_rows)),
        "tampered_verdicts": dict(Counter(x["verdict"] for x in fake_rows)),
        "clean_exact_alarm_yok_pct": round(tn_ex / max(1, len(real_rows)) * 100, 1),
        "clean_strict_fp_pct": round(fp_s / max(1, len(real_rows)) * 100, 1),
        "tampered_strict_recall_pct": round(rec_s * 100, 1),
        "tampered_broad_recall_pct": round(tp_b / max(1, len(fake_rows)) * 100, 1),
        "strict_precision_pct": round(prec_s * 100, 1),
        "strict_accuracy_pct": round((tp_s + tn_s) / max(1, len(items)) * 100, 1),
        "strict_f1_pct": round(f1_s * 100, 1),
        "broad_accuracy_pct": round((tp_b + tn_b) / max(1, len(items)) * 100, 1),
        "tampered_engine_hits": {
            "rf": sum(1 for x in fake_rows if x.get("rf_label") == 1),
            "ai": sum(1 for x in fake_rows if x.get("verdict") == "Yapay Zekâ Üretimi"),
            "jpeg_plus": sum(1 for x in fake_rows if x.get("plus_alert")),
            "yerel": sum(1 for x in fake_rows if x.get("yerel_hit")),
            "region_human": sum(1 for x in fake_rows if x.get("region_hit_human")),
        },
        "real_engine_hits": {
            "rf": sum(1 for x in real_rows if x.get("rf_label") == 1),
            "ai": sum(1 for x in real_rows if x.get("verdict") == "Yapay Zekâ Üretimi"),
            "jpeg_plus": sum(1 for x in real_rows if x.get("plus_alert")),
            "yerel": sum(1 for x in real_rows if x.get("yerel_hit")),
            "region_human": sum(1 for x in real_rows if x.get("region_hit_human")),
        },
    }
    print(
        f"  => [{tag}] CleanFP={summary['clean_strict_fp_pct']}% (ExactClean={summary['clean_exact_alarm_yok_pct']}%) | "
        f"RealPhotoshopRecall={summary['tampered_strict_recall_pct']}% (Broad={summary['tampered_broad_recall_pct']}%) | "
        f"Acc={summary['strict_accuracy_pct']}% Prec={summary['strict_precision_pct']}% F1={summary['strict_f1_pct']}%",
        flush=True,
    )
    return {"summary": summary, "items": items}


def main() -> None:
    t0 = time.time()
    records = pd.read_csv(EXAM_CSV).to_dict(orient="records")
    print(f"[IMD2020 Held-Out Exam] n={len(records)} real-world images (0 synthetic!)", flush=True)

    os.environ["IMAGETRACE_PYTHON"] = str(PYTHON_EXE)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    if str(FINAL_ROOT) not in sys.path:
        sys.path.insert(0, str(FINAL_ROOT))
    os.chdir(FINAL_ROOT)

    print("[Stage A] Extracting V3 features (workers=12) ...", flush=True)
    feats_by_id: dict[str, dict[str, float]] = {}
    tasks = [(r["id"], str(WS_ROOT / r["path"])) for r in records]
    with ProcessPoolExecutor(max_workers=12) as ex:
        for iid, fv in ex.map(_extract_feat_worker, tasks):
            feats_by_id[iid] = fv

    print("[Stage B] Running live motor/ JPEG Plus (workers=8) ...", flush=True)
    plus_by_id: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for done, (iid, dec) in enumerate(ex.map(_jpeg_plus_worker, tasks), start=1):
            plus_by_id[iid] = dec
            if done % 50 == 0:
                print(f"  JPEG Plus: {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    # Probe whether run_jpeg_plus returned fallback on everything (check signature safety)
    n_fb = sum(1 for d in plus_by_id.values() if d.get("fallback"))
    if n_fb == len(tasks):
        print("[WARN] motor.copy_move_bridge.run_jpeg_plus returned fallback for all; retrying via motor.analiz!", flush=True)
        # Fallback import inspection helper if API signature differs
        raise RuntimeError("JPEG Plus bridge failed on all images; inspect motor/copy_move_bridge.py signature!")

    local_cache: dict[str, dict[str, Any]] = {}
    print("[Stage C] Evaluating V4.0 backups vs V5.0 active models ...", flush=True)
    res_v40 = _score_models(
        "V4.0", records, feats_by_id, plus_by_id,
        WS_ROOT / "models" / "rf_model_v4_0_backup.joblib",
        WS_ROOT / "models" / "ai_expert_v40_backup.pt",
        WS_ROOT / "models" / "region_expert_v40_backup.pt",
        local_cache,
    )
    res_v50 = _score_models(
        "V5.0", records, feats_by_id, plus_by_id,
        FINAL_ROOT / "models" / "rf_model.joblib",
        FINAL_ROOT / "models" / "ai_expert.pt",
        FINAL_ROOT / "models" / "region_expert.pt",
        local_cache,
    )

    report = {
        "exam": "ThaneJoss/IMD2020 held-out 200 (100% REAL third-party Photoshop edits + camera originals)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "jpeg_plus_fallbacks": n_fb,
        "v40": res_v40,
        "v50": res_v50,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {REPORT_PATH} in {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
