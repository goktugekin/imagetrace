"""Independent external internet stress-test runner for ImageTrace.

Downloads brand-new CC0 photos from picsum.photos (strictly excluding every
photo ID recorded in ``reports/pilot_dataset_info.json``), builds a balanced
60-image external evaluation pack (20 clean, 15 splice, 15 copy_move, 10
resaved_clean), and evaluates any saved ``models/*.joblib`` bundle against the
locked ELA baseline threshold.

Use ``--reuse-existing`` to re-score an already-downloaded external pack with a
newer model for fair before/after comparison.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any
import urllib.request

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

from src.baseline_ip import BASELINE_FEATURE, POSITIVE_CLASS, predict_baseline
from src.train_rf import DEFAULT_MODEL_PATH, load_model_bundle, predict_with_bundle
from src.vision_bridge import extract_features

PILOT_INFO_PATH = Path("reports/pilot_dataset_info.json")
RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (960, 720),
    (800, 600),
    (1024, 683),
    (900, 600),
)
CLEAN_QUALITIES: tuple[int, ...] = (78, 84, 90, 95)
RESAVE_QUALITIES: tuple[int, ...] = (70, 75, 80, 85)
DONOR_QUALITIES: tuple[int, ...] = (55, 62, 68, 72, 98)


def _load_excluded_ids(info_path: Path = PILOT_INFO_PATH) -> set[int]:
    if not info_path.is_file():
        return set()
    data = json.loads(info_path.read_text(encoding="utf-8"))
    excluded = set(int(x) for x in data.get("source_picsum_ids", []))
    excluded.update(int(x) for x in data.get("donor_picsum_ids", []))
    return excluded


def _download_photo(photo_id: int, width: int = 1024, height: int = 768) -> tuple[int, np.ndarray] | None:
    url = f"https://picsum.photos/id/{photo_id}/{width}/{height}"
    req = urllib.request.Request(url, headers={"User-Agent": "ImageTrace-ExternalEval/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
    except Exception:
        return None
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        return None
    if img.shape[1] != width or img.shape[0] != height:
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return photo_id, img


def _encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"JPEG kodlama başarısız (Q={quality})")
    return buf.tobytes()


def _decode_jpeg(data: bytes) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("JPEG geri çözme başarısız.")
    return decoded


def _blend_patch(
    base: np.ndarray,
    patch: np.ndarray,
    mask: np.ndarray,
    y0: int,
    x0: int,
) -> np.ndarray:
    out = base.copy()
    ph, pw = patch.shape[:2]
    roi = out[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
    alpha = mask.astype(np.float32)[:, :, None]
    out[y0 : y0 + ph, x0 : x0 + pw] = np.clip(
        np.rint(roi * (1.0 - alpha) + patch.astype(np.float32) * alpha), 0, 255
    ).astype(np.uint8)
    return out


def _make_mask(ph: int, pw: int, oval: bool, soft_edge: bool) -> np.ndarray:
    if oval:
        mask = np.zeros((ph, pw), dtype=np.float32)
        cv2.ellipse(
            mask,
            (pw // 2, ph // 2),
            (max(4, int(pw * 0.46)), max(4, int(ph * 0.46))),
            0.0,
            0.0,
            360.0,
            1.0,
            -1,
        )
        if soft_edge:
            mask = cv2.GaussianBlur(mask, (9, 9), 2.5)
    else:
        mask = np.ones((ph, pw), dtype=np.float32)
        if soft_edge:
            mask[:3, :] = 0.0
            mask[-3:, :] = 0.0
            mask[:, :3] = 0.0
            mask[:, -3:] = 0.0
            mask = cv2.GaussianBlur(mask, (5, 5), 1.2)
    return np.clip(mask, 0.0, 1.0)


def _create_splice(base_img: np.ndarray, donor_img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    bh, bw = base_img.shape[:2]
    dh, dw = donor_img.shape[:2]
    ph = max(64, min(int(round(bh * float(rng.uniform(0.14, 0.24)))), dh - 20, bh - 40))
    pw = max(64, min(int(round(bw * float(rng.uniform(0.14, 0.24)))), dw - 20, bw - 40))
    dy0 = int(rng.integers(10, dh - ph - 10))
    dx0 = int(rng.integers(10, dw - pw - 10))
    patch = donor_img[dy0 : dy0 + ph, dx0 : dx0 + pw].copy()
    donor_q = int(DONOR_QUALITIES[int(rng.integers(0, len(DONOR_QUALITIES)))])
    patch = _decode_jpeg(_encode_jpeg(patch, donor_q))
    sigma = float(rng.uniform(2.0, 4.5))
    patch = np.clip(
        np.rint(patch.astype(np.float32) + rng.normal(0.0, sigma, size=patch.shape).astype(np.float32)),
        0,
        255,
    ).astype(np.uint8)
    my, mx = max(16, int(bh * 0.06)), max(16, int(bw * 0.06))
    ty0 = int(rng.integers(my, bh - ph - my))
    tx0 = int(rng.integers(mx, bw - pw - mx))
    oval = bool(rng.random() < 0.5)
    return _blend_patch(base_img, patch, _make_mask(ph, pw, oval=oval, soft_edge=oval), ty0, tx0)


def _create_copy_move(base_img: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    h, w = base_img.shape[:2]
    gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
    size = min(int(rng.integers(115, 176)), h - 64, w - 64)
    margin = 16
    best_pos, best_var = (margin, margin), -1.0
    for _ in range(6):
        sy = int(rng.integers(margin, h - size - margin))
        sx = int(rng.integers(margin, w - size - margin))
        var = float(np.var(gray[sy : sy + size, sx : sx + size]))
        if var > best_var:
            best_var, best_pos = var, (sy, sx)
    sy, sx = best_pos
    patch = base_img[sy : sy + size, sx : sx + size].copy()

    angle, scale = 0.0, 1.0
    if mode == "rotate":
        mag = float(rng.uniform(8.0, 14.0))
        angle = mag if bool(rng.random() < 0.5) else -mag
    elif mode == "scale":
        scale = float(rng.uniform(0.90, 0.94)) if bool(rng.random() < 0.5) else float(rng.uniform(1.06, 1.12))

    if mode != "shift":
        rot = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle, scale)
        patch = cv2.warpAffine(patch, rot, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        mask = np.ones((size, size), dtype=np.float32)
        mask[:4, :], mask[-4:, :], mask[:, :4], mask[:, -4:] = 0.0, 0.0, 0.0, 0.0
        mask = cv2.GaussianBlur(mask, (7, 7), 1.8)
    else:
        mask = _make_mask(size, size, oval=False, soft_edge=bool(rng.random() < 0.5))

    ty, tx = margin, margin
    best_dist = -1.0
    for _ in range(40):
        cy = int(rng.integers(margin, max(margin + 1, h - size - margin + 1)))
        cx = int(rng.integers(margin, max(margin + 1, w - size - margin + 1)))
        dist = math.hypot(cy - sy, cx - sx)
        if dist >= 65.0:
            ty, tx = cy, cx
            break
        if dist > best_dist:
            best_dist, ty, tx = dist, cy, cx
    return _blend_patch(base_img, patch, mask, ty, tx)


def build_external_pack(
    out_dir: Path,
    *,
    id_start: int,
    id_end: int,
    num_sources: int,
    num_donors: int,
    seed: int,
) -> dict[str, Any]:
    excluded = _load_excluded_ids()
    candidates = [pid for pid in range(id_start, id_end + 1) if pid not in excluded]
    needed = num_sources + num_donors
    print(f"Dış test için {needed} yeni CC0 fotoğraf indiriliyor (ID aralığı={id_start}..{id_end}, hariç={len(excluded)})...")

    downloaded: list[tuple[int, np.ndarray]] = []
    batch_size = 24
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            futures = [pool.submit(_download_photo, pid) for pid in batch]
            for fut in as_completed(futures):
                res = fut.result()
                if res is not None:
                    downloaded.append(res)
            print(f"  İndirilen geçerli dış fotoğraf: {len(downloaded)} / {needed}")
            if len(downloaded) >= needed:
                break

    downloaded.sort(key=lambda pair: pair[0])
    if len(downloaded) < needed:
        raise RuntimeError(f"Yeterli dış fotoğraf indirilemedi: gerekli={needed}, bulunan={len(downloaded)}")

    selected = downloaded[:needed]
    sources = selected[:num_sources]
    donors = selected[num_sources:needed]
    overlap = set(p for p, _ in selected) & excluded
    assert not overlap, f"Eğitim ID çakışması bulundu: {overlap}"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("clean", "splice", "copy_move", "resaved_clean"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []
    clean_bytes: dict[int, bytes] = {}
    resized: dict[int, np.ndarray] = {}
    qualities: dict[int, int] = {}

    for idx, (pid, raw_img) in enumerate(sources):
        gid = idx + 1
        w, h = RESOLUTIONS[idx % len(RESOLUTIONS)]
        q = CLEAN_QUALITIES[idx % len(CLEAN_QUALITIES)]
        img = cv2.resize(raw_img, (w, h), interpolation=cv2.INTER_AREA)
        resized[gid] = img
        qualities[gid] = q
        data = _encode_jpeg(img, q)
        clean_bytes[gid] = data
        rel = f"clean/ext_{gid:03d}_clean.jpg"
        (out_dir / rel).write_bytes(data)
        items.append({"rel_path": rel, "label": 0, "edit_type": "none", "group": f"ext_{gid:03d}", "split": "main", "picsum_id": pid})

    n_splice = round(num_sources * 0.75)
    for idx in range(n_splice):
        gid = idx + 1
        _, donor = donors[int(rng.integers(0, len(donors)))]
        img = _create_splice(resized[gid], donor, rng)
        rel = f"splice/ext_{gid:03d}_splice.jpg"
        (out_dir / rel).write_bytes(_encode_jpeg(img, qualities[gid]))
        items.append({"rel_path": rel, "label": 1, "edit_type": "splice", "group": f"ext_{gid:03d}", "split": "main"})

    n_cm = round(num_sources * 0.75)
    modes = (["shift"] * (n_cm // 2 + n_cm % 2)) + (["rotate"] * (n_cm // 4)) + (["scale"] * (n_cm - (n_cm // 2 + n_cm % 2) - (n_cm // 4)))
    rng.shuffle(modes)
    start_gid = num_sources - n_cm + 1
    for i, gid in enumerate(range(start_gid, num_sources + 1)):
        img = _create_copy_move(resized[gid], modes[i], rng)
        rel = f"copy_move/ext_{gid:03d}_copy_move.jpg"
        (out_dir / rel).write_bytes(_encode_jpeg(img, qualities[gid]))
        items.append({"rel_path": rel, "label": 1, "edit_type": "copy_move", "group": f"ext_{gid:03d}", "split": "main", "mode": modes[i]})

    n_rs = max(1, num_sources // 2)
    for idx in range(n_rs):
        gid = idx + 1
        rs_q = RESAVE_QUALITIES[idx % len(RESAVE_QUALITIES)]
        rel = f"resaved_clean/ext_{gid:03d}_resaved_clean.jpg"
        (out_dir / rel).write_bytes(_encode_jpeg(_decode_jpeg(clean_bytes[gid]), rs_q))
        items.append({"rel_path": rel, "label": 0, "edit_type": "resaved_clean", "group": f"ext_{gid:03d}", "split": "stress", "resave_q": rs_q})

    meta = {
        "seed": seed,
        "id_range": [id_start, id_end],
        "source_picsum_ids": [pid for pid, _ in sources],
        "donor_picsum_ids": [pid for pid, _ in donors],
        "overlap_with_training": 0,
        "counts": {
            "clean": num_sources,
            "splice": n_splice,
            "copy_move": n_cm,
            "resaved_clean": n_rs,
        },
        "total_images": len(items),
        "items": items,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Dış test paketi hazır: {out_dir} ({len(items)} görüntü, eğitim ID çakışması=0)")
    return meta


def _summarize_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    return {
        "n": int(len(y_true)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores, pos_label=POSITIVE_CLASS)),
    }


def evaluate_external_pack(out_dir: Path, model_path: Path, report_out: Path) -> dict[str, Any]:
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    bundle = load_model_bundle(model_path)
    rf_thresh = float(bundle.get("decision_threshold", 0.5))
    base_thresh = float(bundle["baseline_threshold"])

    main_y: list[int] = []
    main_et: list[str] = []
    main_rf_pred: list[int] = []
    main_rf_score: list[float] = []
    main_base_pred: list[int] = []
    main_base_score: list[float] = []

    stress_rf_pred: list[int] = []
    stress_base_pred: list[int] = []

    for idx, item in enumerate(meta["items"], start=1):
        feats = extract_features(out_dir / item["rel_path"])
        rf_lbl, rf_sc = predict_with_bundle(bundle, feats)
        base_sc = float(feats[BASELINE_FEATURE])
        base_lbl = int(predict_baseline([base_sc], base_thresh)[0])

        if item["split"] == "main":
            main_y.append(int(item["label"]))
            main_et.append(str(item["edit_type"]))
            main_rf_pred.append(rf_lbl)
            main_rf_score.append(rf_sc)
            main_base_pred.append(base_lbl)
            main_base_score.append(base_sc)
        else:
            stress_rf_pred.append(rf_lbl)
            stress_base_pred.append(base_lbl)

        if idx % 15 == 0:
            print(f"  Puanlanan dış görsel: {idx} / {len(meta['items'])}")

    y_arr = np.asarray(main_y, dtype=np.int64)
    et_arr = np.asarray(main_et)
    rf_p = np.asarray(main_rf_pred, dtype=np.int64)
    rf_s = np.asarray(main_rf_score, dtype=np.float64)
    b_p = np.asarray(main_base_pred, dtype=np.int64)
    b_s = np.asarray(main_base_score, dtype=np.float64)

    rf_metrics = _summarize_metrics(y_arr, rf_p, rf_s)
    base_metrics = _summarize_metrics(y_arr, b_p, b_s)

    def _breakdown(preds: np.ndarray) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for et in ("none", "splice", "copy_move"):
            m = et_arr == et
            total = int(m.sum())
            if et == "none":
                fp = int((preds[m] == 1).sum())
                out[et] = {"n": total, "fp": fp, "specificity": float((total - fp) / total) if total else 0.0}
            else:
                tp = int((preds[m] == 1).sum())
                out[et] = {"n": total, "fn": total - tp, "recall": float(tp / total) if total else 0.0}
        return out

    s_n = len(stress_rf_pred)
    rf_s_fp = int(sum(stress_rf_pred))
    b_s_fp = int(sum(stress_base_pred))

    report = {
        "external_dir": str(out_dir),
        "model_path": str(model_path),
        "model_manifest_sha256": bundle.get("manifest_sha256"),
        "model_train_row_count": bundle.get("train_row_count"),
        "rf_decision_threshold": rf_thresh,
        "baseline_threshold": base_thresh,
        "overlap_with_training": meta.get("overlap_with_training", 0),
        "counts": meta["counts"],
        "baseline": {
            "metrics": base_metrics,
            "breakdown": _breakdown(b_p),
            "resaved_clean": {"n": s_n, "fp": b_s_fp, "false_alarm_rate": float(b_s_fp / s_n), "specificity": float((s_n - b_s_fp) / s_n)},
        },
        "rf_v2": {
            "metrics": rf_metrics,
            "breakdown": _breakdown(rf_p),
            "resaved_clean": {"n": s_n, "fp": rf_s_fp, "false_alarm_rate": float(rf_s_fp / s_n), "specificity": float((s_n - rf_s_fp) / s_n)},
        },
    }

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nDış Stres Testi Sonucu -> {out_dir} (n_main={len(y_arr)}, n_stress={s_n}, RF eşik={rf_thresh:.2f})")
    print(f"  Baseline : Acc={base_metrics['accuracy']:.4f} Prec={base_metrics['precision']:.4f} Rec={base_metrics['recall']:.4f} F1={base_metrics['f1']:.4f} ROC-AUC={base_metrics['roc_auc']:.4f} PR-AUC={base_metrics['pr_auc']:.4f} | Stress FP={b_s_fp}/{s_n}")
    print(f"  RF V2    : Acc={rf_metrics['accuracy']:.4f} Prec={rf_metrics['precision']:.4f} Rec={rf_metrics['recall']:.4f} F1={rf_metrics['f1']:.4f} ROC-AUC={rf_metrics['roc_auc']:.4f} PR-AUC={rf_metrics['pr_auc']:.4f} | Stress FP={rf_s_fp}/{s_n}")
    print(f"  RF Kırılım: {report['rf_v2']['breakdown']}")
    print(f"  Rapor     : {report_out}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="ImageTrace bağımsız dış internet stres testi.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/external_eval_v1"))
    parser.add_argument("--id-start", type=int, default=300)
    parser.add_argument("--id-end", type=int, default=440)
    parser.add_argument("--num-sources", type=int, default=20)
    parser.add_argument("--num-donors", type=int, default=6)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report-out", type=Path, default=Path("reports/external_eval_v1.json"))
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()

    if not args.reuse_existing:
        build_external_pack(
            args.out_dir,
            id_start=args.id_start,
            id_end=args.id_end,
            num_sources=args.num_sources,
            num_donors=args.num_donors,
            seed=args.seed,
        )
    elif not (args.out_dir / "meta.json").is_file():
        raise FileNotFoundError(f"Mevcut dış set bulunamadı: {args.out_dir / 'meta.json'}")

    evaluate_external_pack(args.out_dir, args.model, args.report_out)


if __name__ == "__main__":
    main()
