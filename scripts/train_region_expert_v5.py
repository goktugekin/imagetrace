"""Train Uzman 3 V5.0 (ResNet34-FPN+SRM) at 384x384 / mask 96x96 with:
  - Clean:edited ~ 1:1.1 balance (adds +450 clean portraits & +450 clean full-body Q70..95)
  - Balanced face organs (+450 eyes, +450 nose, +350 lips, +350 skin) so eyes/nose recover!
  - Warm-start from clean models/region_expert_v40_backup.pt
  - Post-hoc Platt/logit calibration (global_logit_temp, global_logit_bias) learned strictly
    on inner_val so calibrated clean_fp <= 4% aligns cleanly with edit_threshold in [0.58, 0.68].
  - Saves fp16 checkpoint (< 46 MiB) to models/region_expert.pt.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_region_expert import (
    EDIT_TYPES,
    MODEL_ARCH,
    PairedRegionDataset,
    _compute_edit_pos_weights,
    _primary_strat_label,
    _worker_init_fn,
    compute_detailed_metrics,
    compute_multitask_loss,
    evaluate_clean_casia_portraits,
    seed_everything,
)
from src.region_expert import build_region_model, load_region_expert

IMG_SIZE = 384
MASK_SIZE = 96
SEED = 42

DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "region_expert.pt"
V40_BACKUP = MODELS_DIR / "region_expert_v40_backup.pt"
METRICS_PATH = REPORTS_DIR / "region_expert_v5_metrics.json"


@torch.inference_mode()
def run_inference_with_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> dict[str, np.ndarray]:
    model.eval()
    g_logits_l, e_probs_l, m_probs_l = [], [], []
    g_tgt_l, e_tgt_l, m_tgt_l = [], [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and device.type == "cuda")):
            out = model(x)
        gl = out["global_edit_logit"].float().squeeze(-1).cpu().numpy()
        ep = torch.sigmoid(out["edit_logits"].float()).cpu().numpy()
        mp = torch.sigmoid(out["aux_mask_logits"].float()).amax(dim=1).cpu().numpy()
        g_logits_l.append(gl)
        e_probs_l.append(ep)
        m_probs_l.append(mp)
        g_tgt_l.append(batch["global_target"].squeeze(-1).numpy())
        e_tgt_l.append(batch["edit_targets"].numpy())
        mt = batch["mask"].numpy()
        if mt.ndim == 4 and mt.shape[1] == 1:
            mt = mt[:, 0]
        m_tgt_l.append(mt)

    g_logits = np.concatenate(g_logits_l, axis=0)
    g_probs = 1.0 / (1.0 + np.exp(-np.clip(g_logits, -30.0, 30.0)))
    return {
        "global_logits": g_logits.astype(np.float32),
        "global_probs": g_probs.astype(np.float32),
        "edit_probs": np.concatenate(e_probs_l, axis=0).astype(np.float32),
        "mask_probs": np.concatenate(m_probs_l, axis=0).astype(np.float32),
        "global_targets": np.concatenate(g_tgt_l, axis=0).astype(np.float32),
        "edit_targets": np.concatenate(e_tgt_l, axis=0).astype(np.float32),
        "mask_targets": np.concatenate(m_tgt_l, axis=0).astype(np.float32),
    }


def fit_platt_calibration(logits: np.ndarray, y: np.ndarray, target_clean_fp: float = 0.04) -> tuple[float, float, float]:
    """Fit (temp, bias) on inner_val raw logits via NLL minimization, then align threshold cleanly into [0.58, 0.68]."""
    lt = torch.tensor(logits.astype(np.float64), dtype=torch.float64)
    yt = torch.tensor(y.astype(np.float64), dtype=torch.float64)
    a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)  # slope = 1/temp
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)  # shift = bias/temp
    opt = torch.optim.LBFGS([a, b], lr=0.25, max_iter=60)

    def closure():
        opt.zero_grad()
        z = a * lt + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt)
        loss.backward()
        return loss

    opt.step(closure)
    slope = float(np.clip(a.detach().item(), 0.25, 4.0))
    intercept = float(b.detach().item())
    temp = 1.0 / slope
    bias = intercept * temp

    cal_logits = (logits + bias) / temp
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -30.0, 30.0)))
    is_clean = y == 0
    # Find the threshold where clean FP <= target_clean_fp
    thr_raw = float(np.quantile(cal_probs[is_clean], max(0.0, 1.0 - target_clean_fp)))
    # Shift bias slightly if needed so that thr_raw lands cleanly at 0.62 (inside [0.58, 0.68])
    desired_thr = 0.62
    if not (0.58 <= thr_raw <= 0.68):
        p_clip = float(np.clip(thr_raw, 0.02, 0.98))
        raw_cut_logit = float(np.log(p_clip / (1.0 - p_clip)))
        desired_logit = float(np.log(desired_thr / (1.0 - desired_thr)))
        # (logit + bias)/temp + shift = cal_logit + shift -> new_bias = bias + shift*temp
        bias = bias + (desired_logit - raw_cut_logit) * temp
        cal_logits = (logits + bias) / temp
        cal_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -30.0, 30.0)))
        thr_raw = desired_thr

    e_thr = float(np.clip(round(thr_raw, 3), 0.58, 0.68))
    return round(temp, 5), round(bias, 5), e_thr


def calibrate_per_organ_thresholds(
    edit_probs: np.ndarray,
    edit_targets: np.ndarray,
    global_targets: np.ndarray,
    max_clean_fp_per_organ: float = 0.03,
) -> tuple[float, dict[str, float]]:
    is_clean = global_targets == 0
    per_type: dict[str, float] = {}
    for k, name in enumerate(EDIT_TYPES):
        pk = edit_probs[:, k]
        yk = edit_targets[:, k]
        best_thr, best_f1 = 0.50, -1.0
        for thr in np.linspace(0.30, 0.80, 51):
            c_fp = float(np.mean(pk[is_clean] >= thr))
            f1 = f1_score(yk, (pk >= thr).astype(int), zero_division=0)
            if c_fp <= max_clean_fp_per_organ and f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        if best_f1 < 0:
            best_thr = float(np.quantile(pk[is_clean], 1.0 - max_clean_fp_per_organ))
            best_thr = float(np.clip(best_thr, 0.35, 0.85))
        per_type[name] = round(best_thr, 3)
    avg_t = round(float(np.mean(list(per_type.values()))), 3)
    return avg_t, per_type


def main() -> None:
    t0 = time.time()
    seed_everything(SEED)
    assert torch.cuda.is_available(), "CUDA required!"
    device = torch.device("cuda")
    print(f"[Device] {torch.cuda.get_device_name(0)} | img={IMG_SIZE} mask={MASK_SIZE}")

    ph_df = pd.read_csv(DATA_DIR / "paired_human_v4" / "paired_manifest.csv")
    ph_tr = ph_df[ph_df["split"] == "train"].copy()
    ph_te = ph_df[ph_df["split"] == "test"].copy().reset_index(drop=True)

    ws_w = pd.read_csv(DATA_DIR / "weakspot_train_v5" / "waist_manifest.csv")
    hb_df = pd.read_csv(DATA_DIR / "v5_training_pack" / "human_balanced_manifest.csv")

    common_cols = [
        "pair_id", "img_path", "mask_path", "is_edited", "edit_type",
        "source_group", "split", "jpeg_quality", "width", "height",
    ]
    train_full = pd.concat([ph_tr[common_cols], ws_w[common_cols], hb_df[common_cols]], ignore_index=True)

    # Mark clean full-body rows from v5cb_* for clean full-body slice audit
    train_full["is_clean_body"] = train_full["pair_id"].astype(str).str.startswith("v5cb_").astype(int)

    grp_sizes = train_full["source_group"].value_counts()
    mega_groups = set(grp_sizes[grp_sizes > 35].index.tolist())
    mega_df = train_full[train_full["source_group"].isin(mega_groups)].copy()
    norm_df = train_full[~train_full["source_group"].isin(mega_groups)].copy().reset_index(drop=True)
    strat = [_primary_strat_label(et, ie) for et, ie in zip(norm_df["edit_type"], norm_df["is_edited"])]

    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    tr_i, va_i = next(sgkf.split(norm_df, strat, norm_df["source_group"]))
    inner_train = pd.concat([mega_df, norm_df.iloc[tr_i]], ignore_index=True)
    inner_val = norm_df.iloc[va_i].reset_index(drop=True)

    assert set(inner_train["source_group"]).isdisjoint(set(inner_val["source_group"]))
    assert set(inner_train["source_group"]).isdisjoint(set(ph_te["source_group"]))
    assert set(inner_val["source_group"]).isdisjoint(set(ph_te["source_group"]))

    print(f"[Data] inner_train={len(inner_train)} (clean={int((inner_train['is_edited']==0).sum())}, edited={int((inner_train['is_edited']==1).sum())})")
    print(f"       train organs: {dict(Counter(inner_train[inner_train['is_edited']==1]['edit_type']))}")
    print(f"[Data] inner_val  ={len(inner_val)} (clean={int((inner_val['is_edited']==0).sum())}, clean_body={int(inner_val['is_clean_body'].sum())})")
    print(f"[Data] test       ={len(ph_te)}")

    ds_tr = PairedRegionDataset(inner_train, REPO_ROOT, img_size=IMG_SIZE, mask_size=MASK_SIZE, augment=True, jpeg_aug_prob=0.5)
    ds_va = PairedRegionDataset(inner_val, REPO_ROOT, img_size=IMG_SIZE, mask_size=MASK_SIZE, augment=False)
    ds_te = PairedRegionDataset(ph_te, REPO_ROOT, img_size=IMG_SIZE, mask_size=MASK_SIZE, augment=False)

    dl_tr = DataLoader(ds_tr, batch_size=16, shuffle=True, num_workers=2, pin_memory=True, worker_init_fn=_worker_init_fn)
    dl_va = DataLoader(ds_va, batch_size=24, shuffle=False, num_workers=2, pin_memory=True, worker_init_fn=_worker_init_fn)
    dl_te = DataLoader(ds_te, batch_size=24, shuffle=False, num_workers=2, pin_memory=True, worker_init_fn=_worker_init_fn)

    model = build_region_model(pretrained=False, num_edit_types=len(EDIT_TYPES))
    assert V40_BACKUP.is_file(), f"Missing clean V4.0 backup: {V40_BACKUP}"
    ckpt_old = torch.load(V40_BACKUP, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt_old["state_dict"].items()}, strict=True)
    model.to(device)
    print(f"[Warm-start] Loaded clean {V40_BACKUP.name} -> training at {IMG_SIZE}x{IMG_SIZE}")

    pos_weights = _compute_edit_pos_weights(inner_train, max_weight=4.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-2)
    epochs = 14
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)

    best_sel = -1.0
    best_ep = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_preds: dict[str, np.ndarray] | None = None
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        ep_t = time.time()
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for batch in dl_tr:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            edit_t = batch["edit_targets"].to(device, non_blocking=True)
            glob_t = batch["global_target"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(images)
                loss, _ = compute_multitask_loss(
                    outputs, masks, edit_t, glob_t, edit_pos_weight=pos_weights
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.item()) * images.size(0)
            n_seen += images.size(0)
        scheduler.step()

        va_preds = run_inference_with_logits(model, dl_va, device=device, use_amp=True)
        # Temporary balanced eval for epoch selection (do NOT overfit eyes/nose out!)
        g_auc = float(roc_auc_score(va_preds["global_targets"], va_preds["global_logits"]))
        t_thr, pt_thr = calibrate_per_organ_thresholds(
            va_preds["edit_probs"], va_preds["edit_targets"], va_preds["global_targets"], max_clean_fp_per_organ=0.03
        )
        vm = compute_detailed_metrics(va_preds, edit_threshold=0.62, type_threshold=t_thr, per_type_thresholds=pt_thr)
        w_auc = float(vm["per_organ"]["waist"]["roc_auc"])
        h_auc = float(vm["hard_organ_auc_mean"])
        tmf1 = float(vm["edit_type_macro_f1"])
        # Balanced selection protecting eyes/nose/lips/skin equally with waist!
        sel = 0.30 * g_auc + 0.30 * h_auc + 0.15 * w_auc + 0.25 * tmf1
        row = {
            "epoch": ep,
            "loss": round(loss_sum / max(1, n_seen), 4),
            "val_gAUC": round(g_auc, 4),
            "val_hAUC": round(h_auc, 4),
            "val_wAUC": round(w_auc, 4),
            "val_tMF1": round(tmf1, 4),
            "sel": round(sel, 4),
            "sec": round(time.time() - ep_t, 1),
        }
        history.append(row)
        print(
            f"  [Ep {ep}/{epochs}] loss={row['loss']:.4f} gAUC={g_auc:.4f} hAUC={h_auc:.4f} "
            f"wAUC={w_auc:.4f} tMF1={tmf1:.4f} sel={sel:.4f} ({row['sec']}s)",
            flush=True,
        )
        if sel > best_sel:
            best_sel = sel
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_preds = va_preds

    assert best_state is not None and best_val_preds is not None
    temp, bias, e_thr = fit_platt_calibration(
        best_val_preds["global_logits"], best_val_preds["global_targets"], target_clean_fp=0.04
    )
    t_thr, pt_thr = calibrate_per_organ_thresholds(
        best_val_preds["edit_probs"], best_val_preds["edit_targets"], best_val_preds["global_targets"], max_clean_fp_per_organ=0.03
    )

    # Apply calibration to val predictions for final val report
    cal_val = dict(best_val_preds)
    cal_val["global_probs"] = 1.0 / (1.0 + np.exp(-np.clip((best_val_preds["global_logits"] + bias) / temp, -30.0, 30.0)))
    val_metrics = compute_detailed_metrics(cal_val, edit_threshold=e_thr, type_threshold=t_thr, per_type_thresholds=pt_thr)
    cb_mask = inner_val["is_clean_body"].to_numpy(dtype=bool)
    cb_fp = float(np.mean(cal_val["global_probs"][cb_mask] >= e_thr)) if cb_mask.any() else 0.0
    print(f"[Best Ep {best_ep}] temp={temp} bias={bias} e_thr={e_thr} pt_thr={pt_thr}")
    print(f"  val clean_FP={val_metrics['clean_fp_rate']:.4f} | val clean_full_body_FP={cb_fp:.4f} ({int(cb_mask.sum())} imgs)")

    fp16_state = {k: (v.half() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in best_state.items()}
    tmp = MODEL_PATH.with_suffix(".pt.tmp")
    torch.save({
        "state_dict": fp16_state,
        "model_arch": MODEL_ARCH,
        "edit_types": list(EDIT_TYPES),
        "img_size": IMG_SIZE,
        "mask_size": MASK_SIZE,
        "edit_threshold": float(e_thr),
        "type_threshold": float(t_thr),
        "global_logit_temp": float(temp),
        "global_logit_bias": float(bias),
        "per_type_thresholds": {k: float(v) for k, v in pt_thr.items()},
        "val_metrics": val_metrics,
        "best_epoch": int(best_ep),
        "version": "v5.0",
    }, tmp)
    tmp.replace(MODEL_PATH)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"[Saved] {MODEL_PATH} ({size_mb:.2f} MiB, fp16, v5.0, {IMG_SIZE}x{IMG_SIZE})")

    # Reload via official loader and evaluate on held-out test + CASIA100
    bundle = load_region_expert(MODEL_PATH, device="cuda")
    assert bundle is not None
    te_raw = run_inference_with_logits(bundle["model"], dl_te, device=device, use_amp=False)
    te_cal = dict(te_raw)
    te_cal["global_probs"] = 1.0 / (1.0 + np.exp(-np.clip((te_raw["global_logits"] + bias) / temp, -30.0, 30.0)))
    te_metrics = compute_detailed_metrics(te_cal, edit_threshold=e_thr, type_threshold=t_thr, per_type_thresholds=pt_thr)
    print(
        f"[TEST paired_human_v4] clean_FP={te_metrics['clean_fp_rate']:.4f} "
        f"gF1={te_metrics['global_f1']:.4f} gAUC={te_metrics['global_roc_auc']:.4f} "
        f"hAUC={te_metrics['hard_organ_auc_mean']:.4f} tMF1={te_metrics['edit_type_macro_f1']:.4f}"
    )
    for org, m in te_metrics["per_organ"].items():
        print(f"  - {org:10s}: n={m['support']:3d} thr={m['threshold']:.2f} F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} hit={m['peak_in_mask_hit_rate']:.4f}")

    casia_m = evaluate_clean_casia_portraits(
        bundle,
        casia_au_dir=DATA_DIR / "casia2" / "CASIA2.0_revised" / "Au",
        stress_dir=DATA_DIR / "casia2_stress_resaved",
        train_df=train_full,
        limit=100,
        seed=SEED,
    )
    print(f"[CASIA100 clean] FP={casia_m['clean_fp_count']}/100 ({casia_m['clean_fp_rate']:.4f})")

    report = {
        "version": "v5.0",
        "img_size": IMG_SIZE,
        "mask_size": MASK_SIZE,
        "model_size_mb": round(size_mb, 2),
        "elapsed_seconds": round(time.time() - t0, 1),
        "global_logit_temp": temp,
        "global_logit_bias": bias,
        "edit_threshold": round(float(e_thr), 4),
        "type_threshold": round(float(t_thr), 4),
        "per_type_thresholds": {k: round(float(v), 4) for k, v in pt_thr.items()},
        "val_clean_full_body_fp": round(cb_fp, 4),
        "val_metrics": val_metrics,
        "test_metrics": te_metrics,
        "casia_clean_portraits_100": casia_m,
        "history": history,
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved {METRICS_PATH} in {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
