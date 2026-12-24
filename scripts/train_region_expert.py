"""Train and evaluate Uzman 3 (human face/body region edit & mask localizer).

Uses ONLY data/paired_human_v4/paired_manifest.csv:
    - split == "train" -> deterministic group-safe ~85% inner_train / ~15% inner_val
      (grouped strictly by source_group, pinning mega-groups >10 rows like
      casia:ani_00001 into inner_train; NEVER tunes on test!)
    - split == "test"  -> final held-out unseen-person evaluation
    - plus 100 clean CASIA2 Au_cha_*.jpg portraits (excluding stress_resaved and train stems)
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.region_expert import (  # noqa: E402
    DEFAULT_IMG_SIZE,
    DEFAULT_MASK_SIZE,
    EDIT_TYPES,
    MODEL_ARCH,
    build_region_model,
    load_region_expert,
    predict_region_expert,
    preprocess_rgb_for_region,
)

EDIT_TYPE_TO_IDX = {name: i for i, name in enumerate(EDIT_TYPES)}
HARD_ORGANS: tuple[str, ...] = ("eyes", "nose", "lips", "skin", "waist")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_path(raw: str, manifest_dir: Path) -> Path:
    p = Path(raw)
    if p.is_file():
        return p
    cand1 = REPO_ROOT / p
    if cand1.is_file():
        return cand1
    cand2 = manifest_dir / p
    if cand2.is_file():
        return cand2
    return cand1


def _parse_edit_targets(edit_type_raw: Any, is_edited: int) -> np.ndarray:
    target = np.zeros(len(EDIT_TYPES), dtype=np.float32)
    if int(is_edited) == 0:
        return target
    if edit_type_raw is None or (isinstance(edit_type_raw, float) and math.isnan(edit_type_raw)):
        return target
    s = str(edit_type_raw).strip().lower()
    if not s or s == "nan" or s == "none":
        return target
    for token in re.split(r"[,;|+]+", s):
        t = token.strip()
        if t in EDIT_TYPE_TO_IDX:
            target[EDIT_TYPE_TO_IDX[t]] = 1.0
    return target


def _primary_strat_label(edit_type_raw: Any, is_edited: int) -> str:
    if int(is_edited) == 0:
        return "clean"
    s = str(edit_type_raw or "").strip().lower()
    if not s or s == "nan":
        return "edited_other"
    first = re.split(r"[,;|+]+", s)[0].strip()
    return first if first in EDIT_TYPE_TO_IDX else "edited_other"


def _load_rgb_u8(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _load_mask_f32(path: Path | None, mask_size: int = DEFAULT_MASK_SIZE) -> np.ndarray:
    if path is None or not path.is_file():
        return np.zeros((mask_size, mask_size), dtype=np.float32)
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    if arr.shape != (mask_size, mask_size):
        arr = cv2.resize(arr, (mask_size, mask_size), interpolation=cv2.INTER_NEAREST)
    return (arr >= 0.5).astype(np.float32)


def _random_jpeg_roundtrip(rgb_u8: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return np.asarray(decoded.convert("RGB"), dtype=np.uint8)


def _worker_init_fn(worker_id: int) -> None:
    cv2.setNumThreads(1)
    seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(seed)
    np.random.seed(seed)


class PairedRegionDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        manifest_dir: Path,
        img_size: int = DEFAULT_IMG_SIZE,
        mask_size: int = DEFAULT_MASK_SIZE,
        augment: bool = False,
        jpeg_aug_prob: float = 0.55,
    ) -> None:
        self.img_size = int(img_size)
        self.mask_size = int(mask_size)
        self.augment = bool(augment)
        self.jpeg_aug_prob = float(jpeg_aug_prob)
        self.records: list[dict[str, Any]] = []

        for row in df.itertuples(index=False):
            img_path = _resolve_path(str(row.img_path), manifest_dir)
            raw_mask = getattr(row, "mask_path", "")
            mask_path: Path | None = None
            if raw_mask is not None and not (isinstance(raw_mask, float) and math.isnan(raw_mask)):
                raw_mask_str = str(raw_mask).strip()
                if raw_mask_str and raw_mask_str.lower() != "nan":
                    mask_path = _resolve_path(raw_mask_str, manifest_dir)
            is_edited = int(row.is_edited)
            edit_targets = _parse_edit_targets(getattr(row, "edit_type", ""), is_edited)
            self.records.append(
                {
                    "pair_id": str(getattr(row, "pair_id", img_path.stem)),
                    "img_path": img_path,
                    "mask_path": mask_path,
                    "is_edited": float(is_edited),
                    "edit_targets": edit_targets,
                    "source_group": str(getattr(row, "source_group", "")),
                    "edit_type_raw": str(getattr(row, "edit_type", "") or "").strip().lower(),
                }
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        rgb = _load_rgb_u8(rec["img_path"])
        if rec["is_edited"] == 0.0:
            mask = np.zeros((self.mask_size, self.mask_size), dtype=np.float32)
        else:
            mask = _load_mask_f32(rec["mask_path"], mask_size=self.mask_size)

        if self.augment:
            if random.random() < self.jpeg_aug_prob:
                q = random.randint(74, 96)
                rgb = _random_jpeg_roundtrip(rgb, quality=q)
            if random.random() < 0.50:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                mask = np.ascontiguousarray(mask[:, ::-1])

        chw = preprocess_rgb_for_region(rgb, img_size=self.img_size)
        return {
            "image": torch.from_numpy(chw),
            "mask": torch.from_numpy(mask).unsqueeze(0),  # (1, 64, 64)
            "edit_targets": torch.from_numpy(rec["edit_targets"].copy()),
            "global_target": torch.tensor([rec["is_edited"]], dtype=torch.float32),
            "idx": idx,
        }


def _sample_balanced_bce_and_dice(
    logits_f32: torch.Tensor,
    targets_f32: torch.Tensor,
    max_pos_weight: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sample-wise sqrt-balanced BCE + soft Dice so tiny eye/lip masks match large background masks."""
    # logits_f32, targets_f32: (B, C, H, W)
    pos_count = targets_f32.sum(dim=(-2, -1), keepdim=True)
    total_px = float(targets_f32.shape[-2] * targets_f32.shape[-1])
    neg_count = (total_px - pos_count).clamp(min=1.0)
    # Sqrt balancing gives ~12x boost for 25px eye/lip masks vs 1x for 2900px background masks.
    has_pos = (pos_count > 0.5).float()
    pw = torch.sqrt(neg_count / pos_count.clamp(min=1.0)).clamp(min=1.0, max=max_pos_weight)
    pixel_w = 1.0 + has_pos * targets_f32 * (pw - 1.0)

    bce_map = F.binary_cross_entropy_with_logits(logits_f32, targets_f32, reduction="none")
    bce_per = (bce_map * pixel_w).mean(dim=(-2, -1)) / pixel_w.mean(dim=(-2, -1)).clamp(min=1e-6)
    mask_bce = bce_per.mean()

    probs = torch.sigmoid(logits_f32)
    inter = (probs * targets_f32).sum(dim=(-2, -1))
    denom = probs.sum(dim=(-2, -1)) + targets_f32.sum(dim=(-2, -1)) + 1.0
    dice_loss = (1.0 - (2.0 * inter + 1.0) / denom)
    # Upweight positive channels slightly (2.0x) vs empty negative channels (0.5x) inside Dice
    ch_w = torch.where(pos_count.squeeze(-1).squeeze(-1) > 0.5, 2.0, 0.35)
    mask_dice = (dice_loss * ch_w).sum() / ch_w.sum().clamp(min=1e-6)
    return mask_bce, mask_dice


def compute_multitask_loss(
    outputs: dict[str, torch.Tensor],
    mask_target: torch.Tensor,
    edit_targets: torch.Tensor,
    global_target: torch.Tensor,
    edit_pos_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute balanced mask_bce + 0.7 * mask_dice + 0.8 * edit_type_bce + 1.0 * global_bce."""
    mask_logits = outputs["mask_logits"].float()
    edit_logits = outputs["edit_logits"].float()
    global_logit = outputs["global_edit_logit"].float()

    mask_t = mask_target.float()
    edit_t = edit_targets.float()
    glob_t = global_target.float()

    # Unified mask loss (B, 1, 64, 64)
    u_bce, u_dice = _sample_balanced_bce_and_dice(mask_logits, mask_t, max_pos_weight=10.0)

    # Per-organ auxiliary mask loss (B, 6, 64, 64): stops background from drowning small organs!
    if "aux_mask_logits" in outputs:
        aux_logits = outputs["aux_mask_logits"].float()
        aux_targets = mask_t * edit_t[:, :, None, None]  # only the edited organ channel carries the mask
        a_bce, a_dice = _sample_balanced_bce_and_dice(aux_logits, aux_targets, max_pos_weight=10.0)
        mask_bce = 0.45 * u_bce + 0.55 * a_bce
        mask_dice = 0.35 * u_dice + 0.65 * a_dice
    else:
        mask_bce = u_bce
        mask_dice = u_dice

    edit_type_bce = F.binary_cross_entropy_with_logits(
        edit_logits,
        edit_t,
        pos_weight=edit_pos_weight.to(device=edit_logits.device, dtype=torch.float32) if edit_pos_weight is not None else None,
    )
    global_bce = F.binary_cross_entropy_with_logits(global_logit, glob_t)

    total = mask_bce + 0.7 * mask_dice + 0.8 * edit_type_bce + 1.0 * global_bce
    parts = {
        "total": float(total.detach().item()),
        "mask_bce": float(mask_bce.detach().item()),
        "mask_dice": float(mask_dice.detach().item()),
        "edit_type_bce": float(edit_type_bce.detach().item()),
        "global_bce": float(global_bce.detach().item()),
    }
    return total, parts


def _compute_edit_pos_weights(train_df: pd.DataFrame, max_weight: float = 4.0) -> torch.Tensor:
    targets = np.stack(
        [_parse_edit_targets(et, ie) for et, ie in zip(train_df["edit_type"].tolist(), train_df["is_edited"].tolist())],
        axis=0,
    )
    n = float(len(targets))
    pos = np.maximum(targets.sum(axis=0), 1.0)
    neg = np.maximum(n - pos, 1.0)
    # Sqrt of neg/pos puts ~7% organs around 3.6x and ~13% organs around 2.6x.
    w = np.clip(np.sqrt(neg / pos), 1.0, max_weight).astype(np.float32)
    return torch.from_numpy(w)


def _make_group_safe_val_split(
    train_df: pd.DataFrame,
    seed: int = 42,
    val_frac: float = 0.15,
    mega_group_threshold: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a deterministic ~15% source_group-disjoint validation split from train_df.

    Mega-groups (e.g., casia:ani_00001) are pinned into inner_train so inner_val stays
    diverse across many unique identities rather than dominated by one cluster.
    """
    sg_counts = train_df["source_group"].astype(str).value_counts()
    mega_groups = set(sg_counts[sg_counts > mega_group_threshold].index.tolist())

    is_mega = train_df["source_group"].astype(str).isin(mega_groups)
    pinned_df = train_df[is_mega].reset_index(drop=True)
    pool_df = train_df[~is_mega].reset_index(drop=True)

    n_splits = max(2, int(round(1.0 / val_frac)))
    labels = [
        _primary_strat_label(et, ie)
        for et, ie in zip(pool_df["edit_type"].tolist(), pool_df["is_edited"].tolist())
    ]
    groups = pool_df["source_group"].astype(str).tolist()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgkf.split(pool_df, labels, groups))
    inner_train = pd.concat([pinned_df, pool_df.iloc[tr_idx]], ignore_index=True)
    inner_val = pool_df.iloc[va_idx].reset_index(drop=True)
    if mega_groups:
        print(f"[Split] Pinned mega-groups into inner_train: {sorted(mega_groups)} ({len(pinned_df)} rows)")
    return inner_train, inner_val


@torch.inference_mode()
def run_inference_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict[str, np.ndarray]:
    model.eval()
    g_probs: list[np.ndarray] = []
    g_targets: list[np.ndarray] = []
    e_probs: list[np.ndarray] = []
    e_targets: list[np.ndarray] = []
    m_probs: list[np.ndarray] = []
    m_targets: list[np.ndarray] = []
    a_probs: list[np.ndarray] = []

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(imgs)
        g_probs.append(torch.sigmoid(out["global_edit_logit"].float()).squeeze(1).cpu().numpy())
        g_targets.append(batch["global_target"].squeeze(1).numpy())
        e_probs.append(torch.sigmoid(out["edit_logits"].float()).cpu().numpy())
        e_targets.append(batch["edit_targets"].numpy())
        m_probs.append(torch.sigmoid(out["mask_logits"].float()).squeeze(1).cpu().numpy())
        m_targets.append(batch["mask"].squeeze(1).numpy())
        if "aux_mask_logits" in out:
            a_probs.append(torch.sigmoid(out["aux_mask_logits"].float()).cpu().numpy())

    res = {
        "global_probs": np.concatenate(g_probs, axis=0),
        "global_targets": np.concatenate(g_targets, axis=0),
        "edit_probs": np.concatenate(e_probs, axis=0),
        "edit_targets": np.concatenate(e_targets, axis=0),
        "raw_mask_probs": np.concatenate(m_probs, axis=0),
        "mask_targets": np.concatenate(m_targets, axis=0),
    }
    if a_probs:
        aux_arr = np.concatenate(a_probs, axis=0)
        res["aux_mask_probs"] = aux_arr
        # Match predict_region_expert(): P(pixel edited) = max_k P(edit_k) * P(mask_k | edit_k)
        res["mask_probs"] = (aux_arr * res["edit_probs"][:, :, None, None]).max(axis=1)
    else:
        res["mask_probs"] = res["raw_mask_probs"]
    return res


def calibrate_edit_threshold(
    global_probs: np.ndarray,
    global_targets: np.ndarray,
    max_clean_fp: float = 0.07,
) -> float:
    """Choose threshold maximizing edit F1 subject to clean portrait FP <= max_clean_fp."""
    y_true = (global_targets >= 0.5).astype(int)
    clean_mask = y_true == 0
    best_thr = 0.50
    best_f1 = -1.0
    best_fp = 1.0

    candidates = np.round(np.arange(0.05, 0.96, 0.01), 2)
    found_feasible = False
    for thr in candidates:
        preds = (global_probs >= thr).astype(int)
        fp_rate = float(preds[clean_mask].mean()) if clean_mask.any() else 0.0
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if fp_rate <= max_clean_fp:
            found_feasible = True
            if (f1 > best_f1) or (math.isclose(f1, best_f1, abs_tol=1e-9) and fp_rate < best_fp):
                best_f1 = f1
                best_fp = fp_rate
                best_thr = float(thr)

    if not found_feasible:
        min_fp = 2.0
        for thr in candidates:
            preds = (global_probs >= thr).astype(int)
            fp_rate = float(preds[clean_mask].mean()) if clean_mask.any() else 0.0
            f1 = float(f1_score(y_true, preds, zero_division=0))
            if (fp_rate < min_fp - 1e-9) or (math.isclose(fp_rate, min_fp, abs_tol=1e-9) and f1 > best_f1):
                min_fp = fp_rate
                best_f1 = f1
                best_thr = float(thr)

    return float(best_thr)


def calibrate_type_threshold(
    edit_probs: np.ndarray,
    edit_targets: np.ndarray,
    global_targets: np.ndarray,
    max_clean_any_fp: float = 0.08,
) -> tuple[float, dict[str, float]]:
    """Calibrate both a global type_threshold and per-organ thresholds on internal val."""
    y_true = (edit_targets >= 0.5).astype(int)
    clean_mask = global_targets < 0.5

    best_thr = 0.45
    best_score = -1.0
    for thr in np.round(np.arange(0.20, 0.86, 0.02), 2):
        preds = (edit_probs >= thr).astype(int)
        clean_any_fp = float(preds[clean_mask].any(axis=1).mean()) if clean_mask.any() else 0.0
        f1s = [
            float(f1_score(y_true[:, k], preds[:, k], zero_division=0))
            for k in range(y_true.shape[1])
            if y_true[:, k].sum() > 0
        ]
        macro_f1 = float(np.mean(f1s)) if f1s else 0.0
        if clean_any_fp <= max_clean_any_fp and macro_f1 > best_score:
            best_score = macro_f1
            best_thr = float(thr)

    if best_score < 0.0:
        for thr in np.round(np.arange(0.25, 0.90, 0.02), 2):
            preds = (edit_probs >= thr).astype(int)
            f1s = [
                float(f1_score(y_true[:, k], preds[:, k], zero_division=0))
                for k in range(y_true.shape[1])
                if y_true[:, k].sum() > 0
            ]
            macro_f1 = float(np.mean(f1s)) if f1s else 0.0
            if macro_f1 > best_score:
                best_score = macro_f1
                best_thr = float(thr)

    # Per-organ thresholds with strict clean FP budget <= 0.025 per organ
    # so combined clean false alarm rate stays tight (~6-8%).
    per_type: dict[str, float] = {}
    max_org_clean_fp = 0.025
    for k, name in enumerate(EDIT_TYPES):
        yk = y_true[:, k]
        sk = edit_probs[:, k]
        best_k_thr = best_thr
        best_k_f1 = -1.0
        best_k_fp = 1.0
        found = False
        for thr in np.round(np.arange(0.25, 0.93, 0.02), 2):
            pk = (sk >= thr).astype(int)
            fp_k = float(pk[clean_mask].mean()) if clean_mask.any() else 0.0
            f1_k = float(f1_score(yk, pk, zero_division=0))
            if fp_k <= max_org_clean_fp:
                found = True
                if (f1_k > best_k_f1) or (math.isclose(f1_k, best_k_f1, abs_tol=1e-9) and fp_k < best_k_fp):
                    best_k_f1 = f1_k
                    best_k_fp = fp_k
                    best_k_thr = float(thr)
        per_type[name] = float(best_k_thr if found else best_thr)

    return float(best_thr), per_type


def _dilate_binary_mask(mask_bool: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    k = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.dilate(mask_bool.astype(np.uint8), k, iterations=1) > 0


def compute_detailed_metrics(
    preds: dict[str, np.ndarray],
    edit_threshold: float,
    type_threshold: float,
    per_type_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    g_prob = preds["global_probs"]
    g_true = (preds["global_targets"] >= 0.5).astype(int)
    g_pred = (g_prob >= edit_threshold).astype(int)

    e_prob = preds["edit_probs"]
    e_true = (preds["edit_targets"] >= 0.5).astype(int)
    thr_vec = np.array(
        [float((per_type_thresholds or {}).get(name, type_threshold)) for name in EDIT_TYPES],
        dtype=np.float32,
    )
    e_pred = (e_prob >= thr_vec[None, :]).astype(int)

    m_prob = preds["mask_probs"]
    m_true = preds["mask_targets"] >= 0.5
    m_pred = m_prob >= 0.5

    clean_mask = g_true == 0
    edit_mask = g_true == 1

    global_roc_auc = float(roc_auc_score(g_true, g_prob)) if len(np.unique(g_true)) > 1 else 0.0
    global_pr_auc = float(average_precision_score(g_true, g_prob)) if len(np.unique(g_true)) > 1 else 0.0
    global_f1 = float(f1_score(g_true, g_pred, zero_division=0))
    global_prec = float(precision_score(g_true, g_pred, zero_division=0))
    global_rec = float(recall_score(g_true, g_pred, zero_division=0))
    clean_fp_rate = float(g_pred[clean_mask].mean()) if clean_mask.any() else 0.0
    clean_mask_max = m_prob[clean_mask].reshape(int(clean_mask.sum()), -1).max(axis=1) if clean_mask.any() else np.array([])

    per_organ: dict[str, dict[str, Any]] = {}
    organ_f1s: list[float] = []
    hard_aucs: list[float] = []
    hard_ious: list[float] = []
    pos_ious: list[float] = []
    peak_hits: list[float] = []
    peak_hits_d1: list[float] = []

    for i in np.where(edit_mask)[0]:
        gt = m_true[i]
        if not gt.any():
            continue
        pr = m_pred[i]
        inter = float(np.logical_and(gt, pr).sum())
        union = float(np.logical_or(gt, pr).sum())
        pos_ious.append(inter / union if union > 0 else 0.0)

        peak_flat = int(np.argmax(m_prob[i]))
        py, px = divmod(peak_flat, m_prob[i].shape[1])
        peak_hits.append(1.0 if gt[py, px] else 0.0)
        gt_d = _dilate_binary_mask(gt, kernel_size=3)
        peak_hits_d1.append(1.0 if gt_d[py, px] else 0.0)

    for k, name in enumerate(EDIT_TYPES):
        yk = e_true[:, k]
        pk = e_pred[:, k]
        sk = e_prob[:, k]
        support = int(yk.sum())
        f1_k = float(f1_score(yk, pk, zero_division=0))
        prec_k = float(precision_score(yk, pk, zero_division=0))
        rec_k = float(recall_score(yk, pk, zero_division=0))
        auc_k = float(roc_auc_score(yk, sk)) if len(np.unique(yk)) > 1 else 0.0
        if support > 0:
            organ_f1s.append(f1_k)
            if name in HARD_ORGANS:
                hard_aucs.append(auc_k)

        org_ious: list[float] = []
        org_hits: list[float] = []
        for i in np.where(yk == 1)[0]:
            gt = m_true[i]
            if not gt.any():
                continue
            pr = m_pred[i]
            inter = float(np.logical_and(gt, pr).sum())
            union = float(np.logical_or(gt, pr).sum())
            org_ious.append(inter / union if union > 0 else 0.0)
            py, px = divmod(int(np.argmax(m_prob[i])), m_prob[i].shape[1])
            org_hits.append(1.0 if gt[py, px] else 0.0)

        org_iou_mean = float(np.mean(org_ious)) if org_ious else 0.0
        if support > 0 and name in HARD_ORGANS:
            hard_ious.append(org_iou_mean)

        per_organ[name] = {
            "support": support,
            "threshold": round(float(thr_vec[k]), 4),
            "f1": round(f1_k, 4),
            "precision": round(prec_k, 4),
            "recall": round(rec_k, 4),
            "roc_auc": round(auc_k, 4),
            "mask_iou": round(org_iou_mean, 4),
            "peak_in_mask_hit_rate": round(float(np.mean(org_hits)), 4) if org_hits else 0.0,
        }

    return {
        "n_samples": int(len(g_true)),
        "n_clean": int(clean_mask.sum()),
        "n_edited": int(edit_mask.sum()),
        "edit_threshold": round(float(edit_threshold), 4),
        "type_threshold": round(float(type_threshold), 4),
        "clean_fp_rate": round(clean_fp_rate, 4),
        "global_f1": round(global_f1, 4),
        "global_precision": round(global_prec, 4),
        "global_recall": round(global_rec, 4),
        "global_roc_auc": round(global_roc_auc, 4),
        "global_pr_auc": round(global_pr_auc, 4),
        "edit_type_macro_f1": round(float(np.mean(organ_f1s)), 4) if organ_f1s else 0.0,
        "hard_organ_auc_mean": round(float(np.mean(hard_aucs)), 4) if hard_aucs else 0.0,
        "hard_organ_iou_mean": round(float(np.mean(hard_ious)), 4) if hard_ious else 0.0,
        "mask_iou_mean": round(float(np.mean(pos_ious)), 4) if pos_ious else 0.0,
        "peak_in_mask_hit_rate": round(float(np.mean(peak_hits)), 4) if peak_hits else 0.0,
        "peak_in_dilated_mask_hit_rate": round(float(np.mean(peak_hits_d1)), 4) if peak_hits_d1 else 0.0,
        "clean_mask_max_mean": round(float(clean_mask_max.mean()), 4) if clean_mask_max.size else 0.0,
        "clean_mask_over_045_rate": round(float((clean_mask_max >= 0.45).mean()), 4) if clean_mask_max.size else 0.0,
        "clean_any_type_fp_rate": round(float(e_pred[clean_mask].any(axis=1).mean()), 4) if clean_mask.any() else 0.0,
        "per_organ": per_organ,
    }


def _collect_excluded_stems(stress_dir: Path, train_df: pd.DataFrame) -> tuple[set[str], set[str]]:
    stress_stems: set[str] = set()
    if stress_dir.is_dir():
        for p in stress_dir.iterdir():
            m = re.search(r"(Au_cha_\d+)", p.name)
            if m:
                stress_stems.add(m.group(1))
    train_stems: set[str] = set()
    for col in ("source_group", "img_path", "pair_id"):
        if col not in train_df.columns:
            continue
        for val in train_df[col].astype(str):
            m = re.search(r"(Au_cha_\d+)", val)
            if m:
                train_stems.add(m.group(1))
            m2 = re.search(r"casia:cha_(\d+)", val)
            if m2:
                train_stems.add(f"Au_cha_{m2.group(1)}")
    return stress_stems, train_stems


def evaluate_clean_casia_portraits(
    model_bundle: dict[str, Any],
    casia_au_dir: Path,
    stress_dir: Path,
    train_df: pd.DataFrame,
    limit: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate false positive rate on clean CASIA2 Au_cha_*.jpg portraits (excluding stress_resaved and train)."""
    all_paths = sorted(casia_au_dir.glob("Au_cha_*.jpg"))
    stress_stems, train_stems = _collect_excluded_stems(stress_dir, train_df)

    unseen_candidates = [
        p for p in all_paths
        if p.stem not in stress_stems and p.stem not in train_stems
    ]
    strictly_unseen_only = True
    pool = unseen_candidates
    if len(pool) < limit:
        strictly_unseen_only = False
        non_stress = [p for p in all_paths if p.stem not in stress_stems]
        remaining = [p for p in non_stress if p not in set(unseen_candidates)]
        rng = random.Random(seed)
        rng.shuffle(remaining)
        pool = unseen_candidates + remaining
    else:
        rng = random.Random(seed)
        pool = list(pool)
        rng.shuffle(pool)

    selected = sorted(pool[:limit])
    edit_thr = float(model_bundle["edit_threshold"])
    type_thr = float(model_bundle["type_threshold"])
    per_type_thr = model_bundle.get("per_type_thresholds") or {}

    edit_probs: list[float] = []
    mask_maxes: list[float] = []
    any_type_flags: list[int] = []
    per_type_fp = {name: 0 for name in EDIT_TYPES}

    for p in selected:
        raw = np.fromfile(str(p), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        res = predict_region_expert(bgr, model_bundle)
        if not res["available"]:
            continue
        edit_probs.append(float(res["edit_prob"]))
        mask_maxes.append(float(res["mask_map"].max()) if res["mask_map"].size else 0.0)
        flagged = False
        for name, prob in res["edit_types"].items():
            if prob >= float(per_type_thr.get(name, type_thr)):
                per_type_fp[name] = per_type_fp.get(name, 0) + 1
                flagged = True
        any_type_flags.append(1 if flagged else 0)

    n = len(edit_probs)
    probs_arr = np.asarray(edit_probs, dtype=np.float32)
    mask_arr = np.asarray(mask_maxes, dtype=np.float32)
    return {
        "n_evaluated": n,
        "total_au_cha_found": len(all_paths),
        "excluded_stress_stems": len(stress_stems),
        "excluded_train_stems": len(train_stems),
        "strictly_excluded_train_and_stress": strictly_unseen_only,
        "edit_threshold": round(edit_thr, 4),
        "type_threshold": round(type_thr, 4),
        "clean_fp_count": int((probs_arr >= edit_thr).sum()) if n else 0,
        "clean_fp_rate": round(float((probs_arr >= edit_thr).mean()), 4) if n else 0.0,
        "edit_prob_mean": round(float(probs_arr.mean()), 4) if n else 0.0,
        "edit_prob_p95": round(float(np.percentile(probs_arr, 95)), 4) if n else 0.0,
        "mask_max_mean": round(float(mask_arr.mean()), 4) if n else 0.0,
        "mask_over_045_rate": round(float((mask_arr >= 0.45).mean()), 4) if n else 0.0,
        "any_type_fp_rate": round(float(np.mean(any_type_flags)), 4) if any_type_flags else 0.0,
        "per_type_fp_counts": per_type_fp,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Uzman 3 region edit & mask localizer.")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/paired_human_v4/paired_manifest.csv")
    parser.add_argument("--out-model", type=Path, default=REPO_ROOT / "models/region_expert.pt")
    parser.add_argument("--out-metrics", type=Path, default=REPO_ROOT / "reports/region_expert_metrics.json")
    parser.add_argument("--casia-au-dir", type=Path, default=REPO_ROOT / "data/casia2/CASIA2.0_revised/Au")
    parser.add_argument("--stress-dir", type=Path, default=REPO_ROOT / "data/casia2_stress_resaved")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--mask-size", type=int, default=DEFAULT_MASK_SIZE)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-4)
    parser.add_argument("--lr-decoder", type=float, default=7.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--max-clean-fp", type=float, default=0.07)
    parser.add_argument("--jpeg-aug-prob", type=float, default=0.55)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    cv2.setNumThreads(1)

    t0 = time.time()
    manifest_path = args.manifest.resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest_dir = manifest_path.parent

    df = pd.read_csv(manifest_path)
    required_cols = {"pair_id", "img_path", "mask_path", "is_edited", "edit_type", "source_group", "split"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    df["split"] = df["split"].astype(str).str.strip().str.lower()
    df["source_group"] = df["source_group"].astype(str)
    df["is_edited"] = df["is_edited"].astype(int)

    train_full_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if train_full_df.empty or test_df.empty:
        raise ValueError(f"Expected non-empty train/test splits; got train={len(train_full_df)}, test={len(test_df)}")

    inner_train_df, inner_val_df = _make_group_safe_val_split(train_full_df, seed=args.seed, val_frac=0.15)

    g_tr = set(inner_train_df["source_group"])
    g_va = set(inner_val_df["source_group"])
    g_te = set(test_df["source_group"])
    assert g_tr.isdisjoint(g_va), "Leakage between inner_train and inner_val!"
    assert g_tr.isdisjoint(g_te), "Leakage between inner_train and test!"
    assert g_va.isdisjoint(g_te), "Leakage between inner_val and test!"

    edit_pos_weight = _compute_edit_pos_weights(inner_train_df, max_weight=4.0)
    print(
        f"[Split] inner_train={len(inner_train_df)} ({len(g_tr)} groups) | "
        f"inner_val={len(inner_val_df)} ({len(g_va)} groups) | "
        f"test={len(test_df)} ({len(g_te)} groups)"
    )
    print(f"[edit_pos_weight] {dict(zip(EDIT_TYPES, [round(float(x), 2) for x in edit_pos_weight.tolist()]))}")
    print(f"[Train edit_type counts]\n{inner_train_df['edit_type'].fillna('clean').replace('', 'clean').value_counts().to_string()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[Device] {device} | bf16_amp={use_amp} | img_size={args.img_size} | mask_size={args.mask_size}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    ds_train = PairedRegionDataset(
        inner_train_df, manifest_dir, args.img_size, args.mask_size, augment=True, jpeg_aug_prob=args.jpeg_aug_prob
    )
    ds_val = PairedRegionDataset(inner_val_df, manifest_dir, args.img_size, args.mask_size, augment=False)
    ds_test = PairedRegionDataset(test_df, manifest_dir, args.img_size, args.mask_size, augment=False)

    dl_train = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=(args.num_workers > 0),
        worker_init_fn=_worker_init_fn if args.num_workers > 0 else None,
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        worker_init_fn=_worker_init_fn if args.num_workers > 0 else None,
    )
    dl_test = DataLoader(
        ds_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        worker_init_fn=_worker_init_fn if args.num_workers > 0 else None,
    )

    model = build_region_model(pretrained=(not args.no_pretrained), num_edit_types=len(EDIT_TYPES)).to(device)

    backbone_modules = (model.stem, model.layer1, model.layer2, model.layer3, model.layer4)
    backbone_param_ids = {id(p) for m in backbone_modules for p in m.parameters()}
    backbone_params = [p for p in model.parameters() if id(p) in backbone_param_ids and p.requires_grad]
    decoder_params = [p for p in model.parameters() if id(p) not in backbone_param_ids and p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": args.weight_decay},
            {"params": decoder_params, "lr": args.lr_decoder, "weight_decay": args.weight_decay},
        ]
    )

    def lr_lambda(epoch: int) -> float:
        warmup = 1
        if epoch < warmup:
            return float(epoch + 1) / float(warmup + 1)
        progress = float(epoch - warmup) / float(max(1, args.epochs - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_score = -1.0
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_val_preds: dict[str, np.ndarray] | None = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        loss_sums = {"total": 0.0, "mask_bce": 0.0, "mask_dice": 0.0, "edit_type_bce": 0.0, "global_bce": 0.0}
        n_batches = 0

        for batch in dl_train:
            imgs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            e_targets = batch["edit_targets"].to(device, non_blocking=True)
            g_targets = batch["global_target"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(imgs)
            loss, parts = compute_multitask_loss(
                out, masks, e_targets, g_targets, edit_pos_weight=edit_pos_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            for k in loss_sums:
                loss_sums[k] += parts[k]
            n_batches += 1

        scheduler.step()
        avg_loss = {k: round(v / max(1, n_batches), 4) for k, v in loss_sums.items()}

        val_preds = run_inference_on_loader(model, dl_val, device=device, use_amp=use_amp)
        val_metrics_raw = compute_detailed_metrics(val_preds, edit_threshold=0.50, type_threshold=0.50)
        sel_score = (
            0.25 * val_metrics_raw["global_roc_auc"]
            + 0.25 * val_metrics_raw["hard_organ_auc_mean"]
            + 0.25 * val_metrics_raw["edit_type_macro_f1"]
            + 0.25 * val_metrics_raw["hard_organ_iou_mean"]
        )
        ep_sec = time.time() - ep_t0

        row_log = {
            "epoch": epoch,
            "seconds": round(ep_sec, 1),
            "train_loss": avg_loss,
            "hf_gate": round(float(model.hf_stem.gate.detach().item()), 3),
            "val_global_roc_auc": val_metrics_raw["global_roc_auc"],
            "val_hard_organ_auc": val_metrics_raw["hard_organ_auc_mean"],
            "val_hard_organ_iou": val_metrics_raw["hard_organ_iou_mean"],
            "val_global_f1_050": val_metrics_raw["global_f1"],
            "val_clean_fp_050": val_metrics_raw["clean_fp_rate"],
            "val_type_macro_f1": val_metrics_raw["edit_type_macro_f1"],
            "val_mask_iou": val_metrics_raw["mask_iou_mean"],
            "val_peak_hit": val_metrics_raw["peak_in_mask_hit_rate"],
            "selection_score": round(sel_score, 4),
        }
        history.append(row_log)
        print(
            f"[E{epoch:02d}/{args.epochs:02d} {ep_sec:4.1f}s] "
            f"loss={avg_loss['total']:.4f} (mb={avg_loss['mask_bce']:.3f} md={avg_loss['mask_dice']:.3f} "
            f"et={avg_loss['edit_type_bce']:.3f} gb={avg_loss['global_bce']:.3f}) | "
            f"gAUC={val_metrics_raw['global_roc_auc']:.4f} hAUC={val_metrics_raw['hard_organ_auc_mean']:.4f} "
            f"tMF1={val_metrics_raw['edit_type_macro_f1']:.4f} "
            f"hIoU={val_metrics_raw['hard_organ_iou_mean']:.4f} IoU={val_metrics_raw['mask_iou_mean']:.4f} "
            f"hit={val_metrics_raw['peak_in_mask_hit_rate']:.4f} sel={sel_score:.4f} gate={row_log['hf_gate']:.2f}"
        )

        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_preds = val_preds

    assert best_state_dict is not None and best_val_preds is not None

    edit_threshold = calibrate_edit_threshold(
        best_val_preds["global_probs"],
        best_val_preds["global_targets"],
        max_clean_fp=args.max_clean_fp,
    )
    type_threshold, per_type_thresholds = calibrate_type_threshold(
        best_val_preds["edit_probs"],
        best_val_preds["edit_targets"],
        best_val_preds["global_targets"],
        max_clean_any_fp=0.08,
    )
    val_metrics = compute_detailed_metrics(
        best_val_preds,
        edit_threshold=edit_threshold,
        type_threshold=type_threshold,
        per_type_thresholds=per_type_thresholds,
    )
    print(
        f"[Best Epoch {best_epoch}] edit_thr={edit_threshold:.2f}, type_thr={type_threshold:.2f}, "
        f"per_type={per_type_thresholds} | val_fp={val_metrics['clean_fp_rate']:.4f}, "
        f"val_f1={val_metrics['global_f1']:.4f}, val_gAUC={val_metrics['global_roc_auc']:.4f}, "
        f"val_hAUC={val_metrics['hard_organ_auc_mean']:.4f}, val_tMF1={val_metrics['edit_type_macro_f1']:.4f}, "
        f"val_IoU={val_metrics['mask_iou_mean']:.4f}, val_hIoU={val_metrics['hard_organ_iou_mean']:.4f}, "
        f"val_hit={val_metrics['peak_in_mask_hit_rate']:.4f}"
    )

    # Atomic save: write .tmp then replace so app.py/qa-v4 never see a partial file.
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out_model.with_suffix(".pt.tmp")
    checkpoint = {
        "state_dict": best_state_dict,
        "model_arch": MODEL_ARCH,
        "edit_types": list(EDIT_TYPES),
        "img_size": int(args.img_size),
        "mask_size": int(args.mask_size),
        "edit_threshold": float(edit_threshold),
        "type_threshold": float(type_threshold),
        "per_type_thresholds": {k: float(v) for k, v in per_type_thresholds.items()},
        "val_metrics": val_metrics,
        "best_epoch": int(best_epoch),
        "epochs_trained": int(args.epochs),
    }
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(args.out_model)
    model_size_mb = args.out_model.stat().st_size / (1024 * 1024)
    print(f"[Saved] {args.out_model} ({model_size_mb:.2f} MB)")

    bundle = load_region_expert(args.out_model, device=device)
    if bundle is None:
        raise RuntimeError(f"Failed to reload saved checkpoint: {args.out_model}")

    test_preds = run_inference_on_loader(bundle["model"], dl_test, device=device, use_amp=False)
    test_metrics = compute_detailed_metrics(
        test_preds,
        edit_threshold=edit_threshold,
        type_threshold=type_threshold,
        per_type_thresholds=per_type_thresholds,
    )
    print(
        f"[TEST paired_human_v4] n={test_metrics['n_samples']} (clean={test_metrics['n_clean']}, edited={test_metrics['n_edited']}) | "
        f"clean_FP={test_metrics['clean_fp_rate']:.4f} | any_type_FP={test_metrics['clean_any_type_fp_rate']:.4f} | "
        f"global_F1={test_metrics['global_f1']:.4f} | ROC-AUC={test_metrics['global_roc_auc']:.4f} | "
        f"PR-AUC={test_metrics['global_pr_auc']:.4f} | hAUC={test_metrics['hard_organ_auc_mean']:.4f} | "
        f"type_mF1={test_metrics['edit_type_macro_f1']:.4f} | mask_IoU={test_metrics['mask_iou_mean']:.4f} | "
        f"hIoU={test_metrics['hard_organ_iou_mean']:.4f} | "
        f"peak_hit={test_metrics['peak_in_mask_hit_rate']:.4f} (d1={test_metrics['peak_in_dilated_mask_hit_rate']:.4f})"
    )
    for org, m in test_metrics["per_organ"].items():
        print(
            f"  - {org:10s}: n={m['support']:3d} thr={m['threshold']:.2f} F1={m['f1']:.4f} "
            f"P={m['precision']:.4f} R={m['recall']:.4f} AUC={m['roc_auc']:.4f} "
            f"IoU={m['mask_iou']:.4f} hit={m['peak_in_mask_hit_rate']:.4f}"
        )

    casia_metrics = evaluate_clean_casia_portraits(
        bundle,
        casia_au_dir=args.casia_au_dir,
        stress_dir=args.stress_dir,
        train_df=train_full_df,
        limit=100,
        seed=args.seed,
    )
    print(
        f"[TEST CASIA2 Au_cha clean] n={casia_metrics['n_evaluated']} "
        f"(strict_unseen={casia_metrics['strictly_excluded_train_and_stress']}) | "
        f"FP={casia_metrics['clean_fp_count']}/{casia_metrics['n_evaluated']} ({casia_metrics['clean_fp_rate']:.4f}) | "
        f"any_type_FP={casia_metrics['any_type_fp_rate']:.4f} | "
        f"p_mean={casia_metrics['edit_prob_mean']:.4f} p95={casia_metrics['edit_prob_p95']:.4f} | "
        f"mask>=0.45={casia_metrics['mask_over_045_rate']:.4f}"
    )

    report = {
        "model_arch": MODEL_ARCH,
        "model_path": str(args.out_model.relative_to(REPO_ROOT)) if args.out_model.is_relative_to(REPO_ROOT) else str(args.out_model),
        "model_size_mb": round(model_size_mb, 3),
        "img_size": int(args.img_size),
        "mask_size": int(args.mask_size),
        "edit_types": list(EDIT_TYPES),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "best_epoch": int(best_epoch),
        "elapsed_seconds": round(time.time() - t0, 1),
        "splits": {
            "inner_train_rows": int(len(inner_train_df)),
            "inner_train_groups": int(len(g_tr)),
            "inner_val_rows": int(len(inner_val_df)),
            "inner_val_groups": int(len(g_va)),
            "test_rows": int(len(test_df)),
            "test_groups": int(len(g_te)),
            "group_overlap": 0,
        },
        "thresholds": {
            "edit_threshold": round(float(edit_threshold), 4),
            "type_threshold": round(float(type_threshold), 4),
            "per_type_thresholds": {k: round(float(v), 4) for k, v in per_type_thresholds.items()},
            "target_max_clean_fp": float(args.max_clean_fp),
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "casia_clean_portraits_100": casia_metrics,
        "history": history,
    }

    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved metrics] {args.out_metrics} | total_time={report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
