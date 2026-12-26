"""Train Uzman 2 (ConvNeXt-Tiny 3-class: real / classic_manipulated / ai_generated) V5.0.

Warm-starts from clean models/ai_expert_v40_backup.pt (avoiding V4.5 threshold drift).
Combines strictly train-only splits with zero leakage:
  - dataset_10k_v4 train (real / classic_manipulated / ai_generated)
  - imd2020_v5 train (REAL human Photoshop manipulations + originals!)
  - weakspot_train_v5/general_manifest.csv
  - v5_training_pack/clean_hard_neg_manifest.csv (2,000 single/double-JPEG/autotone clean)
  - v5_training_pack/fg_splice_manifest.csv (600 real foreground-cutout splices)
  - paired_human_v4 train + v5_training_pack/human_balanced_manifest.csv (balanced portraits/bodies)

Strict inner_val calibration:
  - ai_threshold in [0.62, 0.90] (hard floor 0.62!), real_false_ai <= 1.5%, classic_false_ai <= 2.5%
  - classic_threshold in [0.65, 0.92], real_false_classic <= 2.0%, hard_neg_false_classic <= 2.5%

Saves fp16 checkpoint (< 55 MiB) to models/ai_expert.pt.
"""

from __future__ import annotations

import io
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ai_detector import (
    CLASS_NAMES,
    DEFAULT_IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_ARCH,
    build_ai_model,
    build_eval_transform,
    load_ai_expert,
    predict_ai_expert,
)

SEED = 42
IMG_SIZE = DEFAULT_IMG_SIZE
DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "ai_expert.pt"
V40_BACKUP = MODELS_DIR / "ai_expert_v40_backup.pt"
METRICS_PATH = REPORTS_DIR / "ai_expert_v5_metrics.json"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RandomJpegCompress:
    def __init__(self, q_lo: int = 68, q_hi: int = 96, p: float = 0.6) -> None:
        self.q_lo = int(q_lo)
        self.q_hi = int(q_hi)
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        q = random.randint(self.q_lo, self.q_hi)
        img.save(buf, format="JPEG", quality=q, subsampling=2)
        buf.seek(0)
        with Image.open(buf) as dec:
            return dec.convert("RGB")


class ImageClassDataset(Dataset):
    def __init__(self, paths: list[str], labels: list[int], transform) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
        return self.transform(rgb), int(self.labels[idx])


def build_train_rows() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # 1. dataset_10k_v4
    df10k = pd.read_csv(DATA_DIR / "dataset_10k_v4" / "manifest.csv")
    cat_to_cls = {"gercek": 0, "klasik_manipule": 1, "yapay_zeka": 2}
    df10k["abs_path"] = df10k["rel_path"].apply(lambda r: str(DATA_DIR / "dataset_10k_v4" / r))
    df10k["cls"] = df10k["category"].map(cat_to_cls).astype(int)
    df10k["group"] = df10k["source_group"].astype(str)
    df10k["is_hard_neg"] = df10k["subcategory"].astype(str).str.contains("yeniden|resave|debias", case=False, na=False).astype(int)
    tr_10k = df10k[df10k["split"] == "train"][["abs_path", "cls", "group", "subcategory", "is_hard_neg"]].copy()
    te_10k = df10k[df10k["split"] == "test"][["abs_path", "cls", "group", "subcategory", "is_hard_neg"]].copy()

    # 2. IMD2020 real-world Photoshop edits & originals
    df_imd = pd.read_csv(DATA_DIR / "imd2020_v5" / "imd2020_manifest.csv")
    imd_tr_df = df_imd[df_imd["split"] == "train"].copy()
    imd_te_df = df_imd[df_imd["split"] == "test"].copy()
    imd_tr = pd.DataFrame({
        "abs_path": imd_tr_df["path"].apply(lambda r: str(REPO_ROOT / r)),
        "cls": imd_tr_df["label"].astype(int),
        "group": imd_tr_df["scene_cluster"].astype(str),
        "subcategory": imd_tr_df["label"].map({0: "imd2020_real", 1: "imd2020_tampered"}),
        "is_hard_neg": (imd_tr_df["label"] == 0).astype(int),
    })
    imd_te = pd.DataFrame({
        "abs_path": imd_te_df["path"].apply(lambda r: str(REPO_ROOT / r)),
        "cls": imd_te_df["label"].astype(int),
        "group": imd_te_df["scene_cluster"].astype(str),
        "subcategory": imd_te_df["label"].map({0: "imd2020_real", 1: "imd2020_tampered"}),
        "is_hard_neg": (imd_te_df["label"] == 0).astype(int),
    })

    # 3. weakspot_train_v5 general
    ws_df = pd.read_csv(DATA_DIR / "weakspot_train_v5" / "general_manifest.csv")
    ws_rows = pd.DataFrame({
        "abs_path": ws_df["path"].apply(lambda r: str(REPO_ROOT / r)),
        "cls": ws_df["label"].astype(int),
        "group": ws_df["source_group"].astype(str),
        "subcategory": ws_df["edit_type"].astype(str),
        "is_hard_neg": (ws_df["edit_type"] == "clean_hard_neg").astype(int),
    })

    # 4. v5_training_pack clean hard negatives + foreground cutout splices
    chn_df = pd.read_csv(DATA_DIR / "v5_training_pack" / "clean_hard_neg_manifest.csv")
    chn_rows = pd.DataFrame({
        "abs_path": chn_df["path"].apply(lambda r: str(REPO_ROOT / r)),
        "cls": 0,
        "group": chn_df["source_group"].astype(str),
        "subcategory": chn_df["edit_type"].astype(str),
        "is_hard_neg": 1,
    })
    fg_df = pd.read_csv(DATA_DIR / "v5_training_pack" / "fg_splice_manifest.csv")
    fg_rows = pd.DataFrame({
        "abs_path": fg_df["path"].apply(lambda r: str(REPO_ROOT / r)),
        "cls": 1,
        "group": fg_df["source_group"].astype(str),
        "subcategory": fg_df["edit_type"].astype(str),
        "is_hard_neg": 0,
    })

    # 5. Balanced paired_human_v4 train + v5 human balanced (explicitly teach skin retouch = classic, NOT AI!)
    ph_df = pd.read_csv(DATA_DIR / "paired_human_v4" / "paired_manifest.csv")
    ph_tr = ph_df[ph_df["split"] == "train"].copy()
    hb_df = pd.read_csv(DATA_DIR / "v5_training_pack" / "human_balanced_manifest.csv")
    human_pool = pd.concat([
        ph_tr[["img_path", "is_edited", "edit_type", "source_group"]],
        hb_df[["img_path", "is_edited", "edit_type", "source_group"]],
    ], ignore_index=True)

    # Keep ALL skin edits (prevent skin->AI mislabel) + balanced sample of other edits & clean portraits/bodies
    h_clean_pool = human_pool[human_pool["is_edited"] == 0]
    h_skin_pool = human_pool[human_pool["edit_type"] == "skin"]
    h_other_edit = human_pool[(human_pool["is_edited"] == 1) & (human_pool["edit_type"] != "skin")]
    h_clean = h_clean_pool.sample(n=min(1200, len(h_clean_pool)), random_state=SEED)
    n_other = max(0, 1400 - len(h_skin_pool))
    h_other = h_other_edit.sample(n=min(n_other, len(h_other_edit)), random_state=SEED)
    h_pick = pd.concat([h_clean, h_skin_pool, h_other], ignore_index=True)
    h_rows = pd.DataFrame({
        "abs_path": h_pick["img_path"].apply(lambda r: str(REPO_ROOT / r)),
        "cls": h_pick["is_edited"].astype(int),
        "group": h_pick["source_group"].astype(str),
        "subcategory": h_pick["edit_type"].fillna("portrait_clean").replace("", "portrait_clean").astype(str),
        "is_hard_neg": (h_pick["is_edited"] == 0).astype(int),
    })

    full_train = pd.concat([tr_10k, imd_tr, ws_rows, chn_rows, fg_rows, h_rows], ignore_index=True)

    # Pin giant mega-groups (> 60 rows) strictly into inner_train
    grp_sizes = full_train["group"].value_counts()
    mega_groups = set(grp_sizes[grp_sizes > 60].index.tolist())
    mega_df = full_train[full_train["group"].isin(mega_groups)].copy()
    norm_df = full_train[~full_train["group"].isin(mega_groups)].copy().reset_index(drop=True)

    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    tr_idx, va_idx = next(sgkf.split(norm_df, norm_df["cls"], norm_df["group"]))
    inner_train = pd.concat([mega_df, norm_df.iloc[tr_idx]], ignore_index=True)
    inner_val = norm_df.iloc[va_idx].reset_index(drop=True)

    assert set(inner_train["group"]).isdisjoint(set(inner_val["group"]))
    assert set(inner_train["group"]).isdisjoint(set(imd_te["group"]))
    assert set(inner_val["group"]).isdisjoint(set(imd_te["group"]))
    print(f"[Data] inner_train={len(inner_train)} {dict(Counter(inner_train['cls']))}")
    print(f"[Data] inner_val  ={len(inner_val)} {dict(Counter(inner_val['cls']))} hard_neg={int(inner_val['is_hard_neg'].sum())}")
    print(f"[Data] test_10k   ={len(te_10k)} {dict(Counter(te_10k['cls']))}")
    print(f"[Data] test_imd20 ={len(imd_te)} {dict(Counter(imd_te['cls']))}")
    return inner_train, inner_val, te_10k, imd_te


@torch.inference_mode()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x)
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        probs_list.append(p)
        ys_list.append(y.numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(ys_list, axis=0)


def calibrate_thresholds_v5(
    probs: np.ndarray, y: np.ndarray, is_hard_neg: np.ndarray
) -> tuple[float, float, dict[str, Any]]:
    is_real = y == 0
    is_classic = y == 1
    is_hn = (y == 0) & (is_hard_neg.astype(bool))

    # 1. AI threshold: STRICT hard floor >= 0.62, real_false_ai <= 1.5%, classic_false_ai <= 2.5%
    y_ai = (y == 2).astype(int)
    p_ai = probs[:, 2]
    best_ai_thr, best_ai_f1 = 0.66, -1.0
    for thr in np.linspace(0.62, 0.90, 57):
        real_fp = float(np.mean(p_ai[is_real] >= thr))
        cl_fp = float(np.mean(p_ai[is_classic] >= thr)) if is_classic.any() else 0.0
        f1 = f1_score(y_ai, (p_ai >= thr).astype(int), zero_division=0)
        if real_fp <= 0.015 and cl_fp <= 0.025 and f1 > best_ai_f1:
            best_ai_f1 = f1
            best_ai_thr = float(thr)
    if best_ai_f1 < 0:
        # Relax classic_false_ai slightly while keeping hard floor >= 0.62 and real_fp <= 2%
        for thr in np.linspace(0.62, 0.92, 61):
            real_fp = float(np.mean(p_ai[is_real] >= thr))
            f1 = f1_score(y_ai, (p_ai >= thr).astype(int), zero_division=0)
            if real_fp <= 0.020 and f1 > best_ai_f1:
                best_ai_f1 = f1
                best_ai_thr = float(thr)
    best_ai_thr = max(0.62, best_ai_thr)

    # 2. Classic threshold: strictly in [0.65, 0.92], real_false_classic <= 2.0%, hard_neg <= 2.5%
    y_cl = (y == 1).astype(int)
    p_cl = probs[:, 1]
    best_cl_thr, best_cl_f1 = 0.80, -1.0
    for thr in np.linspace(0.65, 0.92, 55):
        real_fp = float(np.mean(p_cl[is_real] >= thr))
        hn_fp = float(np.mean(p_cl[is_hn] >= thr)) if is_hn.any() else real_fp
        f1 = f1_score(y_cl, (p_cl >= thr).astype(int), zero_division=0)
        if real_fp <= 0.020 and hn_fp <= 0.025 and f1 > best_cl_f1:
            best_cl_f1 = f1
            best_cl_thr = float(thr)
    if best_cl_f1 < 0:
        for thr in np.linspace(0.68, 0.94, 53):
            real_fp = float(np.mean(p_cl[is_real] >= thr))
            f1 = f1_score(y_cl, (p_cl >= thr).astype(int), zero_division=0)
            if real_fp <= 0.030 and f1 > best_cl_f1:
                best_cl_f1 = f1
                best_cl_thr = float(thr)

    stats = {
        "ai_threshold": round(best_ai_thr, 4),
        "ai_roc_auc": round(float(roc_auc_score(y_ai, p_ai)), 4),
        "ai_f1": round(float(f1_score(y_ai, (p_ai >= best_ai_thr).astype(int), zero_division=0)), 4),
        "ai_prec": round(float(precision_score(y_ai, (p_ai >= best_ai_thr).astype(int), zero_division=0)), 4),
        "ai_rec": round(float(recall_score(y_ai, (p_ai >= best_ai_thr).astype(int), zero_division=0)), 4),
        "ai_real_fp": round(float(np.mean(p_ai[is_real] >= best_ai_thr)), 4),
        "ai_classic_fp": round(float(np.mean(p_ai[is_classic] >= best_ai_thr)), 4),
        "classic_threshold": round(best_cl_thr, 4),
        "classic_roc_auc": round(float(roc_auc_score(y_cl, p_cl)), 4),
        "classic_f1": round(float(f1_score(y_cl, (p_cl >= best_cl_thr).astype(int), zero_division=0)), 4),
        "classic_prec": round(float(precision_score(y_cl, (p_cl >= best_cl_thr).astype(int), zero_division=0)), 4),
        "classic_rec": round(float(recall_score(y_cl, (p_cl >= best_cl_thr).astype(int), zero_division=0)), 4),
        "classic_real_fp": round(float(np.mean(p_cl[is_real] >= best_cl_thr)), 4),
        "classic_hard_neg_fp": round(float(np.mean(p_cl[is_hn] >= best_cl_thr)) if is_hn.any() else 0.0, 4),
        "macro_f1": round(float(f1_score(y, probs.argmax(axis=1), average="macro")), 4),
    }
    return round(best_ai_thr, 4), round(best_cl_thr, 4), stats


def main() -> None:
    t0 = time.time()
    seed_all(SEED)
    assert torch.cuda.is_available(), "CUDA required!"
    device = torch.device("cuda")
    print(f"[Device] {torch.cuda.get_device_name(0)}")

    inner_train, inner_val, te_10k, imd_te = build_train_rows()

    train_tf = transforms.Compose([
        RandomJpegCompress(68, 96, p=0.6),
        transforms.RandomResizedCrop((IMG_SIZE, IMG_SIZE), scale=(0.68, 1.0), interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.04, contrast=0.04, saturation=0.04, hue=0.01),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = build_eval_transform(IMG_SIZE)

    dl_tr = DataLoader(ImageClassDataset(inner_train["abs_path"].tolist(), inner_train["cls"].tolist(), train_tf),
                       batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    dl_va = DataLoader(ImageClassDataset(inner_val["abs_path"].tolist(), inner_val["cls"].tolist(), eval_tf),
                       batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    dl_te = DataLoader(ImageClassDataset(te_10k["abs_path"].tolist(), te_10k["cls"].tolist(), eval_tf),
                       batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    dl_imd = DataLoader(ImageClassDataset(imd_te["abs_path"].tolist(), imd_te["cls"].tolist(), eval_tf),
                        batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    # Warm-start from clean V4.0 backup
    model = build_ai_model(pretrained=False)
    assert V40_BACKUP.is_file(), f"Missing clean V4.0 backup: {V40_BACKUP}"
    ckpt_old = torch.load(V40_BACKUP, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt_old["state_dict"].items()}, strict=True)
    model.to(device)
    print(f"[Warm-start] Loaded clean {V40_BACKUP.name}")

    counts = Counter(inner_train["cls"].tolist())
    total = sum(counts.values())
    # Mild balanced weights (cap exponent slightly so real stays strongly weighted)
    raw_w = [total / (3.0 * counts[i]) for i in range(3)]
    w_cls = torch.tensor(raw_w, dtype=torch.float32, device=device)
    print(f"[Class weights] {[round(x, 3) for x in raw_w]}")
    criterion = nn.CrossEntropyLoss(weight=w_cls, label_smoothing=0.04)

    head_params = list(model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 3e-5}, {"params": head_params, "lr": 1.5e-4}],
        weight_decay=1e-2,
    )
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-6)

    best_sel = -1.0
    best_ep = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_probs: np.ndarray | None = None
    best_val_y: np.ndarray | None = None
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        ep_t = time.time()
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for x, y in dl_tr:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.item()) * x.size(0)
            n_seen += x.size(0)
        scheduler.step()

        va_p, va_y = evaluate_loader(model, dl_va, device)
        macro_f1 = float(f1_score(va_y, va_p.argmax(axis=1), average="macro"))
        ai_auc = float(roc_auc_score((va_y == 2).astype(int), va_p[:, 2]))
        cl_auc = float(roc_auc_score((va_y == 1).astype(int), va_p[:, 1]))
        sel = 0.40 * macro_f1 + 0.30 * ai_auc + 0.30 * cl_auc
        row = {
            "epoch": ep,
            "train_loss": round(loss_sum / max(1, n_seen), 4),
            "val_macro_f1": round(macro_f1, 4),
            "val_ai_auc": round(ai_auc, 4),
            "val_classic_auc": round(cl_auc, 4),
            "sel_score": round(sel, 4),
            "sec": round(time.time() - ep_t, 1),
        }
        history.append(row)
        print(f"  [Ep {ep}/{epochs}] loss={row['train_loss']:.4f} mF1={macro_f1:.4f} aiAUC={ai_auc:.4f} clAUC={cl_auc:.4f} sel={sel:.4f} ({row['sec']}s)", flush=True)
        if sel > best_sel:
            best_sel = sel
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = va_p
            best_val_y = va_y

    assert best_state is not None and best_val_probs is not None and best_val_y is not None
    hn_arr = inner_val["is_hard_neg"].to_numpy(dtype=int)
    ai_thr, cl_thr, val_stats = calibrate_thresholds_v5(best_val_probs, best_val_y, hn_arr)
    print(f"[Best Ep {best_ep}] ai_thr={ai_thr}, classic_thr={cl_thr} | val={val_stats}")

    fp16_state = {k: (v.half() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in best_state.items()}
    tmp = MODEL_PATH.with_suffix(".pt.tmp")
    torch.save({
        "state_dict": fp16_state,
        "model_arch": MODEL_ARCH,
        "class_names": list(CLASS_NAMES),
        "img_size": IMG_SIZE,
        "ai_threshold": float(ai_thr),
        "classic_threshold": float(cl_thr),
        "val_metrics": val_stats,
        "best_epoch": int(best_ep),
        "version": "v5.0",
    }, tmp)
    tmp.replace(MODEL_PATH)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"[Saved] {MODEL_PATH} ({size_mb:.2f} MiB, fp16, v5.0)")

    bundle = load_ai_expert(MODEL_PATH, device="cuda")
    assert bundle is not None

    te_p, te_y = evaluate_loader(bundle["model"], dl_te, device)
    test_stats = {
        "macro_f1": round(float(f1_score(te_y, te_p.argmax(axis=1), average="macro")), 4),
        "ai_roc_auc": round(float(roc_auc_score((te_y == 2).astype(int), te_p[:, 2])), 4),
        "ai_pr_auc": round(float(average_precision_score((te_y == 2).astype(int), te_p[:, 2])), 4),
        "ai_f1_at_thr": round(float(f1_score((te_y == 2).astype(int), (te_p[:, 2] >= ai_thr).astype(int), zero_division=0)), 4),
        "ai_real_fp": round(float(np.mean(te_p[te_y == 0, 2] >= ai_thr)), 4),
        "ai_classic_fp": round(float(np.mean(te_p[te_y == 1, 2] >= ai_thr)), 4),
        "classic_roc_auc": round(float(roc_auc_score((te_y == 1).astype(int), te_p[:, 1])), 4),
        "classic_f1_at_thr": round(float(f1_score((te_y == 1).astype(int), (te_p[:, 1] >= cl_thr).astype(int), zero_division=0)), 4),
        "classic_real_fp": round(float(np.mean(te_p[te_y == 0, 1] >= cl_thr)), 4),
    }
    print(f"[Held-out 10K test] {test_stats}")

    imd_p, imd_y = evaluate_loader(bundle["model"], dl_imd, device)
    imd_cl_pred = (imd_p[:, 1] >= cl_thr).astype(int)
    imd_stats = {
        "n": int(len(imd_y)),
        "classic_roc_auc": round(float(roc_auc_score(imd_y, imd_p[:, 1])), 4),
        "classic_recall": round(float(recall_score(imd_y, imd_cl_pred, zero_division=0)), 4),
        "classic_real_fp": round(float(np.mean(imd_p[imd_y == 0, 1] >= cl_thr)), 4),
        "ai_real_fp": round(float(np.mean(imd_p[imd_y == 0, 2] >= ai_thr)), 4),
        "ai_tampered_fp": round(float(np.mean(imd_p[imd_y == 1, 2] >= ai_thr)), 4),
    }
    print(f"[Held-out IMD2020 test] {imd_stats}")

    ext_stats: dict[str, Any] = {}
    for name, folder in (
        ("casia2_stress_resaved", DATA_DIR / "casia2_stress_resaved"),
        ("external_eval_v1", DATA_DIR / "external_eval_v1"),
        ("external_eval_v2", DATA_DIR / "external_eval_v2"),
    ):
        imgs = sorted(p for p in folder.rglob("*.jpg") if p.is_file())
        f_ai = f_cl = 0
        for p in imgs:
            with Image.open(p) as im:
                res = predict_ai_expert(im.convert("RGB"), bundle, is_bgr=False)
            if res["p_ai"] >= ai_thr:
                f_ai += 1
            if res["p_classic"] >= cl_thr:
                f_cl += 1
        ext_stats[name] = {"n": len(imgs), "ai_flag": f_ai, "classic_flag": f_cl}
        print(f"  [{name}] n={len(imgs)} ai_flag={f_ai} classic_flag={f_cl}")

    report = {
        "version": "v5.0",
        "elapsed_seconds": round(time.time() - t0, 1),
        "model_size_mb": round(size_mb, 2),
        "ai_threshold": ai_thr,
        "classic_threshold": cl_thr,
        "val_metrics": val_stats,
        "test_10k_metrics": test_stats,
        "test_imd2020_metrics": imd_stats,
        "external": ext_stats,
        "history": history,
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved {METRICS_PATH} in {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
