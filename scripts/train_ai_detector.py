"""Train Uzman 2 (3-class ConvNeXt-Tiny) on data/dataset_10k_v4/manifest.csv.

Strictly:
- Carves an internal source_group-disjoint 15% validation split from `train`.
- Never tunes hyperparameters, picks checkpoints, or calibrates thresholds on
  `test`, `external_eval_v1`, `external_eval_v2`, or `casia2_stress_resaved`.
- Applies anti-shortcut JPEG re-compression + spatial/color augmentations on
  the training split only.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ai_detector import (  # noqa: E402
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

CATEGORY_TO_CLASS: dict[str, int] = {
    "gercek": 0,
    "klasik_manipule": 1,
    "yapay_zeka": 2,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


class RandomJPEGCompression:
    """In-memory JPEG re-compression augmentation to block DCT/Q shortcuts."""

    def __init__(self, q_min: int = 72, q_max: int = 96, p: float = 0.5) -> None:
        self.q_min = int(q_min)
        self.q_max = int(q_max)
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        quality = random.randint(self.q_min, self.q_max)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, subsampling=2)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert("RGB")


def build_train_transform(img_size: int = DEFAULT_IMG_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            RandomJPEGCompression(q_min=72, q_max=96, p=0.5),
            transforms.RandomResizedCrop(
                (int(img_size), int(img_size)),
                scale=(0.65, 1.0),
                ratio=(0.75, 1.333),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class ManifestImageDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        labels: list[int],
        transform: transforms.Compose,
    ) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path = self.paths[idx]
        label = int(self.labels[idx])
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        tensor = self.transform(rgb)
        return tensor, label


class ResavedEvalDataset(Dataset):
    """Deterministic in-memory JPEG re-save wrapper for shortcut auditing."""

    def __init__(self, paths: list[Path], labels: list[int], transform: transforms.Compose, quality: int = 80) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = transform
        self.quality = int(quality)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=self.quality, subsampling=2)
        buf.seek(0)
        with Image.open(buf) as decoded:
            resaved = decoded.convert("RGB")
        return self.transform(resaved), int(self.labels[idx])


def load_manifest_df(manifest_path: Path, dataset_root: Path) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)
    required = {"rel_path", "category", "label", "source_group", "split", "subcategory"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    bad_sub = [
        str(s)
        for s in df["subcategory"].dropna().unique()
        if any(tok in str(s).lower() for tok in ("anime", "hentai"))
    ]
    if bad_sub:
        raise ValueError(f"Forbidden subcategories found in cleaned manifest: {bad_sub}")

    df = df.copy()
    df["target"] = df["category"].map(CATEGORY_TO_CLASS)
    if df["target"].isna().any():
        unknown = sorted(df.loc[df["target"].isna(), "category"].unique().tolist())
        raise ValueError(f"Unknown categories in manifest: {unknown}")
    df["target"] = df["target"].astype(int)

    # Sanity-check binary label consistency
    if not ((df["target"] == 0) == (df["label"].astype(int) == 0)).all():
        raise ValueError("Manifest category vs binary label mismatch detected.")

    df["abs_path"] = df["rel_path"].apply(lambda r: str((dataset_root / str(r)).resolve()))
    missing_files = [p for p in df["abs_path"] if not Path(p).is_file()]
    if missing_files:
        raise FileNotFoundError(f"{len(missing_files)} image files missing; first={missing_files[0]}")

    train_groups = set(df.loc[df["split"] == "train", "source_group"].astype(str))
    test_groups = set(df.loc[df["split"] == "test", "source_group"].astype(str))
    overlap = train_groups & test_groups
    if overlap:
        raise ValueError(f"Train/test source_group leakage detected: {len(overlap)} overlapping groups.")
    return df


def carve_internal_val_split(train_df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group-safe ~13-15% validation split carved from `train_df`.

    Mega-groups (e.g., a single CASIA union-find component containing >5% of
    `train_df`) are pinned to `inner_train` so `inner_val` stays balanced and
    close to ~15% while preserving strict `source_group` disjointness.
    """
    group_sizes = train_df["source_group"].astype(str).value_counts()
    mega_threshold = max(200, int(0.05 * len(train_df)))
    mega_groups = set(group_sizes[group_sizes > mega_threshold].index.tolist())

    is_mega = train_df["source_group"].astype(str).isin(mega_groups)
    pinned_train = train_df[is_mega].reset_index(drop=True)
    pool_df = train_df[~is_mega].reset_index(drop=True)

    if len(pool_df) == 0:
        raise RuntimeError("No non-mega groups available to form internal validation split.")

    n_splits = 5 if mega_groups else 7
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    # Stratify on subcategory when feasible so every AI generator & real source is represented
    sub_counts = pool_df["subcategory"].value_counts()
    strat_key = pool_df["subcategory"].where(
        pool_df["subcategory"].map(sub_counts) >= n_splits,
        pool_df["target"].astype(str),
    )
    groups = pool_df["source_group"].astype(str)

    tr_idx, va_idx = next(sgkf.split(pool_df, strat_key, groups))
    inner_train = pd.concat([pinned_train, pool_df.iloc[tr_idx]], ignore_index=True)
    inner_val = pool_df.iloc[va_idx].reset_index(drop=True)

    if mega_groups:
        print(
            f"[ai-expert] Pinned mega source_groups to inner_train: {sorted(mega_groups)} "
            f"({len(pinned_train)} rows)"
        )

    overlap = set(inner_train["source_group"].astype(str)) & set(inner_val["source_group"].astype(str))
    if overlap:
        raise RuntimeError(f"Internal train/val leakage detected: {len(overlap)}")
    return inner_train, inner_val


def build_optimizer(
    model: nn.Module,
    *,
    head_lr: float = 2e-4,
    backbone_lr: float = 5e-5,
    weight_decay: float = 1e-2,
) -> torch.optim.AdamW:
    head_ids = {id(p) for p in model.classifier[2].parameters()}
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = head_lr if id(param) in head_ids else backbone_lr
        is_no_decay = param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
        wd = 0.0 if is_no_decay else weight_decay
        groups.setdefault((lr, wd), []).append(param)

    param_groups = [
        {"params": params, "lr": lr, "weight_decay": wd, "group_kind": ("head" if lr == head_lr else "backbone")}
        for (lr, wd), params in sorted(groups.items(), key=lambda item: (-item[0][0], -item[0][1]))
    ]
    return torch.optim.AdamW(param_groups)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.02,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.inference_mode()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=(device.type == "cuda"))
        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
        else:
            logits = model(x)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        probs_list.append(probs)
        labels_list.append(y.numpy())

    return np.concatenate(probs_list, axis=0), np.concatenate(labels_list, axis=0)


def compute_ai_threshold_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    y_ai = (y_true == 2).astype(int)
    p_ai = probs[:, 2]
    pred_ai = (p_ai >= threshold).astype(int)

    tp = int(((pred_ai == 1) & (y_ai == 1)).sum())
    fp = int(((pred_ai == 1) & (y_ai == 0)).sum())
    fn = int(((pred_ai == 0) & (y_ai == 1)).sum())
    tn = int(((pred_ai == 0) & (y_ai == 0)).sum())

    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    real_mask = y_true == 0
    classic_mask = y_true == 1
    real_fp = int((pred_ai[real_mask] == 1).sum())
    classic_fp = int((pred_ai[classic_mask] == 1).sum())

    return {
        "threshold": round(float(threshold), 4),
        "ai_precision": round(prec, 6),
        "ai_recall": round(rec, 6),
        "ai_f1": round(f1, 6),
        "real_false_ai_count": real_fp,
        "real_total": int(real_mask.sum()),
        "real_false_ai_rate": round(float(real_fp / real_mask.sum()) if real_mask.any() else 0.0, 6),
        "classic_false_ai_count": classic_fp,
        "classic_total": int(classic_mask.sum()),
        "classic_false_ai_rate": round(float(classic_fp / classic_mask.sum()) if classic_mask.any() else 0.0, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def calibrate_ai_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> tuple[float, dict[str, Any]]:
    """Select ai_threshold on internal val only.

    Because the violet "Yapay Zekâ Üretimi" verdict is a strong accusation
    (and borderline scores in [t-0.18, t) still surface as amber review),
    prioritize very high AI precision (>= 0.96) and low real false-AI rate
    (<= 0.02) while maximizing AI F1. Falls back cleanly if unmet.
    """
    candidates = [round(float(t), 2) for t in np.arange(0.25, 0.951, 0.01)]
    evaluated = [compute_ai_threshold_metrics(y_val, probs_val, t) for t in candidates]

    tier0 = [
        m for m in evaluated
        if m["ai_precision"] >= 0.96 and m["real_false_ai_rate"] <= 0.02
    ]
    if tier0:
        best = max(tier0, key=lambda m: (m["ai_f1"], m["ai_recall"], -m["real_false_ai_rate"], -m["threshold"]))
        best = dict(best)
        best["calibration_rule"] = "ai_precision>=0.96_and_real_fp<=0.02_max_f1"
        return float(best["threshold"]), best

    tier1 = [
        m for m in evaluated
        if m["ai_precision"] >= 0.90 and m["real_false_ai_rate"] < 0.05
    ]
    if tier1:
        best = max(tier1, key=lambda m: (m["ai_f1"], m["ai_recall"], -m["real_false_ai_rate"], m["threshold"]))
        best = dict(best)
        best["calibration_rule"] = "ai_precision>=0.90_and_real_fp<0.05_max_f1"
        return float(best["threshold"]), best

    tier2 = [m for m in evaluated if m["real_false_ai_rate"] < 0.05]
    if tier2:
        best = max(tier2, key=lambda m: (m["ai_f1"], m["ai_precision"], m["threshold"]))
        best = dict(best)
        best["calibration_rule"] = "real_fp<0.05_max_f1"
        return float(best["threshold"]), best

    best = max(evaluated, key=lambda m: (m["ai_f1"], m["ai_precision"], m["threshold"]))
    best = dict(best)
    best["calibration_rule"] = "max_f1_fallback"
    return float(best["threshold"]), best


def compute_multiclass_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    ai_threshold: float,
    subcategories: list[str] | None = None,
) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    per_class: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "accuracy_recall": round(float(rec[idx]), 6),
            "precision": round(float(prec[idx]), 6),
            "recall": round(float(rec[idx]), 6),
            "f1": round(float(f1[idx]), 6),
            "support": int(support[idx]),
        }

    y_ai = (y_true == 2).astype(int)
    p_ai = probs[:, 2]
    ai_roc_auc = float(roc_auc_score(y_ai, p_ai)) if len(np.unique(y_ai)) == 2 else None
    ai_pr_auc = float(average_precision_score(y_ai, p_ai)) if len(np.unique(y_ai)) == 2 else None

    real_or_ai = (y_true == 0) | (y_true == 2)
    if real_or_ai.any() and len(np.unique(y_true[real_or_ai])) == 2:
        y_rva = (y_true[real_or_ai] == 2).astype(int)
        denom = np.clip(probs[real_or_ai, 0] + probs[real_or_ai, 2], 1e-8, None)
        score_rva = probs[real_or_ai, 2] / denom
        real_vs_ai_auc = float(roc_auc_score(y_rva, score_rva))
    else:
        real_vs_ai_auc = None

    sweep = {
        f"{t:.2f}": compute_ai_threshold_metrics(y_true, probs, t)
        for t in (0.40, 0.50, 0.60, 0.70, 0.80)
    }

    result: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "ai_roc_auc": round(ai_roc_auc, 6) if ai_roc_auc is not None else None,
        "ai_pr_auc": round(ai_pr_auc, 6) if ai_pr_auc is not None else None,
        "real_vs_ai_roc_auc": round(real_vs_ai_auc, 6) if real_vs_ai_auc is not None else None,
        "per_class": per_class,
        "confusion_matrix_labels": list(CLASS_NAMES),
        "confusion_matrix": cm.tolist(),
        "ai_at_calibrated_threshold": compute_ai_threshold_metrics(y_true, probs, ai_threshold),
        "ai_threshold_sweep": sweep,
    }

    if subcategories is not None:
        sub_arr = np.asarray(subcategories)
        by_sub: dict[str, dict[str, Any]] = {}
        for sub in sorted(np.unique(sub_arr)):
            mask = sub_arr == sub
            sub_y = y_true[mask]
            sub_p = probs[mask]
            sub_pred = y_pred[mask]
            sub_ai_flag = sub_p[:, 2] >= ai_threshold
            by_sub[str(sub)] = {
                "n": int(mask.sum()),
                "true_class": CLASS_NAMES[int(np.bincount(sub_y, minlength=3).argmax())],
                "class_acc": round(float((sub_pred == sub_y).mean()), 6),
                "mean_p_real": round(float(sub_p[:, 0].mean()), 6),
                "mean_p_classic": round(float(sub_p[:, 1].mean()), 6),
                "mean_p_ai": round(float(sub_p[:, 2].mean()), 6),
                "ai_flagged_count": int(sub_ai_flag.sum()),
                "ai_flagged_rate": round(float(sub_ai_flag.mean()), 6),
            }
        result["by_subcategory"] = by_sub

    return result


def evaluate_path_group(
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    paths: list[Path],
    group_labels: list[str],
    ai_threshold: float,
    batch_size: int = 64,
    num_workers: int = 2,
) -> dict[str, Any]:
    ds = ManifestImageDataset(paths=paths, labels=[0] * len(paths), transform=transform)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    probs, _ = predict_loader(model, loader, device=device, use_bf16=False)
    pred_idx = np.argmax(probs, axis=1)
    grp_arr = np.asarray(group_labels)

    def _summarize(mask: np.ndarray) -> dict[str, Any]:
        p = probs[mask]
        pi = pred_idx[mask]
        ai_flag = p[:, 2] >= ai_threshold
        pred_counts = {CLASS_NAMES[i]: int((pi == i).sum()) for i in range(3)}
        return {
            "n": int(mask.sum()),
            "mean_p_real": round(float(p[:, 0].mean()), 6),
            "mean_p_classic": round(float(p[:, 1].mean()), 6),
            "mean_p_ai": round(float(p[:, 2].mean()), 6),
            "max_p_ai": round(float(p[:, 2].max()), 6),
            "false_ai_count": int(ai_flag.sum()),
            "false_ai_rate": round(float(ai_flag.mean()), 6),
            "pred_class_counts": pred_counts,
        }

    overall = _summarize(np.ones(len(paths), dtype=bool))
    by_subset: dict[str, dict[str, Any]] = {}
    for g in sorted(np.unique(grp_arr)):
        by_subset[str(g)] = _summarize(grp_arr == g)

    return {"ai_threshold": round(float(ai_threshold), 4), "overall": overall, "by_subset": by_subset}


def evaluate_external_eval_dir(
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    eval_dir: Path,
    ai_threshold: float,
    batch_size: int = 64,
    num_workers: int = 2,
) -> dict[str, Any]:
    meta_path = eval_dir / "meta.json"
    if not meta_path.is_file():
        return {"error": f"Missing {meta_path}"}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    paths: list[Path] = []
    subsets: list[str] = []
    for item in meta.get("items", []):
        p = eval_dir / item["rel_path"]
        if p.is_file():
            paths.append(p)
            subsets.append(Path(item["rel_path"]).parts[0])
    out = evaluate_path_group(
        model,
        transform,
        device,
        paths=paths,
        group_labels=subsets,
        ai_threshold=ai_threshold,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    out["path"] = str(eval_dir)
    return out


def evaluate_stress_dir(
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
    stress_dir: Path,
    ai_threshold: float,
    batch_size: int = 64,
    num_workers: int = 2,
) -> dict[str, Any]:
    paths = sorted(stress_dir.glob("*.jpg"))
    if not paths:
        return {"error": f"No JPG files in {stress_dir}"}
    groups: list[str] = []
    for p in paths:
        parts = p.stem.split("_")
        q_tok = next((tok for tok in parts if tok.startswith("q") and tok[1:].isdigit()), "q_unknown")
        groups.append(q_tok)
    out = evaluate_path_group(
        model,
        transform,
        device,
        paths=paths,
        group_labels=groups,
        ai_threshold=ai_threshold,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    out["path"] = str(stress_dir)
    return out


def verify_inference_roundtrip(
    model_path: Path,
    sample_paths: list[Path],
    batched_probs: np.ndarray,
    device: str,
) -> float:
    bundle = load_ai_expert(model_path=model_path, device=device)
    if bundle is None:
        raise RuntimeError(f"load_ai_expert returned None for saved model {model_path}")
    max_diff = 0.0
    for idx, p in enumerate(sample_paths):
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"))
        res = predict_ai_expert(rgb, bundle, is_bgr=False)
        assert res["available"] is True
        diff = max(
            abs(res["p_real"] - float(batched_probs[idx, 0])),
            abs(res["p_classic"] - float(batched_probs[idx, 1])),
            abs(res["p_ai"] - float(batched_probs[idx, 2])),
        )
        max_diff = max(max_diff, diff)
    return max_diff


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Uzman 2 (ConvNeXt-Tiny 3-class AI detector).")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "dataset_10k_v4" / "manifest.csv")
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "data" / "dataset_10k_v4")
    parser.add_argument("--output-model", type=Path, default=REPO_ROOT / "models" / "ai_expert.pt")
    parser.add_argument("--output-metrics", type=Path, default=REPO_ROOT / "reports" / "ai_expert_metrics.json")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recalibrate-only", action="store_true", help="Load saved checkpoint, recalibrate threshold on internal val, and regenerate metrics JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU training (expected RTX 5070).")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[ai-expert] Device: {device} ({gpu_name}), bf16_supported={torch.cuda.is_bf16_supported()}")

    df = load_manifest_df(args.manifest, args.dataset_root)
    train_full = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    inner_train, inner_val = carve_internal_val_split(train_full, seed=args.seed)
    print(
        f"[ai-expert] Splits: inner_train={len(inner_train)} inner_val={len(inner_val)} "
        f"held_out_test={len(test_df)}"
    )
    print("[ai-expert] inner_train counts:", inner_train["target"].value_counts().sort_index().to_dict())
    print("[ai-expert] inner_val   counts:", inner_val["target"].value_counts().sort_index().to_dict())
    print("[ai-expert] test        counts:", test_df["target"].value_counts().sort_index().to_dict())

    train_tf = build_train_transform(args.img_size)
    eval_tf = build_eval_transform(args.img_size)

    train_ds = ManifestImageDataset(
        [Path(p) for p in inner_train["abs_path"]],
        inner_train["target"].tolist(),
        train_tf,
    )
    val_ds = ManifestImageDataset(
        [Path(p) for p in inner_val["abs_path"]],
        inner_val["target"].tolist(),
        eval_tf,
    )
    test_ds = ManifestImageDataset(
        [Path(p) for p in test_df["abs_path"]],
        test_df["target"].tolist(),
        eval_tf,
    )

    loader_kwargs: dict[str, Any] = {
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        worker_init_fn=_worker_init_fn,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    # Inverse-frequency class weights from inner_train ONLY
    counts = np.bincount(inner_train["target"].to_numpy(), minlength=len(CLASS_NAMES)).astype(np.float64)
    raw_weights = counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    class_weights = torch.tensor(raw_weights, dtype=torch.float32, device=device)
    print("[ai-expert] Class weights:", {CLASS_NAMES[i]: round(float(raw_weights[i]), 4) for i in range(3)})

    model = build_ai_model(pretrained=(not args.recalibrate_only)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(
        model,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(round(args.warmup_epochs * len(train_loader)))
    scheduler = build_warmup_cosine_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)

    best_score = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    best_val_probs: np.ndarray | None = None
    best_val_labels: np.ndarray | None = None
    history: list[dict[str, Any]] = []

    t_start = time.time()
    if args.recalibrate_only:
        if not args.output_model.is_file():
            raise FileNotFoundError(f"Cannot recalibrate: {args.output_model} missing.")
        prev_ckpt = torch.load(args.output_model, map_location="cpu", weights_only=True)
        model.load_state_dict(prev_ckpt["state_dict"], strict=True)
        model.to(device).eval()
        best_state = {k: v.detach().cpu() for k, v in prev_ckpt["state_dict"].items()}
        best_epoch = int(prev_ckpt.get("best_epoch", -1))
        best_val_probs, best_val_labels = predict_loader(model, val_loader, device=device, use_bf16=False)
        val_acc = float(accuracy_score(best_val_labels, np.argmax(best_val_probs, axis=1)))
        val_macro_f1 = float(f1_score(best_val_labels, np.argmax(best_val_probs, axis=1), average="macro", zero_division=0))
        val_ai_auc = float(roc_auc_score((best_val_labels == 2).astype(int), best_val_probs[:, 2]))
        best_score = 0.5 * val_macro_f1 + 0.5 * val_ai_auc
        prev_report = json.loads(args.output_metrics.read_text(encoding="utf-8")) if args.output_metrics.is_file() else {}
        history = prev_report.get("history", [])
        total_train_sec = float(prev_report.get("training_seconds", 0.0))
        print(f"[ai-expert] Recalibrate-only loaded ep={best_epoch} val_acc={val_acc:.4f} macro_f1={val_macro_f1:.4f} ai_auc={val_ai_auc:.5f}")
    else:
        for epoch in range(1, args.epochs + 1):
            ep_t0 = time.time()
            model.train()
            running_loss = 0.0
            seen = 0

            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = criterion(logits, y)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                bs = x.size(0)
                running_loss += float(loss.detach().cpu()) * bs
                seen += bs

            train_loss = running_loss / max(1, seen)
            val_probs, val_labels = predict_loader(model, val_loader, device=device, use_bf16=False)
            val_pred = np.argmax(val_probs, axis=1)
            val_acc = float(accuracy_score(val_labels, val_pred))
            val_macro_f1 = float(f1_score(val_labels, val_pred, average="macro", zero_division=0))
            val_ai_auc = float(roc_auc_score((val_labels == 2).astype(int), val_probs[:, 2]))
            val_at_050 = compute_ai_threshold_metrics(val_labels, val_probs, 0.50)
            sel_score = 0.5 * val_macro_f1 + 0.5 * val_ai_auc
            ep_sec = time.time() - ep_t0

            rec = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_acc": round(val_acc, 6),
                "val_macro_f1": round(val_macro_f1, 6),
                "val_ai_roc_auc": round(val_ai_auc, 6),
                "val_sel_score": round(sel_score, 6),
                "val_ai_prec_050": val_at_050["ai_precision"],
                "val_ai_rec_050": val_at_050["ai_recall"],
                "val_real_fp_050": val_at_050["real_false_ai_rate"],
                "lr_head": round(float(optimizer.param_groups[0]["lr"]), 8),
                "epoch_sec": round(ep_sec, 2),
            }
            history.append(rec)
            print(
                f"[ep {epoch:02d}/{args.epochs}] loss={train_loss:.4f} | "
                f"val_acc={val_acc:.4f} macro_f1={val_macro_f1:.4f} ai_auc={val_ai_auc:.5f} "
                f"sel={sel_score:.5f} | ai@0.50 P={val_at_050['ai_precision']:.3f} "
                f"R={val_at_050['ai_recall']:.3f} realFP={val_at_050['real_false_ai_rate']:.3f} | "
                f"{ep_sec:.1f}s",
                flush=True,
            )

            if sel_score > best_score:
                best_score = sel_score
                best_epoch = epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                best_val_probs = val_probs.copy()
                best_val_labels = val_labels.copy()

        total_train_sec = time.time() - t_start
    assert best_state is not None and best_val_probs is not None and best_val_labels is not None
    print(f"[ai-expert] Best epoch={best_epoch} sel_score={best_score:.5f} total_train={total_train_sec:.1f}s")

    # Restore best checkpoint & calibrate ai_threshold on internal val ONLY
    model.load_state_dict(best_state, strict=True)
    model.to(device).eval()

    ai_threshold, cal_info = calibrate_ai_threshold(best_val_labels, best_val_probs)
    print(
        f"[ai-expert] Calibrated ai_threshold={ai_threshold:.2f} "
        f"(rule={cal_info['calibration_rule']}, val P={cal_info['ai_precision']:.4f}, "
        f"R={cal_info['ai_recall']:.4f}, F1={cal_info['ai_f1']:.4f}, "
        f"realFP={cal_info['real_false_ai_rate']:.4f})"
    )

    val_metrics = compute_multiclass_metrics(
        best_val_labels,
        best_val_probs,
        ai_threshold=ai_threshold,
        subcategories=inner_val["subcategory"].astype(str).tolist(),
    )
    val_metrics["best_epoch"] = int(best_epoch)
    val_metrics["selection_score"] = round(float(best_score), 6)
    val_metrics["calibration"] = cal_info

    # Save checkpoint with pure Python metadata + CPU state_dict (weights_only=True safe)
    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_arch": MODEL_ARCH,
        "class_names": list(CLASS_NAMES),
        "img_size": int(args.img_size),
        "ai_threshold": float(ai_threshold),
        "best_epoch": int(best_epoch),
        "val_metrics": {
            "accuracy": float(val_metrics["accuracy"]),
            "macro_f1": float(val_metrics["macro_f1"]),
            "ai_roc_auc": float(val_metrics["ai_roc_auc"] or 0.0),
            "ai_pr_auc": float(val_metrics["ai_pr_auc"] or 0.0),
            "real_vs_ai_roc_auc": float(val_metrics["real_vs_ai_roc_auc"] or 0.0),
            "ai_precision": float(cal_info["ai_precision"]),
            "ai_recall": float(cal_info["ai_recall"]),
            "ai_f1": float(cal_info["ai_f1"]),
            "real_false_ai_rate": float(cal_info["real_false_ai_rate"]),
            "calibration_rule": str(cal_info["calibration_rule"]),
        },
        "state_dict": best_state,
    }
    tmp_model_path = args.output_model.with_suffix(".pt.tmp")
    torch.save(checkpoint, tmp_model_path)
    tmp_model_path.replace(args.output_model)
    model_size_mb = args.output_model.stat().st_size / (1024 * 1024)
    print(f"[ai-expert] Saved {args.output_model} ({model_size_mb:.2f} MB)")

    # Strictly post-training read-only evaluation on held-out sets
    test_probs, test_labels = predict_loader(model, test_loader, device=device, use_bf16=False)
    test_metrics = compute_multiclass_metrics(
        test_labels,
        test_probs,
        ai_threshold=ai_threshold,
        subcategories=test_df["subcategory"].astype(str).tolist(),
    )

    # Read-only JPEG Q=80 shortcut audit on held-out test set
    test_q80_ds = ResavedEvalDataset(
        [Path(p) for p in test_df["abs_path"]],
        test_df["target"].tolist(),
        eval_tf,
        quality=80,
    )
    test_q80_loader = DataLoader(test_q80_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_q80_probs, test_q80_labels = predict_loader(model, test_q80_loader, device=device, use_bf16=False)
    test_q80_metrics = compute_multiclass_metrics(
        test_q80_labels,
        test_q80_probs,
        ai_threshold=ai_threshold,
        subcategories=test_df["subcategory"].astype(str).tolist(),
    )

    ext_v1 = evaluate_external_eval_dir(
        model,
        eval_tf,
        device,
        REPO_ROOT / "data" / "external_eval_v1",
        ai_threshold=ai_threshold,
        batch_size=args.batch_size,
        num_workers=max(0, min(2, args.num_workers)),
    )
    ext_v2 = evaluate_external_eval_dir(
        model,
        eval_tf,
        device,
        REPO_ROOT / "data" / "external_eval_v2",
        ai_threshold=ai_threshold,
        batch_size=args.batch_size,
        num_workers=max(0, min(2, args.num_workers)),
    )
    stress = evaluate_stress_dir(
        model,
        eval_tf,
        device,
        REPO_ROOT / "data" / "casia2_stress_resaved",
        ai_threshold=ai_threshold,
        batch_size=args.batch_size,
        num_workers=max(0, min(2, args.num_workers)),
    )

    # Verify load_ai_expert + predict_ai_expert parity
    sample_indices = [0, len(test_df) // 4, len(test_df) // 2, (3 * len(test_df)) // 4, len(test_df) - 1]
    sample_paths = [Path(test_df.iloc[i]["abs_path"]) for i in sample_indices]
    roundtrip_max_diff = verify_inference_roundtrip(
        args.output_model,
        sample_paths=sample_paths,
        batched_probs=test_probs[sample_indices],
        device="cuda",
    )
    print(f"[ai-expert] API round-trip max prob diff = {roundtrip_max_diff:.2e}")

    report = {
        "model_arch": MODEL_ARCH,
        "class_names": list(CLASS_NAMES),
        "img_size": int(args.img_size),
        "ai_threshold": round(float(ai_threshold), 4),
        "best_epoch": int(best_epoch),
        "model_path": str(args.output_model.relative_to(REPO_ROOT)) if args.output_model.is_relative_to(REPO_ROOT) else str(args.output_model),
        "model_size_mb": round(model_size_mb, 3),
        "device": gpu_name,
        "training_seconds": round(total_train_sec, 2),
        "roundtrip_max_prob_diff": round(float(roundtrip_max_diff), 8),
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "head_lr": args.head_lr,
            "backbone_lr": args.backbone_lr,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "warmup_epochs": args.warmup_epochs,
            "seed": args.seed,
            "class_weights": {CLASS_NAMES[i]: round(float(raw_weights[i]), 6) for i in range(3)},
            "augmentations": {
                "jpeg_q_range": [72, 96],
                "jpeg_prob": 0.5,
                "random_resized_crop_scale": [0.65, 1.0],
                "hflip_prob": 0.5,
                "color_jitter": [0.08, 0.08, 0.08, 0.02],
            },
        },
        "splits": {
            "inner_train": len(inner_train),
            "inner_val": len(inner_val),
            "test": len(test_df),
            "inner_val_fraction_of_train": round(len(inner_val) / max(1, len(train_full)), 4),
            "inner_train_class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in inner_train["target"].value_counts().sort_index().items()},
            "inner_val_class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in inner_val["target"].value_counts().sort_index().items()},
            "test_class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in test_df["target"].value_counts().sort_index().items()},
        },
        "history": history,
        "internal_val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_q80_shortcut_audit": test_q80_metrics,
        "external_eval_v1": ext_v1,
        "external_eval_v2": ext_v2,
        "casia2_stress_resaved": stress,
    }

    args.output_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.output_metrics.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ai-expert] Saved metrics to {args.output_metrics}")

    print("\n=== HELD-OUT TEST SUMMARY (dataset_10k_v4) ===")
    print(
        f"Acc={test_metrics['accuracy']:.4f} MacroF1={test_metrics['macro_f1']:.4f} "
        f"AI_ROC_AUC={test_metrics['ai_roc_auc']:.5f} AI_PR_AUC={test_metrics['ai_pr_auc']:.5f} "
        f"RealVsAI_AUC={test_metrics['real_vs_ai_roc_auc']:.5f}"
    )
    for cname, cm in test_metrics["per_class"].items():
        print(
            f"  {cname:20s}: P={cm['precision']:.4f} R={cm['recall']:.4f} "
            f"F1={cm['f1']:.4f} (n={cm['support']})"
        )
    tc = test_metrics["ai_at_calibrated_threshold"]
    print(
        f"  At ai_threshold={ai_threshold:.2f}: AI P={tc['ai_precision']:.4f} R={tc['ai_recall']:.4f} "
        f"F1={tc['ai_f1']:.4f} | real_false_AI={tc['real_false_ai_count']}/{tc['real_total']} "
        f"({tc['real_false_ai_rate']:.4f}) | classic_false_AI={tc['classic_false_ai_count']}/{tc['classic_total']} "
        f"({tc['classic_false_ai_rate']:.4f})"
    )
    print("\n=== EXTERNAL & STRESS FALSE-AI SUMMARY ===")
    for name, block in (
        ("external_eval_v1", ext_v1),
        ("external_eval_v2", ext_v2),
        ("casia2_stress_resaved", stress),
    ):
        ov = block.get("overall", {})
        print(
            f"  {name:22s}: false_AI={ov.get('false_ai_count')}/{ov.get('n')} "
            f"({ov.get('false_ai_rate', 0.0):.4f}) mean_p_ai={ov.get('mean_p_ai', 0.0):.4f} "
            f"pred={ov.get('pred_class_counts')}"
        )


if __name__ == "__main__":
    main()
