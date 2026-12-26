"""Learned human face/body region edit detector & 64x64 mask localizer (Uzman 3).

Architecture (resnet34_fpn3_srm_aux6):
    - Pretrained ResNet-34 encoder (multi-scale features c1..c5).
    - Fixed high-frequency SRM/Laplacian residual branch (4 kernels x 3 RGB = 12 ch)
      downsampled to 64x64 and fused with a learnable gate to expose subtle skin
      smoothing, Liquify warp resampling, and boundary seams.
    - Lightweight 3-stage FPN/UNet decoder fusing c5 (8x8) -> c4 (16x16)
      -> c3 (32x32) -> c2+c1+hf (64x64).
    - Multi-task heads:
        * aux_mask_logits:   (B, 6, 64, 64) per-organ spatial edit logits
        * mask_logits:       (B, 1, 64, 64) unified spatial edit logits (max over 6 organs)
        * edit_logits:       (B, 6) multi-label logits over EDIT_TYPES
        * global_edit_logit: (B, 1) binary "locally edited?" logit
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

EDIT_TYPES: tuple[str, ...] = ("eyes", "nose", "lips", "skin", "waist", "background")
DEFAULT_IMG_SIZE = 256
DEFAULT_MASK_SIZE = 64
DEFAULT_EDIT_THRESHOLD = 0.50
DEFAULT_TYPE_THRESHOLD = 0.45
MODEL_ARCH = "resnet34_fpn3_srm_aux6"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _conv_bn_relu(in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def _build_srm_kernels() -> torch.Tensor:
    """Return 4 classic fixed 3x3 high-pass forensic filters repeated depthwise for 3 RGB channels -> (12, 1, 3, 3)."""
    laplacian = np.array(
        [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
        dtype=np.float32,
    ) / 4.0
    horiz_2nd = np.array(
        [[0.0, 0.0, 0.0], [-1.0, 2.0, -1.0], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    ) / 2.0
    vert_2nd = np.array(
        [[0.0, -1.0, 0.0], [0.0, 2.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=np.float32,
    ) / 2.0
    srm_cross = np.array(
        [[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]],
        dtype=np.float32,
    ) / 4.0
    base = np.stack([laplacian, horiz_2nd, vert_2nd, srm_cross], axis=0)  # (4, 3, 3)
    # Depthwise conv with groups=3 expects (3*4, 1, 3, 3) arranged per input channel.
    kernels = np.tile(base, (3, 1, 1))[:, None, :, :]
    return torch.from_numpy(kernels.astype(np.float32))


class HighFreqForensicStem(nn.Module):
    """Fixed depthwise high-pass residual filters followed by a lightweight stem to 64x64."""

    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        self.register_buffer("srm_weight", _build_srm_kernels(), persistent=False)
        self.stem = nn.Sequential(
            _conv_bn_relu(12, 32, kernel_size=3, stride=2, padding=1),      # 256 -> 128
            _conv_bn_relu(32, 64, kernel_size=3, stride=2, padding=1),      # 128 -> 64
            _conv_bn_relu(64, out_dim, kernel_size=3, stride=1, padding=1), # 64 -> 64
        )
        self.gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.srm_weight.to(dtype=x.dtype, device=x.device)
        res = F.conv2d(x, w, bias=None, stride=1, padding=1, groups=3)
        res = torch.clamp(res, -4.0, 4.0)
        return self.stem(res) * self.gate.to(dtype=x.dtype)


class RegionExpertNet(nn.Module):
    """Multi-task ResNet-34 + SRM residual branch + 3-stage FPN/UNet localizer."""

    def __init__(
        self,
        num_edit_types: int = len(EDIT_TYPES),
        fpn_dim: int = 128,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        backbone = resnet34(weights=weights)

        # Encoder stages for 256x256 input:
        # c1: 64x128x128, c2: 64x64x64, c3: 128x32x32, c4: 256x16x16, c5: 512x8x8
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # High-frequency forensic stem (256 -> 64)
        self.hf_stem = HighFreqForensicStem(out_dim=fpn_dim)

        # Lateral projections into FPN width
        self.lat5 = nn.Conv2d(512, fpn_dim, kernel_size=1, bias=False)
        self.lat4 = nn.Conv2d(256, fpn_dim, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(128, fpn_dim, kernel_size=1, bias=False)
        self.lat2 = nn.Conv2d(64, fpn_dim, kernel_size=1, bias=False)
        # Preserve fine pixel phase from c1 (128x128 -> 64x64) for subtle organ warps
        self.c1_to_64 = _conv_bn_relu(64, fpn_dim, kernel_size=3, stride=2, padding=1)

        # 3-stage FPN/UNet refinement blocks (16x16, 32x32, 64x64)
        self.smooth4 = nn.Sequential(_conv_bn_relu(fpn_dim, fpn_dim), _conv_bn_relu(fpn_dim, fpn_dim))
        self.smooth3 = nn.Sequential(_conv_bn_relu(fpn_dim, fpn_dim), _conv_bn_relu(fpn_dim, fpn_dim))
        self.smooth2 = nn.Sequential(_conv_bn_relu(fpn_dim, fpn_dim), _conv_bn_relu(fpn_dim, fpn_dim))

        # Per-organ spatial mask head -> (B, num_edit_types, 64, 64)
        # Separating organ channels stops large background masks (71% area) from
        # drowning out tiny eye/nose/lip masks (~0.7% area).
        self.aux_mask_head = nn.Sequential(
            _conv_bn_relu(fpn_dim, 96, kernel_size=3, padding=1),
            nn.Dropout2d(p=0.10),
            _conv_bn_relu(96, 64, kernel_size=3, padding=1),
            nn.Conv2d(64, num_edit_types, kernel_size=1),
        )

        # Global binary edit head -> (B, 1)
        global_in = 512 + fpn_dim + fpn_dim + (num_edit_types * 2)
        self.global_head = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(global_in, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(128, 1),
        )

        # Multi-label edit type head -> (B, num_edit_types)
        edit_in = 512 + fpn_dim + fpn_dim + (num_edit_types * 2)
        self.edit_head = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(edit_in, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(256, num_edit_types),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        c1 = self.stem(x)                   # (B, 64, 128, 128)
        c2 = self.layer1(self.maxpool(c1))  # (B, 64, 64, 64)
        c3 = self.layer2(c2)                # (B, 128, 32, 32)
        c4 = self.layer3(c3)                # (B, 256, 16, 16)
        c5 = self.layer4(c4)                # (B, 512, 8, 8)
        hf = self.hf_stem(x)                # (B, fpn_dim, 64, 64)

        # 3-stage top-down FPN/UNet decoding to 64x64
        p5 = self.lat5(c5)
        p4 = self.smooth4(F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False) + self.lat4(c4))
        p3 = self.smooth3(F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False) + self.lat3(c3))
        c2_fused = self.lat2(c2) + self.c1_to_64(c1) + hf
        p2 = self.smooth2(F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False) + c2_fused)

        aux_mask_logits = self.aux_mask_head(p2)              # (B, 6, 64, 64)
        mask_logits = aux_mask_logits.amax(dim=1, keepdim=True)  # (B, 1, 64, 64)

        gap_c5 = c5.mean(dim=(-2, -1))
        gap_p2 = p2.mean(dim=(-2, -1))
        gmp_p2 = p2.amax(dim=(-2, -1))

        # Float32 pooling for bfloat16 AMP stability
        aux_prob_f32 = torch.sigmoid(aux_mask_logits.float())
        mask_prob_f32 = aux_prob_f32.amax(dim=1, keepdim=True)
        aux_max = aux_prob_f32.amax(dim=(-2, -1)).to(dtype=p2.dtype)
        aux_mean = aux_prob_f32.mean(dim=(-2, -1)).to(dtype=p2.dtype)

        p2_f32 = p2.float()
        masked_num = (p2_f32 * mask_prob_f32).sum(dim=(-2, -1))
        masked_den = mask_prob_f32.sum(dim=(-2, -1)) + 1.0
        masked_p2 = (masked_num / masked_den).to(dtype=p2.dtype)

        global_feat = torch.cat([gap_c5, gap_p2, gmp_p2, aux_max, aux_mean], dim=1)
        edit_feat = torch.cat([gap_c5, gmp_p2, masked_p2, aux_max, aux_mean], dim=1)

        global_edit_logit = self.global_head(global_feat)
        edit_logits = self.edit_head(edit_feat)

        return {
            "mask_logits": mask_logits,
            "aux_mask_logits": aux_mask_logits,
            "edit_logits": edit_logits,
            "global_edit_logit": global_edit_logit,
        }


def build_region_model(
    pretrained: bool = False,
    num_edit_types: int = len(EDIT_TYPES),
) -> RegionExpertNet:
    """Build the RegionExpertNet multi-task localizer."""
    return RegionExpertNet(num_edit_types=num_edit_types, pretrained=pretrained)


def preprocess_rgb_for_region(rgb_u8: np.ndarray, img_size: int = DEFAULT_IMG_SIZE) -> np.ndarray:
    """Resize RGB uint8 image to (img_size, img_size) and apply ImageNet normalization (CHW float32)."""
    h, w = rgb_u8.shape[:2]
    interp = cv2.INTER_AREA if (h > img_size or w > img_size) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb_u8, (img_size, img_size), interpolation=interp)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1)).astype(np.float32, copy=False)


def _to_rgb_u8(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.ndim == 2:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    elif image_bgr.shape[2] == 4:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def _select_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_region_expert(
    model_path: Path | str = Path("models/region_expert.pt"),
    device: str | torch.device | None = None,
) -> dict[str, Any] | None:
    """Safely load the trained region expert bundle. Returns None if file is missing or invalid."""
    path = Path(model_path)
    if not path.is_file():
        return None
    resolved_device = _select_device(device)
    try:
        try:
            ckpt = torch.load(path, map_location=resolved_device, weights_only=True)
        except Exception:
            ckpt = torch.load(path, map_location=resolved_device, weights_only=False)
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            return None

        edit_types = tuple(str(x) for x in ckpt.get("edit_types", EDIT_TYPES))
        img_size = int(ckpt.get("img_size", DEFAULT_IMG_SIZE))
        mask_size = int(ckpt.get("mask_size", DEFAULT_MASK_SIZE))
        edit_threshold = float(ckpt.get("edit_threshold", DEFAULT_EDIT_THRESHOLD))
        type_threshold = float(ckpt.get("type_threshold", DEFAULT_TYPE_THRESHOLD))
        global_logit_temp = float(ckpt.get("global_logit_temp", 1.0))
        global_logit_bias = float(ckpt.get("global_logit_bias", 0.0))
        raw_per_type = ckpt.get("per_type_thresholds")
        per_type_thresholds = (
            {str(k): float(v) for k, v in raw_per_type.items()}
            if isinstance(raw_per_type, dict)
            else {name: type_threshold for name in edit_types}
        )

        model = build_region_model(pretrained=False, num_edit_types=len(edit_types))
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(resolved_device)
        model.eval()

        return {
            "model": model,
            "device": resolved_device,
            "img_size": img_size,
            "mask_size": mask_size,
            "edit_types": edit_types,
            "edit_threshold": edit_threshold,
            "type_threshold": type_threshold,
            "global_logit_temp": global_logit_temp,
            "global_logit_bias": global_logit_bias,
            "per_type_thresholds": per_type_thresholds,
            "val_metrics": dict(ckpt.get("val_metrics", {})),
            "model_arch": str(ckpt.get("model_arch", MODEL_ARCH)),
            "model_path": str(path),
        }
    except Exception:
        return None


def _empty_result(
    edit_types: tuple[str, ...] = EDIT_TYPES,
    hw: tuple[int, int] = (0, 0),
    edit_threshold: float = DEFAULT_EDIT_THRESHOLD,
) -> dict[str, Any]:
    h, w = int(hw[0]), int(hw[1])
    return {
        "edit_prob": 0.0,
        "edit_types": {name: 0.0 for name in edit_types},
        "mask_map": np.zeros((max(h, 0), max(w, 0)), dtype=np.float32),
        "top_edits": [],
        "edit_threshold": float(edit_threshold),
        "available": False,
    }


def predict_region_expert(
    image_bgr: np.ndarray,
    model_bundle: dict[str, Any] | None,
) -> dict[str, Any]:
    """Run human face/body edit localization on a BGR image.

    Returns:
        {
            "edit_prob": float,
            "edit_types": {name: float},
            "mask_map": np.ndarray float32 (H, W) in [0, 1],
            "top_edits": list[tuple[str, float]],
            "available": bool,
        }
    """
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0 or image_bgr.ndim < 2:
        return _empty_result()

    h, w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    if model_bundle is None or "model" not in model_bundle:
        return _empty_result(hw=(h, w))

    edit_types = tuple(model_bundle.get("edit_types", EDIT_TYPES))
    img_size = int(model_bundle.get("img_size", DEFAULT_IMG_SIZE))
    edit_threshold = float(model_bundle.get("edit_threshold", DEFAULT_EDIT_THRESHOLD))
    type_threshold = float(model_bundle.get("type_threshold", DEFAULT_TYPE_THRESHOLD))
    global_logit_temp = float(model_bundle.get("global_logit_temp", 1.0))
    global_logit_bias = float(model_bundle.get("global_logit_bias", 0.0))
    per_type_thr = model_bundle.get("per_type_thresholds") or {}
    device = model_bundle.get("device", torch.device("cpu"))
    model: nn.Module = model_bundle["model"]

    try:
        rgb = _to_rgb_u8(image_bgr)
        chw = preprocess_rgb_for_region(rgb, img_size=img_size)
        tensor = torch.from_numpy(chw).unsqueeze(0).to(device, non_blocking=False)

        with torch.inference_mode():
            outputs = model(tensor)
            raw_global_logit = outputs["global_edit_logit"].float()
            cal_global_logit = (raw_global_logit + global_logit_bias) / max(1e-4, global_logit_temp)
            edit_prob = float(torch.sigmoid(cal_global_logit)[0, 0].item())
            edit_probs_arr = torch.sigmoid(outputs["edit_logits"].float())[0].cpu().numpy().astype(np.float32)
            if "aux_mask_logits" in outputs:
                aux_probs = torch.sigmoid(outputs["aux_mask_logits"].float())[0].cpu().numpy().astype(np.float32)
                # Gate each organ mask by its predicted edit probability:
                # P(pixel edited) = max_k P(edit_k | x) * P(pixel in mask_k | edit_k, x).
                # Keeps clean faces quiet while preserving sharp peaks on edited regions.
                mask_64 = (aux_probs * edit_probs_arr[:, None, None]).max(axis=0)
            else:
                mask_64 = torch.sigmoid(outputs["mask_logits"].float())[0, 0].cpu().numpy().astype(np.float32)

        edit_map = {name: float(np.clip(p, 0.0, 1.0)) for name, p in zip(edit_types, edit_probs_arr)}
        sorted_edits = sorted(edit_map.items(), key=lambda kv: kv[1], reverse=True)
        top_edits = [
            (k, v)
            for k, v in sorted_edits
            if v >= float(per_type_thr.get(k, type_threshold))
        ]
        if not top_edits and edit_prob >= edit_threshold and sorted_edits and sorted_edits[0][1] >= 0.30:
            top_edits = [sorted_edits[0]]

        mask_64 = np.clip(mask_64, 0.0, 1.0)
        mask_hw = cv2.resize(mask_64, (w, h), interpolation=cv2.INTER_CUBIC)
        mask_hw = np.clip(mask_hw, 0.0, 1.0).astype(np.float32, copy=False)

        return {
            "edit_prob": float(np.clip(edit_prob, 0.0, 1.0)),
            "edit_types": edit_map,
            "mask_map": mask_hw,
            "top_edits": top_edits,
            "edit_threshold": edit_threshold,
            "available": True,
        }
    except Exception:
        return _empty_result(edit_types=edit_types, hw=(h, w), edit_threshold=edit_threshold)
