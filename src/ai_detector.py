"""Uzman 2: ConvNeXt-Tiny 3-class deep visual detector for ImageTrace V4.

Classes:
    0: real
    1: classic_manipulated
    2: ai_generated
"""

from __future__ import annotations

import threading
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CLASS_NAMES: tuple[str, ...] = ("real", "classic_manipulated", "ai_generated")
MODEL_ARCH: str = "convnext_tiny"
DEFAULT_IMG_SIZE: int = 256
DEFAULT_AI_THRESHOLD: float = 0.60
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = _REPO_ROOT / "models" / "ai_expert.pt"

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, int, str], dict[str, Any]] = {}


def build_ai_model(pretrained: bool = False):
    """Build a torchvision ConvNeXt-Tiny with a 3-class classification head."""
    import torch.nn as nn
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

    weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, len(CLASS_NAMES))
    return model


def build_eval_transform(img_size: int = DEFAULT_IMG_SIZE):
    """Deterministic RGB ImageNet-normalized transform matching validation."""
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    return transforms.Compose(
        [
            transforms.Resize(
                (int(img_size), int(img_size)),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _resolve_device(device: str | Any | None) -> str:
    import torch

    if device is not None:
        return str(torch.device(device))
    return "cuda" if torch.cuda.is_available() else "cpu"


def _to_pil_rgb(image_bgr_or_rgb: Any, *, is_bgr: bool) -> Image.Image:
    if isinstance(image_bgr_or_rgb, Image.Image):
        return image_bgr_or_rgb.convert("RGB")

    arr = np.asarray(image_bgr_or_rgb)
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            rgb = np.repeat(arr, 3, axis=2)
        elif channels == 3:
            rgb = arr[..., ::-1] if is_bgr else arr
        elif channels == 4:
            rgb = arr[..., 2::-1] if is_bgr else arr[..., :3]
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(f"Unsupported image array shape: {arr.shape}")

    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    rgb = np.ascontiguousarray(rgb)
    return Image.fromarray(rgb, mode="RGB")


def _unavailable_result(ai_threshold: float = DEFAULT_AI_THRESHOLD) -> dict[str, Any]:
    return {
        "p_real": 0.0,
        "p_classic": 0.0,
        "p_ai": 0.0,
        "pred_class": "unavailable",
        "ai_threshold": float(ai_threshold),
        "available": False,
    }


def load_ai_expert(
    model_path: str | Path = Path("models/ai_expert.pt"),
    device: str | Any | None = None,
) -> dict[str, Any] | None:
    """Safely load and cache the trained Uzman 2 ConvNeXt-Tiny bundle.

    Returns ``None`` gracefully if the checkpoint file does not exist or cannot
    be loaded. Cache entries are invalidated automatically when ``mtime_ns``
    changes.
    """
    path = Path(model_path)
    if not path.is_file():
        return None

    try:
        resolved_path = path.resolve()
        mtime_ns = resolved_path.stat().st_mtime_ns
    except OSError:
        return None

    try:
        import torch
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        warnings.warn(f"PyTorch unavailable for AI expert: {exc}", RuntimeWarning, stacklevel=2)
        return None

    device_str = _resolve_device(device)
    cache_key = (str(resolved_path), int(mtime_ns), device_str)

    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

    try:
        try:
            ckpt = torch.load(resolved_path, map_location="cpu", weights_only=True)
        except Exception:
            ckpt = torch.load(resolved_path, map_location="cpu", weights_only=False)

        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
            class_names = tuple(str(x) for x in ckpt.get("class_names", CLASS_NAMES))
            img_size = int(ckpt.get("img_size", DEFAULT_IMG_SIZE))
            ai_threshold = float(ckpt.get("ai_threshold", DEFAULT_AI_THRESHOLD))
            classic_threshold = float(ckpt.get("classic_threshold", 0.72))
            model_arch = str(ckpt.get("model_arch", MODEL_ARCH))
            val_metrics = ckpt.get("val_metrics", {})
        elif isinstance(ckpt, dict):
            state_dict = ckpt
            class_names = CLASS_NAMES
            img_size = DEFAULT_IMG_SIZE
            ai_threshold = DEFAULT_AI_THRESHOLD
            classic_threshold = 0.72
            model_arch = MODEL_ARCH
            val_metrics = {}
        else:
            raise ValueError("Unsupported AI expert checkpoint format.")

        if len(class_names) != len(CLASS_NAMES):
            raise ValueError(f"Expected {len(CLASS_NAMES)} classes, got {len(class_names)}.")

        model = build_ai_model(pretrained=False)
        model.load_state_dict(state_dict, strict=True)
        target_device = torch.device(device_str)
        model.to(target_device)
        model.eval()

        bundle: dict[str, Any] = {
            "model": model,
            "device": str(target_device),
            "class_names": class_names,
            "img_size": img_size,
            "ai_threshold": ai_threshold,
            "classic_threshold": classic_threshold,
            "model_arch": model_arch,
            "val_metrics": val_metrics,
            "transform": build_eval_transform(img_size),
            "model_path": str(resolved_path),
            "mtime_ns": int(mtime_ns),
        }
    except (OSError, RuntimeError, ValueError, EOFError, KeyError) as exc:
        warnings.warn(f"Failed to load AI expert from {resolved_path}: {exc}", RuntimeWarning, stacklevel=2)
        return None

    with _CACHE_LOCK:
        stale_keys = [k for k in _MODEL_CACHE if k[0] == str(resolved_path) and k[2] == device_str]
        for k in stale_keys:
            _MODEL_CACHE.pop(k, None)
        _MODEL_CACHE[cache_key] = bundle

    return bundle


def predict_ai_expert(
    image_bgr_or_rgb: Any,
    model_bundle: dict[str, Any] | None,
    *,
    is_bgr: bool = True,
) -> dict[str, Any]:
    """Run deterministic 3-class inference on a single BGR/RGB image."""
    if not model_bundle or "model" not in model_bundle:
        return _unavailable_result()

    import torch

    model = model_bundle["model"]
    device = torch.device(model_bundle.get("device", "cpu"))
    class_names = tuple(model_bundle.get("class_names", CLASS_NAMES))
    img_size = int(model_bundle.get("img_size", DEFAULT_IMG_SIZE))
    ai_threshold = float(model_bundle.get("ai_threshold", DEFAULT_AI_THRESHOLD))
    classic_threshold = float(model_bundle.get("classic_threshold", 0.72))
    transform = model_bundle.get("transform") or build_eval_transform(img_size)

    pil_img = _to_pil_rgb(image_bgr_or_rgb, is_bgr=is_bgr)
    tensor = transform(pil_img).unsqueeze(0).to(device, non_blocking=(device.type == "cuda"))

    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits.float(), dim=-1)[0].detach().cpu().numpy()

    p_real = float(probs[0])
    p_classic = float(probs[1])
    p_ai = float(probs[2])
    pred_idx = int(np.argmax(probs))
    pred_class = str(class_names[pred_idx])

    return {
        "p_real": p_real,
        "p_classic": p_classic,
        "p_ai": p_ai,
        "pred_class": pred_class,
        "ai_threshold": ai_threshold,
        "classic_threshold": classic_threshold,
        "available": True,
    }


__all__ = [
    "CLASS_NAMES",
    "DEFAULT_AI_THRESHOLD",
    "DEFAULT_IMG_SIZE",
    "DEFAULT_MODEL_PATH",
    "MODEL_ARCH",
    "build_ai_model",
    "build_eval_transform",
    "load_ai_expert",
    "predict_ai_expert",
]
