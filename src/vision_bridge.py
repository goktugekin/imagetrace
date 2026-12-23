"""Bridge between Emir's pipeline/UI and Goktug's V3 vision modules.

Auto-detects ``src.features`` and ``src.heatmap`` when available; otherwise falls
back to a lightweight deterministic pixel-statistic stub so the ML pipeline and
Streamlit interface can run independently.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

FEATURE_SCHEMA_VERSION = "3.0"

FEATURE_NAMES_V1: tuple[str, ...] = (
    "ela_mean",
    "ela_std",
    "ela_p95",
    "ela_block_std",
    "ela_max_block",
    "ela_max_minus_median",
    "noise_var",
    "noise_block_var_std",
    "noise_block_var_ratio",
    "edge_density",
    "white_ratio",
    "contour_count",
    "largest_contour_ratio",
)

FEATURE_NAMES_V2: tuple[str, ...] = FEATURE_NAMES_V1 + (
    "orb_keypoint_count",
    "orb_match_count",
    "orb_inlier_count",
    "orb_inlier_ratio",
    "sift_keypoint_count",
    "sift_match_count",
    "sift_inlier_count",
    "sift_inlier_ratio",
)

FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES_V2 + (
    "ela_mq_peak_contrast",
    "ela_mq_std_spread",
    "ela_mq_q75_q95_ratio",
    "chroma_ela_max_block",
    "chroma_ela_peak_ratio",
    "chroma_noise_var_ratio",
    "bag_peak_strength",
    "bag_std",
    "srm_noise_p95_p10_ratio",
    "srm_noise_block_cv",
    "kp_cluster_compactness",
    "kp_clustered_inlier_count",
)

FEATURE_GROUPS: dict[str, str] = {
    "ela_mean": "ELA",
    "ela_std": "ELA",
    "ela_p95": "ELA",
    "ela_block_std": "ELA",
    "ela_max_block": "ELA",
    "ela_max_minus_median": "ELA",
    "noise_var": "Gürültü",
    "noise_block_var_std": "Gürültü",
    "noise_block_var_ratio": "Gürültü",
    "edge_density": "Yapısal",
    "white_ratio": "Yapısal",
    "contour_count": "Yapısal",
    "largest_contour_ratio": "Yapısal",
    "orb_keypoint_count": "ORB",
    "orb_match_count": "ORB",
    "orb_inlier_count": "ORB",
    "orb_inlier_ratio": "ORB",
    "sift_keypoint_count": "SIFT",
    "sift_match_count": "SIFT",
    "sift_inlier_count": "SIFT",
    "sift_inlier_ratio": "SIFT",
    "ela_mq_peak_contrast": "Çoklu-ELA",
    "ela_mq_std_spread": "Çoklu-ELA",
    "ela_mq_q75_q95_ratio": "Çoklu-ELA",
    "chroma_ela_max_block": "Kromatik",
    "chroma_ela_peak_ratio": "Kromatik",
    "chroma_noise_var_ratio": "Kromatik",
    "bag_peak_strength": "JPEG-BAG",
    "bag_std": "JPEG-BAG",
    "srm_noise_p95_p10_ratio": "SRM",
    "srm_noise_block_cv": "SRM",
    "kp_cluster_compactness": "Kümelenme",
    "kp_clustered_inlier_count": "Kümelenme",
}

VISUAL_KEYS: tuple[str, ...] = ("original", "ela", "heatmap_overlay")

_EPS = 1e-6
_JPEG_SOI = b"\xff\xd8\xff"


def _load_real_callable(module_name: str, func_name: str) -> Callable[[Any], Any] | None:
    """Import a callable from Goktug's module if present, else return None."""
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    fn = getattr(module, func_name, None)
    return fn if callable(fn) else None


def is_demo_mode() -> bool:
    """Return True when real vision modules are not yet present."""
    has_features = _load_real_callable("src.features", "extract_features") is not None
    has_heatmap = _load_real_callable("src.heatmap", "generate_visuals") is not None
    return not (has_features and has_heatmap)


def get_vision_mode() -> str:
    """Return 'real' when Goktug's modules are active, else 'demo_stub'."""
    return "demo_stub" if is_demo_mode() else "real"


def validate_features(
    features: dict[str, float],
    expected_names: Sequence[str] = FEATURE_NAMES,
) -> dict[str, float]:
    """Validate feature keys, order, and finiteness against expected schema names."""
    if not isinstance(features, dict):
        raise ValueError("Ozellik ciktisi sozluk (dict) formatinda olmalidir.")

    missing = [name for name in expected_names if name not in features]
    if missing:
        raise ValueError(f"Eksik ozellik anahtarlari: {', '.join(missing)}")

    ordered: dict[str, float] = {}
    for name in expected_names:
        try:
            value = float(features[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{name}' ozelligi sayisal degere donusturulemedi.") from exc
        if not math.isfinite(value):
            raise ValueError(f"'{name}' ozelligi sonlu degil (NaN/Inf): {value}")
        ordered[name] = value
    return ordered


def validate_visuals(visuals: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Validate RGB uint8 image contract and shape consistency across panels."""
    if not isinstance(visuals, dict):
        raise ValueError("Gorsel ciktisi sozluk (dict) formatinda olmalidir.")

    missing = [key for key in VISUAL_KEYS if key not in visuals]
    if missing:
        raise ValueError(f"Eksik gorsel panelleri: {', '.join(missing)}")

    expected_shape: tuple[int, ...] | None = None
    validated: dict[str, np.ndarray] = {}
    for key in VISUAL_KEYS:
        arr = visuals[key]
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"'{key}' paneli NumPy dizisi olmalidir.")
        if arr.dtype != np.uint8:
            raise ValueError(f"'{key}' paneli uint8 olmalidir, gelen: {arr.dtype}")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"'{key}' paneli H x W x 3 biciminde olmalidir, gelen: {arr.shape}")
        if expected_shape is None:
            expected_shape = arr.shape
        elif arr.shape != expected_shape:
            raise ValueError(
                f"Tum gorsel panelleri ayni boyutta olmalidir "
                f"('{key}': {arr.shape}, beklenen: {expected_shape})."
            )
        validated[key] = arr
    return validated


def _ensure_jpeg_file(image_path: str | Path) -> Path:
    """Validate that image_path exists, is non-empty, and starts with JPEG SOI bytes."""
    path = Path(image_path)
    if not path.is_file():
        raise ValueError(f"Goruntu dosyasi bulunamadi: {path}")

    with path.open("rb") as fh:
        header = fh.read(len(_JPEG_SOI))
    if not header:
        raise ValueError(f"Goruntu dosyasi bos: {path.name}")
    if not header.startswith(_JPEG_SOI):
        raise ValueError(f"Gecersiz JPEG dosyasi (JPEG basligi bulunamadi): {path.name}")
    return path


def _read_jpeg_bgr(image_path: str | Path) -> np.ndarray:
    """Read a JPEG file strictly via Path.read_bytes() and cv2.imdecode."""
    path = _ensure_jpeg_file(image_path)
    raw_bytes = path.read_bytes()
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError(f"JPEG goruntusu cozulemedi veya bozuk: {path.name}")
    return image_bgr


def _compute_stub_maps(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute lightweight deterministic proxy maps for local deviation and gradient."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smoothed = cv2.boxFilter(gray, ddepth=-1, ksize=(5, 5))
    local_dev = np.abs(gray - smoothed)

    dx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    dy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = 0.5 * (dx + dy)
    return local_dev, grad


def _grid_blocks(arr: np.ndarray, block_size: int = 16) -> list[np.ndarray]:
    """Split a 2D array into non-overlapping blocks, keeping partial edge blocks."""
    height, width = arr.shape
    blocks: list[np.ndarray] = []
    for y in range(0, height, block_size):
        for x in range(0, width, block_size):
            blocks.append(arr[y : y + block_size, x : x + block_size])
    return blocks


def _stub_extract_features(image_path: str | Path) -> dict[str, float]:
    """Compute deterministic placeholder features matching the V3 33-feature schema."""
    image_bgr = _read_jpeg_bgr(image_path)
    local_dev, grad = _compute_stub_maps(image_bgr)

    dev_blocks = _grid_blocks(local_dev)
    grad_blocks = _grid_blocks(grad)

    block_means = np.array([float(b.mean()) for b in dev_blocks], dtype=np.float64)
    block_vars = np.array([float(b.var()) for b in grad_blocks], dtype=np.float64)

    ela_mean = float(local_dev.mean())
    ela_std = float(local_dev.std())
    ela_p95 = float(np.percentile(local_dev, 95))

    ela_block_std = float(block_means.std())
    ela_max_block = float(block_means.max())
    ela_max_minus_median = float(ela_max_block - np.median(block_means))

    noise_var = float(block_vars.mean())
    noise_block_var_std = float(block_vars.std())
    noise_block_var_ratio = float(block_vars.max() / (block_vars.min() + _EPS))

    grad_thresh = max(12.0, float(grad.mean() + grad.std()))
    edge_density = float((grad > grad_thresh).mean())

    dev_thresh = float(local_dev.mean() + local_dev.std())
    binary_mask = (local_dev > dev_thresh).astype(np.uint8)
    white_ratio = float(binary_mask.mean())

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        contour_count = float(len(contours))
        max_area = max(cv2.contourArea(c) for c in contours)
        largest_contour_ratio = float(max_area / float(local_dev.size))
    else:
        contour_count = 0.0
        largest_contour_ratio = 0.0

    return {
        "ela_mean": ela_mean,
        "ela_std": ela_std,
        "ela_p95": ela_p95,
        "ela_block_std": ela_block_std,
        "ela_max_block": ela_max_block,
        "ela_max_minus_median": ela_max_minus_median,
        "noise_var": noise_var,
        "noise_block_var_std": noise_block_var_std,
        "noise_block_var_ratio": noise_block_var_ratio,
        "edge_density": edge_density,
        "white_ratio": white_ratio,
        "contour_count": contour_count,
        "largest_contour_ratio": largest_contour_ratio,
        "orb_keypoint_count": 0.0,
        "orb_match_count": 0.0,
        "orb_inlier_count": 0.0,
        "orb_inlier_ratio": 0.0,
        "sift_keypoint_count": 0.0,
        "sift_match_count": 0.0,
        "sift_inlier_count": 0.0,
        "sift_inlier_ratio": 0.0,
        "ela_mq_peak_contrast": 0.0,
        "ela_mq_std_spread": 0.0,
        "ela_mq_q75_q95_ratio": 0.0,
        "chroma_ela_max_block": 0.0,
        "chroma_ela_peak_ratio": 0.0,
        "chroma_noise_var_ratio": 0.0,
        "bag_peak_strength": 0.0,
        "bag_std": 0.0,
        "srm_noise_p95_p10_ratio": 0.0,
        "srm_noise_block_cv": 0.0,
        "kp_cluster_compactness": 0.0,
        "kp_clustered_inlier_count": 0.0,
    }


def _normalize_to_unit(arr: np.ndarray) -> np.ndarray:
    """Scale array to [0, 1]; map constant arrays to all zeros."""
    arr_min = float(arr.min())
    arr_max = float(arr.max())
    if math.isclose(arr_max, arr_min):
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - arr_min) / (arr_max - arr_min)).astype(np.float32)


def _draw_demo_badge(panel_rgb: np.ndarray, label: str) -> np.ndarray:
    """Draw a subtle top-left DEMO STUB tag if the image is large enough."""
    height, width = panel_rgb.shape[:2]
    if width < 220 or height < 44:
        return panel_rgb
    out = panel_rgb.copy()
    cv2.rectangle(out, (8, 8), (210, 34), (20, 20, 20), thickness=-1)
    cv2.putText(
        out,
        label,
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 220, 80),
        1,
        cv2.LINE_AA,
    )
    return out


def _stub_generate_visuals(image_path: str | Path) -> dict[str, np.ndarray]:
    """Generate three matching RGB uint8 panels marked as DEMO STUB."""
    image_bgr = _read_jpeg_bgr(image_path)
    original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    local_dev, grad = _compute_stub_maps(image_bgr)

    dev_unit = _normalize_to_unit(local_dev)
    grad_unit = _normalize_to_unit(grad)

    ela_gray = np.clip(dev_unit * 255.0, 0, 255).astype(np.uint8)
    ela_rgb = np.repeat(ela_gray[:, :, np.newaxis], 3, axis=2)

    combined = np.clip(0.65 * dev_unit + 0.35 * grad_unit, 0.0, 1.0)
    combined = cv2.GaussianBlur(combined, (11, 11), sigmaX=0)
    combined_u8 = np.clip(combined * 255.0, 0, 255).astype(np.uint8)

    jet_bgr = cv2.applyColorMap(combined_u8, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)

    alpha = (combined * 0.35)[:, :, np.newaxis]
    blended = (
        original_rgb.astype(np.float32) * (1.0 - alpha)
        + jet_rgb.astype(np.float32) * alpha
    )
    overlay_rgb = np.clip(blended, 0, 255).astype(np.uint8)

    return {
        "original": original_rgb,
        "ela": _draw_demo_badge(ela_rgb, "DEMO STUB - ELA"),
        "heatmap_overlay": _draw_demo_badge(overlay_rgb, "DEMO STUB - HEATMAP"),
    }


def extract_features(image_path: str | Path, *, strict_jpeg: bool = True) -> dict[str, float]:
    """Extract and validate the 33 ordered V3 ImageTrace features."""
    if strict_jpeg:
        _ensure_jpeg_file(image_path)
    real_fn = _load_real_callable("src.features", "extract_features")
    raw = real_fn(str(image_path)) if real_fn is not None else _stub_extract_features(image_path)
    return validate_features(raw, expected_names=FEATURE_NAMES)


def extract_features_v2(image_path: str | Path, *, strict_jpeg: bool = True) -> dict[str, float]:
    """Extract and validate the 21 ordered V2 ImageTrace features for ablation."""
    if strict_jpeg:
        _ensure_jpeg_file(image_path)
    real_fn = _load_real_callable("src.features", "extract_features_v2")
    raw = (
        real_fn(str(image_path))
        if real_fn is not None
        else {k: _stub_extract_features(image_path)[k] for k in FEATURE_NAMES_V2}
    )
    return validate_features(raw, expected_names=FEATURE_NAMES_V2)


def extract_features_v1(image_path: str | Path, *, strict_jpeg: bool = True) -> dict[str, float]:
    """Extract and validate the 13 ordered V1 ImageTrace features for ablation."""
    if strict_jpeg:
        _ensure_jpeg_file(image_path)
    real_fn = _load_real_callable("src.features", "extract_features_v1")
    raw = (
        real_fn(str(image_path))
        if real_fn is not None
        else {k: _stub_extract_features(image_path)[k] for k in FEATURE_NAMES_V1}
    )
    return validate_features(raw, expected_names=FEATURE_NAMES_V1)


def generate_visuals(
    image_path: str | Path,
    *,
    strict_jpeg: bool = True,
) -> dict[str, np.ndarray]:
    """Generate and validate original, ELA, and heatmap_overlay RGB uint8 panels."""
    if strict_jpeg:
        _ensure_jpeg_file(image_path)
    real_fn = _load_real_callable("src.heatmap", "generate_visuals")
    raw = real_fn(str(image_path)) if real_fn is not None else _stub_generate_visuals(image_path)
    return validate_visuals(raw)
