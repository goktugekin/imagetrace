"""ImageTrace V2 için 13 temel ve 8 ORB/SIFT özelliği çıkarır."""

import math
from typing import TypedDict

import cv2
import numpy as np


if __package__:
    from . import ip_pipeline as ip
    from . import keypoint_features
else:
    import ip_pipeline as ip
    import keypoint_features


class FeaturesV1(TypedDict):
    ela_mean: float
    ela_std: float
    ela_p95: float
    ela_block_std: float
    ela_max_block: float
    ela_max_minus_median: float
    noise_var: float
    noise_block_var_std: float
    noise_block_var_ratio: float
    edge_density: float
    white_ratio: float
    contour_count: int
    largest_contour_ratio: float


class Features(FeaturesV1):
    orb_keypoint_count: int
    orb_match_count: int
    orb_inlier_count: int
    orb_inlier_ratio: float
    sift_keypoint_count: int
    sift_match_count: int
    sift_inlier_count: int
    sift_inlier_ratio: float


FEATURE_NAMES_V1 = tuple(FeaturesV1.__annotations__)
FEATURE_NAMES = tuple(Features.__annotations__)


def _base_features(raw, structure, image_path) -> FeaturesV1:
    ela = np.mean(raw.ela_diff, axis=2, dtype=np.float64)
    means = ip.block_values(ela, np.mean)
    max_block = float(np.max(means))
    variances = raw.noise_variances
    edges = structure.edges
    mask = structure.otsu_mask
    areas = structure.contour_areas

    features: FeaturesV1 = {
        "ela_mean": float(np.mean(ela)),
        "ela_std": float(np.std(ela)),
        "ela_p95": float(np.percentile(ela, 95)),
        "ela_block_std": float(np.std(means)),
        "ela_max_block": max_block,
        "ela_max_minus_median": float(max_block - np.median(means)),
        "noise_var": float(np.mean(variances)),
        "noise_block_var_std": float(np.std(variances)),
        "noise_block_var_ratio": float(np.max(variances) / (np.min(variances) + 1e-6)),
        "edge_density": cv2.countNonZero(edges) / edges.size,
        "white_ratio": cv2.countNonZero(mask) / mask.size,
        "contour_count": len(areas),
        "largest_contour_ratio": max(areas, default=0.0) / mask.size,
    }
    if not all(math.isfinite(value) for value in features.values()):
        raise ValueError(f"Sonlu olmayan özellik değeri hesaplandı ({image_path}).")
    return features


def extract_features_v1(image_path: str) -> FeaturesV1:
    """Önceden eğitilmiş 13 sütunlu modeller için eski sözleşme."""
    raw, structure = ip.run_pipeline(image_path)
    return _base_features(raw, structure, image_path)


def extract_features(image_path: str) -> Features:
    """Görüntüyü bir kez oku, FEATURE_NAMES sırasıyla 21 sonlu sayı döndür."""
    raw, structure = ip.run_pipeline(image_path)
    base = _base_features(raw, structure, image_path)
    orb, sift = keypoint_features.measure(raw.image_bgr)
    return {
        **base,
        "orb_keypoint_count": orb.keypoints,
        "orb_match_count": orb.matches,
        "orb_inlier_count": orb.inliers,
        "orb_inlier_ratio": orb.inlier_ratio,
        "sift_keypoint_count": sift.keypoints,
        "sift_match_count": sift.matches,
        "sift_inlier_count": sift.inliers,
        "sift_inlier_ratio": sift.inlier_ratio,
    }
