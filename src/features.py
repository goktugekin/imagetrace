"""ImageTrace V3 için 13 temel, 8 ORB/SIFT ve 12 yeni adli özelliği çıkarır."""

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


FEATURE_SCHEMA_VERSION = "3.0"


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


class FeaturesV2(FeaturesV1):
    orb_keypoint_count: int
    orb_match_count: int
    orb_inlier_count: int
    orb_inlier_ratio: float
    sift_keypoint_count: int
    sift_match_count: int
    sift_inlier_count: int
    sift_inlier_ratio: float


class Features(FeaturesV2):
    ela_mq_peak_contrast: float
    ela_mq_std_spread: float
    ela_mq_q75_q95_ratio: float
    chroma_ela_max_block: float
    chroma_ela_peak_ratio: float
    chroma_noise_var_ratio: float
    bag_peak_strength: float
    bag_std: float
    srm_noise_p95_p10_ratio: float
    srm_noise_block_cv: float
    kp_cluster_compactness: float
    kp_clustered_inlier_count: int


FEATURE_NAMES_V1 = tuple(FeaturesV1.__annotations__)
FEATURE_NAMES_V2 = tuple(FeaturesV2.__annotations__)
FEATURE_NAMES = tuple(Features.__annotations__)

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

_EPS = 1e-6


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
        "noise_block_var_ratio": float(np.max(variances) / (np.min(variances) + _EPS)),
        "edge_density": cv2.countNonZero(edges) / edges.size,
        "white_ratio": cv2.countNonZero(mask) / mask.size,
        "contour_count": len(areas),
        "largest_contour_ratio": max(areas, default=0.0) / mask.size,
    }
    if not all(math.isfinite(value) for value in features.values()):
        raise ValueError(f"Sonlu olmayan özellik değeri hesaplandı ({image_path}).")
    return features


def _v3_signal_features(
    v3: ip.V3Maps,
    kp: keypoint_features.DetailedKeypointResult,
    image_path: str,
) -> dict[str, float | int]:
    mq_contrasts = []
    mq_stds = []
    for q in ip.MQ_QUALITIES:
        bm = ip.block_values(v3.mq_ela_maps[q], np.mean)
        bm_std = float(np.std(bm))
        bm_contrast = float((np.max(bm) - np.median(bm)) / (bm_std + 0.1))
        mq_contrasts.append(bm_contrast)
        mq_stds.append(bm_std)

    ela_mq_peak_contrast = float(max(mq_contrasts))
    ela_mq_std_spread = float(max(mq_stds) - min(mq_stds))
    ela_mq_q75_q95_ratio = float(
        np.mean(v3.mq_ela_maps[75], dtype=np.float64)
        / (np.mean(v3.mq_ela_maps[95], dtype=np.float64) + _EPS)
    )

    chroma_bm = ip.block_values(v3.chroma_ela_map, np.mean)
    chroma_ela_max_block = float(np.max(chroma_bm))
    chroma_ela_peak_ratio = float(
        chroma_ela_max_block / (np.mean(v3.chroma_ela_map, dtype=np.float64) + _EPS)
    )
    cn = v3.chroma_noise_variances
    chroma_noise_var_ratio = float(
        np.percentile(cn, 95) / (np.percentile(cn, 10) + 1.0)
    )

    bag_bm = ip.block_values(v3.bag_map, np.mean)
    bag_peak_strength = float(np.max(bag_bm) - np.median(bag_bm))
    bag_std = float(np.std(bag_bm))

    srm = v3.srm_noise_variances
    srm_noise_p95_p10_ratio = float(
        np.percentile(srm, 95) / (np.percentile(srm, 10) + 1.0)
    )
    srm_noise_block_cv = float(np.std(srm) / (np.mean(srm) + _EPS))

    v3_feats: dict[str, float | int] = {
        "ela_mq_peak_contrast": ela_mq_peak_contrast,
        "ela_mq_std_spread": ela_mq_std_spread,
        "ela_mq_q75_q95_ratio": ela_mq_q75_q95_ratio,
        "chroma_ela_max_block": chroma_ela_max_block,
        "chroma_ela_peak_ratio": chroma_ela_peak_ratio,
        "chroma_noise_var_ratio": chroma_noise_var_ratio,
        "bag_peak_strength": bag_peak_strength,
        "bag_std": bag_std,
        "srm_noise_p95_p10_ratio": srm_noise_p95_p10_ratio,
        "srm_noise_block_cv": srm_noise_block_cv,
        "kp_cluster_compactness": float(kp.cluster_compactness),
        "kp_clustered_inlier_count": len(kp.clustered_pairs),
    }
    if not all(math.isfinite(float(value)) for value in v3_feats.values()):
        raise ValueError(f"Sonlu olmayan V3 özellik değeri hesaplandı ({image_path}).")
    return v3_feats


def extract_features_v1(image_path: str) -> FeaturesV1:
    """Önceden eğitilmiş 13 sütunlu modeller için eski sözleşme."""
    raw, structure = ip.run_pipeline(image_path)
    return _base_features(raw, structure, image_path)


def extract_features_v2(image_path: str) -> FeaturesV2:
    """Önceden eğitilmiş 21 sütunlu modeller için V2 sözleşmesi."""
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


def extract_features(image_path: str) -> Features:
    """Görüntüyü bir kez oku, FEATURE_NAMES sırasıyla 33 sonlu sayı döndür."""
    raw, structure = ip.run_pipeline(image_path)
    base = _base_features(raw, structure, image_path)
    kp = keypoint_features.measure_detailed(raw.image_bgr)
    v3_maps = ip.analyze_v3_maps(raw.image_bgr)
    v3_feats = _v3_signal_features(v3_maps, kp, image_path)

    result: Features = {
        **base,
        "orb_keypoint_count": kp.orb.keypoints,
        "orb_match_count": kp.orb.matches,
        "orb_inlier_count": kp.orb.inliers,
        "orb_inlier_ratio": kp.orb.inlier_ratio,
        "sift_keypoint_count": kp.sift.keypoints,
        "sift_match_count": kp.sift.matches,
        "sift_inlier_count": kp.sift.inliers,
        "sift_inlier_ratio": kp.sift.inlier_ratio,
        **v3_feats,
    }
    if not all(math.isfinite(float(value)) for value in result.values()):
        raise ValueError(f"Sonlu olmayan özellik değeri hesaplandı ({image_path}).")
    return result
