"""Aynı görüntüdeki uzak ORB ve SIFT eşleşmelerinin sayısal ve mekânsal kümelenme özeti."""
from __future__ import annotations

import math
from typing import NamedTuple

import cv2
import numpy as np


Point2D = tuple[int, int]
PointPair = tuple[Point2D, Point2D]

_ORB_NFEATURES = 3000
_SIFT_NFEATURES = 3000
_FLANN_MIN_DESCRIPTORS = 12
_MIN_PAIR_DISTANCE_SQ = 40 ** 2
_CELL_SIZE = 5
_MIN_CLUSTER_PAIRS = 4
_MIN_NEIGHBORS = 2


class MatchStats(NamedTuple):
    keypoints: int
    matches: int
    inliers: int
    inlier_ratio: float


class DetailedKeypointResult(NamedTuple):
    orb: MatchStats
    sift: MatchStats
    inlier_pairs: tuple[PointPair, ...]
    clustered_pairs: tuple[PointPair, ...]
    cluster_compactness: float


def _create_matcher(descriptor_count: int, *, sift: bool):
    if sift and descriptor_count >= _FLANN_MIN_DESCRIPTORS:
        cv2.setRNGSeed(0)
        index_params = {"algorithm": 1, "trees": 5}  # FLANN_INDEX_KDTREE
        search_params = {"checks": 50}
        return cv2.FlannBasedMatcher(index_params, search_params)
    norm = cv2.NORM_L2 if sift else cv2.NORM_HAMMING
    return cv2.BFMatcher(norm)


def _candidate_pairs(points, descriptors, *, sift: bool) -> list[PointPair]:
    """Uzak ORB/SIFT aday eşleşmelerini FLANN (SIFT) veya BFMatcher (ORB) ile bul."""
    if descriptors is None or len(descriptors) < 2:
        return []
    limit, ratio = (300.0, 0.78) if sift else (58.0, 0.84)
    coords = [(round(p.pt[0]), round(p.pt[1])) for p in points]
    desc = descriptors.astype(np.float32, copy=False) if sift else descriptors
    matcher = _create_matcher(len(desc), sift=sift)
    k = min(12, len(desc))
    neighbors = matcher.knnMatch(desc, desc, k=k)
    pairs: dict[PointPair, float] = {}
    for i, row in enumerate(neighbors):
        a = coords[i]
        ax, ay = a
        distant = []
        for match in row:
            b = coords[match.trainIdx]
            dx = ax - b[0]
            dy = ay - b[1]
            if dx * dx + dy * dy < _MIN_PAIR_DISTANCE_SQ:
                continue
            # SIFT aynı konumu farklı yönlerde birden fazla kez tanımlayabilir.
            if sift and distant and distant[0][1] == b:
                continue
            distant.append((float(match.distance), b))
            if len(distant) == 2:
                break
        if not distant:
            continue
        distance, b = distant[0]
        if distance > limit or (len(distant) == 2 and distance >= ratio * distant[1][0]):
            continue
        pair: PointPair = (a, b) if a <= b else (b, a)
        prev = pairs.get(pair)
        if prev is None or distance < prev:
            pairs[pair] = distance
    return sorted(pairs, key=lambda pair: (pairs[pair], pair))


def _inlier_details(pairs: list[PointPair]) -> tuple[int, tuple[PointPair, ...]]:
    """İki yöndeki dönüşümü dene, aynı hücredeki desteği tekrar sayma."""
    if len(pairs) < 4:
        return 0, ()
    arr = np.asarray(pairs, dtype=np.float32)
    a, b = arr[:, 0, :], arr[:, 1, :]
    src, dst = np.vstack((a, b)), np.vstack((b, a))
    cv2.setRNGSeed(0)
    transform, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=3000, confidence=0.995, refineIters=10,
    )
    if transform is None or inliers is None:
        return 0, ()
    scale = float(np.linalg.norm(transform[:, 0]))
    if not 0.4 <= scale <= 2.5:
        return 0, ()
    errors = np.linalg.norm(src @ transform[:, :2].T + transform[:, 2] - dst, axis=1)
    valid = (inliers.ravel() != 0) & (errors <= 3.0)

    n = len(pairs)
    occupied: set[tuple[int, int]] = set()
    kept: list[PointPair] = []
    for i, (pa, pb) in enumerate(pairs):
        fwd = bool(valid[i])
        rev = bool(valid[i + n])
        if not (fwd or rev):
            continue
        cells = {(pa[0] // _CELL_SIZE, pa[1] // _CELL_SIZE), (pb[0] // _CELL_SIZE, pb[1] // _CELL_SIZE)}
        if cells & occupied:
            continue
        occupied.update(cells)
        kept.append((pa, pb) if fwd else (pb, pa))
    if len(kept) < 4:
        return 0, ()
    return len(kept), tuple(kept)


def _cluster_inlier_pairs(
    inlier_pairs: tuple[PointPair, ...],
    image_shape: tuple[int, int],
) -> tuple[tuple[PointPair, ...], float]:
    """Doğal tekrar gürültüsünü (tuğla/yaprak) ele, sıkı kaynak-hedef kümelerini ayır."""
    if len(inlier_pairs) < _MIN_CLUSTER_PAIRS:
        return (), 0.0

    height, width = image_shape
    min_side = max(1.0, float(min(height, width)))
    diag = max(1.0, math.hypot(float(width), float(height)))
    radius_sq = max(24.0, 0.14 * min_side) ** 2

    pts = np.asarray(inlier_pairs, dtype=np.float32)
    src = pts[:, 0, :]
    dst = pts[:, 1, :]

    # Hem kaynak hem hedef alanda aynı yarıçap içinde komşuluk şartı.
    src_d2 = np.sum((src[:, None, :] - src[None, :, :]) ** 2, axis=2)
    dst_d2 = np.sum((dst[:, None, :] - dst[None, :, :]) ** 2, axis=2)
    adj = (src_d2 <= radius_sq) & (dst_d2 <= radius_sq)
    np.fill_diagonal(adj, False)
    neighbor_counts = adj.sum(axis=1)

    mask = neighbor_counts >= _MIN_NEIGHBORS
    clustered_idx = np.flatnonzero(mask)
    if clustered_idx.size < _MIN_CLUSTER_PAIRS:
        return (), 0.0

    clustered = tuple(inlier_pairs[int(i)] for i in clustered_idx)
    src_c = src[clustered_idx]
    dst_c = dst[clustered_idx]

    survival_ratio = float(len(clustered)) / float(len(inlier_pairs))
    src_spread = float(np.sqrt(np.mean(np.sum((src_c - src_c.mean(axis=0)) ** 2, axis=1))))
    dst_spread = float(np.sqrt(np.mean(np.sum((dst_c - dst_c.mean(axis=0)) ** 2, axis=1))))
    norm_spread = 0.5 * (src_spread + dst_spread) / max(0.35 * diag, 1.0)
    spatial_tight = float(np.clip(1.0 - norm_spread, 0.0, 1.0))
    compactness = float(np.clip(survival_ratio * (0.35 + 0.65 * spatial_tight), 0.0, 1.0))
    if not math.isfinite(compactness):
        return (), 0.0
    return clustered, compactness


def _merge_pairs(*groups: tuple[PointPair, ...]) -> tuple[PointPair, ...]:
    """ORB ve SIFT çiftlerini hücre bazında tekilleştirip birleştir."""
    occupied: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    merged: list[PointPair] = []
    for group in groups:
        for pa, pb in group:
            c1 = (pa[0] // _CELL_SIZE, pa[1] // _CELL_SIZE)
            c2 = (pb[0] // _CELL_SIZE, pb[1] // _CELL_SIZE)
            key = (c1, c2) if c1 <= c2 else (c2, c1)
            if key in occupied:
                continue
            occupied.add(key)
            merged.append((pa, pb))
    return tuple(merged)


def _measure_detailed_single(gray: np.ndarray, *, sift: bool) -> tuple[MatchStats, tuple[PointPair, ...]]:
    if sift:
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("SIFT desteği olan bir OpenCV kurulumu gerekiyor.")
        detector = cv2.SIFT_create(nfeatures=_SIFT_NFEATURES, contrastThreshold=0.04)
    else:
        detector = cv2.ORB_create(nfeatures=_ORB_NFEATURES, fastThreshold=7, edgeThreshold=16)
    points, descriptors = detector.detectAndCompute(gray, None)
    pairs = _candidate_pairs(points, descriptors, sift=sift)
    count, inlier_pairs = _inlier_details(pairs)
    stats = MatchStats(len(points), len(pairs), count, count / len(pairs) if pairs else 0.0)
    return stats, inlier_pairs


def measure_detailed(image_bgr: np.ndarray) -> DetailedKeypointResult:
    """ORB/SIFT istatistiklerini, RANSAC inlier çiftlerini ve kümeli kopyaları döndür."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Çok küçük görüntülerde OpenCV'nin ORB piramidi sıfır boyuta düşebilir.
    if min(gray.shape) <= 32:
        orb_stats, orb_pairs = MatchStats(0, 0, 0, 0.0), ()
    else:
        orb_stats, orb_pairs = _measure_detailed_single(gray, sift=False)
    sift_stats, sift_pairs = _measure_detailed_single(gray, sift=True)

    orb_clustered, orb_comp = _cluster_inlier_pairs(orb_pairs, gray.shape)
    sift_clustered, sift_comp = _cluster_inlier_pairs(sift_pairs, gray.shape)

    all_inliers = _merge_pairs(sift_pairs, orb_pairs)
    all_clustered = _merge_pairs(sift_clustered, orb_clustered)
    compactness = max(sift_comp, orb_comp) if all_clustered else 0.0

    return DetailedKeypointResult(
        orb=orb_stats,
        sift=sift_stats,
        inlier_pairs=all_inliers,
        clustered_pairs=all_clustered,
        cluster_compactness=float(compactness),
    )


def measure(image_bgr: np.ndarray) -> tuple[MatchStats, MatchStats]:
    """Geriye dönük uyumlu (orb, sift) MatchStats çifti döndür."""
    detailed = measure_detailed(image_bgr)
    return detailed.orb, detailed.sift
