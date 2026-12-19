"""Aynı görüntüdeki uzak ORB ve SIFT eşleşmelerinin sayısal özeti."""
from typing import NamedTuple

import cv2
import numpy as np


class MatchStats(NamedTuple):
    keypoints: int
    matches: int
    inliers: int
    inlier_ratio: float


def _candidate_pairs(points, descriptors, *, sift):
    """Önceki ORB ve SIFT deneylerinde seçilen uzaklık ve oran eşiklerini uygula."""
    if descriptors is None or len(descriptors) < 2:
        return []
    norm, limit, ratio = (cv2.NORM_L2, 300, .78) if sift else (cv2.NORM_HAMMING, 58, .84)
    coords = [(round(p.pt[0]), round(p.pt[1])) for p in points]
    matcher = cv2.BFMatcher(norm)
    neighbors = matcher.knnMatch(descriptors, descriptors, k=min(12, len(descriptors)))
    pairs = {}
    for i, row in enumerate(neighbors):
        a = coords[i]
        distant = []
        for match in row:
            b = coords[match.trainIdx]
            if (a[0]-b[0])**2 + (a[1]-b[1])**2 < 40**2:
                continue
            # SIFT aynı konumu farklı yönlerde birden fazla kez tanımlayabilir.
            if sift and distant and distant[0][1] == b:
                continue
            distant.append((match.distance, b))
            if len(distant) == 2:
                break
        if not distant:
            continue
        distance, b = distant[0]
        if distance > limit or (len(distant) == 2 and distance >= ratio*distant[1][0]):
            continue
        pair = tuple(sorted((a, b)))
        pairs[pair] = min(distance, pairs.get(pair, np.inf))
    return sorted(pairs, key=lambda pair: (pairs[pair], pair))


def _inlier_count(pairs):
    """İki yöndeki dönüşümü dene, aynı hücredeki desteği tekrar sayma."""
    if len(pairs) < 4:
        return 0
    a, b = np.asarray(pairs, dtype=np.float32).transpose(1, 0, 2)
    src, dst = np.vstack((a, b)), np.vstack((b, a))
    transform, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=3000, confidence=.995, refineIters=10)
    if transform is None or inliers is None or not .4 <= np.linalg.norm(transform[:, 0]) <= 2.5:
        return 0
    errors = np.linalg.norm(src @ transform[:, :2].T + transform[:, 2] - dst, axis=1)
    valid = (inliers.ravel() != 0) & (errors <= 3.)
    occupied = set()
    count = 0
    for i, pair in enumerate(pairs):
        if valid[i] or valid[i + len(pairs)]:
            cells = {(x // 5, y // 5) for x, y in pair}
            if not cells & occupied:
                occupied.update(cells)
                count += 1
    return count if count >= 4 else 0


def _measure(gray, *, sift):
    if sift:
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("SIFT desteği olan bir OpenCV kurulumu gerekiyor.")
        detector = cv2.SIFT_create(nfeatures=6000, contrastThreshold=.04)
    else:
        detector = cv2.ORB_create(nfeatures=6000, fastThreshold=7, edgeThreshold=16)
    points, descriptors = detector.detectAndCompute(gray, None)
    pairs = _candidate_pairs(points, descriptors, sift=sift)
    count = _inlier_count(pairs)
    return MatchStats(len(points), len(pairs), count, count / len(pairs) if pairs else 0.)


def measure(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Çok küçük görüntülerde OpenCV'nin ORB piramidi sıfır boyuta düşebilir.
    # 16 piksellik kenar payıyla geçerli ORB noktası zaten oluşamaz.
    orb = MatchStats(0, 0, 0, 0.) if min(gray.shape) <= 32 else _measure(gray, sift=False)
    return orb, _measure(gray, sift=True)
