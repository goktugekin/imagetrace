"""Yerel Dense SIFT deneyi. Motorun kararını değiştirmez."""
from pathlib import Path
import argparse
import cv2
import numpy as np
from analiz_motoru import advanced_heatmap as hm

def candidates(gray):
    h, w = gray.shape
    step = max(8, int(np.ceil(np.sqrt(h * w / 16000))))
    points = [cv2.KeyPoint(float(x), float(y), 6.0, 0.0) for y in range(16, h - 16, step) for x in range(16, w - 16, step)]
    if len(points) < 8:
        return []
    points, desc = cv2.SIFT_create().compute(gray, points)
    xy = np.int32([p.pt for p in points])
    valid = desc.any(axis=1)
    xy, desc = (xy[valid], desc[valid])
    if len(desc) < 8:
        return []
    cv2.setRNGSeed(2026)
    tree = cv2.flann_Index(desc, dict(algorithm=1, trees=4))
    idx, dist = tree.knnSearch(desc, 8, params=dict(checks=48))
    dist[((xy[idx] - xy[:, None]) ** 2).sum(axis=2) < 40 ** 2] = np.inf
    i = np.arange(len(xy))
    first, second = np.argsort(dist, axis=1)[:, :2].T
    d, alt = (dist[i, first], dist[i, second])
    keep = np.isfinite(alt) & (d < 0.84 ** 2 * alt) & (d <= 300 ** 2)
    rows = i[keep]
    rows = rows[np.argsort(d[rows])]
    pairs = {}
    for j in rows:
        a, b = (xy[j], xy[idx[j, first[j]]])
        pairs[tuple(sorted((tuple(map(int, a)), tuple(map(int, b)))))] = None
    return list(pairs)

def analyze(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raw = candidates(gray)
    if raw:
        a, b = np.float32(raw).transpose(1, 0, 2)
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray, gray, a.copy(), b.copy(), winSize=(19, 19), maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        good = (ok.ravel() > 0) & (np.linalg.norm(moved - b, axis=1) <= 6)
        raw = [(tuple(map(int, x)), tuple(map(int, np.rint(y)))) for x, y in zip(a[good], moved[good])]
    mask, pairs, alignment = hm.region(gray, raw)
    links = hm.supported(pairs, alignment, mask)
    errors = []
    for (x, y), (u, v) in links:
        left = gray[y - 8:y + 9, x - 8:x + 9]
        right = gray[v - 8:v + 9, u - 8:u + 9]
        if min(left.std(), right.std()) >= 3:
            errors.append(float(cv2.absdiff(left, right).mean()))
    votes = sum((e <= 6 for e in errors))
    stats = dict(candidates=len(raw), supported=len(links), votes=votes, area=int(mask.sum()), alarm=int(votes >= 5 and mask.sum() >= 128))
    return (stats, mask, hm.sample_links(links))
