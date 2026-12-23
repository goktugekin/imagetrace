"""PatchMatch adaylarını görüntü içindeki tekrarlar ve ince ayrıntılarla denetle."""
from pathlib import Path
import argparse
import cv2
import numpy as np
import patchmatch_deneme as pm

def third_match(gray, a, b):
    r = min(12, *(min(x, y, gray.shape[1] - 1 - x, gray.shape[0] - 1 - y) for x, y in (a, b)))
    x, y = a
    patch = gray[y - r:y + r + 1, x - r:x + r + 1]
    scores = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
    for x, y in (a, b):
        i, j = (x - r, y - r)
        scores[max(0, j - 18):j + 19, max(0, i - 18):i + 19] = -1
    return float(scores.max())

def analyze(image):
    raw, mask, links = pm.analyze(image)
    stats = dict(raw=raw['alarm'], alarm=0, third=0, detail=0.0, error=None, core=0, reason='no_candidate')
    if not raw['alarm']:
        return (stats, mask, [])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    matches = [third_match(gray, a, b) for a, b in links]
    third = sum((s >= 0.95 for s in matches)) / len(links)
    dx, dy = np.subtract(links[0][1], links[0][0])
    h, w = gray.shape
    left = np.s_[max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)]
    right = np.s_[max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)]
    paired = (mask[left] & mask[right]).astype(np.uint8)
    core = cv2.erode(paired, np.ones((5, 5), np.uint8)).astype(bool)
    stats.update(third=round(third, 4), core=int(core.sum()))
    if core.sum() < 128:
        stats['reason'] = 'small_core'
        return (stats, np.zeros_like(mask), [])
    residual = cv2.Laplacian(gray, cv2.CV_32F).clip(-12, 12)
    u, v = (residual[left][core], residual[right][core])
    detail = float(np.sum(u * v) / max(1.0, np.linalg.norm(u) * np.linalg.norm(v)))
    error = float(cv2.absdiff(image[left], image[right])[core].mean())
    stats.update(detail=round(detail, 5), error=round(error, 5))
    exact = error == 0 and detail > 0.99 and (core.sum() >= 1024)
    repeated = third >= 0.5 and (not exact or sum((s >= 0.995 for s in matches)) * 2 >= len(matches))
    coherent = third == 0 and detail >= 0.5 and (error <= 8)
    if repeated:
        stats['reason'] = 'repetition'
    elif not coherent and (detail < 0.65 or error > 3):
        stats['reason'] = 'weak_detail'
    else:
        stats.update(alarm=1, reason='accepted')
        return (stats, mask, links)
    return (stats, np.zeros_like(mask), [])
