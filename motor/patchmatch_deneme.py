"""Aynı görüntüde öteleme arayan, seyrek ızgaralı PatchMatch deneyi."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from analiz_motoru import advanced_heatmap as hm

def search(gray, seed=2026):
    h, w = gray.shape
    step = max(6, int(np.ceil(np.sqrt(h * w / 12000))))
    y, x = np.mgrid[8:h - 8:step, 8:w - 8:step].astype(np.int32)
    rng = np.random.default_rng(seed)
    samples = np.arange(-6, 7, 3, dtype=np.int32)
    delta = (samples[:, None] * w + samples).ravel()
    flat = cv2.GaussianBlur(gray, (3, 3), 0.8).ravel()
    src = flat[(y * w + x)[..., None] + delta].astype(np.int16)
    best = np.full(x.shape, 10000, np.int32)
    dx, dy = (np.zeros_like(x), np.zeros_like(y))

    def offer(u, v):
        ok = (u >= 8) & (u < w - 8) & (v >= 8) & (v < h - 8) & ((u - x) ** 2 + (v - y) ** 2 >= 40 ** 2)
        idx = np.nonzero(ok & (best > 0))
        target = flat[(v[idx] * w + u[idx])[:, None] + delta]
        cost = np.abs(src[idx] - target).sum(axis=1, dtype=np.int32)
        take = cost < best[idx]
        pos = tuple((i[take] for i in idx))
        best[pos] = cost[take]
        dx[pos], dy[pos] = (u[pos] - x[pos], v[pos] - y[pos])
    for _ in range(3):
        offer(rng.integers(8, w - 8, x.shape, dtype=np.int32), rng.integers(8, h - 8, x.shape, dtype=np.int32))
    for direction in (1, -1, 1, -1):
        for jump in (1, 2, 4):
            for axis in (0, 1):
                shift = direction * jump
                u = x + np.roll(dx, shift, axis)
                v = y + np.roll(dy, shift, axis)
                border = slice(0, shift) if shift > 0 else slice(shift, None)
                u[(border, slice(None)) if axis == 0 else (slice(None), border)] = -1
                offer(u, v)
        radius = max(h, w)
        while radius:
            a, b = rng.integers(-radius, radius + 1, (2, *x.shape), dtype=np.int32)
            offer(x + dx + a, y + dy + b)
            radius //= 2
    return (x, y, dx, dy, best)

def analyze(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    empty = np.zeros_like(gray, bool)
    if min(gray.shape) < 32 or gray.std() < 1:
        return (dict(alarm=0, support=0, area=0), empty, [])
    x, y, dx, dy, cost = search(gray)
    flip = (dy < 0) | (dy == 0) & (dx < 0)
    moves = np.stack([dx, dy], axis=-1)
    start = np.stack([x, y], axis=-1)
    start[flip] += moves[flip]
    moves[flip] *= -1
    good = cost <= 25 * 5
    offsets, labels, counts = np.unique(moves[good], axis=0, return_inverse=True, return_counts=True)
    starts = start[good]
    detail = gray.astype(np.float32) - cv2.GaussianBlur(gray, (5, 5), 1.1)
    top = 0
    for k in np.argsort(-counts)[:12]:
        if counts[k] < 6:
            break
        pairs = []
        for a in np.unique(starts[labels.ravel() == k], axis=0):
            b = a + offsets[k]

            def patch(im, p):
                i, j = p
                return im[j - 7:j + 8, i - 7:i + 8]
            u, v = (patch(detail, a), patch(detail, b))
            if min(u.std(), v.std()) < 1.5:
                continue
            sim = np.sum(u * v) / (np.linalg.norm(u) * np.linalg.norm(v))
            if sim >= 0.86 and cv2.absdiff(patch(image, a), patch(image, b)).mean() <= 4:
                pairs.append((tuple(map(int, a)), tuple(map(int, b))))
        links = hm.sample_links(pairs, limit=12)
        top = max(top, len(links))
        if len(links) < 5:
            continue
        aligned = hm.align(gray, pairs, refined=True)
        mask = hm.grow(gray.shape, aligned, 0.32, 60)
        supported = hm.sample_links(hm.supported(pairs, aligned, mask))
        if len(supported) >= 5 and mask.sum() >= 400:
            return (dict(alarm=1, support=len(supported), area=int(mask.sum())), mask, supported)
    return (dict(alarm=0, support=top, area=0), empty, [])
