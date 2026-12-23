"""Yalnız mevcut eşleşmenin çevresini, iki görüntü parçasını hizalayarak genişletir."""
from pathlib import Path
import cv2, numpy as np
from functools import lru_cache
MODEL = Path(__file__).with_name('sinir_model.npz')
cv2.setNumThreads(1)

def warp(x, m, size, back=False):
    return cv2.warpAffine(x, m, size, flags=cv2.INTER_LINEAR | (cv2.WARP_INVERSE_MAP if back else 0))

def prepare(im, heat, warps):
    h, w = heat.shape
    if not len(warps) or not heat.any():
        return
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    seed = (heat > 0).astype('uint8')
    best = 0
    for original in warps[:12]:
        m = original.copy()
        if abs(np.linalg.det(m[:, :2])) < 0.25:
            continue
        if abs(np.linalg.det(m[:, :2])) < 1:
            m = cv2.invertAffineTransform(m)
        pair = warp(seed, m, (w, h)) * seed
        if pair.sum() < 45:
            continue
        ok = pair > 0
        err = cv2.absdiff(g, warp(g, m, (w, h)))
        score = pair.sum() / (6 + np.median(err[ok]))
        if score > best:
            best = score
            matrix = m
            anchor = pair
    if not best:
        return
    m = matrix.copy()
    x, y, bw, bh = cv2.boundingRect(anchor)
    margin = min(120, max(52, int(max(bw, bh) * 0.55)))
    x0, y0 = (max(x - margin, 0), max(y - margin, 0))
    roi = np.s_[y0:min(h, y + bh + margin), x0:min(w, x + bw + margin)]
    m[:, 2] -= [x0, y0]
    dest = g[roi]
    size = dest.shape[::-1]
    pts = cv2.goodFeaturesToTrack(dest, 350, 0.002, 4, mask=anchor[roi])
    if pts is not None and len(pts) >= 6:
        pts = pts[:, 0, :]
        for step in range(3):
            src = warp(g, m, size)
            p, ok, err = cv2.calcOpticalFlowPyrLK(dest, src, pts, None, winSize=(15, 15), maxLevel=0)
            valid = (ok.ravel() > 0) & (np.linalg.norm(p - pts, axis=1) < 3)
            if valid.sum() < 6:
                break
            pre = (p[valid] - m[:, 2]) @ np.linalg.inv(m[:, :2]).T
            reflect = np.sign(np.linalg.det(m[:, :2]))
            pre[:, 0] *= reflect
            new, inliers = cv2.estimateAffinePartial2D(pre, pts[valid], ransacReprojThreshold=0.65, maxIters=500)
            if new is None or inliers.sum() < max(5, 0.4 * valid.sum()):
                break
            new[:, 0] *= reflect
            if np.linalg.norm(new[:, :2] - m[:, :2]) > 0.1:
                break
            test = warp(g, new, size)
            k = anchor[roi] > 0
            if cv2.absdiff(test, dest)[k].mean() > 1.04 * cv2.absdiff(src, dest)[k].mean():
                break
            m = new
    a = warp(im, m, size)
    b = im[roi]
    ok = warp(np.ones_like(g), m, size) > 0
    dist = cv2.distanceTransform(1 - anchor[roi], cv2.DIST_L2, 5)
    zone = ok & (dist < margin)
    return (m, roi, a, b, anchor[roi], dist, zone)

def features(prep):
    m, roi, a, b, anchor, dist, zone = prep
    x = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype('f')
    y = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype('f')
    u = cv2.cvtColor(a, cv2.COLOR_BGR2YCrCb).astype('f')
    v = cv2.cvtColor(b, cv2.COLOR_BGR2YCrCb).astype('f')
    maps = []

    def add(t):
        maps.append(t[zone])
    add(dist)
    add(dist / (np.sqrt(anchor.sum()) + 1))
    diff = abs(u - v)
    luma = diff[:, :, 0]
    color = diff[:, :, 1:].mean(2)
    add(luma)
    add(color)
    for k in (5, 13, 31):

        def avg(t):
            return cv2.blur(t, (k, k))
        add(avg(anchor.astype('f')))
        for f in (luma, color):
            add(avg(f))
            add(avg((f < 7).astype('f')))
        for p, q in [(x, y), (x - cv2.GaussianBlur(x, (7, 7), 1.5), y - cv2.GaussianBlur(y, (7, 7), 1.5))]:
            px = avg(p)
            qy = avg(q)
            sx = np.sqrt(np.maximum(0, avg(p * p) - px * px))
            sy = np.sqrt(np.maximum(0, avg(q * q) - qy * qy))
            add((avg(p * q) - px * qy) / (sx * sy + 0.5))
            add(np.minimum(sx, sy))
            add(np.abs(sx - sy) / (sx + sy + 1))
            add(np.abs(px - qy))
            add(avg(np.abs(p - q)) / (1 + sx + sy))
        add(abs(avg(u[:, :, 1]) - avg(v[:, :, 1])) + abs(avg(u[:, :, 2]) - avg(v[:, :, 2])))
    return np.stack(maps, axis=1).astype('f')

@lru_cache
def model():
    with np.load(MODEL, allow_pickle=False) as z:
        return (float(z['bias']), [z['tree' + str(i)] for i in range(int(z['count']))])

def predict(x):
    bias, trees = model()
    score = np.full(len(x), bias)
    for tree in trees:
        stack = [(0, np.arange(len(x)))]
        while stack:
            i, idx = stack.pop()
            if not len(idx):
                continue
            t = tree[i]
            if t['is_leaf']:
                score[idx] += t['value']
            else:
                a = x[idx, t['feature_idx']] <= t['num_threshold']
                stack.extend([(t['left'], idx[a]), (t['right'], idx[~a])])
    return 1 / (1 + np.exp(-score))

def probability(prep):
    zone = prep[-1]
    out = np.zeros(zone.shape, 'f')
    out[zone] = predict(features(prep))
    return cv2.GaussianBlur(out, (5, 5), 1.0)

def extend(heat, prep, prob, cut=0.55):
    m, roi, a, b, anchor, dist, zone = prep
    candidate = (zone & ((prob >= cut) | (anchor > 0))).astype('uint8')
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    close = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(close)
    support = np.bincount(lab[anchor > 0], minlength=n)
    keep = (support >= 8) & (stats[:, 4] <= np.maximum(500, 12 * support))
    keep[0] = False
    part = keep[lab] & zone
    if not part.any():
        return heat
    val = np.where(part, 60 + 130 * prob, 0).astype('uint8')
    back = warp(val, m, heat.shape[::-1], True)
    back[back < 50] = 0
    back[roi] = np.maximum(back[roi], val)
    return np.maximum(heat, back)

def improve(im, heat, warps):
    prep = prepare(im, heat, warps)
    if prep is None:
        return heat
    return extend(heat, prep, probability(prep))
