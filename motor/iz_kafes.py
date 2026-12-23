"""Düzenli yama araması. Geometriyi sabit açılarda ve farklı ölçeklerde doğrula."""
import cv2
import numpy as np
from iz_geometri import verify

def descriptors(gray):
    h, w = gray.shape
    y, x = np.mgrid[18:h - 18:6, 18:w - 18:6]
    locations = np.stack([x.ravel(), y.ravel()], axis=1).astype(np.int32)
    offsets = np.arange(-15, 16, 5)
    idx = (locations[:, 1] * w + locations[:, 0])[:, None] + (offsets[:, None] * w + offsets).ravel()
    a = cv2.GaussianBlur(gray, (11, 11), 2.3).ravel()[idx].astype(np.float32)
    avg = a.mean(axis=1, keepdims=True)
    std = a.std(axis=1, keepdims=True)
    keep = std[:, 0] >= 3
    d = np.hstack(((a - avg) / (std + 1), avg / 10, std / 6))
    return (locations[keep].astype(np.float32), d[keep])

def peaks(gray):
    xy, d = descriptors(gray)
    if len(d) < 10:
        return
    cv2.setRNGSeed(98)
    index = cv2.flann_Index(d, dict(algorithm=1, trees=3))
    for scale in (1.0, 0.9, 0.8, 0.67, 0.5):
        if min(gray.shape) * scale < 64:
            continue
        if scale == 1:
            pts, z = (xy, d)
        else:
            pts, z = descriptors(cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        if not len(pts):
            continue
        for turn in range(4) if scale == 1 else [0]:
            if turn:
                desc = z.copy()
                desc[:, :49] = np.rot90(z[:, :49].reshape(-1, 7, 7), turn, (1, 2)).reshape(-1, 49)
            else:
                desc = z
            ids, dist = index.knnSearch(desc, 4, params=dict(checks=20))
            source = (pts + 0.5) / scale - 0.5
            dist[((xy[ids] - source[:, None]) ** 2).sum(axis=2) < 38 ** 2] = np.inf
            order = np.argsort(dist, axis=1)
            best = order[:, 0]
            ar = np.arange(len(pts))
            d0 = dist[ar, best]
            keep = (d0 < 12) & (d0 < dist[ar, order[:, 1]] * 0.75)
            if keep.sum() < 7:
                continue
            a = source[keep]
            b = xy[ids[ar, best]][keep]
            r = cv2.getRotationMatrix2D((0.0, 0.0), turn * 90.0, scale)[:, :2]
            offsets = b - a @ r.T
            buckets = np.rint(offsets / 6).astype(np.int32)
            bins, labels, counts = np.unique(buckets, axis=0, return_inverse=True, return_counts=True)
            for i in np.argsort(-counts)[:4]:
                if counts[i] < 7:
                    break
                sel = labels.ravel() == i
                yield (int(counts[i]), a[sel], b[sel], np.column_stack((r, np.median(offsets[sel], axis=0))))

def analyze(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    best = (dict(score=0, n=0, area=0, angle=0.0, scale=1.0), np.zeros_like(gray, bool), [])
    if min(h, w) < 64:
        return best
    for count, a, b, m in sorted(peaks(gray), key=lambda p: -p[0])[:16]:
        a = a[:250]
        b = b[:250]
        shifted = cv2.warpAffine(gray, m, (w, h))
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(shifted, gray, b.copy(), None, winSize=(21, 21), maxLevel=0)
        shift = moved - b
        keep = (ok.ravel() > 0) & (np.linalg.norm(shift, axis=1) < 6)
        if keep.sum() < 7:
            continue
        delta = np.median(shift[keep], axis=0)
        keep &= np.linalg.norm(shift - delta, axis=1) < 0.65
        if keep.sum() < 7:
            continue
        m[:, 2] += delta
        if np.max(abs(np.rint(m[:, 2]) - m[:, 2])) < 0.15:
            m[:, 2] = np.rint(m[:, 2])
        b = b[keep]
        a = (b - m[:, 2]) @ np.linalg.inv(m[:, :2]).T
        ans = verify(gray, m, a, b, np.ones(len(b)) * 0.5)
        if ans is None:
            continue
        stats, mask, links = ans
        n = stats['points']
        quality = stats['core'] / max(1, int(mask.sum()))
        score = round(min(40, n) + min(30, stats['core'] / 70) + min(30, quality * 90), 3)
        if score > best[0]['score']:
            best = (dict(score=score, n=n, area=int(mask.sum()), angle=round(float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))), 2), scale=round(float(np.linalg.norm(m[:, 0])), 3)), mask, links)
    return best
