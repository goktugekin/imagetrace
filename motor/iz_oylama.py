"""Dönüş açısı ve ölçeğe göre kümelenmiş çoklu RootSIFT hipotezleri."""
import cv2
import numpy as np
import iz_geometri as geo

def votes(im):
    key, d = cv2.SIFT_create(nfeatures=4800, contrastThreshold=0.006, edgeThreshold=18).detectAndCompute(im, None)
    if d is None or len(d) < 10:
        return
    x = np.float32([p.pt for p in key])
    angle = np.float32([p.angle for p in key])
    size = np.float32([p.size for p in key])
    d = np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1))
    cv2.setRNGSeed(1024)
    tree = cv2.flann_Index(d, dict(algorithm=1, trees=4))
    ids, dist = tree.knnSearch(d, 10, params=dict(checks=72))
    dist[((x[ids] - x[:, None]) ** 2).sum(axis=2) < 32 ** 2] = np.inf
    i = np.arange(len(x))
    k = dist.argmin(axis=1)
    j = ids[i, k]
    best = dist[i, k]
    dist[((x[ids] - x[j, None]) ** 2).sum(axis=2) < 4 ** 2] = np.inf
    second = dist.min(axis=1)
    good = (best < 0.55 ** 2) & (best < 0.94 ** 2 * second) & np.isfinite(second)
    i = i[good]
    j = j[good]
    ratio = np.sqrt(best[good] / second[good])
    a = (angle[j] - angle[i] + 180) % 360 - 180
    scale = np.log2(size[j] / size[i])
    src = np.vstack([x[i], x[j]])
    dst = np.vstack([x[j], x[i]])
    angle = np.r_[a, -a]
    scale = np.r_[scale, -scale]
    q = np.tile(ratio, 2)
    centers = np.stack((np.round(angle / 15), np.round(scale * 4)), axis=1)
    bins, counts = np.unique(centers, axis=0, return_counts=True)
    ranked = sorted(zip(counts, bins), key=lambda pair: -pair[0])
    taken = np.zeros(len(q), bool)
    for number, center in ranked[:36]:
        if number < 2:
            break
        mask = (np.abs((angle - 15 * center[0] + 180) % 360 - 180) < 16) & (np.abs(scale - center[1] / 4) < 0.25) & ~taken
        if mask.sum() < 4:
            continue
        for attempt in range(3):
            ii = np.where(mask & ~taken)[0]
            if len(ii) < 4:
                break
            m, s = cv2.estimateAffinePartial2D(src[ii], dst[ii], ransacReprojThreshold=3.5, maxIters=1500, confidence=0.995)
            if m is None or s.sum() < 4:
                break
            err = np.linalg.norm(src @ m[:, :2].T + m[:, 2] - dst, axis=1)
            sel = np.where((err < 4) & ~taken)[0]
            if len(sel) < 4:
                break
            taken[sel] = True
            taken[(sel + len(i)) % len(q)] = True
            idx = sel[q[sel].argsort()]
            _, idx2 = np.unique(np.floor(src[idx] / 3), axis=0, return_index=True)
            idx = idx[idx2]
            if len(idx) < 4:
                continue
            x1, x2 = (src[idx], dst[idx])
            if cv2.contourArea(cv2.convexHull(x1)) < 50:
                continue
            if len(idx) >= 6:
                alt, s = cv2.estimateAffine2D(x1, x2, ransacReprojThreshold=1.5)
                if alt is not None and s.sum() >= 5 and (np.linalg.norm(m[:, :2] - alt[:, :2]) < 0.3):
                    m = alt
            scale2 = np.linalg.svd(m[:, :2], compute_uv=False)
            if scale2.min() < 0.3 or scale2.max() > 3:
                continue
            keep = np.linalg.norm(x1 @ m[:, :2].T + m[:, 2] - x2, axis=1) < 2.5
            if keep.sum() < 4:
                continue
            snap = np.rint(m[:, :2])
            shift = np.rint(np.median(x2 - x1 @ snap.T, axis=0))
            if abs(np.linalg.det(snap)) == 1 and np.median(np.linalg.norm(x1 @ snap.T + shift - x2, axis=1)) < 0.45:
                m = np.column_stack([snap, shift])
            yield (m, x1[keep], x2[keep], q[idx[keep]])

def candidates(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for n, (m, a, b, q) in enumerate(votes(gray)):
        if n >= 16:
            break
        ans = geo.verify(gray, m, a, b, q)
        if not ans:
            continue
        stats, mask, pairs = ans
        stats['angle'] = round(float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))), 2)
        stats['scale'] = round(float(np.sqrt(abs(np.linalg.det(m[:, :2])))), 4)
        stats['area'] = int(mask.sum())
        stats['low'] = int((q < 0.5).sum())
        stats['minq'] = round(float(np.percentile(q, 20)), 4)
        stats['fill'] = round(float(stats['core'] / max(stats['area'], 1)), 4)
        yield (stats, mask, pairs)

def strength(s):
    return round(float(s['score'] + min(16, s['low'] * 2) - 42 * s['minq'] - 18 * s['ratio'] + 16 * s['fill']), 4)

def analyze(image):
    best = (dict(strength=0, points=0, area=0, ratio=1, angle=0, scale=1, core=0, score=0, low=0, minq=1, fill=0), np.zeros(image.shape[:2], bool), [])
    for stats, mask, pairs in candidates(image):
        stats['strength'] = strength(stats)
        if stats['strength'] > best[0]['strength']:
            best = (stats, mask, pairs)
    return best
