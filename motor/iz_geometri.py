"""RootSIFT eşleşmelerinden birden çok afin dönüşümü çıkar ve dokuyla doğrula."""
import cv2
import numpy as np

def pairs(gray):
    key, d = cv2.SIFT_create(nfeatures=3500, contrastThreshold=0.015, edgeThreshold=14).detectAndCompute(gray, None)
    if d is None or len(d) < 10:
        return []
    x = np.float32([k.pt for k in key])
    d = np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1))
    cv2.setRNGSeed(371)
    index = cv2.flann_Index(d, dict(algorithm=1, trees=4))
    ids, dist = index.knnSearch(d, 10, params=dict(checks=80))
    dist[((x[ids] - x[:, None]) ** 2).sum(axis=2) < 32 ** 2] = np.inf
    a = np.arange(len(x))
    b = np.argmin(dist, axis=1)
    j = ids[a, b]
    best = dist[a, b]
    dist[((x[ids] - x[j, None]) ** 2).sum(axis=2) < 4 ** 2] = np.inf
    second = dist.min(axis=1)
    keep = (best < 0.52 ** 2) & (best < 0.91 ** 2 * second) & np.isfinite(second)
    seen = set()
    result = []
    for i in np.argsort(best):
        if not keep[i]:
            continue
        k = j[i]
        u, v = sorted((tuple((x[i] / 3).astype(int)), tuple((x[k] / 3).astype(int))))
        if (u, v) in seen:
            continue
        seen.add((u, v))
        result.append([*x[i], *x[k], np.sqrt(best[i] / max(second[i], 1e-09))])
    return result

def models(rows):
    data = np.float32(rows)
    for _ in range(5):
        if len(data) < 4:
            break
        x, y = (data[:, :2], data[:, 2:4])
        src, dst = (np.vstack((x, y)), np.vstack((y, x)))
        mat, chosen = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4.5, maxIters=3500, confidence=0.998)
        if mat is None:
            break

        def errors(m):
            return np.linalg.norm(src @ m[:, :2].T + m[:, 2] - dst, axis=1)
        err = errors(mat)
        idx = np.arange(len(data)) + len(data) * err.reshape(2, -1).argmin(axis=0)
        ok = err[idx] < 5
        if ok.sum() < 4:
            break
        seed = idx[ok]
        if len(seed) >= 5:
            full, support = cv2.estimateAffine2D(src[seed], dst[seed], ransacReprojThreshold=1.8)
            if full is not None and support.sum() >= 4 and (np.linalg.norm(full[:, :2] - mat[:, :2]) < 0.4):
                mat = full
        err = errors(mat)
        idx = np.arange(len(data)) + len(data) * err.reshape(2, -1).argmin(axis=0)
        valid = err[idx] < 2.4
        ratios = data[valid, 4]
        data = data[~(ok | valid)]
        if valid.sum() < 4:
            continue
        a, b = (src[idx[valid]], dst[idx[valid]])
        scales = np.linalg.svd(mat[:, :2], compute_uv=False)
        if scales.min() < 0.32 or scales.max() > 3 or scales.max() / scales.min() > 1.65:
            continue
        if cv2.contourArea(cv2.convexHull(b)) < 60:
            continue
        shift = np.median(b - a, axis=0).round()
        if np.percentile(np.linalg.norm(b - a - shift, axis=1), 80) < 0.45:
            mat = np.column_stack((np.eye(2), shift))
        yield (mat, a, b, ratios)

def verify(gray, m, a, b, ratios):
    h, w = gray.shape
    l, t = np.maximum(0, np.floor(b.min(axis=0) - 88).astype(int))
    r, d = np.minimum((w, h), np.ceil(b.max(axis=0) + 89).astype(int))
    local = m.copy()
    local[:, 2] -= (l, t)
    x = cv2.warpAffine(gray, local, (int(r - l), int(d - t))).astype(np.float32)
    y = gray[t:d, l:r].astype(np.float32)

    def avg(v):
        return cv2.blur(v, (11, 11))

    def std(v):
        return np.sqrt(np.maximum(0, avg(v * v) - avg(v) ** 2))
    sx, sy = (std(x), std(y))
    corr = (avg(x * y) - avg(x) * avg(y)) / (sx * sy + 0.1)
    u = x - cv2.GaussianBlur(x, (7, 7), 1.3)
    v = y - cv2.GaussianBlur(y, (7, 7), 1.3)
    detail = avg(u * v) / (np.sqrt(np.maximum(0, avg(u * u) * avg(v * v))) + 0.04)
    mae = avg(np.abs(x - y))
    valid = (corr > 0.84) & (detail > 0.53) & (mae < np.minimum(19, 4 + 0.45 * sy)) & (sy > 3) & (sx > 3)
    pts = np.rint(b - [l, t]).astype(int)
    seeds = np.zeros_like(valid, np.uint8)
    seeds[pts[:, 1], pts[:, 0]] = 1
    valid &= cv2.distanceTransform(1 - seeds, cv2.DIST_L2, 5) < 75
    n, cc, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    labels = cc[pts[:, 1], pts[:, 0]]
    use = (np.bincount(labels, minlength=n) >= 2) & (stats[:, 4] >= 120)
    use[0] = False
    good = use[labels]
    count = len(np.unique(pts[good] // 5, axis=0))
    if count < 3:
        return
    region = use[cc] & valid
    core = region & (corr > 0.96) & (detail > 0.78) & (mae < 8)
    if core.sum() < 70:
        return
    target = np.zeros(gray.shape, bool)
    target[t:d, l:r] = region
    source = cv2.warpAffine(target.astype(np.uint8), m, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
    if (target & source).sum() > 0.25 * min(target.sum(), source.sum()):
        return
    med = float(np.median(ratios[good]))
    score = round(25 * min(count / 10, 1) + 25 * min(core.sum() / 1200, 1) + 25 * np.clip((0.91 - med) / 0.48, 0, 1) + 25 * core.sum() / region.sum(), 3)
    pairs = [(tuple(map(int, p)), tuple(map(int, q))) for p, q in zip(a[good], b[good])]
    return (dict(score=float(score), points=count, core=int(core.sum()), ratio=round(med, 4)), target | source, pairs)

def analyze(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    best = (dict(score=0.0, points=0, core=0, ratio=1.0), np.zeros_like(gray, bool), [])
    for model in models(pairs(gray)):
        candidate = verify(gray, *model)
        if candidate and candidate[0]['score'] > best[0]['score']:
            best = candidate
    return best
