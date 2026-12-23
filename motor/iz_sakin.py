"""Düşük dokulu kopyalar için geniş bağlamlı yama araması."""
import numpy as np
import cv2

def patches(img):
    h, w = img.shape[:2]
    y, x = np.mgrid[32:h - 32:8, 32:w - 32:8]
    coords = np.column_stack([x.ravel(), y.ravel()]).astype(np.int32)
    offs = np.arange(-24, 25, 8)
    idx = (coords[:, 1] * w + coords[:, 0])[:, None] + (offs[:, None] * w + offs).ravel()
    small = cv2.blur(img, (7, 7)).reshape(-1, 3)[idx].astype(np.float32)
    mu = small.mean(axis=1, keepdims=True)
    std = small.std(axis=1).mean(axis=1)
    ok = (std > 1.8) & (std < 45)
    patch = ((small - mu) / (std[:, None, None] + 2)).reshape(len(coords), 147)
    data = np.column_stack([patch, mu[:, 0] / 5, std / 4])
    return (coords[ok], data[ok])

def analyze(im):
    h, w = im.shape[:2]
    best = (dict(conf=0, area=0, agreements=0), np.zeros((h, w), bool), [])
    if min(h, w) < 120:
        return best
    points, des = patches(im)
    if len(des) < 8:
        return best
    cv2.setRNGSeed(211)
    index = cv2.flann_Index(des, dict(algorithm=1, trees=3))
    sm = cv2.GaussianBlur(im, (7, 7), 1.6)
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    for scale in (1.0, 0.8, 0.67):
        if min(h, w) * scale < 76:
            continue
        src, z = (points, des) if scale == 1 else patches(cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        if len(src) < 5:
            continue
        for turns in range(4) if scale == 1 else [0]:
            d = z.copy()
            d[:, :147] = np.rot90(z[:, :147].reshape(-1, 7, 7, 3), turns, (1, 2)).reshape(-1, 147)
            ids, cost = index.knnSearch(d, 5, params=dict(checks=30))
            a = (src + 0.5) / scale - 0.5
            cost[((points[ids] - a[:, None]) ** 2).sum(axis=2) < 64 ** 2] = np.inf
            i = np.arange(len(src))
            k = cost.argmin(axis=1)
            b = points[ids[i, k]]
            keep = cost[i, k] < 27
            if keep.sum() < 5:
                continue
            mat = cv2.getRotationMatrix2D((0, 0), 90 * turns, scale)
            offsets = b - a @ mat[:, :2].T
            vals, labels, counts = np.unique(np.rint(offsets[keep] / 8).astype(int), axis=0, return_counts=True, return_inverse=True)
            for j in np.argsort(-counts)[:3]:
                if counts[j] < 5:
                    break
                target = b[keep][labels.ravel() == j]
                source = a[keep][labels.ravel() == j]
                center = np.median(target, axis=0)
                anchor = np.linalg.norm(target - center, axis=1).argmin()
                xx, yy = target[anchor]
                if xx < 34 or yy < 34 or xx + 34 > w or (yy + 34 > h):
                    continue
                mat[:, 2] = np.median(offsets[keep][labels.ravel() == j], axis=0)
                m = mat.copy()
                m[:, 2] -= (xx - 34, yy - 34)
                local = cv2.warpAffine(sm, m, (69, 69))
                template = sm[yy - 24:yy + 25, xx - 24:xx + 25]
                _, _, (u, v), _ = cv2.minMaxLoc(cv2.matchTemplate(local, template, cv2.TM_SQDIFF))
                mat[:, 2] -= (u - 10, v - 10)
                aligned = cv2.warpAffine(sm, mat, (w, h))
                err = cv2.absdiff(sm, aligned).mean(axis=2, dtype=np.float32)
                mae = cv2.blur(err, (25, 25))
                if mae[yy, xx] > 2.2:
                    continue
                warped = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
                x = gray.astype(np.float32)
                y = warped.astype(np.float32)

                def blur(t):
                    return cv2.blur(t, (21, 21))
                sx = np.maximum(0, blur(x * x) - blur(x) ** 2)
                sy = np.maximum(0, blur(y * y) - blur(y) ** 2)
                corr = (blur(x * y) - blur(x) * blur(y)) / (np.sqrt(sx * sy) + 0.001)
                ok = (mae < 2.25) & (corr > 0.8) & (sx > 2.25) & (sy > 2.25)
                n, cc, shape, _ = cv2.connectedComponentsWithStats(ok.astype(np.uint8))
                l = cc[yy, xx]
                if l == 0 or shape[l, 4] < 900:
                    continue
                hit = cc == l
                a1 = hit[target[:, 1], target[:, 0]].sum()
                if a1 < 4:
                    continue
                area = int(hit.sum())
                if area > 0.2 * w * h:
                    continue
                other = cv2.warpAffine(hit.astype(np.uint8), mat, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
                if (hit & other).sum() > 0.2 * area:
                    continue
                cov = float(np.median(corr[hit]))
                val = float(np.median(mae[hit]))
                confidence = round(25 * min(1, area / 3500) + 25 * min(1, a1 / 15) + 25 * max(0, 1 - val / 2.25) + 25 * max(0, (cov - 0.8) / 0.2), 3)
                if confidence > best[0]['conf']:
                    best = (dict(conf=float(confidence), area=area, agreements=int(a1)), hit | other, [(tuple(map(int, p)), tuple(map(int, q))) for p, q in zip(source, target) if hit[q[1], q[0]]])
    return best
