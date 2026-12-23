"""Düşük kontrast ve ayna adayları. Geniş alanda ortak ölçek ve açı için örnekleme."""
from sinir_kanit import verify
import numpy as np, cv2

def candidates(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    w = gray.shape[1]
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
    img = clahe.apply(gray)
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.009, edgeThreshold=18)
    cv2.setRNGSeed(909)
    k, d = sift.detectAndCompute(img, None)
    if d is None or len(d) < 8:
        return
    d = np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1))
    coords = np.float32([p.pt for p in k])
    for mirror in (False, True):
        if mirror:
            k2, e = sift.detectAndCompute(cv2.flip(img, 1), None)
            if e is None or len(e) < 8:
                continue
            e = np.sqrt(e / np.maximum(e.sum(axis=1, keepdims=True), 1))
            dest = np.float32([p.pt for p in k2])
            dest[:, 0] = w - 1 - dest[:, 0]
        else:
            dest = coords
            e = d
        tree = cv2.flann_Index(e, dict(algorithm=1, trees=4))
        ids, dist = tree.knnSearch(d, 8, params=dict(checks=50))
        dist[((dest[ids] - coords[:, None]) ** 2).sum(axis=2) < 24 ** 2] = np.inf
        index = np.arange(len(coords))
        choice = ids[index, dist.argmin(axis=1)]
        q = dist.min(axis=1)
        dist[((dest[ids] - dest[choice, None]) ** 2).sum(axis=2) < 16] = np.inf
        alt = dist.min(axis=1)
        good = (q < 0.5 ** 2) & (q < 0.89 * alt) & np.isfinite(alt)
        x = coords[good]
        y = dest[choice[good]]
        ratio = np.sqrt(q[good] / alt[good])
        src = np.vstack((x, y))
        dst = np.vstack((y, x))
        ratio = np.tile(ratio, 2)
        if mirror:
            src[:, 0] = w - 1 - src[:, 0]
        for attempt in range(10):
            if len(src) < 4:
                break
            m, keep = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3.0, maxIters=3500, confidence=0.999)
            if m is None or keep.sum() < 4:
                break
            err = np.linalg.norm(src @ m[:, :2].T + m[:, 2] - dst, axis=1)
            mask = err < 3.5
            if mask.sum() < 4:
                break
            a, b, s = (src[mask], dst[mask], ratio[mask])
            src, dst, ratio = (src[~mask], dst[~mask], ratio[~mask])
            _, unique = np.unique(np.rint(a / 3), axis=0, return_index=True)
            a, b, s = (a[unique], b[unique], s[unique])
            if len(a) < 4 or cv2.contourArea(cv2.convexHull(a)) < 45:
                continue
            if len(a) >= 6:
                alt, yes = cv2.estimateAffine2D(a, b, ransacReprojThreshold=1.7)
                if alt is not None and yes.sum() >= 5 and (np.linalg.norm(alt[:, :2] - m[:, :2]) < 0.4):
                    m = alt
            if not 0.25 < np.linalg.det(m[:, :2]) < 4:
                continue
            if mirror:
                a[:, 0] = w - 1 - a[:, 0]
                m[:, 2] += m[:, 0] * (w - 1)
                m[:, 0] *= -1
            res = verify(im, gray, m, a, b, s, True)
            if res is not None:
                res[0]['mirror'] = int(mirror)
                yield res
