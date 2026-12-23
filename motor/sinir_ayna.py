"""JPEG için yerel RootSIFT eşleşmeleri ve yansıma denetimi."""
import cv2
import numpy as np
from sinir_kanit import verify

def proposals(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if min(gray.shape) < 48:
        return
    smooth = cv2.GaussianBlur(gray, (5, 5), 0.8)
    lum = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(6, 6)).apply(smooth)
    kp, d = cv2.SIFT_create(nfeatures=3500, contrastThreshold=0.004, edgeThreshold=15).detectAndCompute(lum, None)
    if d is None or len(d) < 12:
        return
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1))
    xy = np.float32([k.pt for k in kp])
    size = np.float32([k.size for k in kp])
    angle = np.float32([k.angle for k in kp])
    cv2.setRNGSeed(714)
    tree = cv2.flann_Index(d, dict(algorithm=1, trees=4))
    for mirror in (False, True):
        desc = d
        if mirror:
            bins = d.reshape(-1, 4, 4, 8)[:, ::-1, :, :]
            desc = np.ascontiguousarray(bins[..., [0, 7, 6, 5, 4, 3, 2, 1]].reshape(-1, 128))
        ids, dist = tree.knnSearch(desc, 10, params=dict(checks=56))
        dist[((xy[ids] - xy[:, None]) ** 2).sum(2) < 18 ** 2] = np.inf
        best = ids[np.arange(len(d)), dist.argmin(1)]
        error = dist.min(1)
        dist[((xy[ids] - xy[best, None]) ** 2).sum(2) < 5 ** 2] = np.inf
        alt = dist.min(1)
        keep = (error < 0.56 ** 2) & (error < 0.975 ** 2 * alt) & np.isfinite(alt)
        i = np.flatnonzero(keep)
        j = best[i]
        if len(i) < 4:
            continue
        ratio = np.sqrt(error[i] / alt[i])
        i, j = (np.r_[i, j], np.r_[j, i])
        ratio = np.tile(ratio, 2)
        turn = angle[j] + angle[i] - 180 if mirror else angle[j] - angle[i]
        zoom = size[j] / size[i]
        src = xy[i].copy()
        dst = xy[j]
        if mirror:
            src[:, 0] *= -1
        ids = np.argsort(ratio)[:240]
        u = src[:, 0] + 1j * src[:, 1]
        v = dst[:, 0] + 1j * dst[:, 1]
        a = zoom[ids] * np.exp(1j * np.deg2rad(turn[ids]))
        delta = u[None, :] - u[ids, None]
        deviation = np.abs(delta * a[:, None] - (v[None, :] - v[ids, None]))
        votes = (deviation < 4 + np.minimum(10, 0.15 * np.abs(delta))) & (np.abs(delta) < 190)
        used = np.zeros(len(src), bool)
        for _ in range(12):
            counts = votes[:, ~used].sum(1)
            k = counts.argmax()
            if counts[k] < 4:
                break
            sel = np.flatnonzero(votes[k] & ~used)
            votes[k] = False
            sel = sel[ratio[sel].argsort()]
            _, unique = np.unique(np.rint(src[sel] / 3), axis=0, return_index=True)
            sel = sel[unique]
            if len(sel) < 4:
                continue
            mat, status = cv2.estimateAffinePartial2D(src[sel], dst[sel], ransacReprojThreshold=2.6, maxIters=500, confidence=0.995)
            if mat is None or status.sum() < 4:
                continue
            scale = np.linalg.norm(mat[:, 0])
            if not 0.45 < scale < 2.2:
                continue
            residual = np.linalg.norm(src @ mat[:, :2].T + mat[:, 2] - dst, axis=1)
            good = (residual < 3.0) & (np.abs(delta[k]) < 220)
            used |= good | np.roll(good, len(src) // 2)
            idx = np.flatnonzero(good)
            idx = idx[ratio[idx].argsort()]
            _, unique = np.unique(np.rint(src[idx] / 3), axis=0, return_index=True)
            idx = idx[unique]
            if len(idx) < 4 or cv2.contourArea(cv2.convexHull(src[idx])) < 20:
                continue
            if mirror:
                mat[:, 0] *= -1
            result = verify(im, gray, mat, xy[i[idx]], dst[idx], ratio[idx], True)
            if result is None:
                continue
            features, mask = result
            features.update(mirror=int(mirror), reciprocal=float(np.mean((best[i[idx]] == j[idx]) & (best[j[idx]] == i[idx]))), distance=float(np.median(np.linalg.norm(desc[i[idx]] - d[j[idx]], axis=1))), reprojection=float(np.median(residual[idx])))
            if all((np.isfinite(x).all() for x in features.values())):
                yield (features, mask)
