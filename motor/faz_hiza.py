"""Aynı dönüşümün alt piksel doğruluğunu ve kamera kaynaklı bozulmaları ölç."""
import numpy as np
import cv2

def geometry(im, gray, m, a, b, region):
    h, w = gray.shape
    y, x = np.nonzero(region)
    x0, y0 = (max(0, x.min() - 12), max(0, y.min() - 12))
    x1, y1 = (min(w, x.max() + 13), min(h, y.max() + 13))
    area = region[y0:y1, x0:x1]
    target = gray[y0:y1, x0:x1]
    size = (int(x1 - x0), int(y1 - y0))
    mat = m.copy()
    mat[:, 2] -= (x0, y0)
    points = cv2.goodFeaturesToTrack(target, 180, 0.002, 4, mask=area.astype(np.uint8), blockSize=5)
    if points is None or len(points) < 5:
        return {}
    points = points[:, 0, :].copy()

    def flatten(gray):
        gray = gray.astype(np.float32)

        def avg(v):
            return cv2.blur(v, (17, 17))
        mu = avg(gray)
        sigma = np.sqrt(np.maximum(avg(gray ** 2) - mu ** 2, 0) + 16)
        return np.clip(128 + 40 * (gray - mu) / sigma, 0, 255).astype(np.uint8)
    norm = flatten(target)
    for step in range(3):
        aligned = cv2.warpAffine(gray, mat, size, flags=cv2.INTER_CUBIC)
        other = flatten(aligned)
        p, ok, e = cv2.calcOpticalFlowPyrLK(norm, other, points, None, winSize=(15, 15), maxLevel=0)
        flow = p - points
        keep = (ok.ravel() > 0) & (np.linalg.norm(flow, axis=1) < 2.5)
        if step == 2 or keep.sum() < 6:
            break
        revise, valid = cv2.estimateAffine2D(p[keep], points[keep], ransacReprojThreshold=0.55)
        if revise is None or valid.sum() < max(5, len(p) * 0.2) or np.linalg.norm(revise[:, :2] - np.eye(2)) > 0.1:
            break
        mat = revise @ np.vstack((mat, [0.0, 0.0, 1.0]))
    fields = {}

    def quant(k, v):
        for q, n in zip((10, 25, 50, 75, 90), np.percentile(v, [10, 25, 50, 75, 90])):
            fields[k + str(q)] = float(n)
    lengths = np.nan_to_num(np.linalg.norm(flow, axis=1), nan=4).clip(0, 4)
    quant('flow', lengths)
    quant('flow_err', np.where(keep, e.ravel(), 40))
    for cut in (0.08, 0.15, 0.3, 0.6):
        fields['n' + str(cut)] = int((lengths < cut).sum())
    aff = mat[:, :2]
    singular = np.linalg.svd(aff, compute_uv=False)
    fields['aniso'] = float(np.log(singular.max() / singular.min()))
    fields['isoerr'] = float(np.linalg.norm(aff.T @ aff - np.eye(2)))
    fields['griderr'] = float(np.linalg.norm(aff - aff.round()))
    fields['phaseerr'] = float(np.linalg.norm(mat[:, 2] - mat[:, 2].round()))
    fields['span'] = float(cv2.contourArea(cv2.convexHull(points)))
    fields['inliers'] = len(points)
    fields['rmse'] = float(np.mean((a @ aff.T + mat[:, 2] + [x0, y0] - b) ** 2))
    ref = im[y0:y1, x0:x1]
    color = cv2.warpAffine(im, mat, size, flags=cv2.INTER_CUBIC)
    normalized = cv2.absdiff(norm, other)
    quant('norm', normalized[area])
    u = color[area].astype(np.float32)
    v = ref[area].astype(np.float32)
    x = u - u.mean(0)
    y = v - v.mean(0)
    slopes = (x * y).sum(0) / ((x * x).sum(0) + 0.01)
    fields['contrast'] = float(abs(slopes.mean() - 1.0))
    fields['slope_diff'] = float(slopes.std())
    quant('fit', np.abs(y - x * slopes).mean(1))
    quant('tone', np.abs(u - v).mean(1))
    a1 = aligned.astype(np.float32)
    b1 = target.astype(np.float32)

    def blur(x):
        return cv2.blur(x, (11, 11))
    for channel, (u, v) in enumerate(((a1, b1), (np.clip(cv2.Laplacian(a1, cv2.CV_32F), -8, 8), np.clip(cv2.Laplacian(b1, cv2.CV_32F), -8, 8)))):
        ux, vy = (blur(u), blur(v))
        prod = np.maximum(0, blur(u * u) - ux ** 2) * np.maximum(0, blur(v * v) - vy ** 2)
        rho = (blur(u * v) - ux * vy) / (np.sqrt(prod) + 0.01)
        quant('rho' + str(channel), rho[area])
        for t in (0.8, 0.9, 0.95, 0.99):
            fields['mass' + str(channel) + '_' + str(t)] = int((rho[area] > t).sum())
    return fields
