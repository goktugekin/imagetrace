"""Fotometrik sapmaya dayanıklı, çoklu dönüşüm kalite ölçümleri."""
import cv2, numpy as np
from iz_oylama import votes

def verify(im, gray, m, a, b, q, refine=False):
    h, w = gray.shape
    x0, y0 = np.maximum(0, b.min(0).astype(int) - 36)
    x1, y1 = np.minimum((w, h), b.max(0).astype(int) + 37)
    matrix = m.copy()
    matrix[:, 2] -= (x0, y0)
    size = (int(x1 - x0), int(y1 - y0))
    transformed = cv2.warpAffine(gray, matrix, size, flags=cv2.INTER_CUBIC)
    fixed = gray[y0:y1, x0:x1]
    pts = (b - [x0, y0]).astype(np.float32)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(transformed, fixed, pts, None, winSize=(21, 21), maxLevel=0)
    err = np.linalg.norm(moved - pts, axis=1)
    sel = (err < 3) & (ok.ravel() == 1)
    if sel.sum() < 4:
        return
    offset = np.median((moved - pts)[sel], axis=0)
    if np.linalg.norm(offset) < 1.5:
        matrix[:, 2] += offset
        transformed = cv2.warpAffine(gray, matrix, size, flags=cv2.INTER_CUBIC)
    motion = np.linalg.norm(moved - pts - offset, axis=1)
    src = transformed.astype(np.float32)
    dst = fixed.astype(np.float32)

    def blur(v):
        return cv2.blur(v, (13, 13))

    def correlation(a, b):
        u = blur(a)
        v = blur(b)
        sx = np.sqrt(np.maximum(0, blur(a * a) - u * u))
        sy = np.sqrt(np.maximum(0, blur(b * b) - v * v))
        return ((blur(a * b) - u * v) / (sx * sy + 0.02), sx, sy)
    corr, sx, sy = correlation(src, dst)
    hf1 = src - cv2.GaussianBlur(src, (5, 5), 1)
    hf2 = dst - cv2.GaussianBlur(dst, (5, 5), 1)
    fine, _, _ = correlation(hf1, hf2)
    weak, _, _ = correlation(hf1.clip(-3, 3), hf2.clip(-3, 3))
    good = (corr > 0.82) & (fine > 0.52) & (sx > 3) & (sy > 3)
    xx, yy = np.rint(pts).astype(int).T
    xx = xx.clip(0, size[0] - 1)
    yy = yy.clip(0, size[1] - 1)
    seeds = np.zeros_like(fixed)
    seeds[yy, xx] = 1
    good &= cv2.distanceTransform(1 - seeds, cv2.DIST_L2, 5) < 56
    count, labs, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(good.astype(np.uint8), np.ones((5, 5), np.uint8)))
    n = np.bincount(labs[yy, xx], minlength=count)
    valid = (n >= 2) & (stats[:, 4] >= 100)
    valid[0] = False
    region = valid[labs] & good
    use = valid[labs[yy, xx]]
    if use.sum() < 3 or region.sum() < 120:
        return
    mask = np.zeros_like(gray, bool)
    mask[y0:y1, x0:x1] = region
    source = cv2.warpAffine(region.astype(np.uint8), matrix, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
    if (source & mask).sum() > 0.2 * region.sum():
        return
    scales = np.linalg.svd(matrix[:, :2], compute_uv=False)
    det = float(abs(np.linalg.det(matrix[:, :2])))
    angle = float(abs(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))))
    delta = src[region] - dst[region]
    mad = np.median(abs(delta - np.median(delta)))
    row = dict(angle=angle, scale=abs(np.log(det + 0.001)), shear=abs(np.log(scales[0] / scales[1])), match=int(use.sum()), density=float(use.sum() / region.sum()), area=int(region.sum()), exact=int(np.allclose(m[:, :2], np.round(m[:, :2]))), mad=float(mad), sharp_ratio=float(np.median(np.abs(np.log(sx[region] / sy[region])))), flat_fraction=float(np.mean(sx[region] < 8)), median_bias=float(abs(np.median(delta))))
    for name, v in [('point', q[use]), ('lk', motion[use]), ('aff', np.linalg.norm(a[use] @ m[:, :2].T + m[:, 2] - b[use], axis=1)), ('corr', corr[region]), ('fine', fine[region]), ('weak', weak[region]), ('delta', abs(delta))]:
        for percentile, value in zip((10, 50, 90), np.percentile(v, [10, 50, 90])):
            row[name + str(percentile)] = float(value)
    for j, t in enumerate((0.7, 0.85, 0.94, 0.98)):
        row['strong' + str(j)] = int((region & (weak > t) & (corr > 0.97)).sum())
    if refine:
        from faz_hiza import geometry
        row.update(geometry(im, gray, m, a[use], b[use], mask))
    matrix[:, 2] += (x0, y0)
    row['_warp'] = matrix.copy()
    return (row, mask | source)

def candidates(im, refine=False):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    for i, (m, a, b, q) in enumerate(votes(gray)):
        if i >= 18:
            break
        res = verify(im, gray, m, a, b, q, refine)
        if res is not None:
            yield res
