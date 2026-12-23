"""Anahtar noktası az olan bölgelerde yoğun yama eşleştirmesi."""
import cv2, numpy as np
cv2.setNumThreads(1)

def dense(im):
    h, w = im.shape[:2]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    z = cv2.GaussianBlur(g, (9, 9), 1.6)
    y, x = np.mgrid[14:h - 14:4, 14:w - 14:4]
    pos = np.stack((x.ravel(), y.ravel()), 1).astype('f')
    if len(pos) < 30:
        return
    ij = np.arange(-12, 13, 4)
    idx = (y * w + x).reshape(-1, 1) + (ij[:, None] * w + ij).ravel()
    p = z.ravel()[idx].astype('f')
    mu = p.mean(1, keepdims=True)
    sigma = p.std(1, keepdims=True)
    keep = sigma[:, 0] > 2.5
    if keep.sum() < 25:
        return
    chrom = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb), (13, 13), 3)[y, x].reshape(-1, 3)
    desc = np.column_stack(((p - mu) / (sigma + 2), mu / 8, sigma / 7, chrom[:, 1:] / 4))[keep].astype('f')
    pos = pos[keep]
    cv2.setRNGSeed(113)
    tree = cv2.flann_Index(desc, dict(algorithm=1, trees=3))
    for rev in [0, 1]:
        src = pos.copy()
        v = desc.copy()
        if rev:
            src[:, 0] *= -1
            v[:, :49] = desc[:, :49].reshape(-1, 7, 7)[:, :, ::-1].reshape(-1, 49)
        ids, d = tree.knnSearch(v, 5, params=dict(checks=28))
        d[((pos[ids] - pos[:, None]) ** 2).sum(2) < 26 ** 2] = np.inf
        ar = np.arange(len(pos))
        j = ids[ar, d.argmin(1)]
        err = d.min(1)
        d[((pos[ids] - pos[j, None]) ** 2).sum(2) < 9 ** 2] = np.inf
        alt = d.min(1)
        sel = (err < 10) & (err < alt * 0.85)
        if sel.sum() < 10:
            continue
        src0 = src[sel]
        dst = pos[j[sel]]
        ratio = err[sel] / np.maximum(alt[sel], 0.01)
        offsets = dst - src0
        bins = np.rint(offsets / 12).astype(int)
        code = bins[:, 0] * 8192 + bins[:, 1]
        unique, counts = np.unique(code, return_counts=True)
        done = np.zeros(len(src0), bool)
        for key in unique[np.argsort(-counts)[:18]]:
            cand = (code == key) & ~done
            if cand.sum() < 5:
                continue
            loc = np.flatnonzero(cand)[:250]
            pts = src0[loc]
            density = (((pts[:, None] - pts) ** 2).sum(2) < 55 ** 2).sum(1)
            if density.max() < 5:
                continue
            k = loc[density.argmax()]
            area = (((src0 - src0[k]) ** 2).sum(1) < 80 ** 2) & (((offsets - offsets[k]) ** 2).sum(1) < 22 ** 2)
            done |= area
            if area.sum() < 8:
                continue
            a = src0[area]
            b = dst[area]
            mat, valid = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=3.5, maxIters=300)
            if mat is None or valid.sum() < 7:
                continue
            valid = valid.ravel() > 0
            if not 0.62 < np.linalg.norm(mat[:, 0]) < 1.6:
                continue
            if rev:
                mat[:, 0] *= -1
            a = pos[sel][area][valid]
            b = b[valid]
            x0, y0 = np.maximum(0, b.min(0).astype(int) - 24)
            x1, y1 = np.minimum((w, h), b.max(0).astype(int) + 25)
            fixed = z[y0:y1, x0:x1]
            ref = im[y0:y1, x0:x1]
            mat[:, 2] -= (x0, y0)
            pt = (b - [x0, y0]).astype('f')
            for step in range(2):
                warped = cv2.warpAffine(z, mat, fixed.shape[::-1])
                v0, ok, e = cv2.calcOpticalFlowPyrLK(fixed, warped, pt, None, winSize=(19, 19), maxLevel=0)
                dr = np.linalg.norm(v0 - pt, axis=1)
                use = (ok.ravel() > 0) & (dr < 5)
                if step or use.sum() < 6:
                    break
                correction, inlier = cv2.estimateAffinePartial2D(v0[use], pt[use], ransacReprojThreshold=0.9)
                if correction is None or np.linalg.norm(correction[:, :2] - np.eye(2)) > 0.2:
                    break
                mat = correction @ np.vstack([mat, [0, 0, 1]])
            if use.sum() < 5:
                continue

            def blur(t):
                return cv2.blur(t, (13, 13))
            u = fixed.astype('f')
            v1 = warped.astype('f')
            ux = blur(u)
            vy = blur(v1)
            sx = np.maximum(0, blur(u * u) - ux * ux)
            sy = np.maximum(0, blur(v1 * v1) - vy * vy)
            rho = (blur(u * v1) - ux * vy) / (np.sqrt(sx * sy) + 0.05)
            color = cv2.warpAffine(im, mat, fixed.shape[::-1])
            mae = blur(cv2.absdiff(color, ref).mean(2, dtype='f'))
            marks = np.zeros_like(fixed)
            marks[pt[:, 1].astype(int), pt[:, 0].astype(int)] = 1
            region = (rho > 0.9) & (sx > 5) & (sy > 5) & (mae < 10) & (cv2.distanceTransform(1 - marks, cv2.DIST_L2, 3) < 20)
            if region.sum() < 120:
                continue
            target = np.zeros_like(g, bool)
            target[y0:y1, x0:x1] = region
            source = cv2.warpAffine(region.astype('uint8'), mat, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
            if (target & source).sum() > 0.1 * region.sum():
                continue
            f = dict(n=int(valid.sum()), purity=float(valid.mean()), rev=rev, area=int(region.sum()), density=int(density.max()), angle=float(abs(np.arctan2(mat[1, 0], abs(mat[0, 0])))), scale=float(abs(np.log(np.linalg.norm(mat[:, 0]) + 1e-05))))
            for label, arr in [('corr', rho[region]), ('err', mae[region]), ('motion', dr[use]), ('flow', e.ravel()[use]), ('ratio', ratio[area][valid]), ('texture', sx[region])]:
                for pct, num in zip([10, 50, 90], np.percentile(arr, [10, 50, 90])):
                    f[label + str(pct)] = float(num)
            for t in [0.95, 0.98, 0.99, 0.995]:
                match = region & (rho > t)
                f[str(t)] = int(match.sum())
                f['peak' + str(t)] = float(cv2.blur(match.astype('f'), (23, 23)).max())
            mat[:, 2] += (x0, y0)
            f['_warp'] = mat.copy()
            yield (f, target | source)
