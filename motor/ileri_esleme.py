"""Düşük kontrastta tam renk eşleşmesi. Sekiz yön için ortak yama anahtarı."""
import cv2, numpy as np

def match(im, region=None):
    h, w = im.shape[:2]
    v = im[:, :, 0].astype('uint32') + 257 * im[:, :, 1].astype('uint32') + 66049 * im[:, :, 2].astype('uint32')
    original = v.copy()
    v ^= v >> 13
    v *= np.uint32(2654435761)
    v ^= v >> 16
    key = v[1:-1, 1:-1] * np.uint32(131)
    for d in (1, 2):
        s = sum((v[i:h - 2 + i, j:w - 2 + j] for i in range(3) for j in range(3) if abs(i - 1) + abs(j - 1) == d))
        key += s * np.uint32(13 if d == 1 else 1)
    order = np.argsort(key.ravel())
    a = key.ravel()[order]
    same = a[1:] == a[:-1]
    ix = np.flatnonzero(same & ~np.r_[False, same[:-1]] & ~np.r_[same[1:], False])
    p, q = (order[ix], order[ix + 1])
    y, x = np.divmod(p, w - 2)
    b, c = np.divmod(q, w - 2)
    good = ((x - c) ** 2 + (y - b) ** 2 >= 16 ** 2) & (v[y + 1, x + 1] == v[b + 1, c + 1])
    x, y, b, c = [t[good] + 1 for t in (x, y, b, c)]
    if len(x) < 12:
        return (0, 0, 0, 0)
    best = (0, 0, 0, 0)
    for swap in (0, 1):
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            u, t = (y, x) if swap else (x, y)
            offset = (c - sx * u) * 4096 + b - sy * t
            codes, counts = np.unique(offset, return_counts=True)
            for i in np.argsort(counts)[::-1][:3]:
                if counts[i] < 12:
                    break
                z = offset == codes[i]
                ay, ax = (y[z], x[z])
                by, bx = (b[z], c[z])
                ok = np.ones(len(ay), bool)
                for j in range(-1, 2):
                    for k in range(-1, 2):
                        ok &= v[ay + j, ax + k] == v[by + sy * (k if swap else j), bx + sx * (j if swap else k)]
                n = int(ok.sum())
                if n < 12:
                    continue
                colors = len(np.unique(v[ay[ok], ax[ok]]))
                yy, xx, ty, tx = [a[ok] for a in (ay, ax, by, bx)]
                support = np.zeros(n, int)
                for j, k in ((2, 0), (-2, 0), (0, 2), (0, -2)):
                    a1, a2 = (yy + j, xx + k)
                    b1, b2 = (ty + sy * (k if swap else j), tx + sx * (j if swap else k))
                    valid = (a1 >= 0) & (a1 < h) & (a2 >= 0) & (a2 < w) & (b1 >= 0) & (b1 < h) & (b2 >= 0) & (b2 < w)
                    support[valid] += original[a1[valid], a2[valid]] == original[b1[valid], b2[valid]]
                value = (min(n, colors * 5), n, colors, int((support >= 2).sum()))
                if value > best:
                    best = value
                    if region is not None:
                        region.fill(False)
                        region[yy, xx] = True
                        region[ty, tx] = True
    return best
