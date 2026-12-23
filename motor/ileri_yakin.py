"""Birbirine yakın renkli yamalarda öteleme ve yerel hata kontrolü."""
import cv2, numpy as np

def near(im, region=None):
    h, w = im.shape[:2]
    v = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    peak = (0, 0, 0)
    for step in (1, 4):
        key = np.zeros((h - 4, w - 4), np.uint64)
        for y, x in [(0, 0), (4, 0), (0, 4), (4, 4), (2, 2), (1, 2), (2, 1), (3, 2)]:
            key = key << 8 | v[y:h - 4 + y, x:w - 4 + x] // step
        order = np.argsort(key.ravel())
        a = key.ravel()[order]
        same = a[1:] == a[:-1]
        ix = np.flatnonzero(same & ~np.r_[False, same[:-1]] & ~np.r_[same[1:], False])
        y, x = np.divmod(order[ix], w - 4)
        b, c = np.divmod(order[ix + 1], w - 4)
        dx, dy = (x - c, y - b)
        good = dx * dx + dy * dy >= 16 ** 2
        codes, counts = np.unique(abs(dx[good] + dy[good] * 4096), return_counts=True)
        for i in counts.argsort()[::-1][:5]:
            if counts[i] < 8:
                break
            dy, dx = divmod(int(codes[i]) + 2048, 4096)
            dx -= 2048
            x0 = max(0, -dx)
            x1 = min(w, w - dx)
            a = im[:h - dy, x0:x1]
            b = im[dy:, x0 + dx:x1 + dx]
            d = cv2.absdiff(a, b).max(2)
            ok = (cv2.blur((d <= 1).astype('f'), (7, 7)) > 0.91) & (cv2.blur((d == 0).astype('f'), (7, 7)) > 0.35)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(ok.astype('uint8'))
            for j in np.flatnonzero(stats[1:, 4] >= 50) + 1:
                colors = len(np.unique(a[lab == j], axis=0))
                value = (min(int(stats[j, 4]), colors * 4), int(counts[i]), colors)
                if value > peak:
                    peak = value
                    if region is not None:
                        region.fill(False)
                        region[:h - dy, x0:x1] |= lab == j
                        region[dy:, x0 + dx:x1 + dx] |= lab == j
    return peak
