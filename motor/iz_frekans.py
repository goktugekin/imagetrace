"""Katsayıların dağılımı, çift sıkıştırma ve uzamsal değişim ölçüleri."""
import cv2, numpy as np

def descriptor(im):
    ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
    if min(ycc.shape[:2]) < 64:
        raise ValueError('En az 64×64 piksel gerekli')
    basis = cv2.dct(np.eye(8, dtype=np.float32), flags=cv2.DCT_ROWS).T.copy()
    out = []

    def stats(v):
        out.extend(np.percentile(v, [5, 25, 50, 75, 95, 99]).tolist())
        out.extend([float(v.std()), float(v.mean())])
    for n in range(3):
        y = ycc[:, :, n].astype(np.float32)
        h, w = (y.shape[0] // 8, y.shape[1] // 8)
        y = y[:h * 8, :w * 8]
        blocks = (y - 128).reshape(h, 8, w, 8).transpose(0, 2, 1, 3)
        coeff = (basis @ blocks @ basis.T).reshape(h, w, 64)
        a = np.abs(coeff)
        for band in ([1, 8, 9, 2, 16], [10, 17, 24, 3, 18], [19, 26, 27, 32, 4, 11, 25], [37, 44, 45, 38, 52, 53, 60, 61, 62, 63]):
            freq = a[:, :, band]
            hist = np.bincount(np.clip(np.rint(freq), 0, 32).astype(int).ravel(), minlength=33)
            hist = hist / hist.sum()
            out.extend(np.sqrt(hist))
            out.extend(abs(np.fft.rfft(hist[1:]))[1:])
            power = np.log1p(freq.mean(axis=2))
            stats(power)
            stats(power - cv2.blur(power, (5, 5)))
            for q in (2, 3, 5, 8):
                z = (np.cos(freq * (2 * np.pi / q)) * (freq > 0.75)).mean(axis=2)
                stats(cv2.blur(z, (5, 5)))
        residual = y - cv2.GaussianBlur(y, (5, 5), 1.0)
        for axis in (0, 1):
            diff = np.abs(np.diff(y, axis=axis))
            if axis == 0:
                diff = diff.T
            v = np.minimum(20, diff[:, :-7]).reshape(-1, 8)
            grid = v.mean(axis=0)
            out.extend(grid / (0.2 + grid.mean()))
            for gap in (1, 2, 3, 4, 8):
                x1, x2 = (residual[:-gap, :], residual[gap:, :]) if axis == 0 else (residual[:, :-gap], residual[:, gap:])
                out.append(float(np.mean(x1 * x2) / (np.mean(residual ** 2) + 0.1)))
        filtered = np.clip(residual, -6, 6)
        e = cv2.blur(filtered ** 2, (17, 17))
        stats(e)
        stats(e / (cv2.blur(e, (63, 63)) + 0.1))
    return np.asarray(out, np.float32)
