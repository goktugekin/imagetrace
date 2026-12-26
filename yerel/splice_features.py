"""Complementary JPEG grid, colour and quantization features at 8-pixel spacing."""
import cv2
import numpy as np


def splice_features(image):
    h, w = image.shape[:2]
    im = cv2.copyMakeBorder(image, 0, -h % 8, 0, -w % 8, cv2.BORDER_REFLECT_101)
    a, b = im.shape[0] // 8, im.shape[1] // 8
    y, u, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb).astype('f'))

    def blocks(z):
        return z.reshape(a, 8, b, 8).transpose(0, 2, 1, 3)

    def mean(z):
        return blocks(z).mean((2, 3))

    signals = []
    for c in (y, u, v):
        r = c - cv2.blur(c, (3, 3))
        signals.extend([np.log1p(mean(abs(r))), mean(abs(r) < .6)])
        for axis in (0, 1):
            grad = abs(c - np.roll(c, 1, axis))
            if axis == 1:
                grad[:, 0] = grad[:, 1]
            else:
                grad[0] = grad[1]
            d = blocks(np.log1p(grad))
            if axis == 0:
                d = d.swapaxes(-2, -1)
            phase = d.mean(2)
            signals.extend([phase[..., 0] - phase[..., 1:].mean(2),
                            phase[..., 1::2].mean(2) - phase[..., 2::2].mean(2),
                            phase.std(2)])
    for c in (u, v):
        ry, rc = y - cv2.blur(y, (3, 3)), c - cv2.blur(c, (3, 3))
        signals.extend([mean(ry * rc) / np.sqrt((mean(ry*ry)+.1)*(mean(rc*rc)+.1)),
                        np.log1p(blocks(c).std((2, 3)))])
    basis = cv2.dct(np.eye(8, dtype='f'), flags=cv2.DCT_ROWS).T
    ac = abs(basis @ blocks(y) @ basis.T)
    base = np.array([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],
                     [14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],
                     [18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],
                     [49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]],'f')
    diagonal = np.indices((8,8)).sum(0)
    for lo, hi in ((1,3),(4,8)):
        selection = (diagonal >= lo) & (diagonal <= hi)
        values = ac[:,:,selection]
        active = values >= 2
        denom = 1 + active.sum(2)
        for q in (50, 65, 70, 75, 80, 85, 90, 92, 95, 98):
            step = np.maximum(1, np.floor(base[selection]*(100-q)/50 + .5))
            coef = values / step
            signals.append((abs(coef - coef.round())*active).sum(2)/denom)
    return np.ascontiguousarray(np.stack(signals).astype('f'))

