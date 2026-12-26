"""Block features for splice localization, independent of the image label."""
import cv2
import numpy as np


def describe(bgr):
    h, w = bgr.shape[:2]
    image = cv2.copyMakeBorder(bgr, 0, -h % 8, 0, -w % 8, cv2.BORDER_REFLECT_101)
    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    a, b = image.shape[0]//8, image.shape[1]//8
    def blocks(x):
        return x.reshape(a, 8, b, 8).transpose(0, 2, 1, 3)
    def avg(x):
        return blocks(x).mean((2, 3))
    def high(x):
        return cv2.absdiff(x, cv2.GaussianBlur(x, (5, 5), 1.1))
    y, cr, cb = cv2.split(yuv)
    vals = []
    for channel in (y, cv2.max(cv2.absdiff(cr, 128), cv2.absdiff(cb, 128))):
        x = channel.astype('f')
        d = cv2.absdiff(channel, cv2.medianBlur(channel, 3))
        hp = high(x)
        lap = np.abs(cv2.Laplacian(x, cv2.CV_32F))
        vals.extend([avg(d), avg(hp), avg(lap), avg(np.minimum(lap, 3)),
                     blocks(x).std((2,3)), avg(lap < .5)])
        for axis in (0, 1):
            delta = np.abs(x - np.roll(x, 1, axis=axis))
            if axis == 1:
                delta[:, 0] = delta[:, 1]
            else:
                delta[0, :] = delta[1, :]
            g = blocks(delta)
            if axis == 0:
                g = g.swapaxes(2,3)
            vals.extend([g[..., 0].mean(2), g[..., 1::2].mean((2,3)),
                         g[..., 2::2].mean((2,3))])
    for q in (75, 90, 98):
        ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:
            raise ValueError('JPEG ölçümü yapılamadı.')
        dec = cv2.cvtColor(cv2.imdecode(buf, 1), cv2.COLOR_BGR2YCrCb)
        dy, dr, db = cv2.split(cv2.absdiff(dec, yuv))
        vals.extend([avg(dy), avg(cv2.add(dr, db))])
    basis = cv2.dct(np.eye(8, dtype='f'), flags=cv2.DCT_ROWS).T
    ac = np.abs(basis @ blocks(y.astype('f')) @ basis.T)
    u, v = np.indices((8, 8))
    for lo, hi in ((1, 3), (4, 6), (7, 10), (11, 14)):
        band = ac[:, :, (u+v >= lo) & (u+v <= hi)]
        vals.extend([band.mean(2), (band < 1).mean(2), (band < 3).mean(2)])
    feat = np.log1p(np.stack(vals).astype('f'))
    return np.ascontiguousarray(feat)

