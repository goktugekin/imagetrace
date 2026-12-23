"""JPEG görüntüsünün kendisinden geometrik aday çıkarımı. Maske yalnız eğitim etiketleri için."""
import json
import cv2, numpy as np
cv2.setNumThreads(1)
from sinir_kanit import candidates
from sinir_ek import candidates as extra

def collect(im, regions):
    rows = []
    for mirror_pass, gen in enumerate((candidates(im, True), extra(im))):
        for f, m in gen:
            f['extra_pass'] = mirror_pass
            f['reflection'] = int(f.get('mirror', 0))
            f['rot_abs'] = abs(float(f.get('angle', 0)))
            f['size_change'] = abs(float(f.get('scale', 0)))
            f['reliable_fraction'] = f.get('n0.3', 0) / max(1, f.get('inliers', 1))
            f['pixel_fraction'] = f.get('strong0', 0) / max(1, f.get('area', 1))
            f['support_log'] = float(np.log1p(f.get('area', 0)) * np.log1p(f.get('match', 0)))
            row = {'x': f}
            regions.append(m)
            rows.append(row)
    return rows
from sinir_ayna import proposals
import cv2, numpy as np, json
cv2.setNumThreads(1)

def extract(data, regions):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), 129)
    if im is None:
        raise ValueError('Görüntü okunamadı.')
    rows = []
    for factor in (1.0, 1.35):
        x = im if factor == 1 else cv2.resize(im, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        cv2.setRNGSeed(109)
        for f, m in proposals(x):
            f['factor'] = factor
            f['coverage'] = f['area'] / m.size
            f['coherence'] = f.get('n0.3', 0) / max(f.get('inliers', 0), 1)
            f['angle_deviation'] = min(abs(f['angle']), abs(180 - f['angle']))
            f['matching'] = f.get('strong0', 0) / max(f['area'], 1)
            r = dict(x=f)
            a = f['_warp']
            scale = np.array(x.shape[1::-1]) / np.array(im.shape[1::-1])
            T = np.eye(3)
            T[:2, :2] = np.diag(scale)
            T[:2, 2] = (scale - 1) / 2
            f['_warp'] = (np.linalg.inv(T) @ np.vstack([a, [0, 0, 1]]) @ T)[:2]
            regions.append(cv2.resize(m.astype('uint8'), im.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0)
            rows.append(r)
    return rows
