"""JPEG görüntüsünün kendisinden geometrik aday çıkarımı. Maske yalnız eğitim etiketleri için."""
import json
import cv2, numpy as np
cv2.setNumThreads(1)
from faz_kanit import candidates
from faz_ek import candidates as extra

def collect(im, mask=None):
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
            if mask is not None:
                row['hit'] = float((m & mask).sum() / max(1, m.sum()))
            rows.append(row)
    return rows
