"""JPEG 75/85 için ek aday kontrolü. Diğer kalitelerde önceki karar."""
from pathlib import Path
OUT = Path(__file__).resolve().parent / 'astra'
from astra_kalite import quality
from astra_ayna import proposals
import cv2, numpy as np, json
cv2.setNumThreads(1)

def extract(data):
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
            rows.append(r)
    return rows

def matrix(ps, cols):
    return np.array([[p['x'].get(c, -1) for c in cols] for p in ps], np.float32)

def decide(old, risk, config):
    return int(old or risk >= config['threshold'])

def analyze(data):
    import j85_motor
    from ileri_puan import forest
    q = quality(data)
    prev = bool(j85_motor.analyze(data)['alert'])
    if q is None or prev:
        return dict(alert=prev, old=prev, quality=q)
    ps = extract(data)
    cfg = json.loads((OUT / 'ayar.json').read_text())
    risk = float(forest(OUT / 'model.npz', matrix(ps, cfg['cols'])).max()) if ps else 0.0
    return dict(alert=bool(decide(prev, risk, cfg)), old=prev, quality=q, score=risk)
