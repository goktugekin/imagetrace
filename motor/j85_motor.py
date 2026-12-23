"""Ek JPEG yolu. Sıkıştırılmamış girdilerde orijinal ileri hassas kararı korunur."""
from pathlib import Path
import json
OUT = Path(__file__).resolve().parent / 'jpeg_yeni'
from j85_kanit import collect, cv2, np
from ileri_puan import forest
import ileri_analiz as old
from pathlib import Path
from functools import lru_cache

def matrix(ps, cols):
    return np.array([[p['x'].get(k, -1.0) for k in cols] for p in ps], np.float32)

def rule(base, peak, votes, threshold):
    return bool(base['exact'] or base['near'] or base['geometry_votes'] >= votes or (peak >= threshold))

@lru_cache
def settings():
    return json.loads((OUT / 'ayar.json').read_text())

def jpeg(data, base=None):
    if base is None:
        base = old.analyze(data)
    cfg = settings()
    rows = collect(old.iz_aday.hm.decode(data))
    risk = float(forest(OUT / 'aday.npz', matrix(rows, cfg['columns'])).max()) if rows else 0.0
    return dict(alert=rule(base, risk, cfg['votes'], cfg['threshold']), candidate=risk, geometry_votes=base['geometry_votes'], original=base['sensitive'], mode='jpeg')

def analyze(data, quality=None):
    if quality is not None:
        im = old.iz_aday.hm.decode(data)
        data = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
    if data.startswith(b'\xff\xd8'):
        return jpeg(data)
    base = old.analyze(data)
    return dict(alert=base['sensitive'], original=base['sensitive'], mode='original')
