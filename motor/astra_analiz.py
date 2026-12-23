"""Önceki fotoğraf kararını koruyarak JPEG 75 ve 85 için ek denetim."""
from astra_motor import OUT, json, matrix, cv2, np
from ileri_puan import forest
from astra_motor import analyze as first
from astra_yama import dense
from pathlib import Path

def extra(ps, q):
    cfg = json.loads((OUT / 'yama.json').read_text())
    if not ps or cfg['thresholds'][str(q)] > 1:
        return False
    return bool(forest(OUT / 'yama.npz', matrix(ps, cfg['cols'])).max() >= cfg['thresholds'][str(q)])

def analyze(data):
    r = first(data)
    q = r['quality']
    if q and (not r['alert']) and (json.loads((OUT / 'yama.json').read_text())['thresholds'][str(q)] <= 1):
        im = cv2.imdecode(np.frombuffer(data, np.uint8), 129)
        r['alert'] = extra([dict(x=x) for x, m in dense(im)], q)
    return r
