"""JPEG Plus bölge desteği. Karar yalnız görüntünün baytlarından gelir."""
from sinir_aday import collect, extract, np, cv2, json
from astra_motor import matrix, OUT
from astra_analiz import analyze
from sinir_yama import dense
from ileri_puan import forest
import j85_motor
from pathlib import Path
import base64, sys
from functools import lru_cache

@lru_cache
def config(name):
    return json.loads((OUT / name).read_text())

def localize(data, decision, legacy=None, warps=None):
    lookup = {}
    im = j85_motor.old.iz_aday.hm.decode(data)
    shape = im.shape[:2]
    empty = np.zeros(shape, np.uint8)
    if not decision['alert']:
        return (empty, [])
    candidates = []

    def add(name, ps, masks, path, cols, threshold):
        if not ps:
            return
        for p, m in zip(ps, masks):
            lookup[id(m)] = p['x']['_warp']
        scores = forest(path, matrix(ps, cols))
        for m, s in zip(masks, scores, strict=True):
            if s >= threshold and m.any():
                candidates.append((float(s), name, m))
    q = decision['quality']
    if decision['old']:
        masks = []
        ps = collect(im, masks)
        cfg = j85_motor.settings()
        if data.startswith(b'\xff\xd8'):
            add('JPEG geometrisi', ps, masks, j85_motor.OUT / 'aday.npz', cfg['columns'], cfg['threshold'])
        if not candidates and ps:
            scores = []
            for i in range(5):
                folder = OUT.parent / 'faz_birlesim'
                cols = json.loads((folder / f'params{i}.json').read_text())['cols']
                stripped = [dict(x={k: v for k, v in p['x'].items() if k not in ('extra_pass', 'reflection', 'rot_abs', 'size_change', 'reliable_fraction', 'pixel_fraction', 'support_log')}) for p in ps]
                scores.append(forest(folder / f'candidate{i}.npz', matrix(stripped, cols)))
            for s, m in zip(np.mean(scores, axis=0), masks):
                if s >= 0.5:
                    candidates.append((float(s), 'Geometrik oy', m))
    if q:
        masks = []
        ps = extract(data, masks)
        cfg = config('ayar.json')
        add('Çok ölçekli eşleşme', ps, masks, OUT / 'model.npz', cfg['cols'], cfg['threshold'])
        if not candidates:
            cfg = config('yama.json')
            pairs = list(dense(im))
            add('Yoğun yama', [dict(x=x) for x, m in pairs], [m for x, m in pairs], OUT / 'yama.npz', cfg['cols'], cfg['thresholds'][str(q)])
    if not candidates and decision['old']:
        from ileri_esleme import match
        from ileri_yakin import near
        m = np.zeros(shape, bool)
        s, n, c, sup = match(im, m)
        if s >= 48 or (n >= 12 and c >= 10 and (sup >= n * 0.75)):
            candidates.append((1.0, 'Tam renk eşleşmesi', m))
        m = np.zeros(shape, bool)
        v, k, _ = near(im, m)
        if v >= 256 and k >= 8:
            candidates.append((1.0, 'Yakın renk eşleşmesi', m))
        if not candidates and legacy is not None and legacy.summary['alert'] and legacy.masks['combined'].any():
            candidates.append((1.0, 'Klasik bölge kontrolü', legacy.masks['combined']))
        if not candidates and (not data.startswith(b'\xff\xd8')):
            info, m, _ = j85_motor.old.iz_aday.analyze(data)
            if info['alert'] and m.any():
                candidates.append((1.0, 'Birleşik eşleşme', m))
    if not candidates:
        return (empty, [])
    candidates.sort(key=lambda v: -v[0] * min(1.0, v[2].sum() / 400))
    _, _, anchor = candidates[0]
    support = np.zeros(shape, 'f')
    names = []
    for s, name, m in candidates:
        if (m & anchor).sum() < 0.25 * min(anchor.sum(), m.sum()):
            continue
        if warps is not None and id(m) in lookup:
            warps.append(lookup[id(m)])
        if name not in names:
            names.append(name)
        support += m * s
    support /= max(0.01, float(support.max()))
    mask = (support >= 0.28).astype('uint8')
    radius = max(2, min(10, round(min(shape) * 0.014)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, 4] >= max(8, int(mask.sum() * 0.008))
    keep[0] = False
    region = keep[ids]
    if not region.any():
        region = anchor
    heat = cv2.GaussianBlur(support, (0, 0), max(1.0, radius * 0.55))
    heat = np.where(region, 70 + 185 * heat, 0).clip(0, 255).astype('uint8')
    return (heat, names)
