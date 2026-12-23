"""Tek görselde deneme. Dosya adı, eş fotoğraf veya gerçek maske kullanmaz."""
from pathlib import Path
import argparse, json, numpy as np, cv2
import iz_aday, iz_oylama, iz_kafes, iz_sakin, patchmatch_filtre, dense_guven, faz_kanit, faz_ek
from ileri_esleme import match
from ileri_yakin import near
from ileri_puan import forest
ROOT = Path(__file__).resolve().parent
cv2.setNumThreads(1)

def analyze(data):
    im = iz_aday.hm.decode(data)
    base = bool(iz_aday.analyze(data)[0]['alert'])
    s, n, c, sup = match(im)
    v, k, _ = near(im)
    exact = s >= 48 or (n >= 12 and c >= 10 and (sup >= n * 0.75))
    close = v >= 256 and k >= 8
    m = iz_aday.original(data).summary
    motor = dict(score=m['hybrid_score'], area=m['area']['combined'], **m['alarms'])
    patch = patchmatch_filtre.analyze(im)[0]
    evidence = [motor, patch] + [module.analyze(im)[0] for module in (dense_guven, iz_oylama, iz_kafes, iz_sakin)]
    ps = [p for p, _ in faz_kanit.candidates(im, True)] + [p for p, _ in faz_ek.candidates(im)]
    decisions = []
    for i in range(5):
        folder = ROOT / 'faz_birlesim'
        params = json.loads((folder / f'params{i}.json').read_text())
        cols = params['cols']
        x = [float(t[f]) if t[f] is not None and t[f] != '' else -1 for t, (_, names) in zip(evidence, params['files']) for f in names.split()]
        mat = np.array([[p.get(c, -1) for c in cols] for p in ps] or [[-1] * len(cols)])
        feat = np.r_[x, mat.min(0), np.quantile(mat, 0.5, axis=0), mat.max(0)]
        image = forest(folder / f'image{i}.npz', [feat])[0]
        point = forest(folder / f'candidate{i}.npz', mat).max() if ps else 0.0
        w, cut = params['decision']
        decisions.append(bool(w * point + (1 - w) * image >= cut))
    alert = bool(exact or close or patch['alarm'] or motor['pixel'] or (sum(decisions) >= 3))
    return dict(base=base, exact=exact, near=close, geometry_votes=sum(decisions), alert=alert, sensitive=alert or base)
