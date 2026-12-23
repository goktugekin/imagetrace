"""Tek dosyada, maske veya veri kümesi etiketi almayan birleşik aday."""
from pathlib import Path
import json, argparse
import cv2, numpy as np
from analiz_motoru import analyze as original
from analiz_motoru import advanced_heatmap as hm
from iz_karar import vote_ok
from iz_alan import distance
from iz_frekans import descriptor
import iz_oylama, iz_sakin, iz_kafes
D = Path(__file__).resolve().parent / 'deney90'
with np.load(D / 'freq_model.npz', allow_pickle=False) as z:
    forest = dict(z)
with np.load(D / 'alan.npz', allow_pickle=False) as z:
    domain = dict(z)
limit = json.loads((D / 'freq_settings.json').read_text())['limit']

def forest_score(x):
    node = forest['roots'].copy()
    while True:
        cols = forest['cols'][node]
        if (cols < 0).all():
            break
        left = x[cols] <= forest['limits'][node]
        node = np.where(cols < 0, node, np.where(left, forest['left'][node], forest['right'][node]))
    return float(forest['prob'][node].mean())

def decision(base, v, g, l, score, dist):
    if base:
        return 'motor'
    if vote_ok(v):
        return 'oylama'
    if float(g['score']) >= 40 and abs(float(g['angle'])) >= 89 or (float(g['score']) >= 50 and abs(float(g['scale']) - 1) >= 0.18):
        return 'kafes'
    if float(l['conf']) >= 65:
        return 'genis'
    if score >= limit and dist <= float(domain['threshold']):
        return 'frekans'
    return 'none'

def analyze(source):
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    im = hm.decode(data)
    if min(im.shape[:2]) < 64:
        raise ValueError('En az 64×64 piksel gerekli.')
    base = original(data)
    result = {'motor': (base.masks['combined'], base.links['combined'])}
    v = g = l = {}
    flag = bool(base.summary['alert'])
    if not flag:
        v, mask, links = iz_oylama.analyze(im)
        result['oylama'] = (mask, links)
        if not vote_ok(v):
            g, mask, links = iz_kafes.analyze(im)
            result['kafes'] = (mask, links)
            l, mask, links = iz_sakin.analyze(im)
            result['genis'] = (mask, links)
    x = descriptor(im)
    score = forest_score(x)
    dist = float(distance(x, domain['center'], domain['spread'], domain['axes']))
    method = decision(flag, v, g, l, score, dist)
    mask, links = result.get(method, (np.zeros(im.shape[:2], bool), []))
    info = dict(method=method, alert=method != 'none', localized=bool(mask.any()), frequency=round(score, 5), distance=round(dist, 5), in_domain=bool(dist <= domain['threshold']))
    return (info, mask, hm.render(im, im, mask, hm.sample_links(links)))
