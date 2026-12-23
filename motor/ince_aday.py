from sinir_harita import collect, extract, dense, j85_motor, config, OUT, matrix, forest, cv2, np
from sinir_bolge import prepare

def alternatives(data):
    im = j85_motor.old.iz_aday.hm.decode(data)
    options = []

    def add(ps, masks, path, cols):
        if not ps:
            return
        scores = forest(path, matrix(ps, cols))
        for p, m, s in zip(ps, masks, scores):
            if m.sum() > 100:
                options.append((float(s), m, p['x']['_warp']))
    masks = []
    add(collect(im, masks), masks, j85_motor.OUT / 'aday.npz', j85_motor.settings()['columns'])
    masks = []
    add(extract(data, masks), masks, OUT / 'model.npz', config('ayar.json')['cols'])
    z = list(dense(im))
    add([dict(x=f) for f, m in z], [m for f, m in z], OUT / 'yama.npz', config('yama.json')['cols'])
    chosen = []
    for s, m, w in sorted(options, key=lambda v: -(0.1 + v[0]) * min(1.0, v[1].sum() / 900)):
        if any(((m & prev).sum() > 0.6 * min(m.sum(), prev.sum()) for prev in chosen)):
            continue
        chosen.append(m)
        yield (s, m.astype('uint8') * 255, w)
        if len(chosen) == 5:
            break
