import numpy as np

def forest(path, x):
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    x = np.asarray(x, np.float32)
    a = np.tile(d['roots'], (len(x), 1))
    while True:
        c = d['cols'][a]
        mask = c >= 0
        if not mask.any():
            break
        go = x[np.arange(len(x))[:, None], c] <= d['limits'][a]
        a = np.where(mask, np.where(go, d['left'][a], d['right'][a]), a)
    return d['prob'][a].mean(1)
