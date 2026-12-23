"""Tek görüntü kanıtlarıyla karar kuralı. Dosya adı, veri grubu ve maske kullanılmaz."""

def vote_ok(s):
    a = abs(float(s['angle']))
    scale = abs(float(s['scale']) - 1)
    power = float(s['strength'])
    exact = a == 0 and scale == 0
    return power >= 85 or (power >= 28 and (a >= 8 or scale >= 0.15 or exact))

def rigid(s):
    return float(s['score']) >= 90 or (float(s['score']) >= 40 and (abs(float(s['angle'])) >= 89 or abs(float(s['scale']) - 1) >= 0.18))

def decision(base, vote, grid, freq, local, network, limit, nn_limit):
    if base:
        return 'motor'
    if vote_ok(vote):
        return 'oylama'
    if rigid(grid):
        return 'kafes'
    if network >= nn_limit:
        return 'ag'
    if freq >= limit and local >= 0.72:
        return 'frekans'
    return 'none'
