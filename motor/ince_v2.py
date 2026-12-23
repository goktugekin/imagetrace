from ince_ag import *
from sinir_bolge import extend

def consensus(model, p):
    t = torch.from_numpy(channels(p)[None]).to(device)
    h, w = t.shape[-2:]
    t = F.pad(t, (0, -w % 8, 0, -h % 8), mode='replicate')
    with torch.inference_mode():
        scores = []
        for u in [t, t.transpose(2, 3)]:
            v = model(torch.cat([u, u.flip(2), u.flip(3), u.flip((2, 3))]))
            q = (v[0] + v[1].flip(0) + v[2].flip(1) + v[3].flip((0, 1))) / 4
            scores.append(q if u is t else q.T)
        return torch.stack(scores).mean(0).sigmoid()[:h, :w].cpu().numpy()

def segment(heat, p, prob, cut=0.5):
    m, roi, a, b, seed, dist, zone = p
    binary = ((prob >= cut) & zone).astype('uint8')
    n, ids, stats, _ = cv2.connectedComponentsWithStats(binary)
    mass = np.bincount(ids[dist < 4], minlength=n)
    keep = (mass >= 4) & (stats[:, 4] >= 12)
    keep[0] = False
    valid = keep[ids]
    if (valid & seed.astype(bool)).sum() < 0.4 * seed.sum():
        return extend(heat, p, prob)
    soft = prob * zone
    val = np.where(valid, 65 + 190 * prob, 0).astype('uint8')
    mask = cv2.dilate(valid.astype('uint8'), np.ones((3, 3), np.uint8))
    projected = warp(soft * mask, m, heat.shape[::-1], True)
    result = np.where(projected >= cut, 65 + 190 * projected, 0).astype('uint8')
    result[roi] = np.maximum(result[roi], val)
    return result

def refine(net, im, heat, warps, mode='final'):
    p = prepare(im, heat, warps)
    if p is None:
        return (heat, 0.0, 0.0)
    prob = consensus(net, p)
    seed = p[4]
    score = float(prob[seed > 0].mean())
    mass = float(((prob > 0.8) & p[-1]).sum())
    if mode == 'grid':
        return ([segment(heat, p, prob, cut) for cut in [0.3, 0.4, 0.5, 0.6, 0.7]], score, mass)
    return (segment(heat, p, prob, 0.5), score, mass)
