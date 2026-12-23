"""Dense SIFT adaylarını doğrular. Puan olasılık değildir."""
import argparse
from pathlib import Path
import numpy as np
import cv2
from dense_sift import candidates, hm

def groups(gray):
    raw = candidates(gray)
    if raw:
        a, b = np.float32(raw).transpose(1, 0, 2)
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray, gray, a.copy(), b.copy(), winSize=(19, 19), maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        good = (ok.ravel() > 0) & (np.linalg.norm(moved - b, axis=1) <= 6)
        raw = [(tuple(map(int, x)), tuple(map(int, np.rint(y)))) for x, y in zip(a[good], moved[good])]
    mask, pairs, alignment = hm.region(gray, raw)
    return (mask, hm.supported(pairs, alignment, mask), raw)

def exact_group(image, gray, raw):
    groups = {}
    for a, b in raw:
        if patch(gray, a).std() < 5 or cv2.absdiff(patch(image, a), patch(image, b)).mean() > 1:
            continue
        if b < a:
            a, b = (b, a)
        groups.setdefault((b[0] - a[0], b[1] - a[1]), []).append((a, b))
    for pairs in sorted(groups.values(), key=len, reverse=True):
        if len(pairs) < 5:
            break
        mask, pairs, aligned = hm.region(gray, pairs)
        links = hm.supported(pairs, aligned, mask)
        if len(hm.sample_links(links)) >= 4 and mask.sum() >= 128:
            return (mask, links)
    return None

def patch(im, p):
    x, y = p
    return im[y - 8:y + 9, x - 8:x + 9]

def analyze(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask, links, raw_pairs = groups(gray)
    original_mask = mask
    original_votes = sum((min(patch(gray, a).std(), patch(gray, b).std()) >= 3 and cv2.absdiff(patch(gray, a), patch(gray, b)).mean() <= 6 for a, b in links))
    raw = original_votes >= 5 and original_mask.sum() >= 128
    alternative = exact_group(image, gray, raw_pairs) if raw else None
    if alternative is not None:
        mask, links = alternative
    detail = gray.astype(np.float32)
    detail -= cv2.GaussianBlur(detail, (5, 5), 1)
    votes = 0
    verified = []
    for a, b in links:
        x, y = (patch(gray, a), patch(gray, b))
        if min(x.std(), y.std()) < 3 or cv2.absdiff(x, y).mean() > 6:
            continue
        votes += 1
        color = cv2.absdiff(patch(image, a), patch(image, b)).mean()
        u, v = (patch(detail, a), patch(detail, b))
        power = np.linalg.norm(u) * np.linalg.norm(v)
        corr = float(np.sum(u * v) / power) if power > 0 else 0.0
        if color > 5 or corr < 0.8 or min(u.std(), v.std()) < 1:
            continue
        shift = np.subtract(b, a)
        if shift[np.argmax(abs(shift))] < 0:
            shift = -shift
        verified.append((a, b, shift, color, corr))
    group = []
    if verified:
        offsets = np.array([p[2] for p in verified])
        best = max(np.unique(offsets, axis=0), key=lambda d: np.sum(np.sum((offsets - d) ** 2, axis=1) <= 2))
        group = [p for p in verified if np.sum((p[2] - best) ** 2) <= 2]
    spaced = hm.sample_links([(p[0], p[1]) for p in group], limit=12)
    corr = float(np.median([p[4] for p in group])) if group else 0.0
    mae = float(np.median([p[3] for p in group])) if group else None
    score = round(35 * min(len(spaced) / 6, 1) + 30 * np.clip((corr - 0.8) / 0.2, 0, 1) + 20 * (1 - mae / 5) + 15 * len(group) / votes, 2) if group else 0.0
    alarm = raw and len(spaced) >= 4 and (score >= 75)
    stats = dict(raw=int(raw), votes=int(original_votes), alternative=int(alternative is not None), selected_votes=votes, consistent=len(group), spaced=len(spaced), correlation=round(corr, 4), color_error=None if mae is None else round(mae, 3), score=float(score), alarm=int(alarm))
    return (stats, mask if alarm else np.zeros_like(mask), spaced if alarm else [])
