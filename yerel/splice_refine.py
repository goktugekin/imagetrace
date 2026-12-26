"""Refine JPEG block predictions using the image as a local guide."""
import cv2
import numpy as np


def guide(image, score, radius):
    if not radius:
        return score
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    side = 2 * radius + 1

    def mean(field):
        return cv2.blur(field, (side, side))

    mu, level = mean(gray), mean(score)
    cov = mean(gray * score) - mu * level
    var = np.maximum(0, mean(gray * gray) - mu * mu)
    a = cov / (var + 64.0)
    b = level - a * mu
    return np.clip(mean(a) * gray + mean(b), 0, 1)


def localize(score, cutoff, peak):
    count, ids, stats, _ = cv2.connectedComponentsWithStats((score >= cutoff).astype(np.uint8))
    if count == 1:
        return np.zeros(score.shape, np.uint8)
    keep = stats[:, 4] >= max(64, int(.001 * score.size))
    keep[0] = False
    high = np.zeros(count, np.float32)
    np.maximum.at(high, ids.ravel(), score.ravel())
    keep &= high >= peak
    return np.where(keep[ids], score * 255, 0).astype(np.uint8)


def upscale(field, h, w):
    return cv2.resize(field, ((w+7)//8*8, (h+7)//8*8), interpolation=cv2.INTER_LINEAR)[:h,:w]

