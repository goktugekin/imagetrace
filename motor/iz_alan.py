import numpy as np

def transform(x, center, spread):
    return np.clip((x - center) / spread, -6, 6)

def distance(x, center, spread, axes):
    z = transform(x, center, spread)
    err = z - z @ axes.T @ axes
    return np.mean(err * err, axis=-1)
