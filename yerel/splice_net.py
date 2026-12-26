"""Splice model trained on additional colour and JPEG phase statistics."""
from torch import nn
if __package__:
    from .region_net import RegionNet
else:
    from region_net import RegionNet


from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
if __package__:
    from .region_features import describe
    from .region_net import predict
    from .splice_features import splice_features
    from .splice_refine import guide,localize,upscale
else:
    from region_features import describe
    from region_net import predict
    from splice_features import splice_features
    from splice_refine import guide,localize,upscale


class SpliceNet(RegionNet):
    def __init__(self):
        super().__init__()
        self.mean = self.mean.new_zeros(1, 90, 1, 1)
        self.scale = self.scale.new_ones(1, 90, 1, 1)
        self.project = nn.Sequential(nn.Dropout2d(.06), nn.Conv2d(180, 32, 1), nn.SiLU())


def splice_model():
    return _cached_splice_model(Path(__file__).with_name("splice.pt").stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _cached_splice_model(mtime_ns):
    net = SpliceNet()
    weights = Path(__file__).with_name("splice.pt")
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.eval()


def features90(image):
    # Preserve native 8x8 boundaries and bound the size of intermediate arrays.
    h,w = image.shape[:2]
    if h*w <= 2_000_000:
        return np.concatenate((describe(image), splice_features(image)))
    features = np.empty((90,(h+7)//8,(w+7)//8),np.float32)
    for y in range(0,h,768):
        for x in range(0,w,768):
            top, left = max(0,y-16), max(0,x-16)
            patch = features90(image[top:y+784,left:x+784])
            dst = features[:, y//8:y//8+96, x//8:x//8+96]
            i,j = (y-top)//8,(x-left)//8
            dst[:] = patch[:,i:i+dst.shape[1],j:j+dst.shape[2]]
    return features


@torch.inference_mode()
def splice_segment(image, model, raw=None, fields_out=None):
    h,w = image.shape[:2]
    if min(h,w)<96:
        return np.zeros((h,w),np.uint8)
    if raw is None:
        raw = torch.from_numpy(features90(image))[None]
    old = predict(model,raw[:,:42])[0,0].numpy()
    extra = predict(splice_model(),raw)[0,0].numpy()
    weight, radius, cutoff, peak = 0.75, 10, 0.50, 0.62
    mixed=(1-weight)*old + weight*extra
    if fields_out is not None: fields_out[3]=mixed
    field = upscale(mixed, h, w)
    return localize(guide(image,field,radius),cutoff,peak)

