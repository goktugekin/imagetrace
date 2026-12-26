"""Dense block classifier for localizing edits in JPEGs."""
from pathlib import Path
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import cv2


class RegionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(1,42,1,1))
        self.register_buffer('scale', torch.ones(1,42,1,1))
        self.project = nn.Sequential(nn.Conv2d(84,32,1),nn.SiLU())
        self.stages = nn.ModuleList([
            nn.Sequential(nn.Conv2d(32,32,3,padding=d,dilation=d,bias=False),
                          nn.GroupNorm(8,32),nn.SiLU(),nn.Conv2d(32,32,1))
            for d in (1,1,2,3,1)])
        self.head = nn.Conv2d(32,1,1)

    def forward(self,x):
        x = (x-self.mean)/self.scale
        local = (x-x.mean((2,3),keepdim=True))/(x.var((2,3),keepdim=True,unbiased=False)+.05).sqrt()
        z = self.project(torch.cat([x,local],1))
        for stage in self.stages:
            z = z + stage(z)
        return self.head(z)


def grid(x):
    return F.interpolate(x, (32,48), mode='bilinear',align_corners=False)


def load():
    return _cached_load(Path(__file__).with_name("region.pt").stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _cached_load(mtime_ns):
    model = RegionNet()
    model.load_state_dict(torch.load(Path(__file__).with_name('region.pt'),map_location='cpu',weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict(model, x):
    x = grid(x)
    v = torch.cat([x,x.flip(-1),x.flip(-2),x.flip((-2,-1))])
    a,b,c,d = model(v).chunk(4)
    return ((a+b.flip(-1)+c.flip(-2)+d.flip((-2,-1)))/4).sigmoid()

def segment(image, model):
    if __package__:
        from .region_features import describe
    else:
        from region_features import describe
    h,w = image.shape[:2]
    if min(h,w) < 96:
        return np.zeros((h,w),np.uint8)
    # Bound temporary memory on large uploads. Preserve the original JPEG grid.
    if h*w <= 2_000_000:
        features = describe(image)
    else:
        # Tile boundaries and halos are multiples of the JPEG block size.
        features = np.empty((42,(h+7)//8,(w+7)//8),np.float32)
        for y in range(0,h,768):
            for x in range(0,w,768):
                top, left = max(0,y-16), max(0,x-16)
                patch = describe(image[top:y+784,left:x+784])
                dst = features[:, y//8:y//8+96, x//8:x//8+96]
                i,j = (y-top)//8,(x-left)//8
                dst[:] = patch[:,i:i+dst.shape[1],j:j+dst.shape[2]]
    raw = torch.from_numpy(features)[None]
    field = predict(model,raw)[0,0].numpy()
    score = cv2.resize(field, ((w+7)//8*8,(h+7)//8*8),interpolation=cv2.INTER_LINEAR)[:h,:w]
    _, ids, stats, _ = cv2.connectedComponentsWithStats((score >= .50).astype('uint8'))
    keep = stats[:,4] >= max(64,int(.001*h*w))
    keep[0] = False
    high = np.zeros(len(keep),np.float32)
    np.maximum.at(high, ids.ravel(), score.ravel())
    keep &= high >= .75
    return np.where(keep[ids], score*255, 0).astype('uint8')

