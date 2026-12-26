"""Local smoothing and colour changes on a native JPEG grid."""
from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np
import torch
from torch import nn

if __package__:
    from .region_net import RegionNet, predict
    from .splice_refine import localize, upscale, guide
else:
    from region_net import RegionNet, predict
    from splice_refine import localize, upscale, guide


class FilterNet(RegionNet):
    def __init__(self):
        super().__init__()
        self.mean = torch.zeros(1, 114, 1, 1)
        self.scale = torch.ones_like(self.mean)
        self.project = nn.Sequential(nn.Dropout2d(.04), nn.Conv2d(228,32,1), nn.SiLU())
        self.head = nn.Conv2d(32,3,1)


def extras(im):
    h,w = im.shape[:2]
    if h*w > 2_000_000:
        output = np.empty((24,(h+7)//8,(w+7)//8),np.float32)
        for y in range(0,h,768):
            for x in range(0,w,768):
                i,j = max(0,y-16),max(0,x-16)
                block = extras(im[i:y+784,j:x+784])
                dst = output[:,y//8:y//8+96,x//8:x//8+96]
                u,v = (y-i)//8,(x-j)//8
                dst[:] = block[:,u:u+dst.shape[1],v:v+dst.shape[2]]
        return output
    padded = cv2.copyMakeBorder(im,0,-h%8,0,-w%8,cv2.BORDER_REFLECT_101)
    a,b = (h+7)//8,(w+7)//8
    def tile(x):
        return x.reshape(a,8,b,8).transpose(0,2,1,3)
    def avg(x):
        return tile(x).mean((2,3))
    vals = []
    for ch in cv2.split(padded):
        f = ch.astype('f')
        vals.extend([avg(f),np.log1p(tile(f).std((2,3))),avg(ch<4),avg(ch>251)])
    for ch in cv2.split(cv2.cvtColor(padded,cv2.COLOR_BGR2YCrCb)):
        f = ch.astype('f')
        grad = abs(f-cv2.blur(f,(3,3)))
        spread = abs(f-cv2.blur(f,(9,9)))
        vals.extend([np.log1p(avg(grad)),avg(grad)/(avg(spread)+.25),
                     avg(grad<.35),avg(spread<.7)])
    return np.stack(vals).astype('f')




