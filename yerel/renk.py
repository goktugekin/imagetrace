"""Colour and reliability features for the optional single-image colour layer."""
import numpy as np
import cv2
from torch import nn
import torch
if __package__:
    from .region_net import RegionNet
else:
    from region_net import RegionNet


class ColourNet(RegionNet):
    def __init__(self):
        super().__init__()
        self.mean = torch.zeros(1, 64, 1, 1)
        self.scale = torch.ones_like(self.mean)
        self.project = nn.Sequential(nn.Dropout2d(.05), nn.Conv2d(128,32,1), nn.SiLU())


def color_features(im):
    h,w=im.shape[:2]
    if max(h,w)>960:
        f=960/max(h,w)
        im=cv2.resize(im,(max(8,round(w*f)),max(8,round(h*f))),interpolation=cv2.INTER_AREA)
        h,w=im.shape[:2]
    im=cv2.copyMakeBorder(im,0,-h%8,0,-w%8,cv2.BORDER_REFLECT_101)
    def avg(x):
        return cv2.resize(x.astype('f'),(im.shape[1]//8,im.shape[0]//8),interpolation=cv2.INTER_AREA)
    values=[]
    b,g,r=cv2.split(im.astype('f'))
    l,cr,cb=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb).astype('f'))
    sat=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[:,:,1].astype('f')
    for x in (b,g,r,l,cr,cb,sat):
        mu=avg(x)
        values.extend([mu,np.log1p(np.maximum(0,avg(x*x)-mu*mu)),
                       np.log1p(avg(abs(x-cv2.blur(x,(3,3))))),
                       np.log1p(avg(abs(x-cv2.blur(x,(9,9)))))])
    for x in (b,g,r):
        values.extend([avg(x<5),avg(x>250)])
    for x,z in ((r,g),(r,b),(g,b),(l,cb),(l,cr),(cb,cr),(l,sat)):
        for sigma in (1.,3.):
            dx=x-cv2.GaussianBlur(x,(0,0),sigma)
            dz=z-cv2.GaussianBlur(z,(0,0),sigma)
            values.append(avg(dx*dz)/np.sqrt((avg(dx*dx)+.1)*(avg(dz*dz)+.1)))
    # Compare chroma transitions, clipping and texture against local luminance.
    vmax=np.maximum(np.maximum(r,g),b)
    vmin=np.minimum(np.minimum(r,g),b)
    for x in (vmax,vmin,vmax-vmin,sat):
        values.extend([avg(x<3),avg(x>252),avg(abs(x-cv2.blur(x,(5,5)))<1),avg(abs(x-cv2.blur(x,(15,15)))<2)])
    return np.stack(values)







from pathlib import Path
from functools import lru_cache
import json
from .region_net import predict, F

HERE=Path(__file__).parent
WEIGHTS=("renk538.pt","renk830.pt")


@lru_cache(maxsize=2)
def load_model(name,mtime):
    model=ColourNet()
    model.load_state_dict(torch.load(HERE/name,map_location="cpu",weights_only=True))
    return model.eval()


def extract_mask(field,window,threshold,shape):
    if not torch.isfinite(field).all() or not 0 < threshold <= 1 or window not in (3,4,5,6):
        raise ValueError("Renk analizi için geçersiz skor veya eşik.")
    peak=float(F.avg_pool2d(field,window,1).max())
    h,w=shape
    if peak <= threshold:
        return peak,None
    scores=cv2.resize(field[0,0].numpy(),(w,h),interpolation=cv2.INTER_LINEAR)
    n,labels,stats,_=cv2.connectedComponentsWithStats((scores>.5).astype("uint8"))
    maxima=np.zeros(n,np.float32)
    np.maximum.at(maxima,labels.ravel(),scores.ravel())
    keep=(stats[:,4]>max(12,.0008*h*w)) & (maxima>threshold)
    keep[0]=False
    return peak,keep[labels] if keep.any() else None


@torch.inference_mode()
def detect(im, fields_out=None):
    config=json.loads((HERE/"renk.json").read_text(encoding="utf8"))
    x=torch.from_numpy(color_features(im))[None]
    fields=[predict(load_model(name,(HERE/name).stat().st_mtime_ns),x) for name in WEIGHTS]
    field=torch.stack(fields).mean(0)
    if fields_out is not None: fields_out[4]=field[0,0].numpy()
    return extract_mask(field,config["window"],config["threshold"],im.shape[:2])

