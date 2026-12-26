"""Yerel Plus V2 doku ağı ve önceki montaj ağlarının V4 bağdaştırıcısı."""
from pathlib import Path
from functools import lru_cache
import json
import cv2
import numpy as np
import torch
from torch import nn
from .region_net import load, grid, predict, F
from . import renk
from .retouch import FilterNet, extras
from .splice_net import features90, splice_segment

HERE=Path(__file__).parent
TYPES=('Nesne silme','Bulanıklaştırma veya yumuşatma','Bölgesel renk değişikliği','Montaj')
COLORS=((248,80,59),(28,196,225),(168,98,230),(249,171,26))

class Net(FilterNet):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Dropout2d(.04),nn.Conv2d(228,20,1),nn.SiLU())
        self.stages=nn.ModuleList([nn.Sequential(nn.Conv2d(20,20,3,padding=d,dilation=d,bias=False),nn.GroupNorm(5,20),nn.SiLU(),nn.Conv2d(20,20,1)) for d in [1,2,3,1]])
        self.head=nn.Conv2d(20,4,1)

def net():
    return _cached_net(Path(__file__).with_name("yerel.pt").stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _cached_net(mtime_ns):
    model=Net()
    model.load_state_dict(torch.load(HERE/'yerel.pt',map_location='cpu',weights_only=True))
    return model.eval()

def locate(field,w,h):
    local=cv2.resize(field,(w,h),interpolation=cv2.INTER_LINEAR)
    raw=(local>max(.24,float(field.max())*.46)).astype('uint8')
    _,ids,stats,_=cv2.connectedComponentsWithStats(raw)
    keep=stats[:,4]>max(12,.0008*h*w)
    keep[0]=False
    return keep[ids]

@torch.inference_mode()
def analyze(rgb):
    im=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    h,w=im.shape[:2]
    if min(h,w)<96:
        raise ValueError('Yerel analiz için kısa kenar en az 96 piksel olmalı.')
    raw=torch.from_numpy(features90(im))[None]
    # Eğitimdeki 8x8 JPEG blokları, 32x48 ağ ızgarası ve dörtlü yön ortalaması.
    x=torch.cat((grid(raw),grid(torch.from_numpy(extras(im))[None])),dim=1)
    maps=predict(net(),x.half().float())
    peaks=F.avg_pool2d(maps,3,1).flatten(2).amax(2)[0].numpy()
    limits=json.loads((HERE/'esik.json').read_text(encoding='utf-8-sig'))
    if not torch.isfinite(maps).all():
        raise ValueError('Bölge skorları hesaplanamadı.')
    fields={k:maps[0,k].numpy().copy() for k in range(3)}
    layers={}
    for j in range(3):
        if peaks[j]>limits[j]:
            mask=locate(maps[0,j].numpy(),w,h)
            if mask.any():layers[j]=mask
    legacy_color=layers.get(2)
    color_score,color_mask=renk.detect(im,fields)
    if color_mask is not None:
        layers[2]=color_mask if legacy_color is None else legacy_color | color_mask
    splice=splice_segment(im,load(),raw,fields)>0
    if splice.any():layers[3]=splice
    return dict(fields=fields,expert_color=color_mask is not None,layers=layers,color_score=color_score,legacy_color=legacy_color,peaks=peaks.tolist(),splice_support=bool(peaks[3]>limits[3]))

def combine(base,local,classic,threshold):
    title,note=base
    if title in ('Yapay Zekâ Üretimi','İnceleme gerekli'):return base
    layers=local['layers']
    if not layers:return base
    names=', '.join(TYPES[k] for k in layers)
    # A new colour candidate alone is a review cue, not a confirmed edit.
    if (set(layers)=={2} and 'legacy_color' in local and local['legacy_color'] is None
            and title=='Alarm yok' and classic<threshold):
        return 'İncelenmesi Önerilir','Bölgesel renk değişikliği adayı bulundu. Diğer kontroller bu bulguyu desteklemedi. İşaretli alanı inceleyin.'
    strong=any(k!=3 for k in layers) or local['splice_support'] or classic>=threshold
    if title=='Şüpheli' or strong:
        return 'Şüpheli',f'Yerel düzenleme adayı bulundu. {names}. İşaretlenen alanları orijinalle karşılaştırın.'
    return 'İncelenmesi Önerilir','Montaj adayını diğer ölçümler doğrulamadı. İşaretli alanları kontrol edin.'

def overlay(rgb,layers):
    out=rgb.copy()
    for j,mask in layers.items():
        out[mask]=out[mask]*.54+np.array(COLORS[j])*.46
        edges=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(out,edges,-1,COLORS[j],max(1,min(rgb.shape[:2])//350))
    return out




