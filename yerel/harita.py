"""Decision-independent boundary refinement of existing local regions."""
import cv2
import numpy as np
from .splice_refine import upscale,guide

def field_at(local,k,shape):
    fields=local['fields']
    f=fields[k]
    if k==2 and local['expert_color']:
        f=fields[4] if local['legacy_color'] is None else np.maximum(f,fields[4])
    return upscale(f,*shape)

def smooth(im,field,radius,eps):
    if not radius:return field
    if hasattr(cv2,'ximgproc') and hasattr(cv2.ximgproc,'guidedFilter'):
        return np.clip(cv2.ximgproc.guidedFilter(im,field,radius,eps),0,1)
    return guide(im,field,radius)

def refine(mask,scores,cut):
    n,ids,stats,_=cv2.connectedComponentsWithStats((scores>=cut).astype(np.uint8))
    overlap=np.bincount(ids[mask],minlength=n)
    keep=(stats[:,4]>=max(12,.0008*mask.size)) & (overlap>=.1*stats[:,4])
    keep[0]=False
    m=keep[ids]
    return m if m.any() else mask


def snap(im,m,band,iterations=2):
    """Constrain colour-based segmentation to the uncertain boundary."""
    h,w=m.shape
    y,x=np.nonzero(m)
    if not len(y):return m
    sl=np.s_[max(0,y.min()-band*3):min(h,y.max()+1+band*3),
             max(0,x.min()-band*3):min(w,x.max()+1+band*3)]
    a=m[sl].astype(np.uint8)
    inner=cv2.distanceTransform(a,cv2.DIST_L2,5)
    outer=cv2.distanceTransform(1-a,cv2.DIST_L2,5)
    labels=np.where(a,cv2.GC_PR_FGD,cv2.GC_PR_BGD).astype(np.uint8)
    labels[inner>band]=cv2.GC_FGD
    labels[outer>band]=cv2.GC_BGD
    if (labels==cv2.GC_FGD).sum()<8 or (labels==cv2.GC_BGD).sum()<8:return m
    cv2.setRNGSeed(1903)
    try:
        cv2.grabCut(im[sl],labels,None,None,None,iterations,cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return m
    refined=labels%2==1
    if not .55*a.sum()<=refined.sum()<=1.65*a.sum():return m
    ans=m.copy()
    ans[sl]=refined
    return ans

def render_layers(im,local):
    """Refine geometry after classification, without adding new detections."""
    h,w=im.shape[:2]
    scale=min(1.0,1200/max(h,w))
    work=cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else im
    shape=work.shape[:2]
    masks={}
    heat=np.zeros(shape,np.float32)
    for k,original in local['layers'].items():
        m=original if scale==1 else cv2.resize(original.astype('uint8'),shape[::-1],interpolation=cv2.INTER_NEAREST)>0
        score=smooth(work,field_at(local,k,shape),14,4)
        if k in (0,3):
            masks[k]=original
            np.maximum(heat,np.where(m,score,0),out=heat)
            continue
        refined=refine(m,score,.65)
        if k in (1,2):
            refined=snap(work,refined,8)
        np.maximum(heat,np.where(refined,score,0),out=heat)
        if scale<1:
            refined=cv2.resize(refined.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)>0
        masks[k]=refined if refined.any() else original

    return masks,heat


def overlay(rgb,layers,heat):
    """Yellow to red indicates relative evidence inside the displayed mask."""
    union=np.zeros(rgb.shape[:2],bool)
    for mask in layers.values():union|=mask
    out=rgb.copy()
    if not union.any():return out
    if heat.shape!=union.shape:heat=cv2.resize(heat,union.shape[::-1])
    for top in range(0,len(out),256):
        sl=slice(top,top+256)
        active=union[sl]
        if not active.any():continue
        s=np.clip((heat[sl][active]-.4)/.60,0,1)
        colors=np.stack((255-20*s,210-185*s,30+12*s),axis=-1)
        alpha=(.35+.32*s[:,None])
        out[sl][active]=(1-alpha)*rgb[sl][active]+alpha*colors
    edge=union & ~cv2.erode(union.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
    out[edge]=[255,42,22]
    return out


