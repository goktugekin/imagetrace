"""Aynı fotoğraftaki birebir taşınmış dokulu pikselleri denetle."""
import cv2
import numpy as np


def check(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    empty = np.zeros((h,w),bool)
    if min(h,w)<9:
        return empty,0,(0,0)
    # Örtüşen 5x5 yamalardan sekiz örnek. Tek renkli alanlarda oy üretme.
    center = gray[2:-2,2:-2]
    key = np.zeros_like(center,np.uint64)
    for dy,dx in ((0,0),(0,4),(4,0),(4,4),(1,2),(3,2),(2,1),(2,3)):
        key <<= 8
        key |= gray[dy:dy+h-4,dx:dx+w-4]
    contrast = cv2.morphologyEx(gray,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))
    y,x = np.nonzero(contrast[2:-2,2:-2]>=12)
    keys=key[y,x]
    if keys.size<64:
        return empty,0,(0,0)
    order=np.argsort(keys)
    a=keys[order]
    # Yalnızca iki kez görülen yamalar. Tekrarlı desenlerin oylarını sınırlıyoruz.
    same=a[1:]==a[:-1]
    idx=np.flatnonzero(same & ~np.r_[False,same[:-1]] & ~np.r_[same[1:],False])
    if len(idx)<32:
        return empty,0,(0,0)
    p,q=order[idx],order[idx+1]
    dx,dy=x[q]-x[p],y[q]-y[p]
    reverse=(dy<0)|((dy==0)&(dx<0))
    dx[reverse]*=-1
    dy[reverse]*=-1
    far=dx*dx+dy*dy>=40**2
    offsets,counts=np.unique(np.stack([dx[far],dy[far]],axis=1),axis=0,return_counts=True)
    best=0
    shift=(0,0)
    mask=empty
    for i in counts.argsort()[::-1][:3]:
        if counts[i]<32:
            break
        u,v=map(int,offsets[i])
        # Aday ötelemeyi orijinal üç kanalda tekrar doğrula.
        sx,sy=max(-u,0),max(-v,0)
        tx,ty=sx+u,sy+v
        rw,rh=w-abs(u),h-abs(v)
        src=np.s_[sy:sy+rh,sx:sx+rw]
        dst=np.s_[ty:ty+rh,tx:tx+rw]
        equal=np.all(image[src]==image[dst],axis=2).astype(np.uint8)
        core=cv2.erode(equal,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        texture=core & (contrast[src]>=12)
        _,labels=cv2.connectedComponents(core)
        votes=np.bincount(labels.ravel(),weights=texture.ravel())
        k=int(votes.argmax())
        if votes[k]>best:
            best=int(votes[k])
            shift=(u,v)
            part=cv2.dilate((labels==k).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
            mask=empty.copy()
            mask[src]|=part
            mask[dst]|=part
    return mask,best,shift


def strong(count):
    return count>=128
