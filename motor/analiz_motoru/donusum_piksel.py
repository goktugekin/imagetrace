"""Kare ızgarayı koruyan üç döndürme ve dört yansımayı doğrudan doğrula."""
import cv2
import numpy as np


def exact_grid(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    if min(h,w)<9:
        return None
    # 5x5 toplamı ve kareler toplamı 90 derece dönüş ve aynalamada değişmez.
    f=gray.astype(np.float32)
    s=cv2.boxFilter(f,-1,(5,5),normalize=False)
    ss=cv2.boxFilter(f*f,-1,(5,5),normalize=False)
    texture=(ss/25-(s/25)**2)>=4
    texture[:2]=texture[-2:]=False
    texture[:,:2]=texture[:,-2:]=False
    y,x=np.nonzero(texture)
    if len(x)<128:
        return None
    key=(ss[y,x].astype(np.uint64)<<21)+(s[y,x].astype(np.uint64)<<8)+gray[y,x]
    order=key.argsort()
    a=key[order]
    same=a[1:]==a[:-1]
    idx=np.flatnonzero(same & ~np.r_[False,same[:-1]] & ~np.r_[same[1:],False])
    if len(idx)<64:
        return None
    p,q=order[idx],order[idx+1]
    far=(x[p]-x[q])**2+(y[p]-y[q])**2>=40**2
    a=np.column_stack((x[p[far]],y[p[far]]))
    b=np.column_stack((x[q[far]],y[q[far]]))
    if len(a)<64:
        return None
    # Şimdilik sadece aday üret. Son kararı üç kanalın tam eşitliği verir.
    src=np.vstack((a,b))
    dst=np.vstack((b,a))
    best=None
    for mirror in (False,True):
        for angle in (0,90,180,-90):
            if not mirror and angle==0:
                continue
            rot=np.rint(cv2.getRotationMatrix2D((0,0),angle,1)[:,:2]).astype(int)
            if mirror:
                rot[:,0]*=-1
            shift=dst-src@rot.T
            code=shift[:,0]+(4*w+4*h+1)*shift[:,1]
            _,ind,counts=np.unique(code,return_index=True,return_counts=True)
            i=counts.argmax()
            if counts[i]<64:
                continue
            offset=shift[ind[i]]
            chosen=code==code[ind[i]]
            u,v=src[chosen],dst[chosen]
            mat=np.column_stack([rot,offset]).astype(float)
            transformed=cv2.warpAffine(image,mat,(w,h),flags=cv2.INTER_NEAREST)
            valid=cv2.warpAffine(np.ones_like(gray),mat,(w,h),flags=cv2.INTER_NEAREST)
            equal=(transformed==image).all(axis=2).astype(np.uint8)&valid
            core=cv2.erode(equal,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            _,labels=cv2.connectedComponents(core)
            hits=labels[v[:,1],v[:,0]]
            votes=np.bincount(hits)
            votes[0]=0
            k=votes.argmax()
            if votes[k]<64:
                continue
            part=labels==k
            n=int((part&texture).sum())
            if n<256 or (best and n<=best[0]["core"]):
                continue
            part=cv2.dilate(part.astype(np.uint8),np.ones((5,5),np.uint8))
            other=cv2.warpAffine(part,mat,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
            if (part&other).sum()>.25*part.sum():
                continue
            info=dict(kind="mirror" if mirror else "rotation",angle=angle,scale=1.,core=n,support=int(votes[k]))
            sample=np.flatnonzero(hits==k)[::max(1,int(votes[k])//6)][:6]
            best=info,(part|other)>0,list(zip(u[sample],v[sample]))
    return best
