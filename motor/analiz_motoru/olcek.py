"""Saf ölçek değişimi ve öteleme için bağımsız kopyala-taşı kontrolü."""
import cv2
import numpy as np


def candidates(gray):
    points,d=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.012).detectAndCompute(gray,None)
    if d is None or len(d)<6:
        return []
    # RootSIFT. Küçük ölçekli noktayı ilk konuma koyarak iki yönü birleştir.
    d=np.sqrt(d/np.maximum(d.sum(axis=1,keepdims=True),1))
    pairs={}
    for i,row in enumerate(cv2.BFMatcher(cv2.NORM_L2).knnMatch(d,d,k=min(10,len(d)))):
        p=points[i]
        x,y=p.pt
        best=None
        for m in row:
            q=points[m.trainIdx]
            u,v=q.pt
            if (u-x)**2+(v-y)**2<40**2:
                continue
            if best is None:
                best=(q,m.distance)
            elif (u-best[0].pt[0])**2+(v-best[0].pt[1])**2>9:
                if best[1]>=.86*m.distance:
                    best=None
                break
        if best is None:
            continue
        q,dist=best
        if dist>.48 or abs((p.angle-q.angle+180)%360-180)>15:
            continue
        a,b=sorted((p,q),key=lambda t:t.size)
        if b.size/a.size>2.8:
            continue
        key=tuple(round(t/3) for t in (*a.pt,*b.pt))
        if key not in pairs or dist<pairs[key][0]:
            pairs[key]=(dist,a.pt,b.pt,b.size/a.size)
    return sorted(pairs.values())


def fit(a,b):
    """Tüm noktalarda aynı büyütme katsayısı ve iki eksende öteleme."""
    u=a-a.mean(axis=0)
    scale=float((u*(b-b.mean(axis=0))).sum()/max(float((u*u).sum()),1e-8))
    return scale,b.mean(axis=0)-scale*a.mean(axis=0)


def models(pairs):
    # Birden fazla dönüşümü ara. Aynı boyutlu tekrarları modelden ayır.
    for _ in range(4):
        if len(pairs)<4:
            return
        a=np.array([r[1] for r in pairs],np.float32)
        b=np.array([r[2] for r in pairs],np.float32)
        m,ok=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.5,
                                         maxIters=5000,confidence=.999)
        if m is None or ok is None or ok.sum()<4:
            return
        keep=ok.ravel()>0
        ratios=np.array([r[3] for r in pairs])
        pairs=[r for r,k in zip(pairs,keep) if not k]
        if abs(np.degrees(np.arctan2(m[1,0],m[0,0])))>3:
            continue
        for _ in range(2):
            if keep.sum()<4:
                break
            scale,t=fit(a[keep],b[keep])
            keep=(np.linalg.norm(a*scale+t-b,axis=1)<=2.) & (abs(ratios-scale)<.24*scale)
        if keep.sum()<4 or not 1.04<=scale<=2.55:
            continue
        x,y=a[keep],b[keep]
        if np.linalg.norm(np.ptp(x,axis=0))<15:
            continue
        # OpenCV SIFT koordinatlarının piksel merkezi düzeltmesi.
        yield scale,t+(scale-1)*.5,x-.5,y-.5


def verify(gray,scale,t,x,y):
    h,w=gray.shape
    mat=np.array([[scale,0,t[0]],[0,scale,t[1]]],np.float64)
    warped=cv2.warpAffine(gray,mat,(w,h))
    valid=cv2.warpAffine(np.ones_like(gray),mat,(w,h))
    a,b=warped.astype(np.float32),gray.astype(np.float32)
    def avg(z):
        return cv2.blur(z,(9,9))
    std=np.sqrt(np.maximum(0,avg(b*b)-avg(b)**2))
    diff=avg(cv2.absdiff(a,b))/(std+2)
    # İnce doku ve yerel parlaklık ayrı ayrı uyuşmalı.
    ha=a-cv2.GaussianBlur(a,(5,5),1.)
    hb=b-cv2.GaussianBlur(b,(5,5),1.)
    detail=avg(np.abs(ha-hb))/(avg(np.abs(ha)+np.abs(hb))+.5)
    yy,xx=np.ogrid[:h,:w]
    far=(((scale-1)*xx+t[0])**2+((scale-1)*yy+t[1])**2) >= 32**2
    good=(diff<.38)&(detail<.58)&far&(cv2.erode(valid,np.ones((9,9),np.uint8))>0)
    u,v=np.rint(y).astype(int).T
    u,v=np.clip(u,0,w-1),np.clip(v,0,h-1)
    seeds=np.zeros_like(gray)
    seeds[v,u]=good[v,u]
    if seeds.sum()<4:
        return None
    near=cv2.distanceTransform(1-seeds,cv2.DIST_L2,5)<90
    count,lab,stats,_=cv2.connectedComponentsWithStats((good&near).astype(np.uint8))
    votes=np.bincount(lab[seeds>0],minlength=count)
    take=(votes>=2)&(stats[:,cv2.CC_STAT_AREA]>=100)
    take[0]=False
    mask=take[lab]
    keep=mask[v,u]
    support=len(set(map(tuple,(y[keep]//5).astype(int))))
    core=int((mask & (std>=3) & (diff<.18) & (detail<.29)).sum())
    if support<4 or core<160 or mask.sum()<300 or np.median(diff[mask])>.23:
        return None
    other=cv2.warpAffine(mask.astype(np.uint8),mat,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
    if (other&mask).sum()>.2*mask.sum():
        return None
    return core,support,mask|other,list(zip(np.rint(x[keep]).astype(int),np.rint(y[keep]).astype(int)))[:6]


def detect(image,boost=False):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    best=dict(ratio=None,support=0,core=0,mode="none")
    mask=np.zeros_like(gray,bool)
    links=[]
    if min(gray.shape)<16:
        return best,mask,links
    for mode in ("normal","contrast"):
        query=gray
        if mode=="contrast":
            if not boost or best["core"]:
                break
            f=gray.astype(np.float32)
            avg=cv2.GaussianBlur(f,(0,0),5)
            std=np.sqrt(np.maximum(0,cv2.GaussianBlur(f*f,(0,0),5)-avg**2))
            if (std<8).mean()<.05:
                break
            query=np.clip(128+(f-avg)*58/(std+2),0,255).astype(np.uint8)
        for scale,t,x,y in models(candidates(query)):
            # İki yönün de örnekleme hatasını özgün gri görüntüde ölç.
            for args in ((scale,t,x,y),(1/scale,-t/scale,y,x)):
                result=verify(gray,*args)
                if result and result[0]>best["core"]:
                    core,support,mask,links=result
                    best=dict(ratio=round(scale,5),support=support,core=core,mode=mode)
    return best,mask,links
