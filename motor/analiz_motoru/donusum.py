"""Döndürme ve yansıma için bağımsız kopyala-taşı deneyi."""
import cv2
import numpy as np
from .donusum_piksel import exact_grid


def match(a, b, width, mirror):
    """İkinci kümedeki koordinatları özgün resme geri taşı."""
    points,des = a
    other,desc = b
    if des is None or desc is None or len(desc)<2:
        return np.empty((0,2,2),np.float32)
    xy = np.array([p.pt for p in points],np.float32)
    uv = np.array([p.pt for p in other],np.float32)
    if mirror:
        uv[:,0] = width-1-uv[:,0]
    pairs = {}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for i,row in enumerate(matcher.knnMatch(des,desc,k=min(8,len(desc)))):
        x,y = xy[i]
        best = None
        for hit in row:
            u,v = uv[hit.trainIdx]
            if (x-u)**2+(y-v)**2<40**2:
                continue
            if best is None:
                best = (u,v,hit.distance)
            elif (u-best[0])**2+(v-best[1])**2>3**2:
                if best[2]>=.82*hit.distance:
                    best = None
                break
        if best is None or best[2]>300:
            continue
        u,v,d = best
        # Belirsiz yönü RANSAC'ta iki yönde değerlendir.
        left,right = sorted(((float(x),float(y)),(float(u),float(v))))
        cell = tuple(int(t//4) for t in (*left,*right))
        if cell not in pairs or d<pairs[cell][0]:
            pairs[cell]=(d,left,right)
    return np.array([p[1:] for p in sorted(pairs.values())],np.float32).reshape(-1,2,2)


def models(pairs, w, mirror):
    for _ in range(3):
        if len(pairs)<4:
            break
        a,b = pairs.transpose(1,0,2)
        src,dst = np.vstack((a,b)),np.vstack((b,a))
        if mirror:
            src[:,0] = w-1-src[:,0]
        mat,ok = cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,
                  ransacReprojThreshold=2.5,maxIters=4000,confidence=.999,refineIters=15)
        if mat is None or ok is None:
            break
        errors = np.linalg.norm(src@mat[:,:2].T+mat[:,2]-dst,axis=1)
        errors[ok.ravel()==0] = np.inf
        idx = np.arange(len(pairs))+len(pairs)*errors.reshape(2,-1).argmin(axis=0)
        keep = errors[idx]<=2.5
        if keep.sum()<4:
            break
        idx=idx[keep]
        pairs=pairs[~keep]
        scale=float(np.linalg.norm(mat[:,0]))
        angle=float(np.degrees(np.arctan2(-mat[1,0],mat[0,0])))
        if not .80<=scale<=1.25 or (not mirror and abs(angle)<3):
            continue
        x,y=src[idx],dst[idx]
        if mirror:
            x[:,0]=w-1-x[:,0]
            mat[:,2]+=mat[:,0]*(w-1)
            mat[:,0]*=-1
        if abs(angle)>175 and not mirror:
            # 180° dönüş kendi tersidir. Vektörlerin baskın eksenini aynı yöne çevir.
            axis=int(np.argmax(np.median(np.abs(y-x),axis=0)))
            rev=y[:,axis]<x[:,axis]
            x[rev],y[rev]=y[rev].copy(),x[rev].copy()
        yield mat,x,y,angle,scale


def verify(gray,mat,x,y):
    """Hizalanan alanlarda parlaklığı ve ince ayrıntıyı birlikte karşılaştır."""
    h,w=gray.shape
    warped=cv2.warpAffine(gray,mat,(w,h))
    valid=cv2.warpAffine(np.ones_like(gray),mat,(w,h))
    target=gray.astype(np.float32)
    source=warped.astype(np.float32)
    def avg(z):
        return cv2.blur(z,(9,9))
    std=np.sqrt(np.maximum(0,avg(target**2)-avg(target)**2))
    diff=avg(np.abs(source-target))
    high1=source-cv2.GaussianBlur(source,(5,5),1.)
    high2=target-cv2.GaussianBlur(target,(5,5),1.)
    detail=avg(np.abs(high1-high2))/(avg(np.abs(high1)+np.abs(high2))+.5)
    cost=np.maximum(diff/np.minimum(std+2,38),.7*detail)
    # Doğal simetri ekseninin kendisini eşleşme sayma.
    inv=cv2.invertAffineTransform(mat)
    yy,xx=np.ogrid[:h,:w]
    dx=(inv[0,0]-1)*xx+inv[0,1]*yy+inv[0,2]
    dy=inv[1,0]*xx+(inv[1,1]-1)*yy+inv[1,2]
    cost[(dx*dx+dy*dy<32**2)|(cv2.erode(valid,np.ones((9,9),np.uint8))==0)]=np.inf
    u,v=np.rint(y).astype(int).T
    u,v=u.clip(0,w-1),v.clip(0,h-1)
    supported=cost[v,u]<.40
    if supported.sum()<3:
        return None
    seed=np.zeros_like(gray)
    seed[v[supported],u[supported]]=1
    near=cv2.distanceTransform(1-seed,cv2.DIST_L2,5)<=80
    count,labels,stats,_=cv2.connectedComponentsWithStats(((cost<.40)&near).astype(np.uint8))
    votes=np.bincount(labels[seed>0],minlength=count)
    good=(votes>=2)&(stats[:,cv2.CC_STAT_AREA]>=100)
    good[0]=False
    region=good[labels]
    kept=region[v,u]
    if kept.sum()<3 or region.sum()<300:
        return None
    other=cv2.warpAffine(region.astype(np.uint8),mat,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
    if (other&region).sum()>.25*region.sum():
        return None
    core=int(np.count_nonzero(region & (cost<.23) & (std>=2)))
    # Aynı bölgenin farklı yönlü SIFT tanımlarını tek oy say.
    support=len(set(tuple(t) for t in np.floor(y[kept]/5).astype(int)))
    if core<256 or support<6 or float(np.median(cost[region]))>.22:
        return None
    # Doğal simetrilerin çoğunda nesne benzer olsa bile piksel ayrıntısı farklıdır.
    reliable=region & (std>=2) & (detail<.20)
    if reliable.sum()<160:
        return None
    return region|other,core,support,x[kept],y[kept]


def detect(image):
    exact=exact_grid(image)
    if exact is not None:
        return exact
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    w=gray.shape[1]
    best=dict(kind="none",angle=None,scale=None,core=0,support=0)
    mask=np.zeros_like(gray,bool)
    links=[]
    for boost in (False,True):
        if boost:
            # Yalnız nokta aramada düşük kontrastı güçlendir. Doğrulama özgün piksellerde.
            f=gray.astype(np.float32)
            mean=cv2.GaussianBlur(f,(0,0),4)
            std=np.sqrt(np.maximum(0,cv2.GaussianBlur(f*f,(0,0),4)-mean*mean))
            if (std<8).mean()<.05:
                continue
            query=np.clip(128+(f-mean)*45/(std+2),0,255).astype(np.uint8)
        else:
            query=gray
        sift=cv2.SIFT_create(nfeatures=2200 if boost else 4500,contrastThreshold=.018)
        orig=sift.detectAndCompute(query,None)
        for mirror in (False,True):
            second=sift.detectAndCompute(cv2.flip(query,1),None) if mirror else orig
            for mat,x,y,angle,scale in models(match(orig,second,w,mirror),w,mirror):
                result=verify(gray,mat,x,y)
                if result is None:
                    continue
                found,core,support,a,b=result
                if core>best["core"]:
                    best=dict(kind="mirror" if mirror else "rotation",angle=round(angle,2),
                              scale=round(scale,4),core=core,support=support)
                    mask=found
                    links=list(zip(np.rint(a).astype(int),np.rint(b).astype(int)))[:6]
        if best["core"]:
            break
    return best,mask,links
