"""JPEG Plus karar filtresi. SIFT eşleşmeleri ve hizalanmış bölge ölçüleri."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ileri_puan import forest


def measurements(data,heat,decision):
    im=cv2.imdecode(np.frombuffer(data,np.uint8),129)
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    m=(heat>0).astype(np.uint8)
    if g.shape!=m.shape:
        raise ValueError("Harita ve fotoğraf boyutları uyuşmuyor.")
    n,_,stats,_=cv2.connectedComponentsWithStats(m)
    areas=sorted(stats[1:,4],reverse=True)+[0,0]
    count=max(1,int(m.sum()))
    edge=cv2.morphologyEx(m,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    names=decision['regions']
    x=[float(m.mean()),n-1,areas[0]/count,areas[1]/max(1,areas[0]),edge.sum()/np.sqrt(count),
       float((heat>225).sum()/count),float(heat.sum()/count),len(names),
       int('JPEG geometrisi' in names),int('Çok ölçekli eşleşme' in names),int(decision['refined'])]
    # Bölge içindeki ve yakın çevresindeki ayrıntı düzeyi
    around=cv2.dilate(m,np.ones((25,25),np.uint8))-m
    noise=cv2.absdiff(g,cv2.medianBlur(g,3))
    for a in (noise,cv2.absdiff(g,cv2.GaussianBlur(g,(9,9),2))):
        u=cv2.mean(a,mask=m)[0]
        v=cv2.mean(a,mask=around)[0]
        x.extend([u,(u+1)/(v+1)])
    points,d=cv2.SIFT_create(nfeatures=1600,contrastThreshold=.025).detectAndCompute(g,None)
    pairs={}
    if d is not None and len(d)>=3:
        pos=np.rint([p.pt for p in points]).astype(int)
        pos=np.clip(pos,0,np.array(g.shape[::-1])-1)
        for i,group in enumerate(cv2.BFMatcher(cv2.NORM_L2).knnMatch(d,d,k=min(6,len(d)))):
            a=tuple(pos[i])
            if not m[a[1],a[0]]:continue
            seen={}
            for match in group:
                b=tuple(pos[match.trainIdx])
                if (a[0]-b[0])**2+(a[1]-b[1])**2>=40**2:seen.setdefault(b,match.distance)
                if len(seen)>=2:break
            if len(seen)!=2:continue
            b,c=seen
            if not m[b[1],b[0]] or seen[b]>=.85*seen[c]:continue
            k=tuple(sorted((a,b)))
            pairs[k]=min(pairs.get(k,1.),seen[b]/max(1,seen[c]))
    x.extend([len(pairs),sum(t<.65 for t in pairs.values()),min(pairs.values(),default=1)])
    if len(pairs)<4:
        return x+[0]*7,None
    a,b=np.asarray(sorted(pairs),np.float32).transpose(1,0,2)
    src,dst=np.vstack([a,b]),np.vstack([b,a])
    mat,valid=cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=3)
    if mat is None:return x+[0]*7,None
    aligned=cv2.warpAffine(m,mat,g.shape[::-1],flags=cv2.INTER_NEAREST)&m
    x.extend([valid.sum(),valid.sum()/len(a),aligned.sum()/count])
    for arr in (im,noise):
        delta=cv2.absdiff(cv2.warpAffine(arr,mat,g.shape[::-1]),arr)
        err=delta[aligned>0]
        x.extend([float(np.median(err)),float((err<5).mean())] if err.size else [0,0])

    photo = photometry(im,m,mat) if valid.sum()>=4 else None
    return x,photo


def photometry(im,m,mat):
    size=m.shape[::-1]
    overlap=cv2.warpAffine(m,mat,size,flags=cv2.INTER_NEAREST)&m
    core=cv2.erode(overlap,np.ones((5,5),np.uint8))
    if core.sum()<50:return None
    x,y,w,h=cv2.boundingRect(overlap)
    sl=np.s_[y:y+h,x:x+w]
    mask=core[sl]>0
    a=cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb).astype(np.float32)
    b=cv2.warpAffine(a,mat,size)[sl]
    a=a[sl]
    u,v=a[:,:,0],b[:,:,0]
    def avg(z):return cv2.blur(z,(11,11))
    mu,mv=avg(u),avg(v)
    va=np.maximum(0,avg(u*u)-mu*mu)
    vb=np.maximum(0,avg(v*v)-mv*mv)
    corr=(avg(u*v)-mu*mv+4)/(np.sqrt(va*vb)+4)
    hp=lambda z:z-cv2.GaussianBlur(z,(5,5),1)
    p,q=hp(u),hp(v)
    texture=(avg(p*q)+1)/(np.sqrt(np.maximum(0,avg(p*p))*np.maximum(0,avg(q*q)))+1)
    corr=np.clip(corr,-1,1)
    texture=np.clip(texture,-1,1)
    color=np.linalg.norm(a[:,:,1:]-b[:,:,1:],axis=2)
    offset=(mu-mv)[mask]
    ans={'light_bias':abs(np.median(offset)),'light_spread':np.median(abs(offset-np.median(offset)))}
    for name,val in [('light',abs(mu-mv)),('color',color),('contrast',abs(np.sqrt(va)-np.sqrt(vb))),('local_corr',corr),('texture',texture),('residual',avg(abs(p-q))),('centered',avg(abs((u-mu)-(v-mv))))]:
        z=val[mask]
        for n,quant in zip(['10','50','90'],np.percentile(z,[10,50,90])):
            ans[name+n]=quant
    ans['good_texture']=np.mean(texture[mask]>.85)
    ans['good_local']=np.mean(corr[mask]>.95)
    return {k:float(z) for k,z in ans.items()}


@lru_cache(maxsize=2)
def parameters(mode):
    path = Path(__file__).with_name(f"hnm_{mode}.npz")
    with np.load(path, allow_pickle=False) as z:
        return path, float(z["threshold"]), z["columns"].tolist()


def classify(features, photo):
    mode = "base" if photo is None else "combined"
    path, threshold, columns = parameters(mode)
    values = list(features) + [photo[k] for k in columns]
    if len(features) != 25 or len(columns) != (0 if photo is None else 25) or not np.isfinite(values).all():
        raise ValueError("JPEG ölçümleri model ile uyuşmuyor.")
    score = float(forest(path, [values])[0])
    return dict(alert=score >= threshold, support=score, threshold=threshold, filter_mode=mode)


def apply_filter(data, heat, decision):
    decision["raw_alert"] = decision["alert"]
    decision["filter_mode"] = "skipped"
    if decision["alert"] and decision["region_quality"] in (75, 85, 95):
        decision.update(classify(*measurements(data, heat, decision)))
    if not decision["alert"]:
        return np.zeros_like(heat)
    return heat
