"""Gelişmiş haritanın ORB, SIFT ve hizalama hesapları. Streamlit bağımlılığı yoktur."""
import cv2
import numpy as np

from . import heatmap as hm
from . import ip_pipeline as ip


CONFIG = (.04, .78, 300)
DEFAULT_CONFIG = dict(tolerance=.40, radius=80)
AGREEMENT, BONUS, PENALTY = .70, 8, 6
REVIEW, HIGH = 45, 66
LABELS = {"low":"Düşük şüphe", "review":"İnceleme gerekli", "high":"Yüksek şüphe"}
WEIGHTS = dict(alignment=40, strict_fraction=20, pair_support=15, geometry=10,
               area_support=10, ela_support=2.5, noise_support=2.5)


def geometric_group(pairs):
    """Aynı dönüşüme uyan ve birbirinden ayrı konumlardaki eşleşmeleri tut."""
    if len(pairs) < 4:
        return []
    a, b = np.asarray(pairs, dtype=np.float32).transpose(1, 0, 2)
    # Her iki yönü de dene. Hangi tarafın kaynak olduğu önceden bilinmez.
    src = np.vstack((a, b))
    dst = np.vstack((b, a))
    transform, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=3000, confidence=0.995, refineIters=10)
    if transform is None or inliers is None:
        return []
    scale = np.linalg.norm(transform[:, 0])
    if not 0.4 <= scale <= 2.5:
        return []
    errors = np.linalg.norm(src @ transform[:, :2].T + transform[:, 2] - dst, axis=1)
    valid = (inliers.ravel() != 0) & (errors <= 3.0)
    chosen, occupied = [], set()
    for i, (left, right) in enumerate(pairs):
        if not (valid[i] or valid[i + len(pairs)]):
            continue
        cells = {(x // 5, y // 5) for x, y in (left, right)}
        if cells & occupied:
            continue
        occupied.update(cells)
        chosen.append((left, right))
    return chosen if len(chosen) >= 4 else []


def extra_pairs(gray):
    """Düşük kontrastlı köşelerde daha sık ara ve yakın komşuları ele."""
    detector = cv2.ORB_create(nfeatures=6000, fastThreshold=7, edgeThreshold=16)
    points, desc = detector.detectAndCompute(gray, None)
    if desc is None or len(desc) < 2:
        return []
    xy = [tuple(round(t) for t in pt.pt) for pt in points]
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = {}
    for i, neighbors in enumerate(matcher.knnMatch(desc, desc, k=min(len(desc), 12))):
        a = xy[i]
        distant = []
        for match in neighbors:
            b = xy[match.trainIdx]
            if (b[0]-a[0])**2 + (b[1]-a[1])**2 >= 40**2:
                distant.append((match.distance, b))
        if not distant:
            continue
        distance, b = distant[0]
        if distance > 58 or (len(distant)>1 and distance >= .84*distant[1][0]):
            continue
        key = tuple(sorted((a, b)))
        pairs[key] = min(distance, pairs.get(key, 256))
    return sorted(pairs, key=lambda p: (pairs[p], p))


def refine(gray, transform, src, dst):
    """Ön hizalamadan kalan küçük hatayı Lucas–Kanade ile tahmin et."""
    warped = cv2.warpAffine(gray, transform, gray.shape[::-1])
    targets = (src @ transform[:, :2].T + transform[:, 2]).astype(np.float32)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(warped, gray, targets, None,
                                            winSize=(15, 15), maxLevel=0)
    good = (ok.ravel() > 0) & (np.linalg.norm(moved-dst, axis=1) < 3.0)
    if good.sum() < 4:
        return transform
    fit = cv2.estimateAffine2D if good.sum() >= 8 else cv2.estimateAffinePartial2D
    revised, support = fit(src[good], moved[good], ransacReprojThreshold=1.25)
    if (revised is None or support.sum() < max(4, good.sum()*.6)
            or np.linalg.norm(revised[:, :2]-transform[:, :2]) > .1):
        return transform
    # Saf ötelemede alt piksel interpolasyonunun eklediği hatayı önle.
    offset = np.rint(np.median(moved[good]-src[good], axis=0))
    residual = np.linalg.norm(moved[good]-src[good]-offset, axis=1)
    if np.quantile(residual, .75) < .25:
        return np.column_stack([np.eye(2), offset])
    return revised


def align(gray, pairs, refined=False):
    """Eşleşme yönlerini aynı dönüşüme göre düzenle ve hizalanan yamaları karşılaştır."""
    if len(pairs) < 4:
        return None
    a, b = np.asarray(pairs, np.float32).transpose(1, 0, 2)
    src, dst = np.vstack((a, b)), np.vstack((b, a))
    transform, valid = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3.0)
    if transform is None or valid is None:
        return None
    error = np.linalg.norm(src @ transform[:, :2].T + transform[:, 2] - dst, axis=1)
    error[valid.ravel() == 0] = np.inf
    # Aynı çifti iki yönden sayma.
    indices = np.arange(len(pairs)) + len(pairs)*np.argmin(error.reshape(2, -1), axis=0)
    indices = indices[error[indices] <= 3.0]
    if len(indices) < 4:
        return None
    src, dst = src[indices], dst[indices]
    if len(indices) >= 8:
        affine, _ = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=2.5)
        if affine is not None and np.linalg.norm(affine[:, :2]-transform[:, :2]) < .12:
            transform = affine
    if refined:
        transform = refine(gray, transform, src, dst)
    # Kaynak pikselleri hedef koordinatlarına taşı, dolgu piksellerini dışarıda tut.
    h, w = gray.shape
    shifted = cv2.warpAffine(gray, transform, (w, h))
    valid = cv2.warpAffine(np.ones(gray.shape, np.float32), transform, (w, h))
    patch = (9, 9)
    x, y = shifted.astype(np.float32), gray.astype(np.float32)
    diff = cv2.blur(cv2.absdiff(x, y), patch)
    variance = cv2.blur(y*y, patch) - cv2.blur(y, patch)**2
    contrast = np.sqrt(np.maximum(variance, 0))
    # Keskin kenarlarda küçük hizalama hatalarına daha fazla tolerans ver.
    cost = diff / np.minimum(contrast + 10, 38)
    if refined:
        # Düz yüzeyde benzer parlaklık tek başına güçlü kanıt sayılmasın.
        cost = diff / np.minimum(contrast + 2, 38)
        high_x = x - cv2.GaussianBlur(x, (5, 5), 1)
        high_y = y - cv2.GaussianBlur(y, (5, 5), 1)
        detail = cv2.blur(cv2.absdiff(high_x, high_y), patch)
        power = cv2.blur(np.abs(high_x) + np.abs(high_y), patch)
        cost = np.maximum(cost, .7 * detail / (power + .5))
    cost[cv2.blur(valid, patch) < .999] = np.inf
    seed = np.zeros_like(gray)
    seed[dst[:, 1].astype(int), dst[:, 0].astype(int)] = 1
    distance = cv2.distanceTransform(1-seed, cv2.DIST_L2, 5)
    return transform, cost, distance, seed


def grow(shape, aligned, tolerance, radius):
    """Yalnızca tutarlı eşleşmelerin desteklediği bağlı alanları iki uca taşı."""
    if aligned is None:
        return np.zeros(shape, bool)
    transform, cost, distance, seed = aligned
    candidate = (cost < tolerance) & (distance <= radius)
    count, labels, sizes, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    votes = np.bincount(labels[seed > 0], minlength=count)
    keep = (votes >= 2) & (sizes[:, cv2.CC_STAT_AREA] >= 64)
    keep[0] = False
    region = keep[labels].astype(np.uint8)
    other = cv2.warpAffine(region, transform, (shape[1], shape[0]),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return (region | other).astype(bool)


def sift_neighbors(gray, contrast):
    """Aynı konumun farklı yönlerdeki SIFT tanımlarını ikinci komşu sayma."""
    detector = cv2.SIFT_create(nfeatures=6000, contrastThreshold=contrast)
    points, desc = detector.detectAndCompute(gray, None)
    if desc is None or len(desc) < 2:
        return []
    coords = [(round(p.pt[0]), round(p.pt[1])) for p in points]
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    rows = []
    for i, neighbors in enumerate(matcher.knnMatch(desc, desc, k=min(len(desc),12))):
        a = coords[i]
        distant = {}
        for m in neighbors:
            b = coords[m.trainIdx]
            if (a[0]-b[0])**2 + (a[1]-b[1])**2 < 40**2:
                continue
            distant.setdefault(b, m.distance)
            if len(distant) == 2:
                break
        if distant:
            b = next(iter(distant))
            second = list(distant.values())[1] if len(distant)==2 else np.inf
            rows.append((tuple(sorted((a,b))), distant[b], second))
    return rows


def sift_pairs(neighbors, ratio, max_distance):
    pairs = {}
    for pair, first, second in neighbors:
        if first <= max_distance and first < ratio * second:
            pairs[pair] = min(first, pairs.get(pair, np.inf))
    return sorted(pairs, key=lambda p: (pairs[p],p))


def region(gray, candidates):
    pairs = geometric_group(candidates)
    aligned = align(gray, pairs, refined=True)
    mask = grow(gray.shape, aligned, DEFAULT_CONFIG["tolerance"], DEFAULT_CONFIG["radius"])
    return mask, pairs, aligned


def context_support(channel, mask):
    inside = float(channel[mask].mean())
    overall = float(channel.mean())
    return inside / (inside + overall + 1e-8)


def evidence(image, mask, pairs, aligned, ela, noise):
    """Önceki puanlama kuralını her iki yöntemin kendi eşleşmelerine uygula."""
    strength, cutoff = .60, .55
    soft = np.zeros(mask.shape, np.float32)
    quality = 0.
    if mask.any():
        radius = DEFAULT_CONFIG["radius"]
        tight = grow(mask.shape, aligned, .25, radius)
        wide = grow(mask.shape, aligned, .60, radius)
        soft = (.10*tight + .35*mask + .55*wide).astype(np.float32)
        matrix, cost, _, seeds = aligned
        errors = cost[seeds > 0]
        tol = DEFAULT_CONFIG["tolerance"]
        quality = float(np.clip(1-np.median(errors)/tol,0,1))*float(np.mean(errors<tol))
    # Sabit birleşim yalnızca maskeyi ve üç kanalı kullanır.
    weight = strength if mask.any() else 0.
    field = weight*soft + ((1-weight)*hm.ELA_WEIGHT)*ela + ((1-weight)*(1-hm.ELA_WEIGHT))*noise
    if not mask.any():
        field *= .60
    chosen = field > cutoff
    if not chosen.any():
        return chosen, 0.
    geometry, count = 0., 0
    if aligned is not None and pairs:
        matrix = aligned[0]
        a,b = np.asarray(pairs,np.int32).transpose(1,0,2)
        def error(x, y):
            return np.linalg.norm(x @ matrix[:,:2].T + matrix[:,2] - y, axis=1)
        err = np.minimum(error(a,b),error(b,a))
        ok = chosen[a[:,1],a[:,0]] & chosen[b[:,1],b[:,0]] & (err<=3)
        geometry = float(np.where(ok,1-err/3,0.).mean())
        count = int(ok.sum())
    values = dict(alignment=quality, strict_fraction=float((soft[chosen]>.95).mean()),
                  pair_support=min(1.,float(np.log1p(count)/np.log(26))), geometry=geometry,
                  area_support=min(1.,float(np.sqrt(chosen.mean()/.04))),
                  ela_support=context_support(ela,chosen), noise_support=context_support(noise,chosen))
    return chosen, sum(WEIGHTS[k]*v for k,v in values.items())


def classify(score, has_region):
    """Sınırlar yuvarlanmamış puana uygulanır. Boş maskeye alarm verilmez."""
    if not 0 <= score <= 100:
        raise ValueError("Puan 0 ile 100 arasında olmalı.")
    if not has_region or score < REVIEW:
        return "low"
    return "review" if score < HIGH else "high"


def overlap(a, b):
    total = int((a | b).sum())
    return int((a & b).sum()) / total if total else 0.


def combine(results):
    """Gerçek maske ve sınıf etiketi olmadan tek görüntüde karar ver."""
    a, b = results["orb"], results["sift"]
    for r in (a,b):
        if not 0 <= r["score"] <= 100:
            raise ValueError("Beklenmeyen kanıt puanı.")
    # Ham bölge tespiti ile ELA/gürültü sonrasındaki aday maskesi ayrı tutulur.
    agreement = overlap(a["mask"], b["mask"])
    joint = agreement >= AGREEMENT
    winner = max(results, key=lambda k: (results[k]["score"], results[k]["pairs"]))
    present = [m for m in results if results[m]["mask"].any()]
    if joint:
        region = a["mask"] | b["mask"]
        region_source = "both"
    elif present:
        region_source = winner if winner in present else present[0]
        region = results[region_source]["mask"].copy()
    else:
        region_source, region = "none", np.zeros_like(a["mask"])

    # İki aday aynı konumda olmalı. Boş iki maskeyi anlaşma sayma.
    confirmed = (joint and min(a["score"], b["score"]) >= REVIEW
                 and overlap(a["candidate"], b["candidate"]) >= AGREEMENT)
    if confirmed:
        candidate = a["candidate"] | b["candidate"]
        score = min(100., results[winner]["score"] + BONUS*agreement)
        decision_source = "both"
    else:
        candidate = results[winner]["candidate"].copy()
        score = max(0., results[winner]["score"] - PENALTY) if candidate.any() else 0.
        decision_source = winner if candidate.any() else "none"
    level = classify(score, candidate.any())
    visible = candidate.copy() if level != "low" else np.zeros_like(candidate)
    return dict(mask=region, candidate=candidate, visible_mask=visible,
                region_source=region_source, decision_source=decision_source,
                agreement=agreement, confirmed=bool(confirmed), score=float(score),
                level=level, label=LABELS[level], alert=level=="high", needs_review=level=="review")


def supported(pairs, aligned, mask):
    if aligned is None or not pairs or not mask.any():
        return []
    matrix = aligned[0]
    a,b = np.asarray(pairs,np.int32).transpose(1,0,2)
    def error(x,y):
        return np.linalg.norm(x @ matrix[:,:2].T + matrix[:,2] - y,axis=1)
    err = np.minimum(error(a,b),error(b,a))
    keep = mask[a[:,1],a[:,0]] & mask[b[:,1],b[:,0]] & (err<=3)
    return [pairs[i] for i in np.argsort(err) if keep[i]]


def sample_links(pairs, limit=8):
    """İlk çiftten sonra iki ucu da öncekilerden uzak örnekleri seç."""
    if not pairs:
        return []
    points = np.asarray(pairs,dtype=float)
    nearest = np.full(len(pairs),np.inf)
    chosen = []
    for _ in range(min(limit,len(pairs))):
        i = int(nearest.argmax())
        if nearest[i]<10:
            break
        chosen.append(pairs[i])
        d = np.linalg.norm(points[:,:,None,:]-points[i],axis=3).min(axis=(1,2))
        nearest = np.minimum(nearest,d)
    return chosen


def decode(data, *, mask=False):
    if not data:
        raise ValueError("Dosya boş.")
    flags = cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR
    image = cv2.imdecode(np.frombuffer(data,np.uint8), flags | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Görüntü okunamadı. Geçerli bir PNG veya JPEG seçin.")
    return image


def inspect_bytes(data):
    """Özgün dosya baytlarını bir kez aç. Ara JPEG dosyası oluşturma."""
    image = decode(data)
    raw = ip.RawAnalysis(image, ip._ela_diff(image), ip._noise_variances(image))
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    ela = hm._normalize(raw.ela_diff.mean(axis=2,dtype=np.float32))
    noise = hm._noise_map(raw)
    def blur(x):
        return cv2.GaussianBlur(x,(5,5),sigmaX=1.)
    score = hm._normalize(blur(cv2.addWeighted(ela,hm.ELA_WEIGHT,noise,1-hm.ELA_WEIGHT,0)))
    heat = cv2.applyColorMap(cv2.convertScaleAbs(score,alpha=255),cv2.COLORMAP_JET)
    if not np.ptp(score):
        heat = image.copy()
    ela,noise = blur(ela),blur(noise)
    contrast,ratio,limit = CONFIG
    results, links = {}, {}
    for name in ("orb","sift"):
        if min(gray.shape)<=32 and name=="orb":
            candidates = []
        elif name=="orb":
            candidates = extra_pairs(gray)
        else:
            candidates = sift_pairs(sift_neighbors(gray,contrast),ratio,limit)
        mask,pairs,aligned = region(gray,candidates)
        candidate,value = evidence(image,mask,pairs,aligned,ela,noise)
        results[name] = dict(mask=mask,candidate=candidate,pairs=len(pairs),score=value)
        links[name] = supported(pairs,aligned,mask)
    decision = combine(results)
    masks = {k:v["mask"] for k,v in results.items()}
    masks["hybrid"] = decision["mask"]
    source = decision["region_source"]
    links["hybrid"] = [p for k in ("orb","sift") if source in (k,"both") for p in links[k]]
    links["hybrid"] = list(dict.fromkeys(links["hybrid"]))
    info = dict(label=decision["label"],level=decision["level"],score=round(decision["score"],2),
                source=source,area={k:float(m.mean()) for k,m in masks.items()},
                counts={k:len(v) for k,v in links.items()},
                links={k:sample_links(v) for k,v in links.items()})
    return image,heat,masks,info


def png(image):
    ok,buf = cv2.imencode(".png",image)
    if not ok:
        raise ValueError("PNG oluşturulamadı.")
    return buf.tobytes()


def outline(mask,color):
    layer = np.zeros((*mask.shape,4),np.uint8)
    layer[mask] = (*color,58)
    contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(layer,contours,-1,(*color,255),2)
    return layer


def render(image,heat,mask,links,alpha=.4):
    base = cv2.addWeighted(image,1-alpha,heat,alpha,0)
    layer = outline(mask,(197,249,49))
    a = layer[:,:,3:4]/255.
    panel = np.rint(base*(1-a)+layer[:,:,:3]*a).astype(np.uint8)
    for left,right in links:
        for color,width in (((35,22,10),4),((70,212,255),2)):
            cv2.line(panel,left,right,color,width,cv2.LINE_AA)
        for point in (left,right):
            cv2.circle(panel,point,4,(35,22,10),-1,cv2.LINE_AA)
            cv2.circle(panel,point,2,(70,212,255),-1,cv2.LINE_AA)
    return panel
