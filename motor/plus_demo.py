"""Yerel ImageTrace birleşik motor demosu. python -m streamlit run plus_demo.py"""
from hashlib import sha256
import json
from imagetrace_plus import evaluate, render
import os
import subprocess
from pathlib import Path
import cv2
import numpy as np
import streamlit as st

from analiz_motoru import analyze, overlay
from analiz_motoru.advanced_heatmap import decode, png, outline


NAMES = {"plus":"JPEG Plus ısı haritası","combined":"Önceki birleşik", "hybrid":"ORB + SIFT", "pixel":"Piksel",
         "rotation":"Döndürme", "mirror":"Aynalama", "scale":"Ölçek"}
st.set_page_config(page_title="ImageTrace · JPEG Plus",layout="wide")


def pct(v):
    return f"%{100*v:.2f}".replace(".",",")


def source():
    root = Path(os.getenv("IMAGETRACE_DATA",Path(__file__).parent/"ornekler"))
    folders = {"CoMoFoD":root/"comofod/data","COVERAGE":root/"coverage_data"}
    available = {k:d for k,d in folders.items() if d.is_dir() and any(d.glob("???_F.png"))}
    coco=root/"dis_coco"
    if (coco/"000000567754_F.png").is_file():
        available={"COCO-CMFD":coco,**available}
    st.sidebar.title("ImageTrace")
    st.sidebar.caption("JPEG PLUS  /  YEREL ANALİZ")
    with st.sidebar:
        choice = st.radio("Görüntü kaynağı",[*available,"Dosya yükle"],key="source_choice")
        if choice=="Dosya yükle":
            uploaded=st.file_uploader("İncelenecek görüntü",type=["png","jpg","jpeg"])
            if uploaded is None:
                return None
            data=uploaded.getvalue()
            truth=st.file_uploader("İsteğe bağlı gerçek maske",type=["png"],
                                   key="mask_"+sha256(data).hexdigest())
            return uploaded.name,data,truth.getvalue() if truth else None,False
        folder=available[choice]
        if choice=="COCO-CMFD":
            nums=sorted(p.name[:12] for p in folder.glob("????????????_F.png") if p.name[:12].isdigit())
            num=st.selectbox("Sahne",nums,index=nums.index("000000555805") if "000000555805" in nums else 0)
            side=st.radio("Görüntü",["Oynanmış","Temiz"],horizontal=True)
            path=folder/(num+("_F.png" if side=="Oynanmış" else "_O.png"))
            mask=folder/(num+"_mask.png")
            st.caption("COCO-CMFD · Aynı sahnenin iki sürümünü karşılaştırabilirsiniz.")
            return path.name,path.read_bytes(),mask.read_bytes() if side=="Oynanmış" and mask.exists() else None,False
        ids=sorted(p.stem[:3] for p in folder.glob("???_F.png")
                   if p.stem[:3].isdigit() and (folder/(p.stem[:3]+"_O.png")).is_file())
        if not ids:
            return None
        num=st.selectbox("Örnek numarası",ids,index=ids.index("164") if "164" in ids else 0,key=choice)
        side=st.radio("Görüntü",["Oynanmış","Temiz"],horizontal=True)
        file=folder/(num+("_F.png" if side=="Oynanmış" else "_O.png"))
        truth=folder/(num+"_B.png")
        st.divider()
        if choice=="CoMoFoD":
            st.markdown("**Denenecek örnekler**")
            st.caption("164 · Ölçek\n\n041 · Döndürme\n\n037 · Birebir kopya\n\n006 · Hibrit ve piksel\n\n030 · Kaçırılan örnek")
            st.caption("CoMoFoD · Tralic ve diğerleri, 2013")
        else:
            st.caption("COVERAGE · Wen ve diğerleri, 2016. Referans maske yapıştırılan alanı gösterir.")
        return file.name,file.read_bytes(),truth.read_bytes() if side=="Oynanmış" and truth.is_file() else None,choice=="COVERAGE"


@st.fragment
def display(result,gt,name,digest,decision,heat,previous):
    meta=result.summary
    reason=" + ".join(NAMES[k] for k in meta["reasons"])
    text=reason if reason else "Yüksek alarm yok"
    st.caption("GÖRÜNTÜ ANALİZİ   /   "+name)
    if decision["alert"]:
        st.error("**Kopyalama şüphesi var** · Ayrıntıları inceleyin.")
    else:
        st.success("**Kopyalama alarmı yok** · Bu sonuç özgünlük garantisi vermez.")
    q=decision["region_quality"]
    if decision.get("fallback"):
        st.warning("Ek bölge modeli kullanılamadı. Önceki sonuç gösteriliyor.")
    a,b,c=st.columns(3)
    a.metric("Analiz yolu",f"JPEG {q} Plus" if q else "Standart motor")
    b.metric("Önceki karar","Alarm" if decision["old"] else "Alarm yok")
    c.metric("Son karar","Alarm" if decision["alert"] else "Alarm yok")
    if q and not decision.get("fallback"):
        mode = decision["filter_mode"]
        detail = {"base": "Bölge filtresi", "combined": "Fotometrik filtre + HNM",
                  "skipped": "Filtre öncesinde alarm yok"}[mode]
        network = "Ek ağ kullanıldı" if decision["refined"] else "Ek ağ sonucu uygulanmadı"
        st.caption(f"{network} · {detail}")
        if decision["raw_alert"] and not decision["alert"]:
            st.caption("Aday bölge karar eşiğinin altında kaldı. Son maske boş.")
    st.subheader("Bölge inceleme")
    if decision["alert"] and not heat.any():
        st.warning("Fotoğraf düzeyinde alarm var. Konumu belirlemek için yeterli eşleşme bulunamadı.")
    st.caption("Eşleşen kaynak ve kopya birlikte işaretlenebilir. Hangisinin sonradan eklendiği bu haritadan kesin olarak anlaşılamaz.")
    left,right=st.columns([1.55,1],gap="large")
    with right:
        method=st.selectbox("Görüntülenecek katman",list(NAMES),format_func=NAMES.get,key="layer_"+digest)
        compare=method=="plus" and q in (75,85,95) and (previous.any() or heat.any())
        original_layer=compare and st.toggle("Önceki JPEG Plus haritası",key="prev_"+digest)
        if original_layer:
            heat=previous
        if compare:
            st.caption("Önceki sınırlar" if original_layer else "Yeni bölge haritası")
        mask=(heat>0) if method=="plus" else result.masks[method]
        evidence=" · ".join(decision["regions"]) or "İşaretlenen bölge yok"
        if not decision["alert"] and not original_layer:
            evidence = "İşaretlenen bölge yok"
        st.write(("Önceki harita" if original_layer else evidence) if method=="plus" else NAMES[method])
        a,b=st.columns(2)
        a.metric("İşaretli alan",pct(mask.mean()))
        if gt is not None and gt.any():
            b.metric("Maske IoU",pct((mask&gt).sum()/(mask|gt).sum()))
            if compare and not original_layer:
                old=previous>0
                st.caption("Önceki IoU "+pct((old&gt).sum()/(old|gt).sum()))
            st.caption("IoU, tahmin ile gerçek maskenin kesişiminin birleşimlerine oranıdır.")
        else:
            b.metric("Bölge sayısı",int(cv2.connectedComponents(mask.astype(np.uint8))[0]-1))
        alpha=st.slider("Isı haritası yoğunluğu",0,100,65,format="%d%%")
        lines=st.checkbox("Eşleşme çizgileri",True) if method!="plus" else False
        show_ref=gt is not None and st.checkbox("Gerçek maskeyi göster",key="ref_"+digest)
        plain=st.toggle("Orijinali göster")
        if method=="plus":
            st.caption("Sarıdan kırmızıya doğru bölgesel eşleşme desteği artar. Renkler sahtecilik olasılığı göstermez.")
        else:
            st.caption("Klasik kontrol katmanı. Turkuaz alanlar aday bölgeler, sarı çizgiler eşleşmelerdir.")
        st.download_button("İkili maskeyi indir",cv2.imencode(".png",mask.astype(np.uint8)*255)[1].tobytes(),"maske.png","image/png",on_click="ignore")
    with left:
        if plain:
            view=result.original
        elif method=="plus":
            view=render(result.original, heat, alpha / 100)
        else:
            view=overlay(result,method,alpha=alpha/100,lines=lines)
        if show_ref and not plain:
            mark=outline(gt,(215,117,255))
            weight=mark[:,:,3:4].astype(np.float32)/255
            view=np.rint(view*(1-weight)+mark[:,:,2::-1]*weight).astype(np.uint8)
            st.caption("Pembe · gerçek maske. Yalnızca karşılaştırma için kullanılır.")
        st.image(view,channels="RGB",width="stretch")
        if not plain:
            st.caption(f"{NAMES[method]} · İşaretlenen alan {pct(mask.mean())}")
        with st.container(horizontal=True):
            st.download_button("Görüntüyü indir",png(cv2.cvtColor(view,cv2.COLOR_RGB2BGR)),
                               "imagetrace.png","image/png",on_click="ignore")
            st.download_button("Kararı indir",json.dumps(dict(photo=decision,layer="previous" if original_layer else method,area=float(mask.mean()),legacy=meta),ensure_ascii=False,indent=2).encode(),
                               "karar.json","application/json",on_click="ignore")
    st.markdown("#### Önceki beş yöntemin bulguları")
    t=meta["transform"]
    s=meta["scale"]
    detail={"hybrid":f"{meta['hybrid_score']:.2f} / 100 · {meta['hybrid_matches']} eşleşme",
            "pixel":f"{meta['pixel']['texture']} dokulu merkez",
            "rotation":"—","mirror":"—","scale":"—"}
    if t["kind"]!="none":
        detail[t["kind"]]=f"{t['angle']:.2f}° · {t['support']} destek"
    if s["ratio"]:
        detail["scale"]=f"{s['ratio']:.3f}× kenar oranı · {s['support']} destek"
    st.table([{"Yöntem":NAMES[k],"Durum":"🔴 Alarm" if active else "Alarm yok",
               "Ölçüm":detail[k].replace(".",","),"Aday alan":pct(meta["area"][k])}
              for k,active in meta["alarms"].items()])
    st.caption("62 puan eşiği yalnızca ORB + SIFT için geçerli. Diğer kontroller tek başına alarm verebilir. "
               "Puan olasılık değildir. Doğal tekrarlar da eşleşebilir. Döndürme ve aynalamadan en güçlü aday tutulur.")


def main():
    try:
        item=source()
        if item is None:
            st.session_state.pop("fine_map",None)
            st.info("Sol menüden bir PNG veya JPEG yükleyin.")
            return
        name,data,truth,coverage=item
        mode=st.sidebar.selectbox("Sıkıştırma testi",["Dosyayı olduğu gibi kullan","JPEG 75","JPEG 85","JPEG 95"],index=2 if len(name)==18 and name[:12].isdigit() and st.session_state.get("source_choice")=="COCO-CMFD" else 0)
        if mode.startswith("JPEG"):
            data=cv2.imencode(".jpg",decode(data),[cv2.IMWRITE_JPEG_QUALITY,int(mode[-2:])])[1].tobytes()
            name+=" · "+mode
            st.sidebar.caption("Görüntü bellekte bir kez yeniden sıkıştırılır. Kaynak dosya değişmez.")
        digest="hnm95_"+sha256(data).hexdigest()
        cached=st.session_state.get("fine_map")
        if cached is None or cached[0]!=digest:
            st.session_state.pop("fine_map",None)
            with st.spinner("JPEG Plus ve bölge kontrolleri çalışıyor…"):
                cached=(digest,analyze(data),*evaluate(data))
            st.session_state.fine_map=cached
    except (RuntimeError,subprocess.TimeoutExpired):
        st.error("JPEG Plus çalıştırılamadı. Ayrıntılar yerel sunucu kaydında.")
        return
    except (OSError,ValueError,cv2.error):
        st.error("Görüntü işlenemedi. Başka bir PNG veya JPEG seçin.")
        return
    gt=None
    if truth is not None:
        try:
            ref=decode(truth,mask=True)
            if ref.shape!=cached[1].original.shape[:2] or (not coverage and not np.isin(ref,[0,255]).all()):
                raise ValueError
            gt=ref>=128
        except (ValueError,cv2.error):
            st.warning("Maske kullanılamadı. Görüntüyle aynı boyutta siyah-beyaz bir PNG seçin.")
    display(cached[1],gt,name,digest,cached[2],cached[3],cached[4])


main()
