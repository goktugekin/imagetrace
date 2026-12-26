from .analiz import TYPES,COLORS,overlay
from . import harita, karsilastir
import cv2, streamlit as st

def map_options(result):
    local=result["local"]
    options={}
    if local.get("display_layers",local.get("layers")):
        options["Bölge adayları"]="local"
    plus=result["jpeg_plus"]
    if plus["heat"].any():
        options["Kopyalama izleri"]="copy"
    if result["user_report"].is_localized and result["user_report"].regions:
        options["Rötuş adayları"]="rings"
    options["Teknik izler"]="technical"
    options["JPEG farkı (ELA)"]="ela"
    return options


def show(result):
    import numpy as np
    rgb=result["visuals"]["original"]
    local=result["local"]
    options=map_options(result)
    selected=st.selectbox("Harita kaynağı",list(options))
    kind=options[selected]
    if kind=="local":
        if result["joint_decision"][0]!="Şüpheli":
            st.caption("Bunlar inceleme adaylarıdır. Genel karar fotoğrafın tamamına aittir.")
        return show_local(rgb,local)
    if kind=="copy":
        if not result["jpeg_plus"]["decision"]["alert"]:
            st.caption("Kopyalama adayı alarm eşiğini geçmedi.")
        st.caption("Benzer alanlar kaynak ve kopyayı birlikte gösterebilir. Maske Kopyalama sekmesinde.")
        image=result["jpeg_plus"]["heatmap_overlay"]
    elif kind=="rings":
        st.caption("Halkalar rötuş adaylarını gösterir. Sınırlar yaklaşık konum belirtir.")
        image=result["annotated_rgb"]
    else:
        if local.get("skipped"):
            st.caption("Yapay zekâ kararı nedeniyle yerel tarama atlandı.")
        elif "local" not in options.values():
            st.caption("Yerel tarama bir düzenleme bölgesi işaretlemedi.")
        if kind=="technical":
            st.markdown("**Teknik izler** · Sıkıştırma, gürültü ve doku farkları temiz fotoğraflarda da renk oluşturur. Bu harita manipülasyon bölgesini göstermez.")
            image=result["visuals"]["heatmap_overlay"]
            if np.array_equal(rgb,image):
                st.info("Görüntüde ayırt edilebilir teknik fark bulunmadı.")
                st.image(rgb,width="stretch")
                return selected,image,"Teknik fark saptanmadı. Orijinal görüntü gösteriliyor."
        else:
            st.caption("Parlaklık, JPEG olarak yeniden kaydedildiğinde değişen pikselleri gösterir. Doğal kenarlar da parlak çıkabilir.")
            image=result["visuals"]["ela"]
    karsilastir.show(rgb,image,selected)
    legends={
        "technical":"Sıkıştırma, doku ve gürültü farkları temiz fotoğraflarda da görülebilir. Bu renkler bir düzenlemenin konumunu kanıtlamaz.",
        "ela":"Parlak pikseller JPEG yeniden sıkıştırma farklarını gösterir. Doğal kenarlar da parlak görünebilir.",
        "rings":"Halkalar olası rötuş bölgelerinin yaklaşık konumlarını gösterir.",
        "copy":"Renkli alanlar benzer dokuları ve kopyalama adaylarını gösterir. Kopyalamanın yönü bu haritadan belirlenemez."
    }
    legend=legends[kind]
    if kind in ("technical","ela"):
        if local.get("skipped"): legend="Yerel tarama atlandı. "+legend
        elif not local.get("layers"): legend="Yerel taramada bölge işaretlenmedi. "+legend
    return selected,image,legend


def show_local(rgb,local):
    layers=local.get("display_layers",local["layers"])
    active=layers
    if len(layers)>1:
        choice=st.selectbox("Gösterilecek katman",[-1,*layers],format_func=lambda k:"Tüm izler" if k==-1 else TYPES[k])
        if choice!=-1:active={choice:layers[choice]}
    mode=st.radio("Görünüm",["Karşılaştır","Isı haritası","İşlem türleri","Orijinal"],horizontal=True,label_visibility="collapsed")
    heatmap=harita.overlay(rgb,active,local["heat"])
    if mode in ("Karşılaştır","Isı haritası"):
        if mode=="Karşılaştır":
            karsilastir.show(rgb,heatmap)
        else:
            karsilastir.show(rgb,heatmap,single=True)
        st.markdown('<div class="scale">Zayıf iz<span></span>Güçlü iz</div>',unsafe_allow_html=True)
        st.caption("Kırmızı çizgi aday bölgenin sınırını gösterir. Renkler olasılık belirtmez.")
    elif mode=="İşlem türleri":
        karsilastir.show(rgb,overlay(rgb,active),"İşlem türleri",single=True)
    else:
        karsilastir.show(rgb,rgb,"Orijinal",single=True)
    if len(active)>1:
        import numpy as np
        mask=np.logical_or.reduce(list(active.values()))
        ok,buf=cv2.imencode(".png",mask.astype("uint8")*255)
        if ok:st.download_button("Birleşik maskeyi indir",buf.tobytes(),"birlesik.png","image/png",on_click="ignore")
    for k,m in active.items():
        color="#%02x%02x%02x"%COLORS[k]
        area=f"%{100*m.mean():.2f}".replace('.',',')
        st.markdown(f'<div style="display:flex;align-items:center;gap:10px;padding:5px 0"><span style="background:{color};height:13px;width:13px;border-radius:4px"></span><b>{TYPES[k]}</b><span style="margin-left:auto">Alan {area}</span></div>',unsafe_allow_html=True)
        ok,png=cv2.imencode('.png',m.astype('uint8')*255)
        if ok:st.download_button(TYPES[k]+" maskesini indir",png.tobytes(),f"yerel_{k}.png","image/png",key=f"local{k}",on_click="ignore")
    st.caption("Yüzdeler işaretlenen alanın görüntüye oranıdır. Etiket renkleri işlem türünü gösterir. Güven veya doğruluk yüzdesi değildir.")
    details=" · ".join(f"{TYPES[k]} %{100*m.mean():.2f}".replace(".",",") for k,m in active.items())
    return "Bölgesel ısı haritası", heatmap, "Aday alanların fotoğraftaki payı — "+details+". Sarıdan kırmızıya iz güçlenir. Alan oranları güven yüzdesi değildir."
