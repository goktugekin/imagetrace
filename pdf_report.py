"""Generate a local single-page PDF from the completed analysis."""
from datetime import datetime
from io import BytesIO
from pathlib import Path
from threading import Lock
import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

LOCK = Lock()
INK = "#121815"
MUTED = "#47564F"
GREEN = "#006937"
W,H = A4
M = 36
BODY = W-2*M


def _fonts():
    if "Trace" in pdfmetrics.getRegisteredFontNames():
        return
    from matplotlib import get_data_path
    folder = Path(get_data_path())/"fonts"/"ttf"
    for face, file in (("Trace","DejaVuSans.ttf"),("TraceB","DejaVuSans-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(face,str(folder/file)))


def _picture(c, rgb, x, top, width, height):
    h,w = rgb.shape[:2]
    f = min(1,1100/max(w,h))
    if f < 1:
        rgb=cv2.resize(rgb,(max(1,round(w*f)),max(1,round(h*f))),interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".png", cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Rapor görseli oluşturulamadı.")
    c.setFillColor("#EFF2F0")
    c.rect(x,H-top-height,width,height,fill=1,stroke=0)
    c.drawImage(ImageReader(BytesIO(data.tobytes())),x,H-top-height,width,height,
                preserveAspectRatio=True,anchor="c")


def make_pdf(result, view, digest, raw_bytes=None):
    with LOCK:
        _fonts()
        return _render(result,view,digest,raw_bytes=raw_bytes)


def _render(r,view,digest,raw_bytes=None):
    name,image,legend = view
    original=r["visuals"]["original"]
    height,width=original.shape[:2]
    title,note=r["joint_decision"]
    out=BytesIO()
    c=Canvas(out,pagesize=A4,pageCompression=1)
    c.setTitle("ImageTrace | Görüntü analiz raporu")
    c.setAuthor("ImageTrace")

    def text(x,y,message,size=10,bold=False,color=INK,right=False):
        c.setFillColor(color)
        c.setFont("TraceB" if bold else "Trace",size)
        (c.drawRightString if right else c.drawString)(x,H-y,str(message))

    def paragraph(y,message,lines=3):
        size=10
        while True:
            chunks=simpleSplit(message,"Trace",size,BODY)
            if len(chunks)<=lines or size<=7:break
            size-=.5
        for i,line in enumerate(chunks):
            text(M,y+i*(size+4),line,size,color=MUTED)

    def rule(y):
        c.setStrokeColor("#D6DFDA")
        c.line(M,H-y,W-M,H-y)

    c.setFillColor(INK)
    c.rect(0,H-70,W,70,fill=1,stroke=0)
    text(M,42,"IMAGE",17,True,"#FFFFFF")
    text(M+pdfmetrics.stringWidth("IMAGE","TraceB",17),42,"TRACE",17,True,"#51F467")
    text(W-M,31,"GÖRÜNTÜ ANALİZ RAPORU",10,True,"#FFFFFF",True)
    text(W-M,48,datetime.now().astimezone().strftime("%d.%m.%Y   %H:%M   UTC%z"),8,False,"#DCE6DF",True)
    text(M,100,"MODEL KARARI",9,True,GREEN)
    text(W-M,100,f"JPEG   /   {width} × {height} px",9,False,MUTED,True)
    text(M,130,title,21,True)
    paragraph(151,note,4)
    rule(206)
    pw=(BODY-14)/2
    for x,label,rgb in [(M,"Orijinal fotoğraf",original),(M+pw+14,name,image)]:
        text(x,229,label,10,True)
        _picture(c,rgb,x,241,pw,202)
    paragraph(464,legend,4)
    rule(520)
    text(M,546,"Tarama sonuçları",14,True)
    ai=r["ai_result"]
    local=r["local"]
    score=lambda v:f"{v:.3f}".replace(".",",")
    rows=[
        ("Random Forest",score(r["rf_score"])+"   /   Eşik "+score(r["decision_threshold"])),
        ("Yapay zekâ üretimi",score(ai["p_ai"])+"   /   Eşik "+score(ai["ai_threshold"])),
        ("Kopyalama","Alarm" if r["jpeg_plus"]["decision"]["alert"] else "Alarm yok"),
        ("Yerel tarama","Atlandı" if local.get("skipped") else (f"{len(local['layers'])} işlem türünde aday" if local["layers"] else "Bölge adayı yok")),
        ("Yüz ve vücut",score(r["region_result"]["edit_prob"]) if r["user_report"].scene_type in ("portrait","full_body") else "Karara katılmadı"),
    ]
    if raw_bytes:
        try:
            import forensic_lab
            prov = forensic_lab.inspect_provenance(raw_bytes)
            q_part = f"Q≈{prov['est_quality']}" if prov["est_quality"] else "Q belirsiz"
            exif_part = f"EXIF ({prov['exif_count']})" if prov["has_exif"] else "EXIF yok"
            c2pa_part = " · C2PA var" if prov["c2pa_detected"] else ""
            rows.append(("Dosya kökeni", f"{q_part}   /   {exif_part}{c2pa_part}"))
        except Exception:
            pass
    step_y = 21 if len(rows) > 5 else 24
    for j,(label,value) in enumerate(rows):
        y=570+step_y*j
        text(M,y,label,10,color=MUTED)
        text(W-M,y,value,10,True,right=True)
        rule(y+7)
    paragraph(699,"Skorlar ilgili modelin çıktısıdır. Genel kararın doğruluk yüzdesini göstermez.")
    text(M,738,"Dosya parmak izi  /  SHA-256",9,True)
    text(M,756,digest,8,False,MUTED)
    rule(782)
    text(M,805,"Sonuçlar tek başına adli kanıt sayılmaz.",9,True)
    text(W-M,805,"1 / 1",9,False,MUTED,True)
    c.showPage()
    c.save()
    return out.getvalue()

