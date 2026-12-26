from pathlib import Path
import html, re
import streamlit as st

ROOT = Path(__file__).resolve().parent
SAMPLES = {"splice":"Montaj", "color":"Renk değişikliği", "smooth":"Yumuşatma", "blur":"Bulanıklaştırma", "telea":"Nesne silme"}

def markup(code):
    st.markdown(code, unsafe_allow_html=True)

@st.dialog("ImageTrace nasıl çalışır?")
def help_dialog():
    st.write("Bir JPEG yükleyin veya hazır bir örneği seçin. Analiz otomatik başlar. Bu yerel sürümde fotoğraf bilgisayarınızda işlenir.")
    st.markdown("**Şüpheli** veya **Yapay Zekâ Üretimi** güçlü bir sinyal bulunduğunu gösterir. **İncelenmesi Önerilir** sonucunda bulgular kesin bir karar için yetersizdir. **Alarm yok** sonucunda da düzenleme gözden kaçmış olabilir.")
    st.write("Bölge haritası olası düzenlemeleri, teknik harita ise sıkıştırma ve gürültü farklarını gösterir. Temiz fotoğraflarda da bu farklar görülebilir. Renkler güven yüzdesi vermez.")
    st.caption("Fotoğrafın ilk kaydedilen sürümünü kullanın. Mesajlaşma uygulamaları sıkıştırma izlerini değiştirebilir.")

@st.cache_data
def font_css(version):
    css=(ROOT/"web/dist/style.css").read_text(encoding="utf-8")
    return "".join(re.findall(r"@font-face\{[^}]+\}",css))

def header():
    css=(ROOT/"site.css").read_text(encoding="utf-8-sig")
    st.html("<style>"+font_css((ROOT/"web/dist/style.css").stat().st_mtime_ns)+css+"</style>")
    with st.container(key="mast"):
        left,metrics_slot,help_slot,right=st.columns([5.1,1.75,1.55,1.6],vertical_alignment="center")
        left.markdown("""<div class="brand"><svg aria-hidden="true" width="29" height="29" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="2" stroke-linecap="round"><path d="M3 7V5a2 2 0 012-2h2m10 0h2a2 2 0 012 2v2M3 17v2a2 2 0 002 2h2m10 0h2a2 2 0 002-2v-2M3 12h18"/></svg>IMAGETRACE</div>""",unsafe_allow_html=True)
        if metrics_slot.button("Model metrikleri",key="metrics_btn",icon=":material/analytics:",width="stretch"):
            import forensic_lab
            forensic_lab.model_metrics_dialog()
        if help_slot.button("Nasıl çalışır?",key="help_btn",width="stretch"):
            help_dialog()
        right.button("Yeni analiz",icon=":material/add:",type="primary",on_click=reset,width="stretch")

def select(source):
    st.session_state.source=source
    st.session_state.pop("analysis",None)
    st.session_state.pop("clean_demo",None)
    st.session_state.pop("converted_from",None)

def source_picker():
    source=st.session_state.source
    title=st.session_state.photo_name if source=="upload" else (
        "Örnek · "+SAMPLES[source] if source in SAMPLES else
        ("Orijinal örnek" if source=="demo_original" else "Düzenlenmiş örnek"))
    with st.container(key="headline"):
        a,b=st.columns([3,1],vertical_alignment="center")
        heading=a.empty()
        def set_title(label):
            heading.markdown(f'<div class="heading"><h1>{label}<span>.</span></h1><div class="filename">{html.escape(title)}</div></div>',unsafe_allow_html=True)
        if source in SAMPLES:
            clean=b.toggle("Temiz örneği göster",key="clean_demo")
            if source=="splice" and clean:
                st.caption("Bu temiz örnek farklı bir sahneye aittir.")
            title=("Temiz örnek · " if clean else "Düzenlenmiş örnek · ")+SAMPLES[source]
            source+=("_0" if clean else "_1")
    if source=="upload":
        return st.session_state.photo_bytes, set_title
    return (ROOT/"demo_samples"/(source+".jpg")).read_bytes(), set_title

def file_info(width,height,size,converted_from=None):
    kind = f"{html.escape(str(converted_from))} → JPEG" if converted_from else "JPEG"
    markup(f"""<dl class="file-info"><div><dt>Dosya türü</dt><dd>{kind}</dd></div><div><dt>Çözünürlük</dt><dd>{width} × {height} px</dd></div><div><dt>Dosya boyutu</dt><dd>{size/1024:.1f} KB</dd></div></dl>""".replace(".",","))

def magnifier(content):
    theme="""<style>
    .wrap{padding:0;max-width:none}.img-stage{border-radius:9px;box-shadow:none;border:none}
    .hint{color:#c0c0c0;font-size:13px}.toggle-btn,.toggle-btn:not(.is-on){background:#202020;color:#fafafa;border:1px solid #535353;min-height:44px}
    .toggle-btn:hover{background:#333}.toggle-btn:focus-visible{outline:2px solid #08ea02}
    .toggle-btn.is-on .dot{background:#08ea02}
    </style>"""
    st.iframe(content.replace("</head>",theme+"</head>").replace("Yakından incelemek için fareyi fotoğrafın üzerinde gezdirin","Büyütmek için imleci görüntüde gezdirin veya ekrana dokunun."),height="content")

def reset():
    select(None)
    for k in ("photo_name","photo_bytes","photo"):
        st.session_state.pop(k,None)

