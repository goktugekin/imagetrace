from pathlib import Path
import base64,json,re
import streamlit as st
import site_ui
ROOT=Path(__file__).resolve().parent
DIST=ROOT/'web'/'dist'

@st.cache_resource
def component(version):
    css=(DIST/'style.css').read_text(encoding='utf8')
    fonts=''.join(re.findall(r'@font-face\{[^}]+\}',css))
    samples=[]
    choices=[("demo_original","Orijinal","demo_original"),("demo_spliced","Düzenlenmiş","demo_spliced")]
    for key,label in site_ui.SAMPLES.items():
        choices.append((key+"_clean","Temiz · "+label,key+"_0"))
        choices.append((key,"Düzenlenmiş · "+label,key+"_1"))
    for key,label,name in choices:
        data=(ROOT/'demo_samples'/(name+'.jpg')).read_bytes()
        samples.append([key,label,'data:image/jpeg;base64,'+base64.b64encode(data).decode()])
    hero=st.components.v2.component('image_trace_landing',html='<div id="landing"></div>',css='/* ImageTrace */\n'+css,js=(DIST/'entry.js').read_text(encoding='utf8'))
    return hero,samples,fonts

def display():
    hero,samples,fonts=component((DIST/'entry.js').stat().st_mtime_ns)
    st.html('<style>'+fonts+"""
    [data-testid=stHeader],footer{display:none}
    .block-container{max-width:none!important;padding:0!important}
    [data-testid=stMainBlockContainer] [data-testid=stVerticalBlock]{gap:0}
    </style>""")
    result=hero(data={'samples':samples},key="intro",on_action_change=lambda:None)
    action=result.action
    if not action:return
    if action in [item[0] for item in samples]:
        site_ui.select(action.removesuffix("_clean"))
        if action.endswith("_clean"):
            st.session_state.clean_demo=True
    else:
        try:
            name,data=json.loads(action)
            raw=base64.b64decode(data,validate=True)
            if not raw or len(raw)>10*1024*1024:raise ValueError
        except (TypeError,ValueError):
            st.error("JPEG okunamadı. Lütfen dosyayı kontrol edin.")
            return
        st.session_state.photo_name=Path(name).name
        st.session_state.photo_bytes=raw
        site_ui.select("upload")
    st.rerun()


