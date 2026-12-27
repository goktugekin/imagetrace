from pathlib import Path
import base64, io, json, re, subprocess, tempfile
from PIL import Image, ImageOps
import streamlit as st
import site_ui
ROOT=Path(__file__).resolve().parent
DIST=ROOT/'web'/'dist'

_SUPPORTED_RE = r"/\.(jpe?g|png|webp|heic|heif)$/i"


def _convert_heic_wic(raw: bytes) -> bytes:
    """Windows WIC (PresentationCore) ile iPhone HEIC/HEIF dosyasını Q=95 JPEG'e çevir."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.heic"
        dst = Path(tmp) / "out.jpg"
        src.write_bytes(raw)
        ps = (
            "Add-Type -AssemblyName PresentationCore; "
            f"$fs = [System.IO.File]::OpenRead('{src}'); "
            "$dec = [System.Windows.Media.Imaging.BitmapDecoder]::Create($fs, "
            "[System.Windows.Media.Imaging.BitmapCreateOptions]::PreservePixelFormat, "
            "[System.Windows.Media.Imaging.BitmapCacheOption]::OnLoad); "
            "$enc = New-Object System.Windows.Media.Imaging.JpegBitmapEncoder; "
            "$enc.QualityLevel = 95; $enc.Frames.Add($dec.Frames[0]); "
            f"$ofs = [System.IO.File]::Create('{dst}'); $enc.Save($ofs); $ofs.Close(); $fs.Close()"
        )
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps],
            capture_output=True, timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0 or not dst.is_file():
            raise ValueError("HEIC dönüştürülemedi.")
        return dst.read_bytes()


def _encode_rgb_jpeg(im: Image.Image, max_bytes: int = 10 * 1024 * 1024) -> bytes:
    """EXIF yönünü düzelt, şeffaf kanalı beyaz zemine birleştir ve <=max_bytes JPEG üret."""
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        rgb = bg
    else:
        rgb = im.convert("RGB")
    for q in (95, 90, 85):
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=q, subsampling=2, optimize=False)
        data = buf.getvalue()
        if len(data) <= max_bytes:
            return data
    return data


def normalize_uploaded_image(raw: bytes, filename: str) -> tuple[bytes, str | None]:
    """JPEG ise özgün baytları koru; PNG, WebP veya HEIC ise yüksek kaliteli RGB JPEG'e çevir."""
    if raw.startswith(b"\xff\xd8\xff"):
        return raw, None
    ext = Path(filename).suffix.lower().lstrip(".")
    is_heic = b"ftypheic" in raw[:32].lower() or b"ftypmif1" in raw[:32].lower() or b"ftypheix" in raw[:32].lower() or ext in ("heic", "heif")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            orig_fmt = (im.format or ext or "Görüntü").upper()
            return _encode_rgb_jpeg(im), orig_fmt
    except Exception:
        if is_heic:
            jpg = _convert_heic_wic(raw)
            with Image.open(io.BytesIO(jpg)) as im:
                orient = im.getexif().get(274, 1)
                if jpg.startswith(b"\xff\xd8\xff") and orient == 1 and len(jpg) <= 10 * 1024 * 1024:
                    return jpg, "HEIC"
                return _encode_rgb_jpeg(im), "HEIC"
        raise ValueError("Desteklenmeyen veya bozuk görüntü dosyası.")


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
    js = (DIST/'entry.js').read_text(encoding='utf8')
    js = (
        js.replace("!/\\.jpe?g$/i.test(u.name)", f"!{_SUPPORTED_RE}.test(u.name)")
          .replace('accept: ".jpg,.jpeg,image/jpeg"', 'accept: ".jpg,.jpeg,.png,.webp,.heic,.heif,image/jpeg,image/png,image/webp,image/heic,image/heif"')
          .replace("En fazla 10 MB boyutunda bir JPEG seçin.", "En fazla 10 MB boyutunda JPEG, PNG, WebP veya HEIC seçin.")
          .replace("Yerel analiz   ·   JPEG   ·   En fazla 10 MB ve 20 MP", "Yerel analiz   ·   JPEG · PNG · WebP · HEIC   ·   En fazla 10 MB ve 20 MP")
    )
    hero=st.components.v2.component('image_trace_landing',html='<div id="landing"></div>',css='/* ImageTrace */\n'+css,js=js)
    return hero,samples,fonts

def display():
    hero,samples,fonts=component((DIST/'entry.js').stat().st_mtime_ns)
    st.html('<style>'+fonts+"""
    [data-testid=stHeader],footer{display:none}
    .block-container{max-width:none!important;padding:0!important}
    [data-testid=stMainBlockContainer] [data-testid=stVerticalBlock]{gap:0}
    </style>""")
    result=hero(data={'samples':samples},key="intro",on_action_change=lambda:None)
    import xai_assistant
    xai_assistant.render_floating_assistant(context=None)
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
            raw, converted_from = normalize_uploaded_image(raw, name)
            if len(raw)>10*1024*1024:raise ValueError
        except (TypeError,ValueError):
            st.error("Fotoğraf okunamadı. Geçerli bir JPEG, PNG, WebP veya HEIC dosyası seçin (en fazla 10 MB).")
            return
        st.session_state.photo_name=Path(name).name
        st.session_state.photo_bytes=raw
        site_ui.select("upload")
        if converted_from:
            st.session_state.converted_from=converted_from
    st.rerun()


