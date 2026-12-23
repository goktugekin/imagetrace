"""JPEG Plus bölge ağı ve fotometrik karar filtresi."""
from sinir_harita import analyze,localize,j85_motor,cv2,np,json,base64,sys
from sinir_bolge import improve
from astra_kalite import tables, standard
from jpeg_destek import apply_filter
from pathlib import Path
import subprocess,io,os
def png(x):return base64.b64encode(cv2.imencode('.png',x)[1]).decode()


def region_quality(data, quality):
    # 95 için ana aday üretim yolunu koru. 75/85 yama eşiklerini kullanma.
    if quality is None and data.startswith(b"\xff\xd8") and tables(data) == standard(95):
        return 95
    return quality


def run(data):
    d=analyze(data)
    old=d['alert']
    legacy=j85_motor.old.iz_aday.original(data) if old and d['old'] else None
    w=[]
    seed,names=localize(data,d,legacy,w)
    prior=improve(j85_motor.old.iz_aday.hm.decode(data),seed,w) if w and d['quality'] else seed
    heat=prior
    d['old']=old
    d['refined']=False
    d['region_quality'] = region_quality(data, d['quality'])
    if d['region_quality']:
        from ince_aday import alternatives
        pairs=[(seed,w)] if seed.any() else [(h,[m]) for _,h,m in alternatives(data)]
        if pairs:
            path=Path(__file__).resolve().parent
            exe = os.getenv("IMAGETRACE_GPU", sys.executable)
            buf=io.BytesIO()
            np.savez(buf,im=np.frombuffer(data,np.uint8),count=len(pairs),**{f'h{i}':h for i,(h,_) in enumerate(pairs)},**{f'w{i}':np.asarray(ms) for i,(_,ms) in enumerate(pairs)})
            try:
                result=subprocess.run([exe,'-B','ince_worker.py'],input=buf.getvalue(),cwd=path,capture_output=True,timeout=90,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                with np.load(io.BytesIO(result.stdout),allow_pickle=False) as z:
                    if seed.any() or float(z['score'])>=.6:
                        heat=z['heat']
                        if np.count_nonzero(heat)<.9*np.count_nonzero(prior):
                            heat=np.maximum(prior,heat)
                        if not seed.any():names.append('Ek bölge eşleşmesi')
                        d['alert']=True
                        d['refined']=True
            except (OSError,subprocess.SubprocessError,ValueError,KeyError) as e:
                print(str(e),file=sys.stderr)
                d['fallback']=True
    d['regions'] = names
    if d.get('fallback'):
        d.update(raw_alert=d['alert'], filter_mode='unavailable')
    else:
        heat = apply_filter(data, heat, d)
    d.update(previous_png=png(prior), map_png=png(heat))
    return d
if __name__=='__main__':print(json.dumps(run(sys.stdin.buffer.read())))
