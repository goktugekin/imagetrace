import {lazy,Suspense,useState,useRef,Component,type ReactNode} from "react"
import {createRoot} from "react-dom/client"
import {ScanLine,Upload,ArrowUpRight,X} from "lucide-react"
import {Button} from "./Button"
import "@fontsource-variable/sora"
import "./site.css"

const Spline=lazy(()=>import("@splinetool/react-spline"))
const url="https://prod.spline.design/Slk6b8kz3LRlKiyk/scene.splinecode"
type Bridge={parentElement:ShadowRoot,data:{samples:string[][]},setTriggerValue:(name:string,v:string)=>void}
class Boundary extends Component<{children:ReactNode}> {
 state={error:false}
 static getDerivedStateFromError(){return {error:true}}
 render(){return this.state.error?null:this.props.children}
}
function Hero({data,setTriggerValue}:Bridge){
 const picker=useRef<HTMLInputElement>(null), dialog=useRef<HTMLDialogElement>(null)
 const [ready,loaded]=useState(false),[panel,show]=useState(""),[error,warn]=useState(""),[busy,send]=useState(false)
 const [motion]=useState(()=>!matchMedia("(prefers-reduced-motion: reduce)").matches)
 function open(name:string){show(name);dialog.current?.showModal()}
 function choose(){picker.current?.click()}
 function submit(name:string){send(true);dialog.current?.close();setTriggerValue("action",name)}
 function file(f?:File){
  if(!f)return
  if(!/\.jpe?g$/i.test(f.name)||!f.size||f.size>10*1024*1024){warn("En fazla 10 MB boyutunda bir JPEG seçin.");return}
  const r=new FileReader()
  r.onerror=()=>warn("Dosya okunamadı. Başka bir fotoğraf seçin.")
  r.onload=()=>submit(JSON.stringify([f.name,String(r.result).split(",")[1]]))
  r.readAsDataURL(f)
 }
 return <section className="relative min-h-screen flex items-end bg-hero-bg overflow-hidden font-sora antialiased text-foreground" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();file(e.dataTransfer.files[0])}}>
  {!ready&&<div className="lens" aria-hidden/>}
  <div className={"absolute inset-0 transition-opacity duration-700 "+(ready?"opacity-100":"opacity-0")}>
   {motion&&<Boundary><Suspense fallback={null}><Spline scene={url} onLoad={()=>loaded(true)} className="w-full h-full"/></Suspense></Boundary>}
  </div>
  <div className="absolute inset-0 shade pointer-events-none z-[1]"/>
  <nav className="fixed top-0 left-0 right-0 z-50 flex items-center justify-between px-6 md:px-8 lg:px-16 py-5 animate-fade-in">
   <div className="flex gap-2 items-center text-xl font-semibold tracking-tight"><ScanLine className="text-primary" size={29}/>IMAGETRACE</div>
   <div className="hidden md:flex gap-5 lg:gap-8">{["Analizler","Örnekler","Nasıl çalışır?","Gizlilik"].map(t=><button key={t} className="text-xs lg:text-sm uppercase tracking-widest text-neutral-300 hover:text-white transition-colors" onClick={()=>open(t)}>{t}</button>)}</div>
   <Button variant="navCta" className="hidden md:inline-flex" onClick={choose}>Fotoğraf seç <ArrowUpRight size={16}/></Button>
  </nav>
  <div className="relative pointer-events-none z-10 w-full max-w-2xl px-6 md:px-10 pt-32 pb-10">
   <h1 style={{animationDelay:".2s"}} className="animate-fade-up text-[clamp(3rem,8vw,6rem)] font-bold leading-[1.05] tracking-[-.05em] mb-2 md:mb-4">IMAGE<span className="text-primary">TRACE</span></h1>
   <p style={{animationDelay:".4s"}} className="animate-fade-up text-foreground/90 text-[clamp(1.125rem,2.5vw,1.875rem)] font-light mb-3 md:mb-6">Fotoğrafın izini sür.</p>
   <p style={{animationDelay:".55s"}} className="animate-fade-up text-neutral-300 text-[clamp(.875rem,1.5vw,1.25rem)] font-light mb-5 md:mb-8 max-w-[530px]">Yapay zekâ üretimi, montaj ve kopyalama izlerini araştır. Şüpheli bölgeleri ısı haritasında incele.</p>
   <div style={{animationDelay:".7s"}} className="flex flex-wrap gap-3 font-bold animate-fade-up">
    <Button disabled={busy} variant="hero" className="action" onClick={choose}><Upload size={17}/>Fotoğraf seç</Button>
    <Button disabled={busy} variant="heroOutline" className="action" onClick={()=>open("Örnekler")}>Örnekler<ArrowUpRight size={18}/></Button>
   </div>
   <input hidden type="file" ref={picker} accept=".jpg,.jpeg,image/jpeg" onChange={e=>{file(e.target.files?.[0]);e.target.value=""}}/>
   <p role="status" style={{animationDelay:".85s"}} className="animate-fade-up mt-5 md:mt-6 text-neutral-400 font-light text-xs">{busy?"Analiz başlatılıyor…":error||"Yerel analiz   ·   JPEG   ·   En fazla 10 MB ve 20 MP"}</p>
  </div>
  <dialog ref={dialog} onClick={e=>{if(e.target===dialog.current)dialog.current.close()}} aria-label={panel} className="bg-background text-foreground rounded-2xl m-auto w-[92%] max-w-2xl">
   <div className="p-6"><div className="flex justify-between items-center mb-5"><h2 className="text-2xl font-semibold">{panel}</h2><button aria-label="Kapat" onClick={()=>dialog.current?.close()} className="p-3"><X/></button></div>
   {panel==="Örnekler"?<div className="grid grid-cols-2 sm:grid-cols-3 gap-3">{data.samples.map(([id,title,img])=><button key={id} className="overflow-hidden rounded-lg text-sm bg-secondary hover:text-primary" onClick={()=>submit(id)}><img src={img} alt="" className="aspect-video object-cover w-full"/><span className="block py-3">{title}</span></button>)}</div>:
   <p className="text-neutral-300 leading-relaxed">{{"Analizler":"Yapay zekâ üretimi, kopyalama, montaj, nesne silme, yüz rötuşu, bulanıklaştırma, yumuşatma ve bölgesel renk değişikliği için izler aranır. Her işlem aynı güvenilirlikle tespit edilemez.","Nasıl çalışır?":"Bir JPEG seç veya sayfaya sürükle. Analiz otomatik başlar. Isı haritası olası düzenleme alanlarını gösterir. Renkler güven yüzdesi vermez. Sonuç tek başına adli kanıt sayılmaz.","Gizlilik":"Seçtiğin fotoğraf bu bilgisayardaki uygulamada işlenir. Arka plandaki 3B sahne Spline üzerinden yüklenir. Geri bildirim verirsen karar ve dosyanın dijital özeti yerel olarak kaydedilir."}[panel]}</p>}
   </div>
  </dialog>
 </section>
}
export default function mount(bridge:Bridge){
 const host=bridge.parentElement.querySelector("#landing")!
 const root=createRoot(host)
 root.render(<Hero {...bridge}/>)
 return ()=>root.unmount()
}
