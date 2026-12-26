const tokens="background foreground primary primary-foreground secondary secondary-foreground muted muted-foreground accent accent-foreground destructive border input ring nav-button hero-bg".split(" ")
module.exports={content:["./*.tsx"],theme:{extend:{
colors:Object.fromEntries(tokens.map(k=>[k,"hsl(var(--"+k+") / <alpha-value>)"])),
fontFamily:{sora:["Sora Variable","Sora","sans-serif"]},
keyframes:{"fade-up":{"0%":{opacity:0,transform:"translateY(20px)",filter:"blur(4px)"},"100%":{opacity:1,transform:"translateY(0)",filter:"blur(0)"}},"fade-in":{"0%":{opacity:0},"100%":{opacity:1}}},
animation:{"fade-up":"fade-up .7s cubic-bezier(.16,1,.3,1) both","fade-in":"fade-in .5s ease-out both"}
}},plugins:[require("tailwindcss-animate")]}
