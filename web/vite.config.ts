import {defineConfig} from "vite"
export default defineConfig({
  esbuild:{jsx:"automatic"},
  define:{"process.env.NODE_ENV":JSON.stringify("production")},
  build:{target:"es2022",lib:{entry:"main.tsx",formats:["es"],fileName:()=>"entry.js",cssFileName:"style"},
  rollupOptions:{output:{inlineDynamicImports:true}}}
})
