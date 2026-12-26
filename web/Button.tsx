import {forwardRef,type ButtonHTMLAttributes} from "react"
import {Slot} from "@radix-ui/react-slot"
import {cva,type VariantProps} from "class-variance-authority"
import {twMerge} from "tailwind-merge"
const styles=cva("inline-flex items-center justify-center gap-2 transition-all active:scale-[.97] min-h-11 disabled:opacity-50 disabled:pointer-events-none",{
 variants:{variant:{navCta:"text-foreground bg-nav-button hover:bg-nav-button/80 rounded-lg uppercase text-xs tracking-widest px-6",hero:"bg-primary text-primary-foreground hover:brightness-110",heroOutline:"bg-white text-background hover:brightness-90"}}})
type Props=ButtonHTMLAttributes<HTMLButtonElement>&VariantProps<typeof styles>&{asChild?:boolean}
export const Button=forwardRef<HTMLButtonElement,Props>(({className,variant,asChild,...props},ref)=>{
 const Comp=asChild?Slot:"button"
 return <Comp ref={ref} className={twMerge(styles({variant}),className)} {...props}/>
})
