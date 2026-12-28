// Evaluate public measurements with the same planner shipped to users.
const fs=require('node:fs')
const scripts=[...fs.readFileSync('GPU Lab.html','utf8').matchAll(/<script[^>]*>([^]*?)<\/script>/g)].map(m=>m[1])
const {workstation,defaults,models}=new Function(scripts[0]+scripts[2]+';return {workstation,defaults,models}')()
const {profiles}=JSON.parse(scripts[1].match(/const data=(.*), \$=/)[1])
// Ambiguous AMD label. Use nominal hardware only, never train a catalog profile on this rig.
profiles.GTX1080Ti={vendor:'NVIDIA',backend:'Vulkan',vram_gb:11,memory_gbps:484,tflops:8}
profiles.VegaProxy={vendor:'AMD',backend:'Vulkan',vram_gb:16,memory_gbps:1024,tflops:9}
const prices=Object.fromEntries(Object.keys(profiles).map(k=>[k,0]))
const input=JSON.parse(fs.readFileSync(0,'utf8'))
const results=input.map(row=>{
  models.sample=row.arch
  const lab=workstation({...defaults,model:'sample',context:64,policy:'experimental',offload:false},profiles,prices)
  const x=lab.evaluate(row.cards,row.ratio)
  if(!x||x.parts.length!==row.cards.length)throw Error('Incomplete placement for '+row.model)
  return {rate:x.rate,layers:x.parts.map(d=>d.n).join('/')}
})
console.log(JSON.stringify(results))
