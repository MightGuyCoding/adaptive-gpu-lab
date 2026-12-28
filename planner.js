// Dense single-sequence decode, or a synthetic serial denoising pass.
// Decimal GB, milliseconds. Values are hypotheses, never hardware measurements.
const models={
  '70':{name:'Llama 3.3 70B',layers:80,hidden:8192,kv:8,gb:[42.52,49.95,74.98]},
  '32':{name:'Qwen2.5 32B',layers:64,hidden:5120,kv:8,gb:[19.85,23.26,34.82]},
  '14':{name:'Qwen2.5 14B',layers:48,hidden:5120,kv:8,gb:[8.99,10.51,15.7]},
  '7':{name:'Qwen2.5 7B',layers:28,hidden:3584,kv:4,gb:[4.68,5.44,8.1]},
  // MoE models: gb = [Q4_K_M, Q5_K_M estimate, Q8_0] decimal GB from the llama-bench Q4_K_M/Q8_0
  // file sizes; params and moe fractions are from benchmarks/moe_models.json (config + params_b rows).
  'qwen3-coder-30b-a3b':{name:'Qwen3-Coder 30B-A3B',layers:48,hidden:2048,kv:4,params:30.53,
    gb:[18.554,21.708,32.481],moe:{activeFrac:0.10975794562725191,expertFrac:0.9495915246642647}},
  'qwen3.6-35b-a3b':{name:'Qwen3.6 35B-A3B',layers:40,hidden:2048,kv:2,params:35.95,
    gb:[22.119,25.879,36.894],moe:{activeFrac:0.13197157830319903,expertFrac:0.8960293385257301}},
  'gemma-4-26b-a4b':{name:'Gemma 4 26B-A4B',layers:30,hidden:2816,kv:8,params:25.81,
    gb:[16.933,19.812,26.844],moe:{activeFrac:0.17045287872917464,expertFrac:0.8848502626888803}},
  'gpt-oss-20b':{name:'gpt-oss 20B',layers:24,hidden:2880,kv:8,params:20.91,
    gb:[11.607,13.58,12.101],moe:{activeFrac:0.20031035868005742,expertFrac:0.913931018651363}},
  image:{name:'Image · synthetic',layers:32,passes:20,weights:10,workspace:3,activation:32,flops:8000},
  video:{name:'Video · synthetic',layers:48,passes:30,weights:24,workspace:6,activation:128,flops:96000}
}
const defaults={model:'70',quant:0,context:4096,budget:2500,frontier:4000,prompt:512,reserve:1.25,batch:1,platform:350,slots:4,ram:16,
  cpuBW:35,cpuMoe:0,link:12,eff:55,watts:200,baseW:120,hours:4,kwh:0.18,target:5,policy:'realistic',offload:true}
function workload(o){
  const m=models[o.model]
  // Concurrent sequences (batch) multiply KV cache memory/traffic and per-step FLOPs; weights are shared.
  // Synthetic jobs are single batch.
  const B=m.passes?1:Math.max(1,Math.floor(o.batch??1))
  const weights=m.passes?m.weights:m.gb[o.quant]
  // Calibration models may state KV MB per token directly and their parameter count.
  const cache=B*(m.passes?0:(m.kvMb!==undefined?m.kvMb*o.context/1000:2*2*128*m.kv*m.layers*o.context/1e9))
  const params=m.params??Number(o.model)
  if(!m.moe){
    const total=weights+cache
    const flops=B*(m.flops||2*params+4*m.layers*m.hidden*o.context/1e9)
    // Language-model headroom is learned from training runs only.
    return {...m,weights,cache,total,per:total/m.layers,flops,params,batch:B,passes:m.passes||1,
      activation:m.activation||m.hidden*2/1e6,reserve:m.workspace||(o.reserve??defaults.reserve)}
  }
  // Mixture-of-experts: all experts stay in memory (total); per-token reads only shared weights plus
  // the k active experts. cpuMoe = llama.cpp --n-cpu-moe N keeps the expert weights of N of L layers
  // in system RAM and adds a serial CPU bandwidth cost; cpuBW (35 GB/s default) is an ASSUMPTION.
  const L=m.layers
  const N=Math.max(0,Math.min(L,Math.floor(Number(o.cpuMoe??defaults.cpuMoe)||0)))
  const frac=N/L
  const activeExpertFrac=m.moe.activeFrac-(1-m.moe.expertFrac) // expertFrac * k / E
  const total=weights*(1-m.moe.expertFrac*frac)+cache
  const read=weights*(m.moe.activeFrac-activeExpertFrac*frac)+cache
  const activeParams=params*m.moe.activeFrac
  const flops=B*(2*activeParams+4*L*m.hidden*o.context/1e9)
  const cpuMoeMs=weights*activeExpertFrac*frac*1000/(o.cpuBW??defaults.cpuBW)
  // Language-model headroom is learned from training runs only.
  return {...m,weights,cache,total,read,cpuMoeMs,per:total/L,flops,params,activeParams,batch:B,passes:m.passes||1,
    activation:m.activation||m.hidden*2/1e6,reserve:m.workspace||(o.reserve??defaults.reserve)}
}
const GIB=1.073741824 // vendor VRAM labels are binary GiB; weights and KV below are decimal GB
function workstation(o,profiles,prices){
  const w=workload(o), devices={}
  for(const [id,d] of Object.entries(profiles)){
    // cal_r, cal_overhead_ms and cal_tflops come from calibration.json via build_lab.py; absent for uncalibrated cards.
    devices[id]={id,vendor:d.vendor,backend:d.backend,cap:Math.floor((d.vram_gb*GIB-w.reserve)/w.per),
      ms:Math.max((w.read??w.total)*1000/(d.memory_gbps*(d.cal_r??o.eff/100)),w.flops/d.tflops)/w.layers,
      tflops:d.cal_tflops??d.tflops,beta:d.cal_tflops_beta??0,alpha:d.cal_length_alpha??0,overhead:d.cal_overhead_ms??0}
  }
  const cpu={id:'CPU',cap:o.offload?Math.floor((o.ram-6)/w.per):0,
    ms:Math.max((w.read??w.total)*1000/o.cpuBW,w.flops/0.5)/w.layers,tflops:0.5,beta:0,alpha:0}
  function evaluate(cards,strategy='adaptive'){
    if(!cards.length||!compatible(cards,profiles,o.policy))return null
    const ds=cards.map(k=>devices[k])
    if(ds.some(d=>!d||d.cap<1))return null
    const room=ds.reduce((a,d)=>a+d.cap,0)
    const cpuLayers=Math.max(0,w.layers-room)
    if(cpuLayers>cpu.cap)return null
    const need=w.layers-cpuLayers
    const counts=ds.map(()=>0)
    if(strategy==='adaptive'){
      // For identical layers, fill the lowest time per layer first.
      const order=ds.map((_,i)=>i).sort((i,j)=>ds[i].ms-ds[j].ms)
      let left=need
      for(const i of order){counts[i]=Math.min(left,ds[i].cap);left-=counts[i]}
    }else if(strategy==='equal'){
      for(let i=0;i<ds.length;i++){
        counts[i]=Math.floor(need/ds.length)+(i<need%ds.length?1:0)
        if(counts[i]>ds[i].cap)return null
      }
    }else{
      // Benchmark replays may specify explicit relative weights in device order.
      const shares=Array.isArray(strategy)?strategy:ds.map(d=>d.cap)
      if(shares.length!==ds.length||shares.some(x=>!Number.isFinite(x)||x<=0))return null
      const sum=shares.reduce((a,b)=>a+b,0)
      const order=ds.map((d,i)=>{
        const share=need*shares[i]/sum
        counts[i]=Math.floor(share)
        return {i,remainder:share-counts[i]}
      }).sort((a,b)=>b.remainder-a.remainder)
      const left=need-counts.reduce((a,b)=>a+b,0)
      for(let i=0;i<left;i++)counts[order[i].i]++
      if(counts.some((n,i)=>n>ds[i].cap))return null
    }
    const parts=ds.map((d,i)=>({...d,index:i,n:counts[i]})).filter(d=>d.n)
    if(cpuLayers)parts.push({...cpu,n:cpuLayers})
    let linkMs=0
    for(let i=1;i<parts.length;i++){
      const a=parts[i-1],b=parts[i]
      const staged=b.id!=='CPU'&&o.policy==='experimental'&&(a.vendor!==b.vendor||a.backend!==b.backend)
      linkMs+=(staged?2:1)*(w.activation/o.link+0.01)
    }
    // The fitted fixed overhead is paid once per token/pass, not once per card in the path.
    const overhead=Math.max(0,...parts.map(p=>p.overhead||0))
    const time=w.passes*(parts.reduce((a,d)=>a+d.ms*d.n,0)+linkMs+overhead+(w.cpuMoeMs||0))
    const cost=o.platform+cards.reduce((a,k)=>a+prices[k],0)
    const power=o.baseW+o.watts*cards.length
    // Prompt processing (one pass over P prompt tokens): linear term plus quadratic attention term,
    // shared across GPU and CPU parts by layer fraction. CPU layers use the assumed 0.5 effective TFLOPS.
    // Synthetic jobs (multiple passes) show no TTFT.
    const P=o.prompt??512
    const prefillMs=(w.passes===1&&w.batch===1&&Number.isFinite(w.params)&&parts.every(d=>Number.isFinite(d.tflops)))?
      parts.reduce((a,d)=>{
        const sizeScale=Math.pow(Math.max(1,w.params/7),-(d.beta||0))
        const lengthScale=Math.pow(Math.max(1,P/512),-(d.alpha||0))
        return a+(2*w.params*P+4*w.layers*w.hidden*P*P/1e9)*(d.n/w.layers)/(d.tflops*sizeScale*lengthScale)
      },0):null
    return {cards,parts,time,rate:1000*w.batch/time,perStream:1000/time,cost,power,monthly:power/1000*o.hours*30*o.kwh,
      cpuLayers,linkMs:w.passes*linkMs,overheadMs:w.passes*overhead,cpuMoeMs:w.passes*(w.cpuMoeMs||0),
      ttftMs:prefillMs,ppRate:prefillMs?P*1000/prefillMs:null}
  }
  function search(seeds=[],onlySeeds=false){
    let tested=0,fit=0,first=0,leaders=[],stretch=null
    const visited=new Set()
    function check(cards){
      const key=cards.join('+')
      if(visited.has(key))return
      visited.add(key)
      tested++
      const run=evaluate(cards)
      if(!run)return
      fit++
      if(!first&&run.rate>=o.target)first=tested
      if(leaders.length<15||run.time<=leaders.at(-1).time){
        leaders.push(run)
        leaders.sort((a,b)=>a.time-b.time||a.cost-b.cost)
        leaders.length=Math.min(leaders.length,15)
      }
    }
    const keys=Object.keys(prices).filter(k=>devices[k]&&prices[k]>0).sort((a,b)=>prices[a]-prices[b]||a.localeCompare(b))
    for(const prev of seeds){
      if(!Array.isArray(prev)||!prev.length||prev.length>o.slots||!prev.every(k=>keys.includes(k)))continue
      const cards=prev.slice().sort((a,b)=>keys.indexOf(a)-keys.indexOf(b))
      if(compatible(cards,profiles,o.policy)&&cards.reduce((a,k)=>a+prices[k],o.platform)<=o.budget)check(cards)
    }
    const reused=tested
    function visit(cards,start,cost){
      if(cards.length===o.slots)return
      for(let i=start;i<keys.length;i++){
        const k=keys[i],price=cost+prices[k]
        if(price>o.budget+100)break
        const next=[...cards,k]
        if(!compatible(next,profiles,o.policy))continue
        if(price<=o.budget)check(next)
        else if(!stretch||price<=stretch.cost){
          const x=evaluate(next)
          if(x&&x.rate>=o.target&&(!stretch||price<stretch.cost||x.time<stretch.time))stretch=x
        }
        visit(next,i,price)
      }
    }
    if(!onlySeeds)visit([],0,o.platform)
    return {tested,fit,first,reused,leaders,stretch:first?null:stretch}
  }
  // Value ladder up to an explored total cost, independent of the budget cap: cheapest build for each
  // at least 5% gain in rate, plus the cheapest build anywhere in the range that reaches the target.
  function curve(limit=o.frontier){
    const keys=Object.keys(prices).filter(k=>devices[k]&&prices[k]>0).sort((a,b)=>prices[a]-prices[b]||a.localeCompare(b))
    let tested=0; const runs=[]
    function visit(cards,start,cost){
      if(cards.length===o.slots)return
      for(let i=start;i<keys.length;i++){
        const k=keys[i],price=cost+prices[k]
        if(price>limit)break
        const next=[...cards,k]
        if(!compatible(next,profiles,o.policy))continue
        tested++
        const x=evaluate(next)
        if(x)runs.push(x)
        visit(next,i,price)
      }
    }
    visit([],0,o.platform)
    runs.sort((a,b)=>a.cost-b.cost||a.time-b.time)
    const ladder=[]; let best=0
    for(const x of runs){
      if(!ladder.length||x.rate>=best*1.05){
        ladder.push({cards:x.cards,cost:x.cost,rate:x.rate,cpuLayers:x.cpuLayers,cost_per_rate:x.cost/x.rate,
          ttftMs:x.ttftMs,ppRate:x.ppRate,power:x.power})
        best=x.rate
      }
    }
    let hit=null
    for(const x of runs)if(x.rate>=o.target&&(!hit||x.cost<hit.cost||(x.cost===hit.cost&&x.time<hit.time)))hit=x
    return {tested,limit,ladder:ladder.slice(0,15),
      targetHit:hit?{cards:hit.cards,cost:hit.cost,rate:hit.rate,cpuLayers:hit.cpuLayers,ttftMs:hit.ttftMs,ppRate:hit.ppRate}:null}
  }
  return {w,evaluate,search,curve}
}
// Ready layer-split llama-server command for a planner result: -ngl is the GPU layer count,
// and -ts lists the per-card layer counts in run.parts order.
function llamaCommand(run,o){
  const total=models[o.model]&&Number.isFinite(models[o.model].layers)?models[o.model].layers:null
  const cpu=run.cpuLayers||0
  const gpuLayers=total!==null?Math.max(0,total-cpu):run.parts.filter(p=>p.id!=='CPU').reduce((a,p)=>a+p.n,0)
  const gpuParts=run.parts.filter(p=>p.id!=='CPU')
  const ts=gpuParts.map(p=>p.n).join(',')
  const devs=gpuParts.map((p,j)=>{
    const b=String(p.backend||'').toLowerCase()
    const prefix=b==='cuda'?'CUDA':(b==='rocm'||b==='hip')?'ROCm':b==='sycl'?'SYCL':'Vulkan'
    return prefix+(Number.isInteger(p.index)?p.index:j)
  })
  return 'llama-server -m MODEL.gguf -ngl '+gpuLayers+' -sm layer -ts '+ts+
    (devs.length?' --device '+devs.join(','):'')
}
