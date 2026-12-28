// Pure search over ordered, contiguous, whole-layer placements. No file or network access.
function layerExperiment(profiles, settings, cards, collect=false) {
  if (!Array.isArray(cards) || !cards.length || cards.length>4 ||
      cards.some(k=>!Object.hasOwn(profiles,k))) throw Error('Choose one to four known GPUs')
  const o={...defaults,...settings,offload:false,batch:1}
  if (!compatible(cards,profiles,o.policy)) throw Error('The selected mode excludes this combination.')
  const prices=Object.fromEntries(cards.map(k=>[k,0]))
  const lab=workstation(o,profiles,prices), w=lab.w
  if (w.passes!==1 || !(w.total>0) || !(o.reserve>=0) || !(o.context>=0) || !(o.link>0))
    throw Error('Invalid decode scenario')
  const n=cards.length, caps=cards.map(k=>Math.max(0,Math.floor((profiles[k].vram_gb*GIB-w.reserve)/w.per)))
  const baseline=lab.evaluate(cards,'capacity')
  const cache=new Map()
  const key=a=>a.join('/')
  function score(a){
    if(a.some((x,i)=>x<0||x>caps[i]))return null
    const id=key(a)
    if(cache.has(id))return cache.get(id)
    // Remove idle slots rather than silently assigning their layers to host RAM.
    const active=cards.filter((_,i)=>a[i]>0), counts=a.filter(x=>x>0)
    const r=lab.evaluate(active,counts)
    if(!r || r.cpuLayers || r.parts.some((p,i)=>p.n!==counts[i]))throw Error('Layer assignment mismatch')
    const row={layers:a.slice(),rate:r.rate,ms:r.time,active:active.length,
      balance:a.reduce((sum,x)=>sum+x*x,0)}
    cache.set(id,row)
    return row
  }
  // Within numerical ties, balance counts, then prefer earlier slots.
  function compare(a,b){
    if(Math.abs(a.ms-b.ms)>1e-9)return a.ms-b.ms
    if(a.balance!==b.balance)return a.balance-b.balance
    for(let i=0;i<n;i++)if(a.layers[i]!==b.layers[i])return b.layers[i]-a.layers[i]
    return 0
  }
  const initial=baseline?score(cards.map((_,i)=>baseline.parts.find(p=>p.index===i)?.n||0)):null
  // Feedback phase: try transfers of decreasing size. Each round moves only
  // to a strictly better candidate. No exhaustive results exist at this point.
  function climb(keepAll){
    let current=initial
    if(!current || (keepAll && current.active<n))return null
    const path=[current],visited=new Set([key(current.layers)])
    for(let step=2**Math.floor(Math.log2(w.layers));step>=1;step/=2){
      while(true){
        let next=current
        for(let i=0;i<n;i++)for(let j=0;j<n;j++){
          if(i===j || current.layers[i]<step+Number(keepAll))continue
          const trial=current.layers.slice()
          trial[i]-=step
          trial[j]+=step
          const candidate=score(trial)
          if(!candidate)continue
          visited.add(key(trial))
          if(compare(candidate,next)<0)next=candidate
        }
        if(next===current)break
        current=next
        path.push(current)
      }
    }
    return {path,probed:visited.size,best:current}
  }
  const adaptive=climb(true),flexible=climb(false)
  let tested=0
  const feasible=[],a=Array(n).fill(0)
  function enumerate(i,left){
    if(i===n-1){
      a[i]=left
      tested++
      const row=score(a)
      if(row)feasible.push(row)
      return
    }
    for(let k=0;k<=left;k++){a[i]=k;enumerate(i+1,left-k)}
  }
  enumerate(0,w.layers)
  feasible.sort(compare)
  function summary(rows,walk){
    const best=rows[0]
    if(!best)return null
    return {best,valid:rows.length,ties:rows.filter(x=>Math.abs(x.ms-best.ms)<=1e-9).length,
      gain:initial?100*(best.rate/initial.rate-1):null,walk,
      verified:walk?Math.abs(best.ms-walk.best.ms)<=1e-9:false}
  }
  return {cards,settings:o,layers:w.layers,totalGB:w.total,caps,tested,valid:feasible.length,
    initial,all:summary(feasible.filter(x=>x.active===n),adaptive),any:summary(feasible,flexible),
    rows:collect?feasible:undefined}
}
