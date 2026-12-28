// Browser counterpart of fabric.py and memory.py. Units are MB and ms.
function compatible(cards,profiles,policy){
  if(policy!=='realistic')return true
  const ds=cards.map(k=>profiles[k])
  if(ds.some(d=>d.backend==='Legacy'||d.backend!==ds[0].backend))return false
  if(ds.some(d=>d.architecture==='Blackwell')&&ds.some(d=>['Pascal','Volta'].includes(d.architecture)))return false
  return !cards.includes('MI210')||cards.every(k=>k==='MI210')
}

function simulate({cards,base,profiles,batches,rate,shared,host,policy,mixedOnly,warmOnly}) {
  if(!compatible(cards,profiles,policy))return null
  const w=base.workload, layers=w.groups.flatMap(g=>Array(g.count).fill(g))
  const n=layers.length, m=cards.length, B=w.buffers
  const ids=cards.map((k,i)=>k+(cards.indexOf(k)<i?'#'+(1+cards.slice(0,i).filter(x=>x===k).length):''))
  const links=ids.map((a,i)=>ids.map((b,j)=>{
    const override=base.overrides.find(l=>l.src===a&&l.dst===b)
    const src=profiles[cards[i]],dst=profiles[cards[j]]
    if(policy==='experimental'&&(src.vendor!==dst.vendor||src.backend!==dst.backend))
      return 2*(w.activation_mb/Math.min(rate,host.gbps/(shared?m:1),override?.gbps??Infinity)+host.latency_us/1000)
    return w.activation_mb/Math.min(rate,override?.gbps??Infinity)+(override||base.link).latency_us/1000
  }))
  const copy=layers.map(g=>g.weights_mb?g.weights_mb/(shared?host.gbps/m:host.gbps)+host.latency_us/1000:0)
  const stages=cards.map((k,i)=>{
    const d=profiles[k], costs=layers.map(g=>Math.max(g.traffic_mb/d.memory_gbps,g.gflops/d.tflops))
    return layers.map((_,a)=>{
      let fixed=1000*base.reserve_gb+B*w.activation_mb, scratch=0, total=0, largest=0, time=0
      const list=[]
      for(let j=a;j<n;j++){
        const g=layers[j]
        fixed+=g.cache_mb
        scratch=Math.max(scratch,g.scratch_mb)
        total+=g.weights_mb
        largest=Math.max(largest,g.weights_mb)
        time+=costs[j]
        const room=1000*d.vram_gb-fixed-scratch
        if(room<largest) break
        let slots=0, used=total, boundary=j+1
        if(total>room){
          slots=room>=2*largest?2:1
          used=slots*largest
          boundary=a
          while(used+layers[boundary].weights_mb<=room) used+=layers[boundary++].weights_mb
        }
        list.push({i,a,end:j+1,time,slots,boundary,mb:fixed+scratch+used,costs})
      }
      return list
    })
  })
  const plan=[], compute=new Float64Array(m), wire=new Float64Array(m), free=new Float64Array(m*B)
  const dma=new Float64Array(m), release=new Float64Array(m*2)
  // mode 0 resident, 1 predicted, 2 on demand
  function run(mode,events){
    compute.fill(0);wire.fill(0);free.fill(0);dma.fill(0);release.fill(0)
    for(let b=0;b<batches;b++){
      let t=free[b%B]
      for(let p=0;p<plan.length;p++){
        const s=plan[p], slot=p*B+b%B
        t=Math.max(t,compute[p])
        const begin=t
        if(!mode || (b && !s.slots)) t+=s.time
        else for(let j=s.a;j<s.end;j++){
          if(!b || j>=s.boundary){
            const rolling=j>=s.boundary
            const idx=rolling?2*p+(b*(s.end-s.boundary)+j-s.boundary)%s.slots:0
            const start=Math.max(dma[p],rolling?release[idx]:0,mode===2?t:0)
            dma[p]=start+copy[j]
            if(events)events.push([s.i,start,dma[p],b,'Load'])
            t=Math.max(t,dma[p])
            if(rolling)release[idx]=t+s.costs[j]
          }
          if(events)events.push([s.i,t,t+s.costs[j],b,'Compute'])
          t+=s.costs[j]
        }
        if(events&&(!mode||(b&&!s.slots)))events.push([s.i,begin,t,b,'Compute'])
        compute[p]=t
        if(p+1<plan.length){
          const start=Math.max(t,wire[p],free[slot+B])
          t=wire[p]=start+links[s.i][plan[p+1].i]
          if(events)events.push([s.i,start,t,b,'Send'])
        }
        free[slot]=t
      }
    }
    return compute[plan.length-1]
  }
  let best=Infinity, winner, count=0
  function search(a,mask,stream){
    for(let i=0;i<m;i++){
      if(mask&(1<<i)) continue
      for(const s of stages[i][a]){
        if(!stream&&s.slots)break
        plan.push(s)
        if(s.end===n){
          if(mixedOnly&&!plan.some(x=>profiles[cards[x.i]].vendor!==profiles[cards[plan[0].i]].vendor)){
            plan.pop()
            continue
          }
          count++
          const ms=run(stream?1:0)
          if(ms<best){best=ms;winner=plan.slice()}
        }else if(plan.length<m)search(s.end,mask|(1<<i),stream)
        plan.pop()
      }
    }
  }
  search(0,0,false)
  const warm=winner?best:null
  if(warmOnly&&!winner)return null
  if(!winner)search(0,0,true)
  if(!winner)return null
  plan.push(...winner)
  const events=[], coldEvents=[]
  if(warm)run(0,events)
  const cold=run(1,coldEvents), demand=run(2)
  return {cards,ids,warm,cold,demand,count,events,coldEvents,plan:winner.map(({costs,...s})=>s)}
}

// Screen large searches before running the full placement simulator.
function optimize(opts,progress){
  const {prices,budget,max,metric,profiles,policy,base,batches}=opts
  const keys=Object.keys(prices), combos=[], w=base.workload
  const mb=w.groups.reduce((t,g)=>t+g.count*(g.weights_mb+g.cache_mb),0)
  const overhead=base.reserve_gb*1000+w.buffers*w.activation_mb+Math.min(...w.groups.map(g=>g.scratch_mb))
  const speed={},capacity={}
  for(const k of keys){
    const d=profiles[k]
    capacity[k]=1000*d.vram_gb-overhead
    speed[k]=1/w.groups.reduce((t,g)=>t+g.count*Math.max(g.traffic_mb/d.memory_gbps,g.gflops/d.tflops),0)
  }
  let tested=0
  function enumerate(cards,start,price,room,throughput){
    if(cards.length){
      const mixed=cards.some(k=>profiles[k].vendor!==profiles[cards[0]].vendor)
      if(!opts.mixedOnly||mixed){
        tested++
        if(metric==='cold'||room>=mb){
          const n=cards.length
          const transfer=(n-1)*w.activation_mb/opts.rate*(mixed&&policy==='experimental'?2:1)
          const loading=metric==='cold'?(mb+Math.max(0,mb-room)*(batches-1))/(opts.host.gbps*(opts.shared?1:n)):0
          const score=(batches+n-1)/throughput+transfer+loading
          combos.push({cards,price,score})
        }
      }
    }
    if(cards.length===max)return
    for(let i=start;i<keys.length;i++){
      const k=keys[i],next=price+prices[k]
      if(next>budget)continue
      const build=[...cards,k]
      if(compatible(build,profiles,policy))enumerate(build,i,next,room+capacity[k],throughput+speed[k])
    }
  }
  enumerate([],0,0,0,0)
  // Preserve vendor and card-count diversity in addition to high throughput.
  const limit=opts.exact||(metric==='warm'&&combos.length<=500)?Infinity:80
  let shortlist=combos
  if(combos.length>limit){
    combos.sort((a,b)=>a.score-b.score)
    const keep=new Set(combos.slice(0,limit)), seen=new Set()
    for(const c of combos){
      const group=c.cards.length+Array.from(new Set(c.cards.map(k=>profiles[k].vendor))).sort().join()
      if(!seen.has(group)){seen.add(group);keep.add(c)}
    }
    shortlist=[...keep]
  }
  const rows=[]
  for(const [i,c] of shortlist.entries()){
    const r=simulate({...opts,...c,warmOnly:metric==='warm'})
    if(r && r[metric]!=null)rows.push({...c,ms:r[metric]})
    if(i%5===0||i+1===shortlist.length)progress(i+1,shortlist.length)
  }
  rows.sort((a,b)=>a.ms-b.ms||a.price-b.price)
  return {rows:rows.slice(0,80),tested,eligible:rows.length,simulated:shortlist.length,partial:shortlist.length<combos.length}
}
