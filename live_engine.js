// Causal decode simulation. All intervals are one second of simulated wall time.
// Weights and KV are resident at t=0. A pending copy blocks subsequent intervals.
const liveDefaults={cards:['3090','3060','3060'],model:'32',quant:2,context:64,
  policy:'experimental',link:12,horizon:6,setupMs:40,decisionMs:2}
const livePolicies=['fixed','repair','greedy','live']

function moveCost(from,to,perGB,hops,link,setupMs){
  if(from===to)return {layers:0,gb:0,seconds:0}
  let i=0,j=0,a=from[0],b=to[0],layers=0,traffic=0
  // Overlap actual contiguous layer intervals, including changes across middle slots.
  while(i<from.length&&j<to.length){
    const n=Math.min(a,b)
    if(i!==j){layers+=n;traffic+=n*hops[i][j]}
    a-=n;b-=n
    if(!a)a=from[++i]
    if(!b)b=to[++j]
  }
  return {layers,gb:traffic*perGB,seconds:layers?setupMs/1000+traffic*perGB/link:0}
}

function liveRig(profiles,settings={}){
  const o={...liveDefaults,...settings},cards=o.cards
  if(!(o.horizon>=1&&o.link>0&&o.setupMs>=0&&o.decisionMs>=0&&o.decisionMs<1000))
    throw Error('Invalid timing settings')
  const learned=typeof o.learned==='function'?{decide:o.learned}:o.learned
  if(learned&&typeof learned.decide!=='function')throw Error('learned option requires decide(context)')
  const asyncHookFactory=typeof o.asyncHook==='function'?o.asyncHook:null
  const search=layerExperiment(profiles,o,cards,true)
  if(!search.any)throw Error('Model cannot fit even at idle. Add memory or reduce model size.')
  const ds=cards.map(k=>profiles[k]),w=workload(search.settings)
  const hops=ds.map(a=>ds.map(b=>o.policy==='experimental'&&
    (a.vendor!==b.vendor||a.backend!==b.backend)?2:1))
  const work=ds.map(d=>Math.max(w.total*1000/(d.memory_gbps*(d.cal_r??search.settings.eff/100)),
    w.flops/d.tflops)/w.layers)
  const initial=search.any.best
  const moves=(a,b)=>moveCost(a.layers,b.layers,w.per,hops,o.link,o.setupMs)
  const baseCaps=ds.map(d=>Math.max(0,Math.floor((d.vram_gb*GIB-w.reserve)/w.per)))
  function session(){
    let clock=0,previous=null,stable=0,lastCaps=null
    const asyncHook=asyncHookFactory?asyncHookFactory({cards,options:o,w,work,moves,baseCaps,initial}):null
    const policyNames=learned?[...livePolicies,'learned']:livePolicies
    const states=Object.fromEntries(policyNames.map(k=>[k,{plan:initial,tokens:0,
      pending:0,pause:0,stalled:0,gb:0,moves:0,checks:0}]))
    const learnHistory=learned?[]:null,learnedMemory=learned?{}:null
    function tick(frame){
      if(!Array.isArray(frame)||frame.length!==cards.length||frame.some(([busy,gb])=>
         !Number.isFinite(busy)||busy<0||busy>=100||!Number.isFinite(gb)||gb<0))
        throw Error('Each slot needs a load below 100% and nonnegative occupied GB.')
      const caps=ds.map((d,i)=>Math.max(0,Math.floor((d.vram_gb*GIB-w.reserve-frame[i][1])/w.per)))
      const extra=frame.map(([load],i)=>work[i]*load/(100-load))
      const unchanged=previous&&extra.every((x,i)=>x===previous[i]&&caps[i]===lastCaps[i])
      stable=unchanged?stable+1:1
      const horizon=Math.min(4*o.horizon,o.horizon+Math.max(0,stable-2))
      const fits=p=>p.layers.every((n,i)=>n<=caps[i])
      function speed(p,penalty=extra){
        let ms=p.ms
        for(let i=0;i<cards.length;i++)ms+=p.layers[i]*penalty[i]
        return 1000/ms
      }
      const available=search.rows.filter(fits)
      let fastest=null,peak=0
      for(const p of available){
        const s=speed(p)
        if(s>peak+1e-9){peak=s;fastest=p}
      }
      const result={second:++clock,caps,frame:frame.map(x=>x.slice()),feasible:available.length,horizon}
      if(learned){
        learnHistory.push({second:result.second,frame:frame.map(x=>x.slice()),caps:caps.slice(),stable,horizon})
        if(learnHistory.length>48)learnHistory.shift()
      }
      for(const k of livePolicies){
        const state=states[k]
        let duration=1,reason='hold',moved=0,gb=0,blocked=0,wait=0,check=0
        function drain(){
          const t=Math.min(duration,state.pending)
          duration-=t;state.pending-=t;blocked+=t
        }
        drain()
        if(duration<=0)reason='copying'
        else if(!fastest || (k==='fixed'&&!fits(state.plan))){
          reason='paused';wait=duration;duration=0
        }else{
          const forced=!fits(state.plan)
          let next=state.plan
          if(k==='greedy'||forced||(k==='live'&&previous)){
            check=Math.min(duration,o.decisionMs/1000)
            duration-=check
            if(k!=='live')next=fastest
            else{
              // Require benefit under both current and previous load. A forced
              // move cannot wait for confirmation. Never inspect a future frame.
              const current=speed(state.plan)
              let best=forced?-Infinity:0
              for(const p of available){
                if(p===state.plan)continue
                const cost=moves(state.plan,p).seconds
                const rate=speed(p)
                let gain=rate*(horizon-cost)-current*horizon
                if(!forced&&previous)gain=Math.min(gain,
                  speed(p,previous)*(horizon-cost)-speed(state.plan,previous)*horizon)
                if(gain>best+1e-8){best=gain;next=p}
              }
            }
          }
          if(next!==state.plan){
            const cost=moves(state.plan,next)
            state.plan=next
            state.moves++;state.gb+=cost.gb;gb=cost.gb;moved=cost.layers
            state.pending+=cost.seconds
            reason=forced?'VRAM':k==='live'?'payback':'fastest'
            drain()
          }
        }
        if(duration>0&&!fits(state.plan))throw Error('Decode attempted on an infeasible split')
        const tokens=duration*speed(state.plan)
        state.tokens+=tokens;state.pause+=blocked;state.stalled+=wait;state.checks+=check
        result[k]={layers:state.plan.layers.slice(),reason,moved,gb,blocked,wait,check,tokens,
          total:state.tokens,remaining:state.pending,moves:state.moves}
      }
      if(learned){
        const state=states.learned
        const startPlan=state.plan,startPending=state.pending
        let duration=1,reason='hold',moved=0,gb=0,blocked=0,wait=0,check=0,asyncDecision=null
        function drain(){
          const t=Math.min(duration,state.pending)
          duration-=t;state.pending-=t;blocked+=t
        }
        drain()
        if(duration<=0)reason='copying'
        else if(!fastest){reason='paused';wait=duration;duration=0}
        else{
          const forced=!fits(state.plan)
          let next=state.plan,pick=null
          check=Math.min(duration,o.decisionMs/1000)
          duration-=check
          const context={second:result.second,caps:caps.slice(),baseCaps:baseCaps.slice(),
            frame:frame.map(x=>x.slice()),previous:previous?previous.slice():null,
            extra:extra.slice(),stable,horizon,forced,decisionMs:o.decisionMs,check,
            freeSeconds:duration,
            current:{plan:state.plan,layers:state.plan.layers,ms:state.plan.ms,
              speed:speed(state.plan),speedPrev:previous?speed(state.plan,previous):null,
              remaining:state.pending},
            available,speedNow:p=>speed(p),speedPrev:p=>previous?speed(p,previous):null,
            moveCost:p=>moves(state.plan,p),history:learnHistory.slice()}
          pick=learned.decide(context,learnedMemory)
          if(pick!==undefined&&pick!==null){
            const chosen=typeof pick==='number'?available[pick]:(pick.plan??pick)
            if(!available.includes(chosen))throw Error('Learned policy chose an infeasible split')
            next=chosen
          }
          const decisionPlan=state.plan
          let decisionCost=null
          if(next!==state.plan){
            const cost=moves(state.plan,next)
            state.plan=next
            state.moves++;state.gb+=cost.gb;gb=cost.gb;moved=cost.layers
            state.pending+=cost.seconds
            reason=forced?'VRAM':(pick&&pick.reason)||'learned'
            drain()
          }
          if(asyncHook){
            decisionCost=next!==decisionPlan?moves(decisionPlan,next):null
            asyncDecision={offset:Math.min(1,startPending)+check,oldPlan:decisionPlan,
              nextPlan:next,moved:next!==decisionPlan,forced,check,cost:decisionCost}
          }
        }
        if(duration>0&&!fits(state.plan))throw Error('Decode attempted on an infeasible split')
        const tokens=duration*speed(state.plan)
        state.tokens+=tokens;state.pause+=blocked;state.stalled+=wait;state.checks+=check
        result.learned={layers:state.plan.layers.slice(),reason,moved,gb,blocked,wait,check,tokens,
          total:state.tokens,remaining:state.pending,moves:state.moves}
        if(asyncHook)result.async=asyncHook.tick({
          second:result.second,frame:frame.map(x=>x.slice()),caps:caps.slice(),
          baseCaps:baseCaps.slice(),extra:extra.slice(),fastest:!!fastest,
          planAtStart:startPlan,pendingAtStart:startPending,plan:state.plan,
          pendingAfter:state.pending,decision:asyncDecision,paused:reason==='paused',
          reason,wait,blocked,check,tokens
        })
      }
      previous=extra
      lastCaps=caps
      return result
    }
    function summary(){
      const out={}
      for(const [k,{plan,...s}] of Object.entries(states))
        out[k]={...s,rate:clock?s.tokens/clock:0}
      if(asyncHook)out.async=asyncHook.summary()
      return out
    }
    return {tick,summary}
  }
  return {session,initial,caps:search.caps,feasible:search.valid,w,work,options:o}
}

function liveFrame(name,t,n,seed=1){
  const f=Array.from({length:n},()=>[0,0])
  if(name==='sustained'&&t>=10&&t<65)f[0][0]=82
  if(name==='bursts'&&t%5===2)f[0][0]=88
  if(name==='pressure'&&t>=15&&t<60)f[0][1]=6
  if(name==='combined'){
    if(t>=10&&t<42)f[0][0]=82
    if(t>=24&&t<56)f[1%n][1]=5
    if(t>=50&&t<72)f[0][1]=6
    if(t>=62&&t<80)f[n-1][0]=75
  }
  if(name==='random'){
    // Independent, deterministic five-second epochs, one busy slot plus a memory claimant.
    let x=(Math.imul(seed,2654435761)^Math.imul(1+Math.floor(t/5),1597334677))>>>0
    const rand=()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296}
    f[Math.floor(rand()*n)][0]=Math.floor(95*rand())
    if(rand()<.65)f[Math.floor(rand()*n)][1]=Math.ceil(6*rand())
  }
  if(name==='variable'){
    // Replay a deterministic renewal process. Durations are invisible to tick().
    let x=Math.imul(seed,747796405)>>>0,end=0
    const rand=()=>{x=(Math.imul(1664525,x)+1013904223)>>>0;return x/4294967296}
    while(end<=t){
      end+=1+Math.floor(14*rand())
      const slot=Math.floor(n*rand()),load=Math.floor(rand()*92),mem=Math.floor(n*rand())
      const gb=rand()<.5?Math.ceil(7*rand()):0
      if(end>t){f[slot][0]=load;f[mem][1]=gb}
    }
  }
  return f
}
