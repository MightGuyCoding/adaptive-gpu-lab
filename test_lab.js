// Run with node --test test_lab.js after generating the two reference CSVs.
const fs=require('node:fs'), test=require('node:test'), assert=require('node:assert/strict')
const html=fs.readFileSync('GPU Lab.html','utf8')
const scripts=[...html.matchAll(/<script[^>]*>([^]*?)<\/script>/g)].map(m=>m[1])
const {simulate,optimize}=new Function(scripts[0]+';return {simulate,optimize}')()
const data=JSON.parse(scripts[1].match(/const data=(.*), \$=/)[1])
const config={...data,batches:8,rate:12}
const catalog=require('./systems.json')
for(const [file,shared] of [['comparison',false],['capped',true]]){
  const csv=fs.readFileSync(file+'.csv','utf8').trim().split(/\r?\n/).slice(1)
  for(const row of csv){
    const [name,,,warm,demand,cold,,,count]=row.split(',')
    test(file+' '+name,()=>{
      const r=simulate({...config,cards:catalog.systems[name],shared})
      for(const [x,y] of [[warm,r.warm],[demand,r.demand],[cold,r.cold]]){
        if(!x)assert.equal(y,null)
        else assert.ok(Math.abs(+x-y)<0.00051,x+' vs '+y)
      }
      assert.equal(r.count,+count)
      assert.equal(r.plan.reduce((n,s)=>n+s.end-s.a,0),30)
      for(const s of r.plan)assert.ok(s.mb<=data.profiles[r.cards[s.i]].vram_gb*1000)
    })
  }
}
test('budget and repeats',()=>{
  const search=(budget,metric)=>optimize({...config,budget,metric,max:4,prices:{3060:180,3090:650,P40:160,P100:130,V100:240}},()=>{})
  assert.equal(search(129,'cold').tested,0)
  assert.equal(search(130,'warm').rows.length,0)
  assert.equal(search(130,'cold').rows.length,1)
  const r=search(500,'warm')
  assert.equal(r.tested,23)
  assert.equal(r.rows.length,13)
  assert.ok(r.rows.every((c,i)=>c.price<=500 && (!i||c.ms>=r.rows[i-1].ms)))
  assert.ok(r.rows.some(c=>c.cards.join()==='P40,P40'))
})

test('workbench controls, loading a ranked build, timeline and empty results',()=>{
  const nodes={}
  function element(){
    return {children:[],replaceChildren(){this.children=[]},append(x){this.children.push(x)},scrollIntoView(){}}
  }
  const document={createElement:element,getElementById:k=>nodes[k]??=element()}
  for(const [key,value] of Object.entries({engine:'',rate:12,batches:8,shared:0,budget:900,max:4,goal:'warm'})){
    document.getElementById(key).value=value
  }
  nodes.engine.textContent=scripts[0]
  class Worker {
    postMessage(o){this.onmessage({data:optimize(o,()=>{})})}
    terminate(){}
  }
  const api=new Function('document','Worker',scripts.join('\n')+';return {draw,search,swap(k){cards[0]=k;draw()}}')(document,Worker)
  assert.match(nodes.stats.innerHTML,/484.4/)
  assert.ok(nodes.ranking.children.length>0)
  nodes.ranking.children[0].onclick()
  assert.match(nodes.stats.innerHTML,/405.6/)
  assert.match(nodes.timeline.innerHTML,/P100#2/)
  nodes.add.onclick()
  assert.equal(nodes.count.textContent,'4 / 4')
  assert.equal(nodes.add.disabled,true)
  api.swap('3090')
  assert.match(nodes.cards.innerHTML,/3090" selected/)
  nodes.reset.onclick()
  nodes.budget.value=150
  api.search()
  assert.match(nodes.progress.textContent,/0 eligible/)
  nodes.goal.value='cold'
  api.search()
  nodes.ranking.children[0].onclick()
  assert.match(nodes.insight.textContent,/Streaming/)
  assert.match(nodes.timeline.innerHTML,/Weight|Load/)
})
const prices=Object.fromEntries(Object.entries(data.profiles).filter(([,d])=>d.usd>0).map(([k,d])=>[k,d.usd]))
test('catalog, backend rules and staged transfer',()=>{
  assert.equal(Object.keys(prices).length,51)
  assert.ok(!('ARC130V' in prices) && !('T4' in prices))
  const specOnly=new Set(['ARC130V','T4'])
  for(const [k,d] of Object.entries(data.profiles)){
    assert.ok((specOnly.has(k)?d.usd===0:d.usd>0) && d.vram_gb>0 && d.tflops>0 && d.memory_gbps>0)
    assert.ok(simulate({...config,cards:[k]}))
  }
  const run=(policy,...cards)=>simulate({...config,policy,cards})
  assert.equal(run('realistic','A770','3090'),null)
  assert.equal(run('realistic','P100','5090'),null)
  assert.equal(run('realistic','MI50'),null)
  assert.ok(run('realistic','RX7900XT','RX7900XTX').warm)
  assert.ok(run('realistic','A770','B580'))
  assert.ok(run('experimental','P40','A770').warm>run('theoretical','P40','A770').warm)
})
test('exhaustive mixed-vendor search uses both vendors',()=>{
  const opts={...config,policy:'experimental',mixedOnly:true,prices,max:4,metric:'warm',budget:900,exact:true}
  const r=optimize(opts,()=>{})
  assert.equal(r.partial,false)
  assert.ok(r.eligible>0)
  console.log('Exhaustive mixed search',r.tested,r.simulated,r.eligible,r.rows[0])
  for(const row of r.rows.slice(0,5)){
    const res=simulate({...opts,...row})
    assert.ok(new Set(res.plan.map(s=>data.profiles[row.cards[s.i]].vendor)).size>=2)
    assert.equal(row.ms,res.warm)
    assert.ok(row.price<=900)
  }
  assert.equal(optimize({...opts,budget:500},()=>{}).eligible,0)
})
const {defaults,workload,workstation}=new Function(scripts[0]+scripts[2]+';return {defaults,workload,workstation}')()
test('70B value curve, prompt estimate, calibrated capacity and budget cap',()=>{
 const lab=workstation(defaults,data.profiles,prices),r=lab.search()
 assert.equal(defaults.budget,2500); assert.equal(defaults.frontier,4000); assert.equal(defaults.prompt,512)
 assert.equal(lab.w.weights,42.52)
 assert.equal(lab.w.cache,1.34217728)
 assert.equal(lab.w.reserve,1.25)                       // calibrated per-GPU reserve
 assert.equal(defaults.reserve,1.25)
 assert.equal(defaults.batch,1)                          // single-stream default; batch scales KV and FLOPs
 // Batch 4 on one 3090 (14B): KV cache 4x, weights shared, more total throughput but lower per-stream rate; no prompt estimate.
 const b1=workstation({...defaults,model:'14',batch:1},data.profiles,prices), b4=workstation({...defaults,model:'14',batch:4},data.profiles,prices)
 const oneRun=b1.evaluate(['3090']), fourRun=b4.evaluate(['3090'])
 assert.ok(Math.abs(b4.w.cache-4*b1.w.cache)<1e-9)
 assert.equal(oneRun.cpuLayers,0); assert.equal(fourRun.cpuLayers,0)
 assert.ok(fourRun.rate>3*oneRun.rate)                   // 4 streams share weights; KV traffic grows slower than 4x
 assert.ok(fourRun.perStream<oneRun.rate)                // per-stream rate drops slightly from extra KV traffic
 assert.ok(oneRun.ttftMs>0); assert.equal(fourRun.ttftMs,null)
 assert.equal(fourRun.rate,1000*4/fourRun.time)
 // The per-GPU reserve is adjustable: a larger reserve pushes layers onto the CPU (or rejects a fit).
 const tight=workstation({...defaults,reserve:4.0},data.profiles,prices)
 assert.equal(tight.w.reserve,4.0)
 assert.ok(tight.evaluate(['P40','P40']).cpuLayers>0)
 assert.equal(lab.evaluate(['P40','P40']).cpuLayers,0)
 assert.equal(workstation({...defaults,model:'image',reserve:4.0},data.profiles,prices).w.reserve,3) // synthetic workspace wins
 // Prefill is now estimated for CPU-layer builds too (CPU prompt processing assumes 0.5 effective TFLOPS).
 const split=lab.evaluate(['P100','P40'])
 assert.ok(split.cpuLayers>0)
 assert.ok(split.ttftMs>5000 && split.ttftMs<60000)
 assert.ok(split.ppRate>0 && split.ppRate<100)
 assert.ok(data.profiles.P40.cal_r>0.5 && data.profiles.P40.cal_r<0.7)  // injected from calibration.json
 assert.ok(data.profiles.V100.cal_r>0.6 && data.profiles.V100.cal_r<0.7) // V100-16 fitted directly (no longer alias)
 assert.ok(data.profiles.V100.cal_tflops>0)
 assert.ok(Math.abs(data.profiles.P40.cal_tflops-14.7)<1)               // prefill calibration, effective TFLOPS
 assert.equal(data.profiles.P40.cal_class,'measured')                   // 5 training rows after Agile Tesla table
 assert.equal(data.profiles['3060'].cal_class,'measured')
 assert.equal(data.profiles.V100.cal_class,'sparse')
 assert.equal(data.profiles['A770'].cal_class,'sparse')      // 4 SYCL llama-bench rows; Vulkan row held out
 assert.ok(data.profiles['A770'].cal_overhead_ms>2 && data.profiles['A770'].cal_overhead_ms<4)
 assert.equal(data.profiles['RX7900XTX'].cal_class,'sparse')  // 3 ROCm rows
 assert.equal(data.profiles['P100'].cal_class,'measured')     // 8 rows now
 assert.equal(data.profiles['V100-32'].cal_class,'measured')  // 7 rows now
 assert.equal(data.profiles['4080'].cal_class,'sparse')      // calibrated from the SpecPicks matrix
 assert.equal(data.profiles['1660S'].cal_class,'sparse')       // one Vulkan FA-off issue #34640 row
 assert.equal(data.profiles['2060'].cal_class,'alias')         // inherits the 1660 SUPER fit (Turing 336 GB/s)
 assert.equal(data.profiles['RX7700XT'].cal_class,'uncalibrated')
 // Fastest inside the default $2,500 cap: two V100-32 at 14.80 tok/s (the old $1,000 pick is only on the ladder).
 assert.deepEqual(r.leaders[0].cards,['V100-32','V100-32'])
 assert.equal(r.leaders[0].cost,2190)
 assert.ok(Math.abs(r.leaders[0].rate-14.804)<0.01)
 assert.ok(r.leaders.every(b=>b.cost<=2500))
 assert.equal(r.leaders[0].cpuLayers,0)
 // Value ladder up to $4,000 exposes the budget cliff and the cheapest target hit.
 const curve=lab.curve(4000)
 assert.equal(curve.ladder[0].cards.join('+'),'P100+P40'); assert.equal(curve.ladder[0].cost,886)
 assert.ok(curve.ladder[0].cpuLayers>0 && curve.ladder[0].ttftMs>0)   // CPU-layer prefill estimate on the ladder row
 const l40=curve.ladder.find(x=>x.cards.join('+')==='P40+P40')
 assert.ok(l40 && l40.cost===984 && Math.abs(l40.rate-4.588)<0.01)
 assert.equal(curve.targetHit.cards.join('+'),'P100+P100+P100')          // P100 now has 8 rows: 5.16 tok/s, no CPU layers
 assert.equal(curve.targetHit.cost,1007); assert.ok(curve.targetHit.rate>=5)
 assert.equal(curve.targetHit.cpuLayers,0)
 assert.ok(curve.ladder.some(x=>x.cards.join('+')==='V100+V100+V100' && x.cost===1496))
 // Lowering the cap to $1,000 still returns the old top pick.
 const low=workstation({...defaults,budget:1000},data.profiles,prices)
 assert.deepEqual(low.search().leaders[0].cards,['P40','P40'])
 assert.equal(low.curve(4000).targetHit.cost,1007)
 // Prompt processing: P40 x2 predicts ~105 tok/s at pp512 against Agile's measured 101.3 (never fitted).
 const p40=lab.evaluate(['P40','P40'])
 assert.ok(Math.abs(p40.ppRate/101.3-1)<0.1)
 assert.ok(p40.ttftMs>0 && p40.ttftMs<6000)
 assert.ok(Math.abs(p40.rate-4.588)<0.01)             // calibrated P40 efficiency from 5 rows
 // Synthetic jobs have no prompt-phase estimate.
 assert.equal(workstation({...defaults,model:'image'},data.profiles,prices).evaluate(['3090','3090']).ttftMs,null)
 const deep=workstation({...defaults,context:8192},data.profiles,prices)
 assert.equal(deep.w.cache,lab.w.cache*2)
 assert.equal(deep.evaluate(['P40','P40']).cpuLayers,0) // 24 GiB is 25.77 GB, so both cards hold 80 layers
 assert.equal(deep.search([['5090'],['unknown'],['P40','P40']]).reused,1)
})
test('history ordering preserves rankings and baseline comparison',()=>{
 const lab=workstation({...defaults,model:'14'},data.profiles,prices)
 const r=lab.search(),prior=lab.search([r.leaders[0].cards])
 assert.equal(prior.first,1)
 assert.equal(prior.leaders[0].rate,r.leaders[0].rate)
 assert.ok(lab.evaluate(['P40','V100']).rate>lab.evaluate(['P40','V100'],'equal').rate)
 for(const m of ['image','video']){
   const b=workstation({...defaults,model:m},data.profiles,prices).evaluate(['3090','3090'])
   assert.ok(b.time>0 && b.monthly>0)
 }
})
test('planner UI produces output and replays stored runs',()=>{
 const fields=Object.fromEntries(Object.entries(defaults).map(([k,v])=>[k,{value:v,checked:v}]))
 const el={},doc={getElementById:id=>el[id]??={innerHTML:'',querySelectorAll:()=>[]}}
 const form=doc.getElementById('scenario')
 form.elements=fields
 form.requestSubmit=()=>form.onsubmit({preventDefault(){}})
 doc.getElementById('engine').textContent=scripts[0]
 doc.getElementById('planCode').textContent=scripts[2]
 class Worker{
   terminate(){}
   postMessage(x){const lab=workstation(x.o,x.profiles,x.prices),r=lab.search(x.seeds);r.curve=x.o.frontier>0?lab.curve(x.o.frontier):null;this.onmessage({data:r})}
 }
 const storage={}
 new Function('window','document','Worker','localStorage','prices','data','colors',
   'const $=id=>document.getElementById(id),usd=x=>"$"+x;'+scripts[0]+scripts[2]+scripts[3]+';openPlanner()')(
   {scrollTo(){}},doc,Worker,storage,prices,data,['red','green','blue','purple'])
 // Default run: $2,500 cap picks two V100-32 cards (now measured evidence); ladder and prefill estimate are shown.
 assert.match(el.advanced.innerHTML,/Reserve per GPU/)      // adjustable reserve field is present
 assert.match(el.outcome.innerHTML,/Target met in simulation/)
 assert.match(el.outcome.innerHTML,/V100-32 \+ V100-32/)
 assert.match(el.outcome.innerHTML,/measured/)
 assert.match(el.outcome.innerHTML,/Prompt processing: about 298 tok\/s/)
 assert.match(el.outcome.innerHTML,/Cheapest to reach 5 tok\/s:<\/b> P100 \+ P100 \+ P100 at \$1007/)
 assert.match(el.systems.innerHTML,/Evidence/)     // ranked builds carry an evidence tag
 assert.match(el.ladder.innerHTML,/Value ladder/)
 assert.match(el.ladder.innerHTML,/P40 \+ P40/)
 assert.match(el.placement.innerHTML,/ev-measured/)
 assert.match(el.placement.innerHTML,/Compatibility notes:/)          // software/platform caveats shown beside the build
 assert.match(el.placement.innerHTML,/CUDA 12\.4\/12\.9 build required for V100-32/)
 // Tight budget: the ladder still exposes the $1,164 target hit above the cap; P40 x2 is now measured evidence.
 fields.budget.value=1000
 form.requestSubmit()
 assert.match(el.outcome.innerHTML,/Below target/)
 assert.match(el.outcome.innerHTML,/P40 \+ P40/)
 assert.match(el.outcome.innerHTML,/measured/)     // P40 has 5 training rows
 assert.match(el.outcome.innerHTML,/above the \$1000 budget/)
 assert.match(el.placement.innerHTML,/44 layers/)
 assert.match(el.placement.innerHTML,/ev-measured/)
 assert.equal(JSON.parse(storage.gpuTrials).length,2)
})
