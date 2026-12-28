const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm')
const {trial,liveRig,liveFrame,livePolicies,profiles}=require('./run_live.js')
const rig=liveRig(profiles)
test('steady reference is the existing idle-allowed optimum, including decision overhead',()=>{
 const r=trial(rig,'steady').stats
 assert.ok(Math.abs(r.fixed.rate-rig.initial.rate)<1e-9)
 assert.ok(r.live.rate<r.fixed.rate)
 assert.equal(r.live.moves,0)
 assert.ok(Math.abs(r.live.checks-89*.002)<1e-9)
})
test('one-second bursts do not trigger adaptive copies but sustained shifts do',()=>{
 const b=trial(rig,'bursts').stats
 assert.equal(b.live.moves,0)
 assert.ok(b.greedy.moves>0)
 const s=trial(rig,'sustained').stats
 assert.ok(s.live.moves>=2&&s.live.rate>s.repair.rate)
})
test('causal runs agree on a shared prefix and pressure recovery respects every cap',()=>{
 const a=rig.session(),b=rig.session()
 for(let t=0;t<90;t++){
  const frame=liveFrame('combined',t,3)
  const x=a.tick(frame)
  if(t<35)assert.deepEqual(x,b.tick(frame))
  for(const k of livePolicies){
    const p=x[k]
    assert.ok(p.blocked+p.wait+p.check<=1+1e-9)
    if(p.tokens>0)assert.ok(p.layers.every((n,i)=>n<=x.caps[i]))
    assert.equal(p.layers.reduce((a,b)=>a+b),64)
  }
 }
 assert.ok(a.summary().live.rate>a.summary().repair.rate)
})
test('all-infeasible pause and a multi-second transfer do not double count work',()=>{
 const sess=liveRig(profiles,{link:1}).session()
 const none=sess.tick([[0,24],[0,12],[0,12]])
 assert.equal(none.feasible,0)
 for(const k of livePolicies)assert.equal(none[k].tokens,0)
 const f=[[0,6],[0,0],[0,0]],first=sess.tick(f)
 assert.ok(first.live.remaining>1)
 assert.equal(first.live.tokens,0)
 assert.equal(sess.tick(f).live.reason,'copying')
 for(let i=0;i<20;i++)sess.tick(f)
 const s=sess.summary()
 assert.ok(s.live.tokens>0)
 assert.ok(Math.abs(s.live.pause-(s.live.gb+.04*s.live.moves))<1e-9)
 assert.equal(s.fixed.tokens,0)
})
test('boundary shifts count layers by identity, mixed copies count two hops',()=>{
 const move=new Function(fs.readFileSync('live_engine.js','utf8')+';return moveCost')()
 const x=move([4,4,4],[2,4,6],1,[[1,2,2],[2,1,1],[2,1,1]],3,40)
 assert.equal(x.layers,4)
 assert.equal(x.gb,6)
 assert.equal(x.seconds,2.04)
})
test('saved traces are reproducible and clocks include all overhead',()=>{
 const saved=JSON.parse(fs.readFileSync('live_results.json'))
 assert.equal(saved.runs.length,405)
 assert.equal(saved.groups.variable.n,100)
 assert.equal(saved.groups.mixed.n,100)
 const mixed=liveRig(profiles,saved.mixedOptions)
 assert.deepEqual(trial(mixed,'variable',150).stats,saved.runs.find(x=>x.group==='mixed'&&x.seed===150).stats)
 for(const s of saved.runs.filter(x=>x.group==='preset'||x.group==='variable'&&x.seed===150)){
   const r=trial(rig,s.scenario,s.seed)
   assert.deepEqual(r.stats,s.stats)
   for(const k of livePolicies){
     assert.ok(Math.abs(r.stats[k].pause+r.stats[k].pending-
       (r.stats[k].gb/12+.04*r.stats[k].moves))<1e-7)
   }
 }
})
test('offline panel supports manual injection, stepping and replay',()=>{
 const scripts=[...fs.readFileSync('Live Execution.html','utf8').matchAll(/<script>([^]*?)<\/script>/g)].map(m=>m[1])
 const nodes={},document={getElementById:k=>nodes[k]??={value:'0',innerHTML:''}}
 for(const [k,v] of Object.entries({model:'32',quant:2,context:64,link:12,horizon:6,scenario:'combined',seed:101}))document.getElementById(k).value=v
 vm.runInNewContext(scripts.join('\n'),{document,clearInterval})
 nodes.slider01.value='6'
 nodes.step.onclick()
 assert.match(nodes.status.textContent,/VRAM/)
 nodes.slider01.value='0'
 nodes.reset.onclick()
 nodes.finish.onclick()
 assert.match(nodes.clock.textContent,/90 \/ 90/)
 assert.equal(nodes.gain.textContent,'+15.4%')
 assert.match(nodes.log.innerHTML,/payback/)
})
