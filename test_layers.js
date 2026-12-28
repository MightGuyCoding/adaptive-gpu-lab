const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const test=require('node:test'),crypto=require('node:crypto')
const html=fs.readFileSync('Layer Search.html','utf8')
const scripts=[...html.matchAll(/<script[^>]*>([^]*?)<\/script>/g)].map(m=>m[1])
const {profiles,jobs}=JSON.parse(scripts[1].match(/const bundle=(.*)/)[1])
const run=new Function(scripts[0]+';return layerExperiment')()
const job=jobs[0]
test('whole-layer exhaustive search and distinct, bounded assignments',()=>{
 const r=run(profiles,job,job.cards,true)
 assert.equal(r.tested,65*66/2)
 assert.equal(r.valid,new Set(r.rows.map(x=>x.layers.join())).size)
 for(const x of r.rows){
   assert.equal(x.layers.reduce((s,n)=>s+n,0),r.layers)
   assert.ok(x.layers.every((n,i)=>Number.isInteger(n)&&n>=0&&n<=r.caps[i]))
 }
 assert.ok(r.all.verified)
 assert.ok(r.all.walk.probed<r.all.valid)
 assert.equal(r.all.best.layers[0],r.caps[0])
 assert.ok(r.any.best.rate>=r.all.best.rate)
 assert.equal(r.all.ties,r.rows.filter(x=>x.active===3&&Math.abs(x.rate-r.all.best.rate)<1e-9).length)
})
test('changing slot order, bandwidth and context changes the decision',()=>{
 const r=run(profiles,job,job.cards)
 const rev=run(profiles,job,job.cards.slice().reverse())
 assert.equal(rev.all.best.layers[2],r.all.best.layers[0])
 const p=JSON.parse(JSON.stringify(profiles))
 p['3090'].memory_gbps=100
 assert.ok(run(p,job,job.cards).all.best.layers[0]<r.all.best.layers[0])
 assert.ok(run(profiles,{...job,context:4096},job.cards).all.best.layers[0]<r.all.best.layers[0])
})
test('no fit, mode filters and mixed vendor four-card search',()=>{
 assert.equal(run(profiles,job,['3060']).valid,0)
 const x=jobs.find(j=>j.name==='four-card')
 assert.throws(()=>run(profiles,job,x.cards),/mode/)
 const r=run(profiles,x,x.cards)
 assert.equal(r.tested,67*66*65/6)
 assert.ok(r.all.valid>1000)
 assert.ok(r.any.best.rate>=r.all.best.rate)
})
test('replay saved prediction with no scoring script and check snapshot hash',()=>{
 const snapshot=fs.readFileSync('layer_predictions.json','utf8').replaceAll('\r\n','\n')
 const score=JSON.parse(fs.readFileSync('layer_comparison.json'))
 assert.equal(crypto.createHash('sha256').update(snapshot).digest('hex'),score.snapshot)
 const r=run(profiles,{model:job.model,quant:job.quant,context:job.context},job.cards)
 const saved=JSON.parse(snapshot).results[0]
 assert.deepEqual(r.all,saved.all)
 assert.equal(r.all.gain,score.predicted_gain)
})
test('offline controls and dedicated worker can render results without published data',()=>{
 const nodes={}
 const doc={getElementById:k=>nodes[k]??={value:'',innerHTML:''}}
 nodes.core={textContent:scripts[0]}
 nodes.preset={value:'0'}
 let core
 class MockWorker{
   terminate(){}
   postMessage(d){
     vm.runInNewContext(core+';onmessage({data:d})',{d,postMessage:data=>this.onmessage({data})})
   }
 }
 const scope={document:doc,Worker:MockWorker,Blob:class {constructor(parts){core=parts.join('')}},URL:{createObjectURL:()=>''}}
 vm.runInNewContext(scripts[0]+scripts[1],scope)
 assert.match(nodes.report.innerHTML,/Matched exhaustive optimum/)
 assert.match(nodes.report.innerHTML,/Adaptive search path/)
 assert.equal(nodes.reveal,undefined)
 vm.runInNewContext(scripts[2],scope)
 assert.match(nodes.reveal.innerHTML,/Published run/)
})
