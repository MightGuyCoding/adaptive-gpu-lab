'use strict'
// Replay the frozen shortlist. Change only which formats the policy can use.
const fs = require('node:fs')
const assert = require('node:assert/strict')
const {createRigModel,preparePlanPool,createDynamicPolicy,createFastPolicy,createSession} = require('./precision')
const {generateTestEpisode,TEST_PATTERNS} = require('./telemetry')
const frozen = require('./precision_shortlist.json')
const candidates = require('./precision_candidates.json').candidates
const reference = require('./precision_results.json')
const control = require('./precision_control.json')
const {profiles,liveRig} = require('./run_live')
const {createAdaptiveFine} = require('./fine_migration')
const {createAsyncHook} = require('./async_migration')
const gate = require('./hybrid_gate.json')
const avg = e => e.bits.reduce((a,b)=>a+b,0)/64
const traces = TEST_PATTERNS.flatMap(p=>Array.from({length:100},(_,i)=>
  generateTestEpisode(p,4000001+i,3,60)))
const report = {traces:traces.length,seconds:60,patterns:TEST_PATTERNS,firstSeed:4000001,rigs:{}}
const {poolEntries:pool,finalist,dynamicParams} = frozen
for (const rig of ['default','mixed']) {
  const model = createRigModel(rig)
  const results = report.rigs[rig] = {}
  let controller
  const baseline = liveRig(profiles,{cards:model.cards,quant:2,
    learned:ctx=>controller.decide(ctx),asyncHook:createAsyncHook()})
  const paired = traces.map(trace=>{
    controller = createAdaptiveFine({gate})
    const session = baseline.session()
    for (const frame of trace) session.tick(frame)
    return session.summary().async.tokens
  })
  assert.ok(Math.abs(paired.reduce((a,b)=>a+b)/(60*traces.length)-control.rigs[rig].Q8_0.overall.rate)<1e-8)
  function replay(name,entries,start,counts,fast=false) {
    const prepared = preparePlanPool(model,entries)
    const initial = prepared.plans.find(p=>p.bits.join('')===start.bits.join('') &&
      p.counts.join()===counts.join())
    assert.ok(initial,name)
    const params = {...dynamicParams,minVoluntaryBits:Math.min(dynamicParams.minVoluntaryBits,avg(start))}
    let tokens=0, low=0, switches=0, changes=0, wait=0, blocked=0, nearFour=0
    const histogram = new Map()
    const totals=[]
    for (const trace of traces) {
      const policy = (fast ? createFastPolicy : createDynamicPolicy)(prepared,params,initial)
      const session = createSession(model,policy)
      for (const frame of trace) session.tick(frame)
      const s = session.summary()
      totals.push(s.tokens)
      tokens += s.tokens
      switches += s.switches
      changes += s.precisionLayerChanges
      wait += s.forcedWaitSeconds
      blocked += s.blockedSeconds
      for (const row of s.vectorHistogram) {
        const key = row.bits.join('')
        histogram.set(key,(histogram.get(key)||0)+row.tokens)
        if (avg(row)<6) low += row.tokens
        if (avg(row)<4.1) nearFour += row.tokens
      }
    }
    const share = Array.from(histogram,([bits,n])=>({bits,fraction:n/tokens}))
      .sort((a,b)=>b.fraction-a.fraction)
    const doubled = totals.filter((v,i)=>paired[i]>0 && v>=2*paired[i]).length
    const slower = totals.filter((v,i)=>v<paired[i]).length
    results[name] = {rate:tokens/(traces.length*60),switches,changes,wait,blocked,
      doubled,slower,zeroBaseline:paired.filter(v=>v===0).length,
      belowSixPct:100*low/tokens,nearFourPct:100*nearFour/tokens,share}
    return totals
  }
  const q8 = replay('Q8',[frozen.uniformPlans[rig].uniform_Q8],
    frozen.uniformPlans[rig].uniform_Q8,frozen.uniformPlans[rig].uniform_Q8.counts)
  for (const b of [4,5]) {
    const entry=frozen.uniformPlans[rig]['uniform_Q'+b]
    replay('Q'+b,[entry],entry,entry.counts)
  }
  const counts = finalist.countsByRig[rig]
  const five = frozen.uniformPlans[rig].uniform_Q5
  const fallback = candidates.find(c=>avg(c)<4.1)
  replay('fast',[five,fallback],five,[64,0,0],true)
  replay('lockedFinalist',[finalist],finalist,counts)
  replay('strictSix',pool.filter(e=>avg(e)>=6),finalist,counts)
  const dyn = replay('dynamic',pool,finalist,counts)
  const r = results.dynamic
  const ref = reference.byRig[rig].stats
  assert.ok(Math.abs(r.rate-ref.dynamic.rate)<1e-8)
  assert.ok(Math.abs(ref.originalAdaptiveQ8.rate-control.rigs[rig].Q8_0.overall.rate)<1e-8)
  r.twiceMovingQ8Episodes = dyn.filter((v,i)=>v>=2*q8[i] && q8[i]>0).length
  r.vsOriginalQ8 = r.rate/control.rigs[rig].Q8_0.overall.rate
  results.fast.vsOriginalQ8 = results.fast.rate/control.rigs[rig].Q8_0.overall.rate
  r.vsMovingQ8 = r.rate/results.Q8.rate
  r.vsLocked = r.rate/results.lockedFinalist.rate
  const measured = new Set([...candidates.map(e=>e.bits.join('')), ...[4,5,8].map(b=>String(b).repeat(64))])
  r.snapshotCoverage = r.share.filter(v=>measured.has(v.bits)).reduce((s,v)=>s+v.fraction,0)
  console.table(Object.entries(results).map(([name,v])=>({rig,name,rate:v.rate,low:v.belowSixPct})))
}
fs.writeFileSync('precision_ablation.json',JSON.stringify(report,null,2)+'\n')

