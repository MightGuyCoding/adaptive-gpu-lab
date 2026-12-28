// Diagnostic only. Keep the model, controllers and traces fixed while
// changing the planner's weight format. This cannot score answer quality.
const fs = require('node:fs')
const {liveRig,profiles}=require('./run_live')
const {RIG_SETTINGS}=require('./hybrid')
const {createAdaptiveFine}=require('./fine_migration')
const {createAsyncHook}=require('./async_migration')
const {generateTestEpisode,TEST_PATTERNS}=require('./telemetry')
const gate=require('./hybrid_gate.json')
const assert=require('node:assert/strict')
const precisionControl=process.argv.includes('--precision-control')
const firstSeed=precisionControl ? 4000001 : 2000001
const seconds=60, seeds=Array.from({length:100},(_,i)=>firstSeed+i)
const formats=['Q4_K_M','Q5_K_M','Q8_0']
const traces=TEST_PATTERNS.flatMap(pattern=>seeds.map(seed=>({
  pattern,seed,frames:generateTestEpisode(pattern,seed,3,seconds)
})))
const blank=()=>({runs:0,tokens:0,pauseSeconds:0,blockingSeconds:0,overlapSeconds:0,
  checkSeconds:0,freeComputeSeconds:0,movesStarted:0,gb:0})
function add(s,r){
  s.runs++
  for(const k of Object.keys(s))if(k!=='runs')s[k]+=r[k]
}
function report(s){
  const duration=s.runs*seconds
  const sum=s.pauseSeconds+s.blockingSeconds+s.overlapSeconds+s.checkSeconds+s.freeComputeSeconds
  assert.ok(Math.abs(duration-sum)<1e-6)
  return {...s,rate:s.tokens/duration,pausedPct:100*s.pauseSeconds/duration,
    blockedPct:100*s.blockingSeconds/duration}
}
const results={model:'Qwen2.5 32B',context:64,firstSeed:seeds[0],lastSeed:seeds.at(-1),
  seconds,synthetic:true,qualityMeasured:false,policy:'adaptive sizing',rigs:{}}
for(const [name,settings] of Object.entries(RIG_SETTINGS)){
  const rigResults=results.rigs[name]={}
  for(const quant of [2,1,0]){
    let p
    const rig=liveRig(profiles,{...settings,quant,learned:ctx=>p.decide(ctx),asyncHook:createAsyncHook()})
    const total=blank(),groups=Object.fromEntries(TEST_PATTERNS.map(k=>[k,blank()]))
    for(const {pattern,frames} of traces){
      p=createAdaptiveFine({gate})
      const session=rig.session()
      for(const f of frames)session.tick(f)
      const s=session.summary().async
      add(total,s)
      add(groups[pattern],s)
    }
    const result=rigResults[formats[quant]]={cards:rig.options.cards,weightsGB:rig.w.weights,
      overall:report(total),byPattern:Object.fromEntries(TEST_PATTERNS.map(k=>[k,report(groups[k])]))}
    console.log(name,formats[quant],result.weightsGB,'GB',result.overall.rate.toFixed(3),'tok/s',
      result.overall.pausedPct.toFixed(2)+'% paused',result.overall.blockedPct.toFixed(2)+'% blocked',
      result.byPattern.app_churn.pausedPct.toFixed(2)+'% paused on app turnover')
  }
}
fs.writeFileSync(precisionControl ? 'precision_control.json' : 'memory_diagnostic.json',JSON.stringify(results,null,2)+'\n')
