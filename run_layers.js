// Predictions only. No benchmark row, target throughput, or published split is an input.
const fs=require('node:fs'),crypto=require('node:crypto'),vm=require('node:vm')
const read=p=>fs.readFileSync(p,'utf8')
const hash=s=>crypto.createHash('sha256').update(s).digest('hex')
function run(){
  const jobs=JSON.parse(read('layer_trials.json'))
  const code=['engine.js','planner.js','layer_search.js'].map(read).join('\n')
  const {profiles,calibration}=JSON.parse(read('GPU Lab.html').match(/const data=(.*), \$=/)[1])
  const input={profiles,headroom:calibration.reserve_gb,jobs}
  const results=vm.runInNewContext(code+`
    input.jobs.map(({name,cards,raw,...settings})=>{
      const profiles=JSON.parse(JSON.stringify(input.profiles))
      if(raw)for(const p of Object.values(profiles)){delete p.cal_r; delete p.cal_overhead_ms}
      const r=layerExperiment(profiles,{reserve:input.headroom,...settings},cards,true)
      return {name,raw:!!raw,...r}
    })`,{input},{timeout:60000})
  const lines=['trial,slot1,slot2,slot3,slot4,active,tokens_per_second,ms_per_token']
  for(const r of results){
    for(const x of r.rows)lines.push([r.name,...x.layers,...Array(4-x.layers.length).fill(''),x.active,x.rate,x.ms].join(','))
    delete r.rows
    console.log(r.name,r.tested,r.valid,r.initial?.layers,r.all?.best.layers,r.all?.gain,r.any?.best.layers,r.any?.gain,r.all?.verified)
  }
  const csv=lines.join('\n')+'\n'
  const snapshot=JSON.stringify({codeHash:hash(code),inputHash:hash(JSON.stringify(input)),csvHash:hash(csv),results},null,2)+'\n'
  fs.writeFileSync('layer_distributions.csv',csv)
  fs.writeFileSync('layer_predictions.json',snapshot)
  console.log('Prediction SHA-256',hash(snapshot))
}
if(require.main===module)run()
