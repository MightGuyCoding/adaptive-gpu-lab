// Runs the planner's own workstation simulator on calibration rows.
// Reads {models, rows} as JSON on stdin and writes one result per row as JSON on stdout.
const fs = require('fs')
const scripts = [...fs.readFileSync('GPU Lab.html', 'utf8').matchAll(/<script[^>]*>([^]*?)<\/script>/g)].map(m => m[1])
const {workstation, defaults, models} = new Function(scripts[0] + scripts[2] + ';return {workstation,defaults,models}')()
const {profiles} = JSON.parse(scripts[1].match(/const data=(.*), \$=/)[1])
const prices = Object.fromEntries(Object.entries(profiles).map(([k, d]) => [k, d.usd]))
// Calibration always starts from uncalibrated profiles so the baseline is the planner's 55% assumption.
const base = {}
for (const [k, d] of Object.entries(profiles)) {
  const {cal_r, cal_overhead_ms, ...rest} = d
  base[k] = rest
}
const {extraModels, rows, fits={}} = JSON.parse(fs.readFileSync(0, 'utf8'))
for (const [key, def] of Object.entries(extraModels || {})) {
  if (Object.hasOwn(models, key)) throw new Error('Calibration model key collides with planner catalog: ' + key)
  models[key] = def
}
const out = rows.map(row => {
  const m = {...models[row.o.model]}
  if (!Object.hasOwn(models,row.o.model)) throw new Error('Unknown model '+row.o.model)
  const key='__replay'
  models[key]=m
  if (row.kvMb !== null && row.kvMb !== undefined) m.kvMb = row.kvMb
  // row.scales replaces the bandwidth multiplier per device while keeping eff at 55.
  const prof = {...base}
  for (const [id, factor] of Object.entries(row.scales || {})) {
    if (!prof[id]) throw new Error('Unknown profile ' + id)
    prof[id] = {...prof[id], memory_gbps: prof[id].memory_gbps * factor}
  }
  for(const id of row.cards){
    if(fits[id])prof[id]={...prof[id],cal_r:fits[id].r,cal_overhead_ms:fits[id].overhead_ms}
  }
  const o = {...defaults, ...row.o,model:key}
  m.params??=Number(row.o.model)
  m.gb=[row.weights]
  if (row.reserve !== null && row.reserve !== undefined) o.reserve = row.reserve
  const lab = workstation(o, prof, prices)
  const w = {layers: lab.w.layers, total: lab.w.total, weights: lab.w.weights, cache: lab.w.cache,
    flops: lab.w.flops, per: lab.w.per, reserve: lab.w.reserve}
  const r = lab.evaluate(row.cards,row.strategy)
  if (!r) return {fit: false, w}
  if(row.strategy!=='adaptive' && r.parts.length!==row.cards.length)return {fit:false,w}
  return {fit: true, rate: r.rate, time: r.time, linkMs: r.linkMs, cpuLayers: r.cpuLayers,
    parts: r.parts.map(p => ({id: p.id, n: p.n, ms: p.ms})), w}
})
console.log(JSON.stringify(out))
