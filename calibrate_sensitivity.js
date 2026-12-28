// Decision-sensitivity check for the workstation planner.
// Reads {scenarios:[{name, patch}]} on stdin; patch maps profile id -> {cal_r, cal_overhead_ms} or null.
// The base profiles have all calibration fields stripped, so each scenario states its own evidence assumptions.
const fs = require('fs')
const scripts = [...fs.readFileSync('GPU Lab.html', 'utf8').matchAll(/<script[^>]*>([^]*?)<\/script>/g)].map(m => m[1])
const {workstation, defaults} = new Function(scripts[0] + scripts[2] + ';return {workstation,defaults}')()
const {profiles} = JSON.parse(scripts[1].match(/const data=(.*), \$=/)[1])
const prices = Object.fromEntries(Object.entries(profiles).map(([k, d]) => [k, d.usd]))
const base = {}
for (const [k, d] of Object.entries(profiles)) {
  const {cal_r, cal_overhead_ms, cal_class, cal_rows, ...rest} = d
  base[k] = rest
}
const {scenarios,reserve} = JSON.parse(fs.readFileSync(0, 'utf8'))
const out = scenarios.map(({name, patch}) => {
  const prof = {...base}
  for (const [id, fit] of Object.entries(patch || {})) {
    if (!prof[id]) throw new Error('Unknown profile ' + id)
    if (fit === null) continue
    prof[id] = {...prof[id], cal_r: fit.cal_r, cal_overhead_ms: fit.cal_overhead_ms}
  }
  // The planner's default question: 70B Q4, 4096 context, $2,500 budget, $350 platform, 4 slots,
  // 16 GB RAM, target 5 tok/s, realistic mode, CPU offload allowed, value ladder explored to $4,000.
  const lab = workstation({...defaults,reserve}, prof, prices)
  const r = lab.search()
  const c = lab.curve(defaults.frontier)
  const leaders = r.leaders.slice(0, 5).map(x => ({cards: x.cards, cost: x.cost, rate: x.rate, cpuLayers: x.cpuLayers}))
  return {name, tested: r.tested, fit: r.fit, top: leaders[0] || null, leaders,
    targetHit: c.targetHit, ladder: c.ladder.slice(0, 8)}
})
console.log(JSON.stringify(out))
