'use strict'
// Mixed weight-precision decode simulator for Qwen2.5 32B (64 layers).
// Deterministic synthetic simulation only. "Quality" here is a nominal
// bit-allocation proxy, never a measured model-quality claim.
const { profiles, liveRig } = require('./run_live.js')

const BITS = [4, 5, 8]
const GIB = 1.073741824
const MODEL_SPEC = {
  name: 'Qwen2.5 32B', layers: 64, hidden: 5120, heads: 40, kvHeads: 8,
  headDim: 128, intermediate: 27648, vocab: 152064,
  weightsGB: { 4: 19.85, 5: 23.26, 8: 34.82 }
}
const RIGS = {
  default: { cards: ['3090', '3060', '3060'] },
  mixed: { cards: ['3090', 'RX6800', 'A770'] }
}
const DEFAULTS = {
  link: 12, setupMs: 40, decisionMs: 2, horizon: 6, minVoluntaryBits: 6.0,
  hystFrac: 0.005, cooldownTicks: 2
}

function assertBits(bits) {
  if (!Array.isArray(bits) || bits.length !== MODEL_SPEC.layers) throw Error('bit vector must have 64 entries')
  for (const b of bits) if (!BITS.includes(b)) throw Error('bit values must be 4, 5 or 8')
  return bits
}
function assertCounts(counts, layers = MODEL_SPEC.layers) {
  if (!Array.isArray(counts) || !counts.length || counts.some(n => !Number.isInteger(n) || n < 0) ||
      counts.reduce((a, b) => a + b, 0) !== layers) throw Error('counts must be nonnegative integers summing to 64')
  return counts
}

// Architecture-based per-layer parameter sizes. Normalised inside each nominal
// precision so the 64 layer weights sum exactly to the published GB totals.
function buildLayerTable() {
  const s = MODEL_SPEC
  const q = s.hidden * s.hidden
  const kv = s.hidden * s.kvHeads * s.headDim
  const o = s.hidden * s.heads * s.headDim
  const mlp = 3 * s.hidden * s.intermediate
  const block = q + 2 * kv + o + mlp
  const embed = s.vocab * s.hidden
  const params = Array(s.layers).fill(block)
  params[0] += embed
  params[s.layers - 1] += embed // untied input embedding and output head
  const totalParams = params.reduce((a, b) => a + b, 0)
  const weightGB = {}, layerParams = params.slice()
  for (const bits of BITS) {
    const arr = new Float64Array(s.layers)
    for (let i = 0; i < s.layers; i++) arr[i] = params[i] / totalParams * s.weightsGB[bits]
    weightGB[bits] = arr
  }
  return { weightGB, layerParams, totalParams }
}
const LAYER_TABLE = buildLayerTable()

// Build a rig model from the frozen profile/liveRig definitions. All timing
// uses the same card bandwidth, calibration, reserve, link and mixed hops as
// live_engine.js; precision changes the per-layer resident bytes and time.
function createRigModel(rigName, overrides = {}) {
  const base = RIGS[rigName]
  if (!base) throw Error('unknown rig ' + rigName)
  const settings = { ...base, ...overrides }
  const cards = settings.cards
  const lr = liveRig(profiles, { ...settings, cards, quant: 0 })
  const o = { ...DEFAULTS, ...lr.options }
  const ds = cards.map(k => profiles[k])
  const w = lr.w
  const n = cards.length
  const layers = w.layers
  if (layers !== MODEL_SPEC.layers) throw Error('expected 64-layer model')
  const kvPerLayer = w.cache / layers
  const residentGB = {}
  for (const bits of BITS) {
    const a = new Float64Array(layers)
    for (let i = 0; i < layers; i++) a[i] = LAYER_TABLE.weightGB[bits][i] + kvPerLayer
    residentGB[bits] = a
  }
  const hops = ds.map(a => ds.map(b => o.policy === 'experimental' &&
    (a.vendor !== b.vendor || a.backend !== b.backend) ? 2 : 1))
  const activeHop = (a, b) => o.policy === 'experimental' &&
    (ds[a].vendor !== ds[b].vendor || ds[a].backend !== ds[b].backend) ? 2 : 1
  const linkMs = Array.from({ length: n }, (_, a) => Array.from({ length: n }, (_, b) =>
    (activeHop(a, b) === 2 ? 2 : 1) * (w.activation / o.link + 0.01)))
  const overhead = ds.map(d => d.cal_overhead_ms ?? 0)
  const slotBudgetGB = ds.map(d => d.vram_gb * GIB - w.reserve)
  const layerFlops = w.flops / layers
  const msLayer = Array.from({ length: n }, () => BITS.map(() => new Float64Array(layers)))
  const memRate = ds.map(d => d.memory_gbps * (d.cal_r ?? 0.55))
  for (let c = 0; c < n; c++) {
    for (let bi = 0; bi < BITS.length; bi++) {
      const bits = BITS[bi]
      for (let i = 0; i < layers; i++) {
        msLayer[c][bi][i] = Math.max(
          residentGB[bits][i] * 1000 / memRate[c],
          layerFlops / ds[c].tflops)
      }
    }
  }
  return {
    rigName, cards, options: o, w, layers, slots: n, ds, hops, linkMs, overhead,
    slotBudgetGB, kvPerLayer, weightGB: LAYER_TABLE.weightGB, residentGB, msLayer,
    layerFlops, baseCaps: lr.caps, initial: lr.initial
  }
}

function bitIndex(bits) { return bits === 4 ? 0 : bits === 5 ? 1 : 2 }

// A plan is { bits[64], counts[cards] }. Counts are contiguous layer blocks in
// card order (zero counts are idle cards). Per-layer prefix sums make resident
// bytes, speed and feasibility O(cards) per evaluation.
function createPlan(model, bits, counts, meta = {}) {
  assertBits(bits)
  assertCounts(counts, model.layers)
  if (counts.length !== model.slots) throw Error('counts length must match rig cards')
  const L = model.layers
  const prefixBytes = new Float64Array(L + 1)
  const prefixWeight = new Float64Array(L + 1)
  const prefixMs = Array.from({ length: model.slots }, () => new Float64Array(L + 1))
  const slotOfLayer = new Int8Array(L)
  let sumBits = 0, weightedBits = 0, weights = 0
  for (let i = 0; i < L; i++) {
    const b = bits[i]
    prefixBytes[i + 1] = prefixBytes[i] + model.residentGB[b][i]
    prefixWeight[i + 1] = prefixWeight[i] + model.weightGB[b][i]
    sumBits += b
    weightedBits += b * model.weightGB[b][i]
    weights += model.weightGB[b][i]
    for (let c = 0; c < model.slots; c++)
      prefixMs[c][i + 1] = prefixMs[c][i] + model.msLayer[c][bitIndex(b)][i]
  }
  const starts = [], ends = [], active = []
  let s = 0
  for (let c = 0; c < model.slots; c++) {
    starts.push(s); ends.push(s + counts[c]); slotOfLayer.fill(c, s, s + counts[c])
    if (counts[c] > 0) active.push(c)
    s += counts[c]
  }
  let linkMs = 0
  for (let k = 1; k < active.length; k++) linkMs += model.linkMs[active[k - 1]][active[k]]
  let overheadMs = 0
  for (const c of active) overheadMs = Math.max(overheadMs, model.overhead[c])
  const slotBytes = counts.map((n, c) => prefixBytes[ends[c]] - prefixBytes[starts[c]])
  return {
    id: -1, name: meta.name || '', tier: meta.tier || '', bits: bits.slice(), counts: counts.slice(),
    starts, ends, active, slotBytes, prefixBytes, prefixWeight, prefixMs, slotOfLayer,
    linkMs, overheadMs, avgBits: sumBits / L, byteWeightedBits: weightedBits / weights,
    weightGB: weights, key: bits.join('') + '|' + counts.join('/')
  }
}

function slotMs(plan, loads) {
  let ms = plan.linkMs + plan.overheadMs
  for (const c of plan.active) {
    const base = plan.prefixMs[c][plan.ends[c]] - plan.prefixMs[c][plan.starts[c]]
    const factor = loads ? 100 / (100 - loads[c]) : 1
    ms += base * factor
  }
  return ms
}
function planMs(plan, loads) { return slotMs(plan, loads) }
function planSpeed(plan, loads) { return 1000 / slotMs(plan, loads) }
function planFits(plan, availGB) {
  for (let c = 0; c < plan.slotBytes.length; c++)
    if (plan.slotBytes[c] > availGB[c] + 1e-9) return false
  return true
}

// Transition pays a real reload for every layer whose bit or card changes.
// Same-card precision change reloads new-format weights from host (hop 1);
// cross-card moves pay the old->new vendor hop multiplier. No reformatting or
// KV equivalence is free: resident bytes include the layer's KV share.
function transitionCost(model, from, to) {
  if (from === to) return { layers: 0, precisionChanges: 0, movedLayers: 0, gb: 0, seconds: 0 }
  let layers = 0, precisionChanges = 0, movedLayers = 0, gb = 0
  for (let i = 0; i < model.layers; i++) {
    const sa = from.slotOfLayer[i], sb = to.slotOfLayer[i]
    const ba = from.bits[i], bb = to.bits[i]
    if (sa === sb && ba === bb) continue
    layers++
    if (ba !== bb) precisionChanges++
    if (sa !== sb) movedLayers++
    const hop = sa === sb ? 1 : model.hops[sa][sb]
    gb += model.residentGB[bb][i] * hop
  }
  if (!layers) return { layers: 0, precisionChanges: 0, movedLayers: 0, gb: 0, seconds: 0 }
  const seconds = model.options.setupMs / 1000 + gb / model.options.link
  return { layers, precisionChanges, movedLayers, gb, seconds }
}

// Best contiguous placement for a fixed bit vector under a scenario, using
// only per-layer prefix sums. Returns counts or null if infeasible.
function bestCountsFromPrefixes(model, prefixBytes, prefixMs, loads, availGB) {
  const L = model.layers, n = model.slots
  if (n === 1) return [L]
  if (n === 2) {
    let best = null, bestMs = Infinity, bestBal = Infinity
    for (let n0 = 0; n0 <= L; n0++) {
      const n1 = L - n0
      if (prefixBytes[n0] > availGB[0] + 1e-9 ||
          prefixBytes[L] - prefixBytes[n0] > availGB[1] + 1e-9) continue
      if (n0 === 0 && n1 === 0) continue
      let ms = 0
      if (n0 > 0) ms += prefixMs[0][n0] * 100 / (100 - loads[0])
      if (n1 > 0) ms += (prefixMs[1][L] - prefixMs[1][n0]) * 100 / (100 - loads[1])
      if (n0 > 0 && n1 > 0) ms += model.linkMs[0][1]
      if (n0 > 0) ms = Math.max(0, ms)
      let overhead = 0
      if (n0 > 0) overhead = Math.max(overhead, model.overhead[0])
      if (n1 > 0) overhead = Math.max(overhead, model.overhead[1])
      ms += overhead
      const bal = n0 * n0 + n1 * n1
      if (ms < bestMs - 1e-9 || (Math.abs(ms - bestMs) <= 1e-9 && bal < bestBal)) {
        best = [n0, n1]; bestMs = ms; bestBal = bal
      }
    }
    return best
  }
  if (n !== 3) throw Error('simulator supports one to three cards per rig')
  const total = prefixBytes[L]
  const o0 = model.overhead[0], o1 = model.overhead[1], o2 = model.overhead[2]
  const l01 = model.linkMs[0][1], l12 = model.linkMs[1][2], l02 = model.linkMs[0][2]
  let best = null, bestMs = Infinity, bestBal = Infinity, bestKey = ''
  for (let n0 = 0; n0 <= L; n0++) {
    const b0 = prefixBytes[n0]
    if (b0 > availGB[0] + 1e-9) break
    const f0 = 100 / (100 - loads[0])
    for (let n1 = 0; n0 + n1 <= L; n1++) {
      const n2 = L - n0 - n1
      const b1 = prefixBytes[n0 + n1] - b0
      if (b1 > availGB[1] + 1e-9) break
      const b2 = total - b0 - b1
      if (b2 > availGB[2] + 1e-9) continue
      let ms = 0, overhead = 0
      if (n0 > 0) {
        ms += prefixMs[0][n0] * f0
        overhead = Math.max(overhead, o0)
      }
      if (n1 > 0) {
        ms += (prefixMs[1][n0 + n1] - prefixMs[1][n0]) * (100 / (100 - loads[1]))
        overhead = Math.max(overhead, o1)
      }
      if (n2 > 0) {
        ms += (prefixMs[2][L] - prefixMs[2][n0 + n1]) * (100 / (100 - loads[2]))
        overhead = Math.max(overhead, o2)
      }
      if (n0 > 0 && n1 > 0) ms += l01
      if (n1 > 0 && n2 > 0) ms += l12
      if (n0 > 0 && n1 === 0 && n2 > 0) ms += l02
      ms += overhead
      const bal = n0 * n0 + n1 * n1 + n2 * n2
      if (ms < bestMs - 1e-9 || (Math.abs(ms - bestMs) <= 1e-9 && bal < bestBal)) {
        best = [n0, n1, n2]; bestMs = ms; bestBal = bal
      }
    }
  }
  return best
}
function bestCountsForBits(model, bits, loads, availGB) {
  const L = model.layers
  const pb = new Float64Array(L + 1)
  const pm = Array.from({ length: model.slots }, () => new Float64Array(L + 1))
  for (let i = 0; i < L; i++) {
    pb[i + 1] = pb[i] + model.residentGB[bits[i]][i]
    for (let c = 0; c < model.slots; c++)
      pm[c][i + 1] = pm[c][i] + model.msLayer[c][bitIndex(bits[i])][i]
  }
  return bestCountsFromPrefixes(model, pb, pm, loads, availGB)
}
function bestPlacementPlan(model, bits, loads, availGB, meta = {}) {
  const counts = bestCountsForBits(model, bits, loads, availGB)
  if (!counts) return null
  return createPlan(model, bits, counts, meta)
}

// Deterministic synthetic training frame views. scores use only these views.
function frameView(model, rawFrames) {
  return rawFrames.map(frame => {
    const loads = frame.map(x => x[0])
    const avail = frame.map((x, c) => model.slotBudgetGB[c] - x[1])
    return { loads, avail }
  })
}

// Fast static evaluation on frame views; a static plan that does not fit
// pauses for the whole second (forced wait), exactly like the session.
function evaluateStaticOnViews(model, plan, views) {
  let tokens = 0, forcedWait = 0, fitsCount = 0
  for (const v of views) {
    if (planFits(plan, v.avail)) {
      tokens += planSpeed(plan, v.loads)
      fitsCount++
    } else forcedWait += 1
  }
  return { tokens, seconds: views.length, rate: tokens / views.length, forcedWait, fitsCount }
}

// ---------------------------------------------------------------------------
// candidate generation and fast prefix-sum screening (training inputs only)
// ---------------------------------------------------------------------------
function mulberry32(seed) {
  let a = (seed >>> 0) || 1
  return function () {
    a = (a + 0x6D2B79F5) | 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function generateMixedCandidates(target, seed = 20261219) {
  const rng = mulberry32(seed)
  const seen = new Set(), out = []
  const pick = a => a[Math.floor(rng() * a.length)]
  function add(bits) {
    const set = new Set(bits)
    if (set.size < 2) return
    const key = bits.join('')
    if (seen.has(key)) return
    seen.add(key)
    out.push(bits)
  }
  function iid() {
    const p4 = rng() * 0.7, p8 = rng() * 0.7
    const bits = []
    for (let i = 0; i < 64; i++) {
      const x = rng()
      bits.push(x < p4 ? 4 : x < p4 + p8 ? 8 : 5)
    }
    return bits
  }
  function budgetPermutation() {
    const targetBits = 4.5 + rng() * 3.9
    // choose counts of 4 and 8 around a nominal mean, fill rest with 5
    const n4 = Math.floor(rng() * 48), n8 = Math.floor(rng() * 48)
    const counts = [0, 0, 0]
    const avg = (4 * n4 + 8 * n8 + 5 * Math.max(0, 64 - n4 - n8)) / 64
    if (n4 + n8 > 64 || Math.abs(avg - targetBits) > 3.9) return iid()
    counts[0] = n4; counts[2] = n8; counts[1] = 64 - n4 - n8
    const bits = []
    for (let k = 0; k < 3; k++) for (let j = 0; j < counts[k]; j++) bits.push(BITS[k])
    for (let i = 63; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1))
      const t = bits[i]; bits[i] = bits[j]; bits[j] = t
    }
    return bits
  }
  function blocks() {
    const k = 2 + Math.floor(rng() * 11), cut = [0]
    for (let j = 1; j < k; j++) cut.push(1 + Math.floor(rng() * 63))
    cut.push(64)
    cut.sort((a, b) => a - b)
    const bits = []
    for (let j = 0; j + 1 < cut.length; j++) {
      const b = pick(BITS)
      for (let i = cut[j]; i < cut[j + 1]; i++) bits.push(b)
    }
    return bits
  }
  function pairs() {
    const k = 1 + Math.floor(rng() * 6)
    const pat = Array.from({ length: k }, () => pick(BITS))
    if (rng() < 0.5) pat.reverse()
    const bits = []
    let i = 0
    while (bits.length < 64) {
      const b = pat[i % k]
      const run = 1 + Math.floor(rng() * 3)
      for (let j = 0; j < run && bits.length < 64; j++) bits.push(b)
      i++
    }
    return bits
  }
  function endsWeighted() {
    const pEnd = 0.3 + rng() * 0.65, pMid = rng() * 0.65, endWidth = 2 + Math.floor(rng() * 12)
    const bits = []
    for (let i = 0; i < 64; i++) {
      const d = Math.min(i, 63 - i)
      const w = d < endWidth ? pEnd : pMid
      const x = rng()
      bits.push(x < w * 0.5 ? 8 : x < w ? 5 : 4)
    }
    return bits
  }
  function gradient() {
    const slope = (rng() * 2 - 1) * 0.045, bias = 4.7 + rng() * 2.8, sharp = 0.4 + rng() * 1.6
    const bits = []
    for (let i = 0; i < 64; i++) {
      const v = bias + slope * i + (rng() - 0.5) * 2.2
      bits.push(v > 6.4 + sharp * 0.2 ? 8 : v > 5.0 ? 5 : 4)
    }
    return bits
  }
  function exceptions() {
    const base = pick([4, 5, 8])
    const bits = Array(64).fill(base)
    const m = 1 + Math.floor(rng() * 24)
    for (let j = 0; j < m; j++) bits[Math.floor(rng() * 64)] = pick(BITS.filter(b => b !== base))
    return bits
  }
  function contiguousBudget() {
    const avgTarget = 5.6 + rng() * 2.1
    let lo = 0, hi = 63, bits = []
    // random contiguous ramp between two precisions, rest at 5
    const a = pick([4, 5, 8]), b = pick([4, 5, 8])
    const split = 8 + Math.floor(rng() * 48), dir = rng() < 0.5
    bits = Array(64).fill(5)
    for (let i = 0; i < 64; i++) {
      const front = dir ? i < split : i >= split
      if (front && rng() < avgTarget / 8) bits[i] = a
      else if (!front && rng() < (8 - avgTarget) / 8) bits[i] = b
    }
    return bits
  }
  const families = [iid, budgetPermutation, blocks, iid, pairs, endsWeighted, gradient, iid, exceptions, contiguousBudget, blocks]
  let attempts = 0
  while (out.length < target && attempts < target * 50) {
    const fam = families[attempts % families.length]
    attempts++
    add(fam())
  }
  if (out.length < target) throw Error('could not generate enough unique mixed vectors')
  return out
}

function screenVectorOnViews(model, bits, views) {
  const plan = bestPlacementPlan(model, bits, [0, 0, 0], model.slotBudgetGB)
  if (!plan) return { rate: 0, forcedWait: views.length, counts: null, avgBits: bits.reduce((a, b) => a + b, 0) / bits.length }
  let tokens = 0, forcedWait = 0
  for (const v of views) {
    if (planFits(plan, v.avail)) tokens += planSpeed(plan, v.loads)
    else forcedWait += 1
  }
  return {
    rate: tokens / views.length, forcedWait, counts: plan.counts,
    avgBits: plan.avgBits, byteWeightedBits: plan.byteWeightedBits
  }
}

// Screen every unique mixed vector on training views only, using per-layer
// prefix sums for idle placement and O(1) slot timing per frame.
function screenTrainingVectors(models, trainingRawFrames, { count = 5200, seed = 20261219 } = {}) {
  const vectors = generateMixedCandidates(count, seed)
  const viewsByRig = {}
  for (const [name, model] of Object.entries(models)) viewsByRig[name] = frameView(model, trainingRawFrames)
  const rigNames = Object.keys(models)
  const unique = new Set(vectors.map(v => v.join('')))
  if (unique.size < 4096) throw Error('screen pool must contain at least 4096 unique vectors')
  const results = []
  for (const bits of vectors) {
    const byRig = {}
    let sum = 0
    for (const name of rigNames) {
      const r = screenVectorOnViews(models[name], bits, viewsByRig[name])
      byRig[name] = r
      sum += r.rate
    }
    results.push({ bits, avgBits: bits.reduce((a, b) => a + b, 0) / 64, byRig, score: sum / rigNames.length })
  }
  return { requested: count, uniqueMixed: unique.size, screeningFramesPerRig: trainingRawFrames.length, results }
}

// Training placement scenarios frozen into the shortlist. Values are generic
// reserve/pressure cases derived from telemetry.MAX_OCC_GB (10/4.5/4.5 GB).
const PLACEMENT_SCENARIOS = [
  { name: 'idle', loads: [0, 0, 0], occ: [0, 0, 0] },
  { name: 'load0_70', loads: [70, 0, 0], occ: [0, 0, 0] },
  { name: 'load1_70', loads: [0, 70, 0], occ: [0, 0, 0] },
  { name: 'load2_70', loads: [0, 0, 70], occ: [0, 0, 0] },
  { name: 'occ0_9', loads: [0, 0, 0], occ: [9, 0, 0] },
  { name: 'occ1_4', loads: [0, 0, 0], occ: [0, 4, 0] },
  { name: 'occ2_4', loads: [0, 0, 0], occ: [0, 0, 4] },
  { name: 'pressure_mix', loads: [45, 25, 25], occ: [8, 3.5, 3.5] },
  { name: 'worst_occ', loads: [0, 0, 0], occ: [10, 4.5, 4.5] }
]

function scenarioCapacities(model, scenario) {
  return model.slotBudgetGB.map((x, c) => x - scenario.occ[c])
}

// Build unique placement variants for one bit vector on one rig.
function placementVariants(model, bits, meta = {}) {
  const out = [], seen = new Set()
  for (const sc of PLACEMENT_SCENARIOS) {
    const avail = scenarioCapacities(model, sc)
    const loads = sc.loads
    const counts = bestCountsForBits(model, bits, loads, avail)
    if (!counts) continue
    const key = counts.join('/')
    if (seen.has(key)) continue
    seen.add(key)
    out.push(createPlan(model, bits, counts, { ...meta, name: `${meta.name || 'v'}:${sc.name}`, tier: `${meta.tier || ''}|${sc.name}` }))
  }
  return out
}

// Prepare a frozen pool and all pairwise transition costs once per rig.
function preparePlanPool(model, entries) {
  // entries: [{bits, name, tier}]
  const plans = [], seen = new Set()
  for (const e of entries) {
    for (const p of placementVariants(model, e.bits, { name: e.name, tier: e.tier })) {
      if (seen.has(p.key)) continue
      seen.add(p.key)
      p.id = plans.length
      p.sourceName = e.name
      p.sourceTier = e.tier || ''
      plans.push(p)
    }
  }
  const N = plans.length
  const trans = Array.from({ length: N }, () => new Array(N))
  for (let i = 0; i < N; i++) {
    trans[i][i] = { layers: 0, precisionChanges: 0, movedLayers: 0, gb: 0, seconds: 0 }
    for (let j = i + 1; j < N; j++) {
      const c = transitionCost(model, plans[i], plans[j])
      trans[i][j] = c
      trans[j][i] = transitionCost(model, plans[j], plans[i])
    }
  }
  const index = new Map(plans.map((p, i) => [p, i]))
  return { model, plans, trans, index }
}

// ---------------------------------------------------------------------------
// runtime policy and session (causal; one simulated second per tick)
// ---------------------------------------------------------------------------
function createDynamicPolicy(prepared, params = {}, initialPlan = null) {
  const p = { ...DEFAULTS, ...params }
  if (!initialPlan) initialPlan = prepared.plans[0]
  const { plans, trans, index } = prepared
  let lastVoluntarySecond = -Infinity
  function decide(ctx) {
    const curIdx = index.get(ctx.current)
    const { frame, prev, capsAvail, forced, horizon, second } = ctx
    const curSpeed = planSpeed(ctx.current, frame.loads)
    const curSpeedPrev = prev ? planSpeed(ctx.current, prev.loads) : null
    let best = null
    if (forced) {
      // Emergency: restore feasibility, paying real copy seconds. Maximise
      // speed * (horizon - copySeconds) just like the frozen live rule.
      for (let j = 0; j < plans.length; j++) {
        const cand = plans[j]
        if (!planFits(cand, capsAvail)) continue
        const cost = trans[curIdx][j]
        const rate = planSpeed(cand, frame.loads)
        const net = rate * (horizon - cost.seconds)
        const key = [net, -cost.seconds, -cost.gb, -j]
        if (!best || better(key, best.key)) best = { plan: cand, net, cost, key }
      }
      if (!best) return { plan: null, forced: true }
      return { plan: best.plan, gain: best.net, cost: best.cost, forced: true }
    }
    if (second - lastVoluntarySecond < p.cooldownTicks) return { plan: ctx.current }
    const margin = p.hystFrac * curSpeed * horizon
    let bestGain = 0
    for (let j = 0; j < plans.length; j++) {
      if (j === curIdx) continue
      const cand = plans[j]
      if (cand.avgBits < p.minVoluntaryBits - 1e-9) continue
      if (!planFits(cand, capsAvail)) continue
      const cost = trans[curIdx][j]
      const rate = planSpeed(cand, frame.loads)
      let gain = rate * (horizon - cost.seconds) - curSpeed * horizon
      if (prev) {
        const ratePrev = planSpeed(cand, prev.loads)
        gain = Math.min(gain, ratePrev * (horizon - cost.seconds) - curSpeedPrev * horizon)
      }
      if (gain > bestGain + 1e-9) {
        bestGain = gain
        best = { plan: cand, gain, cost }
      }
    }
    if (best && best.gain > margin) {
      lastVoluntarySecond = second
      return { plan: best.plan, gain: best.gain, cost: best.cost, forced: false }
    }
    return { plan: ctx.current }
  }
  return { type: 'dynamic', params: p, prepare: prepared, initialPlan, decide }
}
function better(a, b) {
  for (let i = 0; i < a.length; i++) if (Math.abs(a[i] - b[i]) > 1e-12) return a[i] > b[i]
  return false
}

function createStaticPolicy(plan) {
  return { type: 'static', initialPlan: plan }
}

// Same-engine uniform-precision placement baseline: keeps bits fixed for every
// layer and adapts only the contiguous placement, using the same blocking copy
// model, causal payback and hysteresis as the dynamic policy. Each tick it
// evaluates the single optimal contiguous placement for the current frame via
// per-layer prefix sums, so it is a strong uniform-Q8 reference.
function createPlacementPolicy(model, bits, params = {}, initialPlan = null) {
  const p = { ...DEFAULTS, ...params }
  const fixedBits = bits.slice()
  if (!initialPlan) {
    initialPlan = bestPlacementPlan(model, fixedBits, [0, 0, 0], model.slotBudgetGB)
    if (!initialPlan) throw Error('no feasible initial placement')
  }
  const cache = new Map([[initialPlan.counts.join('/'), initialPlan]])
  let lastView = null, lastBestCounts = null
  let lastVoluntarySecond = -Infinity
  function candidateFor(view) {
    if (lastView === view) return lastBestCounts
    lastView = view
    lastBestCounts = bestCountsForBits(model, fixedBits, view.loads, view.avail)
    return lastBestCounts
  }
  function decide(ctx) {
    const counts = candidateFor(ctx.frame)
    if (!counts) return { plan: null }
    const key = counts.join('/')
    let cand = cache.get(key)
    if (!cand) {
      cand = createPlan(model, fixedBits, counts, { name: 'placement' })
      cache.set(key, cand)
    }
    if (cand === ctx.current) return { plan: ctx.current }
    const cost = transitionCost(model, ctx.current, cand)
    const curSpeed = planSpeed(ctx.current, ctx.frame.loads)
    const rate = planSpeed(cand, ctx.frame.loads)
    if (ctx.forced) {
      const net = rate * (ctx.horizon - cost.seconds)
      return { plan: cand, cost, gain: net, forced: true }
    }
    if (ctx.second - lastVoluntarySecond < p.cooldownTicks) return { plan: ctx.current }
    let gain = rate * (ctx.horizon - cost.seconds) - curSpeed * ctx.horizon
    if (ctx.prev) {
      const curPrev = planSpeed(ctx.current, ctx.prev.loads)
      const ratePrev = planSpeed(cand, ctx.prev.loads)
      gain = Math.min(gain, ratePrev * (ctx.horizon - cost.seconds) - curPrev * ctx.horizon)
    }
    if (gain > p.hystFrac * curSpeed * ctx.horizon + 1e-9) {
      lastVoluntarySecond = ctx.second
      return { plan: cand, cost, gain, forced: false }
    }
    return { plan: ctx.current }
  }
  function hasFeasible(view) { return candidateFor(view) !== null }
  return { type: 'placement', params: p, initialPlan, decide, hasFeasible }
}

function createSession(model, policy) {
  let plan = policy.initialPlan || (policy.pool && policy.pool[0])
  if (!plan) throw Error('policy needs an initial plan')
  const initialPlan = plan
  let pending = 0, clock = 0, prevView = null, lastAvail = null, stable = 0
  const histogram = new Map()
  const stats = {
    tokens: 0, seconds: 0, rate: 0, forcedWaitSeconds: 0, blockedSeconds: 0,
    checkSeconds: 0, switches: 0, forcedSwitches: 0, voluntarySwitches: 0,
    precisionLayerChanges: 0, layersReloaded: 0, layersMovedAcrossSlots: 0, reloadGB: 0,
    initialBits: initialPlan.bits.slice(), initialCounts: initialPlan.counts.slice(),
    finalBits: initialPlan.bits.slice(), finalCounts: initialPlan.counts.slice(),
    vectorTicks: 0, tokenWeightedBitsSum: 0, activeBitsSum: 0
  }
  function addHistogram(key, bits, tokens) {
    let h = histogram.get(key)
    if (!h) { h = { bits: bits.slice(), ticks: 0, tokens: 0 }; histogram.set(key, h) }
    h.ticks += 1; h.tokens += tokens
  }
  function tick(raw) {
    if (!Array.isArray(raw) || raw.length !== model.slots) throw Error('frame length mismatch')
    for (const [busy, gb] of raw)
      if (!Number.isFinite(busy) || busy < 0 || busy >= 100 || !Number.isFinite(gb) || gb < 0)
        throw Error('frame needs load in [0,100) and nonnegative occupied GB')
    clock++
    const view = {
      loads: raw.map(x => x[0]),
      avail: raw.map((x, c) => model.slotBudgetGB[c] - x[1])
    }
    const unchanged = prevView && view.loads.every((x, c) => x === prevView.loads[c] && view.avail[c] === lastAvail[c])
    stable = unchanged ? stable + 1 : 1
    const horizon = Math.min(4 * model.options.horizon, model.options.horizon + Math.max(0, stable - 2))
    let duration = 1, pendingAtStart = pending, reason = 'hold', wait = 0, blocked = 0, check = 0
    let moved = 0, gb = 0, precisionChanged = 0, movedLayers = 0, forced = false, switched = false
    // Copy from an earlier switch blocks this slot before any new decision.
    let drain = Math.min(duration, pending)
    duration -= drain; pending -= drain; blocked += drain
    if (duration <= 0) reason = 'copying'
    else if (policy.type === 'static') {
      if (!planFits(plan, view.avail)) {
        reason = 'paused'; wait = duration; duration = 0
      }
    } else {
      const feasible = policy.type === 'dynamic'
        ? policy.prepare.plans.some(p => planFits(p, view.avail))
        : policy.hasFeasible(view)
      if (!feasible) {
        reason = 'paused'; wait = duration; duration = 0
      } else {
        check = Math.min(duration, model.options.decisionMs / 1000)
        duration -= check
        forced = !planFits(plan, view.avail)
        const decision = policy.decide({
          second: clock, frame: view, prev: prevView, capsAvail: view.avail,
          current: plan, forced, horizon, stable, pendingAtStart
        })
        const next = decision && decision.plan
        if (next && next !== plan) {
          const from = plan
          plan = next
          const cost = (decision && decision.cost) ||
            policy.prepare.trans[policy.prepare.index.get(from)][policy.prepare.index.get(plan)]
          if (!(cost.seconds > 0) || !(cost.layers > 0))
            throw Error('policy changed plan without a real reload cost')
          pending += cost.seconds
          switched = true
          moved = cost.layers; gb = cost.gb
          precisionChanged = cost.precisionChanges; movedLayers = cost.movedLayers
          stats.switches++
          if (forced) stats.forcedSwitches++; else stats.voluntarySwitches++
          stats.precisionLayerChanges += cost.precisionChanges
          stats.layersReloaded += cost.layers
          stats.layersMovedAcrossSlots += cost.movedLayers
          stats.reloadGB += cost.gb
          reason = forced ? 'VRAM' : 'payback'
          const t = Math.min(duration, pending)
          duration -= t; pending -= t; blocked += t
        }
      }
    }
    let speed = 0, tokens = 0
    if (duration > 0) {
      if (!planFits(plan, view.avail)) throw Error('decode attempted on infeasible plan')
      speed = planSpeed(plan, view.loads)
      tokens = duration * speed
    }
    stats.tokens += tokens
    stats.forcedWaitSeconds += wait
    stats.blockedSeconds += blocked
    stats.checkSeconds += check
    stats.vectorTicks += 1
    stats.activeBitsSum += plan.avgBits
    stats.tokenWeightedBitsSum += tokens * plan.avgBits
    const hkey = plan.bits.join('')
    addHistogram(hkey, plan.bits, tokens)
    stats.seconds = clock
    stats.rate = stats.tokens / clock
    stats.finalBits = plan.bits.slice()
    stats.finalCounts = plan.counts.slice()
    prevView = view
    lastAvail = view.avail.slice()
    return {
      second: clock, reason, moved, gb, precisionChanged, movedLayers, blocked, wait, check,
      forced, switched, tokens, speed, layers: plan.counts.slice(), bits: plan.bits.slice(),
      pending, remaining: pending, horizon, capsAvailGB: view.avail.slice()
    }
  }
  function summary() {
    const vectors = [...histogram.values()].sort((a, b) => b.ticks - a.ticks || b.tokens - a.tokens ||
      a.bits.join('').localeCompare(b.bits.join('')))
    return {
      ...stats,
      meanActiveBits: stats.vectorTicks ? stats.activeBitsSum / stats.vectorTicks : null,
      tokensWeightedBits: stats.tokens > 0 ? stats.tokenWeightedBitsSum / stats.tokens : null,
      forcedWaitPct: clock ? 100 * stats.forcedWaitSeconds / clock : 0,
      blockedPct: clock ? 100 * stats.blockedSeconds / clock : 0,
      commonVectors: vectors.slice(0, 8),
      vectorHistogram: vectors.map(v => ({ bits: v.bits, ticks: v.ticks, tokens: v.tokens }))
    }
  }
  return { tick, summary }
}

// Start on a single card with Q5 and allow a near-Q4 fallback under pressure.
// The session charges for recovery copies just like any other transition.
function createFastPolicy(prepared, params, initial) {
  if (!initial.bits.every(b => b === 5) || initial.counts[0] !== 64)
    throw Error('fast policy requires an initial single-card Q5 plan')
  const policy = createDynamicPolicy(prepared, {...params,minVoluntaryBits:5},initial)
  const decide = policy.decide
  let stable = 0, previous = 0
  policy.decide = ctx => {
    if (ctx.second !== previous+1) stable = 0
    previous = ctx.second
    stable = ctx.capsAvail[0] >= initial.slotBytes[0] && ctx.frame.loads[0] < 25 ? stable+1 : 0
    if (stable >= 5 && ctx.current.avgBits < 5) return {plan:initial}
    return decide(ctx)
  }
  return policy
}

module.exports = {
  BITS, MODEL_SPEC, RIGS, DEFAULTS, PLACEMENT_SCENARIOS, LAYER_TABLE,
  assertBits, assertCounts, createRigModel, createPlan, planMs, planSpeed, planFits,
  transitionCost, bestCountsForBits, bestPlacementPlan, frameView,
  evaluateStaticOnViews, scenarioCapacities, placementVariants, preparePlanPool,
  createStaticPolicy, createDynamicPolicy, createPlacementPolicy, createFastPolicy, createSession,
  generateMixedCandidates, screenTrainingVectors, screenVectorOnViews,
  mulberry32, bitIndex
}
