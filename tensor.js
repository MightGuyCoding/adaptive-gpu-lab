'use strict'
// Standalone simulation of uneven tensor parallel (TP) decode for mismatched GPUs.
// Reuses the calibrated planner (profiles, cal_r, cal_overhead_ms, workload, layer split baseline)
// loaded from the bundled GPU Lab.html. Nothing here is a hardware measurement; every link cost is
// an assumption listed in LINK_PRESETS and TENSOR.md.
const fs = require('node:fs')
const path = require('node:path')

const root = __dirname
const html = fs.readFileSync(path.join(root, 'GPU Lab.html'), 'utf8')
const scripts = [...html.matchAll(/<script[^>]*>([^]*?)<\/script>/g)].map(m => m[1])
const planner = new Function(scripts[0] + scripts[2] + ';return {workstation,defaults,models,workload}')()
const { profiles } = JSON.parse(scripts[1].match(/const data=(.*), \$=/)[1])
const prices = Object.fromEntries(Object.entries(profiles).map(([k, d]) => [k, d.usd]))
const { defaults, models, workstation, workload } = planner

const GIB = 1.073741824
const MLP_STEP = 64

// Anchored TP retention (previous default, opt-in since the overhead mode scored better): a TP pair delivers retention * SUM(card solo decode rate),
// where each card's solo rate is the planner/tensor.js one-card prediction for the same model
// (the same per-card max(memory, compute) formula even when the model does not fit one card).
// Retention is fitted on llama.cpp issue #28863 scenario 1 using MEASURED rates only:
// 47.06 / (2 * 36.05) = 0.6527045769764217 (measured single-card control 36.05, tg512 47.06,
// 2 x RX 7900 XTX, ROCm, build f9f09f02c; author LithiumDevourer, 13 Sep 2026). The planner's
// own solo rate is NOT in the fit, so its single-card error is not baked into the retention.
// The anchored rate is capped by the link-limited TP rate (min), so slow links still hurt.
// See benchmarks/tp_validation/SCORE_28863.md.
const ANCHORED_RETENTION = 47.06 / (2 * 36.05)
const SHARD_EFFICIENCY = ANCHORED_RETENTION
// adeb0fd fit: per-card bandwidth retention when one layer's weights/KV are split across n > 1
// cards, fitted on scenario 1 against the absolute measured rate. Kept reproducible with
// { retentionMode: 'bandwidth', shardEfficiency: LEGACY_SHARD_EFFICIENCY }.
const LEGACY_SHARD_EFFICIENCY = 0.6574625944
const RETENTION_MODES = ['anchored', 'bandwidth', 'overhead']
// Default decided by the held-out #28863 rule (see SCORE_28863.md): overhead has lower mean
// absolute signed error on scenarios 2-3 (5.84% vs 10.81%) and no worse scenario 1 (+6.72% vs +10.68%).
const DEFAULT_RETENTION_MODE = 'overhead'

// Additional planner model data used by the TP validation scenarios. These are checkpoint facts
// (GGUF sizes and the public Qwen3.8 27B Hugging Face config in benchmarks/configs), not fitted
// constants. Adding them to the planner's existing models object lets workload() see them without
// changing planner.js or the calibrated planner defaults.
const TP_MODELS = {
  // gb is [Q4, Q5, Q8]; the Q5 slot is unused (no Q5 scenario is predicted).
  '27': { name: 'Qwen3.8 27B', layers: 64, hidden: 5120, kv: 4, params: 27.78,
    gb: [17.545, 17.545, 29.034], kvMb: 0.065536 }
}
Object.assign(models, TP_MODELS)

// Overhead TP retention (DEFAULT since 21316f9): fixed per-token TP cost instead of a flat retention factor.
// Fitted on llama.cpp issue #28863 scenario 1 using MEASURED rates only:
// F27 = 1000 / 47.06 - 1000 / (2 * 36.05) = 7.379843 ms/token (fixed cost of adding the second
// RX 7900 XTX TP card vs the measured single-card control 36.05 tok/s).
// Express it per layer: f = F27 / L27, with L27 read from the scenario-1 model layers.
const TP_FIXED_COST_27B_MS = 1000 / 47.06 - 1000 / (2 * 36.05)
const TP_FIXED_COST_PER_LAYER_MS = TP_FIXED_COST_27B_MS / models['27'].layers

// Extra model configuration needed for whole-head attention and column-granular MLP splits.
// hidden / layers / KV heads come from planner.js models (or TP_MODELS above); the fields below
// are the public configs for the same Qwen2.5, Qwen3.8 and Llama 3.3 checkpoints.
const MODEL_CONFIGS = {
  '70': { name: 'Llama 3.3 70B', queryHeads: 64, kvHeads: 8, headDim: 128, intermediate: 28672 },
  '32': { name: 'Qwen2.5 32B', queryHeads: 40, kvHeads: 8, headDim: 128, intermediate: 27648 },
  '14': { name: 'Qwen2.5 14B', queryHeads: 40, kvHeads: 8, headDim: 128, intermediate: 13824 },
  '7': { name: 'Qwen2.5 7B', queryHeads: 28, kvHeads: 4, headDim: 128, intermediate: 18944 },
  '27': { name: 'Qwen3.8 27B', queryHeads: 24, kvHeads: 4, headDim: 256, intermediate: 17408 }
}

// All link presets are ASSUMPTIONS, not measurements. GB/s is decimal (1e9 bytes/s).
const LINK_PRESETS = [
  { id: 'pcie4x16', name: 'PCIe4 x16', bandwidth_GBps: 24, latency_us: 8,
    assumption: 'PCIe4 x16 peer-to-peer link assumption' },
  { id: 'pcie4x8', name: 'PCIe4 x8', bandwidth_GBps: 12, latency_us: 8,
    assumption: 'PCIe4 x8 peer-to-peer link assumption (12 GB/s effective from ~15.75 GB/s signalling)' },
  { id: 'pcie3x16', name: 'PCIe3 x16', bandwidth_GBps: 12, latency_us: 10,
    assumption: 'PCIe3 x16 peer-to-peer link assumption' },
  { id: 'pcie3x4', name: 'PCIe3 x4 riser', bandwidth_GBps: 3, latency_us: 12,
    assumption: 'PCIe3 x4 riser link assumption' },
  { id: 'pciex1', name: 'PCIe x1 mining riser', bandwidth_GBps: 0.8, latency_us: 15,
    assumption: 'PCIe x1 mining riser link assumption' },
  { id: 'host_staged', name: 'No-P2P staged through host', bandwidth_GBps: 6, latency_us: 20,
    assumption: 'Half PCIe3 x16 bandwidth and 2x latency staged through host memory; consumer GeForce cards and mixed vendors' },
  { id: 'nvlink', name: 'NVLink / SXM2', bandwidth_GBps: 40, latency_us: 3,
    assumption: 'NVLink / SXM2 link assumption' }
]

function getLinkPreset(id) {
  const link = LINK_PRESETS.find(l => l.id === id || l.name === id)
  if (!link) throw Error('unknown link preset: ' + id)
  return link
}

function modelConfig(modelKey) {
  const base = models[modelKey]
  const extra = MODEL_CONFIGS[String(modelKey)]
  if (!base || !extra) throw Error('tensor model config missing for: ' + modelKey)
  return {
    name: base.name, layers: base.layers, hidden: base.hidden, kvHeadsFromPlanner: base.kv,
    queryHeads: extra.queryHeads, kvHeads: extra.kvHeads, headDim: extra.headDim,
    intermediate: extra.intermediate
  }
}

// Ring all-reduce time in ms for one collective. msgBytes is the fp16 activation message.
function allReduceMs(msgBytes, n, link) {
  if (n <= 1) return 0
  const l = typeof link === 'string' ? getLinkPreset(link) : link
  const transferMs = (2 * (n - 1) / n) * msgBytes / (l.bandwidth_GBps * 1e9) * 1000
  const latencyMs = 2 * (n - 1) * l.latency_us / 1000
  return transferMs + latencyMs
}

function runtimeSupport(cards, profs = profiles) {
  const vendors = [...new Set(cards.map(k => profs[k] && profs[k].vendor))]
  if (vendors.length > 1) return 'no runtime supports this'
  return null
}

function effBandwidth(device, o = defaults) {
  return device.memory_gbps * (device.cal_r ?? (o.eff ?? defaults.eff) / 100)
}

function createModel(options, cards, linkId = 'pcie3x16', overrides = {}) {
  const profs = overrides.profiles || profiles
  const priceMap = overrides.prices || prices
  if (!Array.isArray(cards) || !cards.length) throw Error('cards must be a non-empty array')
  for (const id of cards) {
    if (!Object.hasOwn(profs, id)) throw Error('unknown profile id: ' + id)
  }
  const o = { retentionMode: DEFAULT_RETENTION_MODE, shardEfficiency: SHARD_EFFICIENCY, ...defaults, ...options }
  if (models[o.model] && models[o.model].moe) throw Error('tensor split for MoE models is not modelled')
  if (!RETENTION_MODES.includes(o.retentionMode)) {
    throw Error('retentionMode must be one of: ' + RETENTION_MODES.join(', '))
  }
  if (!(o.shardEfficiency > 0 && o.shardEfficiency <= 1)) {
    throw Error('shardEfficiency must be in (0, 1]')
  }
  const lab = workstation(o, profs, priceMap)
  const w = lab.w
  const cfg = modelConfig(o.model)
  if (cfg.kvHeads !== w.kv) throw Error('KV head mismatch between model config and planner model')
  const attParams = 2 * w.hidden * cfg.queryHeads * cfg.headDim + 2 * w.hidden * cfg.kvHeads * cfg.headDim
  const mlpParams = 3 * w.hidden * cfg.intermediate
  const attFrac = attParams / (attParams + mlpParams)
  const mlpFrac = mlpParams / (attParams + mlpParams)
  if (cfg.intermediate % MLP_STEP !== 0) throw Error('intermediate size is not a multiple of ' + MLP_STEP)
  const mlpUnits = cfg.intermediate / MLP_STEP
  const ds = cards.map(id => profs[id])
  return {
    options: o, cards, profiles: profs, prices: priceMap, lab, w, cfg,
    n: cards.length, layers: w.layers,
    retentionMode: o.retentionMode,
    shardEfficiency: o.shardEfficiency,
    kvHeads: cfg.kvHeads, queryHeads: cfg.queryHeads,
    mlpColumns: cfg.intermediate, mlpUnits, mlpStep: MLP_STEP,
    attFrac, mlpFrac,
    weightsTotal: w.weights, cacheTotal: w.cache,
    layerWeightGB: w.weights / w.layers,
    layerKvGB: w.cache / w.layers,
    layerFlops: w.flops / w.layers,
    msgBytes: w.hidden * 2,
    effBw: ds.map(d => effBandwidth(d, o)),
    tflops: ds.map(d => d.tflops),
    overheads: ds.map(d => d.cal_overhead_ms ?? 0),
    capacityGB: ds.map(d => d.vram_gb * GIB - w.reserve),
    link: typeof linkId === 'string' ? getLinkPreset(linkId) : linkId,
    runtimeLabel: runtimeSupport(cards, profs),
    crossVendor: runtimeSupport(cards, profs) !== null
  }
}

function subsetModel(model, indices) {
  return {
    ...model,
    cards: indices.map(i => model.cards[i]),
    n: indices.length,
    effBw: indices.map(i => model.effBw[i]),
    tflops: indices.map(i => model.tflops[i]),
    overheads: indices.map(i => model.overheads[i]),
    capacityGB: indices.map(i => model.capacityGB[i])
  }
}

function distributeInt(total, n) {
  const base = Math.floor(total / n)
  const rem = total % n
  return Array.from({ length: n }, (_, i) => base + (i < rem ? 1 : 0))
}

// Retention applied inside per-card bandwidth timing and the assignment search. In anchored
// mode the assignment is searched on ideal (unretained) card times; anchored retention is
// applied afterwards to the sum of card solo rates. In legacy bandwidth mode it scales the
// per-card bandwidth exactly as in adeb0fd.
function shardRetention(model) {
  if (model.n <= 1) return 1
  return model.retentionMode === 'bandwidth' ? model.shardEfficiency : 1
}

// Retention used by the anchored TP rate: 1 on a single card, shardEfficiency for TP pairs.
function anchoredRetention(model) {
  return model.n > 1 ? model.shardEfficiency : 1
}

// One card holding the whole model: the same per-card max(memory, compute) formula tensor.js
// uses in cardBaseTimeMs, times all layers plus that card's fixed overhead. Used as the
// single-card decode rate for every card in anchored TP, including cards where the model does
// not fit (rounded capacity is not consulted, matching run_tp_validation.js derivedOneCard).
function soloRate(model, i) {
  const memMs = (model.layerWeightGB + model.layerKvGB) * 1000 / model.effBw[i]
  const computeMs = model.layerFlops / model.tflops[i]
  const timeMs = model.layers * Math.max(memMs, computeMs) + model.overheads[i]
  return 1000 / timeMs
}

function anchoredRates(model) {
  const soloRates = model.cards.map((_, i) => soloRate(model, i))
  const sumSoloRates = soloRates.reduce((a, b) => a + b, 0)
  const fixedCostMs = TP_FIXED_COST_PER_LAYER_MS * model.layers
  const anchoredRate = model.n > 1 && model.retentionMode === 'overhead'
    ? 1000 / (1000 / sumSoloRates + fixedCostMs)
    : anchoredRetention(model) * sumSoloRates
  return {
    soloRates,
    sumSoloRates,
    fixedCostMs,
    anchoredRate
  }
}

// The anchored/overhead retention rate is used when the mode is one of those two and the
// ideal path was not requested via shardEfficiency: 1.
function usesRetentionRate(model) {
  return (model.retentionMode === 'anchored' || model.retentionMode === 'overhead') &&
    model.shardEfficiency < 1
}

function cardBaseTimeMs(model, i, weightShare, kvShare) {
  const mem = (weightShare * model.layerWeightGB + kvShare * model.layerKvGB) * 1000 /
    (model.effBw[i] * shardRetention(model))
  const compute = weightShare * model.layerFlops / model.tflops[i]
  return Math.max(mem, compute)
}

function buildAssignment(view, heads, units, shareCapacityGB) {
  const n = view.n
  const weightShare = heads.map((h, i) =>
    view.attFrac * h / view.kvHeads + view.mlpFrac * units[i] / view.mlpUnits)
  const kvShare = heads.map(h => h / view.kvHeads)
  const memoryGB = weightShare.map((s, i) => s * view.weightsTotal + kvShare[i] * view.cacheTotal)
  const capacityGB = shareCapacityGB || view.capacityGB
  if (memoryGB.some((m, i) => m > capacityGB[i] + 1e-9)) return null
  const cardTimesMs = weightShare.map((s, i) => cardBaseTimeMs(view, i, s, kvShare[i]))
  const layerTimeMs = Math.max(...cardTimesMs)
  return {
    kind: null, n, heads: heads.slice(), units: units.slice(), weightShare, kvShare,
    memoryGB, capacityForShareGB: capacityGB.slice(), cardTimesMs, layerTimeMs
  }
}

function evenAssignment(view, opts = {}) {
  const shareCapacityGB = opts.shareCapacityGB || view.capacityGB
  const heads = distributeInt(view.kvHeads, view.n)
  const units = distributeInt(view.mlpUnits, view.n)
  const assn = buildAssignment(view, heads, units, shareCapacityGB)
  if (!assn) {
    return { fit: false, heads, units, reason: 'even split does not fit card memory limits' }
  }
  assn.kind = 'even'
  return { fit: true, assignment: assn }
}

// Optimum over all whole-KV-head distributions and, for each, the optimal column-unit allocation.
// Allocation is exact for nondecreasing per-card time sequences: choosing the M smallest next-unit
// completion times is a k-way merge of each card's monotone sequence, subject to its memory cap.
function unevenAssignment(view, opts = {}) {
  const shareCapacityGB = opts.shareCapacityGB || view.capacityGB
  const n = view.n, kv = view.kvHeads, M = view.mlpUnits
  const retention = shardRetention(view)
  const mlpUnitWeightGB = view.mlpFrac * view.weightsTotal / M
  const unitWeightFrac = view.mlpFrac / M
  let best = null
  let bestHeadsSq = Infinity
  let feasibleHeadSplit = false
  const minHeads = kv >= n ? 1 : 0

  function considerHeads(heads) {
    const maxUnits = new Array(n)
    const mem0 = new Array(n), memSlope = new Array(n)
    const comp0 = new Array(n), compSlope = new Array(n)
    let capSum = 0
    for (let i = 0; i < n; i++) {
      const attShare = view.attFrac * heads[i] / kv
      const kvShare = heads[i] / kv
      const baseMemGB = attShare * view.weightsTotal + kvShare * view.cacheTotal
      if (baseMemGB > shareCapacityGB[i] + 1e-9) return
      const cap = mlpUnitWeightGB > 0
        ? Math.floor((shareCapacityGB[i] - baseMemGB) / mlpUnitWeightGB + 1e-9)
        : M
      maxUnits[i] = Math.max(0, Math.min(M, cap))
      capSum += maxUnits[i]
      mem0[i] = (attShare * view.layerWeightGB + kvShare * view.layerKvGB) * 1000 /
        (view.effBw[i] * retention)
      memSlope[i] = unitWeightFrac * view.layerWeightGB * 1000 / (view.effBw[i] * retention)
      comp0[i] = attShare * view.layerFlops / view.tflops[i]
      compSlope[i] = unitWeightFrac * view.layerFlops / view.tflops[i]
    }
    if (capSum < M) return
    feasibleHeadSplit = true
    const units = new Array(n).fill(0)
    for (let step = 0; step < M; step++) {
      let pick = -1, bestNext = Infinity
      for (let i = 0; i < n; i++) {
        if (units[i] >= maxUnits[i]) continue
        const u = units[i] + 1
        const val = Math.max(mem0[i] + memSlope[i] * u, comp0[i] + compSlope[i] * u)
        if (val < bestNext - 1e-12) { bestNext = val; pick = i }
      }
      if (pick < 0) return
      units[pick]++
    }
    const assn = buildAssignment(view, heads, units, shareCapacityGB)
    if (!assn) return
    const headsSq = heads.reduce((a, h) => a + h * h, 0)
    const better = !best || assn.layerTimeMs < best.layerTimeMs - 1e-9 ||
      (Math.abs(assn.layerTimeMs - best.layerTimeMs) <= 1e-9 &&
       (headsSq < bestHeadsSq || (headsSq === bestHeadsSq && assn.heads.join() < best.heads.join())))
    if (better) {
      assn.kind = 'uneven'
      best = assn
      bestHeadsSq = headsSq
    }
  }

  const heads = new Array(n)
  function rec(i, rem) {
    if (i === n - 1) {
      if (rem < minHeads) return
      heads[i] = rem
      considerHeads(heads.slice())
      return
    }
    const maxHere = rem - (n - 1 - i) * minHeads
    for (let h = minHeads; h <= maxHere; h++) {
      heads[i] = h
      rec(i + 1, rem - h)
    }
  }
  rec(0, kv)
  if (!best) {
    return { fit: false, reason: feasibleHeadSplit
      ? 'no MLP column allocation fits card memory limits'
      : 'no whole-KV-head split fits card memory limits' }
  }
  return { fit: true, assignment: best }
}

function granularityInfo(model, assignment, opts = {}) {
  const n = assignment.n
  const cleanHeads = model.kvHeads % n === 0
  const cleanMlp = model.mlpUnits % n === 0
  const notes = []
  if (!cleanHeads) notes.push(`${model.kvHeads} KV heads over ${n} cards split as ${assignment.heads.join('/')} (not equal)`)
  if (!cleanMlp) notes.push(`${model.mlpColumns} MLP columns in ${model.mlpStep}-column units over ${n} cards split as ${assignment.units.map(u => u * model.mlpStep).join('/')} columns (not equal)`)
  return {
    kvHeads: model.kvHeads, queryHeads: model.queryHeads,
    headsPerCard: assignment.heads.slice(),
    mlpColumnsPerCard: assignment.units.map(u => u * model.mlpStep),
    mlpStep: model.mlpStep,
    clean: cleanHeads && cleanMlp,
    note: notes.length ? notes.join('; ') : null,
    groupIndex: opts.groupIndex ?? null
  }
}

function assignmentReport(model, assignment) {
  return {
    cards: model.cards.slice(),
    heads: assignment.heads.slice(),
    mlpColumns: assignment.units.map(u => u * model.mlpStep),
    weightShare: assignment.weightShare.map(x => +x.toFixed(6)),
    kvShare: assignment.kvShare.map(x => +x.toFixed(6)),
    memoryGB: assignment.memoryGB.map(x => +x.toFixed(4)),
    capacityGB: model.capacityGB.map(x => +x.toFixed(4)),
    cardBaseTimeMs: assignment.cardTimesMs.map(x => +x.toFixed(6)),
    baseLayerTimeMs: +assignment.layerTimeMs.toFixed(6)
  }
}

function evaluateLayerSplit(model) {
  const r = model.lab.evaluate(model.cards, 'adaptive')
  if (!r) {
    return { fit: false, reason: 'planner adaptive layer split does not fit (memory / CPU capacity)' }
  }
  const layers = new Array(model.cards.length).fill(0)
  for (const p of r.parts) {
    if (Number.isInteger(p.index) && p.index < layers.length) layers[p.index] = p.n
  }
  return {
    fit: true,
    strategy: 'layer_split',
    rate: +r.rate.toFixed(4),
    timeMs: +r.time.toFixed(4),
    layers,
    cpuLayers: r.cpuLayers,
    linkMs: +r.linkMs.toFixed(4),
    overheadMs: +r.overheadMs.toFixed(4),
    runtimeLabel: model.runtimeLabel,
    note: 'planner.js evaluate(cards, adaptive); independent of TP link presets'
  }
}

function evaluateTp(model, assignment, link, meta = {}) {
  if (!assignment) {
    return { fit: false, reason: meta.reason || 'no tensor-parallel assignment fits memory limits',
      strategy: meta.strategy || null, runtimeLabel: model.runtimeLabel }
  }
  const l = typeof link === 'string' ? getLinkPreset(link) : link
  const arPerLayer = allReduceMs(model.msgBytes, model.n, l)
  const allReducePerLayerMs = 2 * arPerLayer
  const overheadMs = Math.max(...model.overheads)
  const layerTimeMs = assignment.layerTimeMs + allReducePerLayerMs
  const totalAllReduceMs = model.layers * allReducePerLayerMs
  // Per-card timing with link cost, before anchored retention. In anchored mode the
  // assignment uses unretained card times, so this is the ideal link-limited TP rate.
  // In bandwidth mode assignment.layerTimeMs already contains shardEfficiency (adeb0fd).
  const linkTimeMs = model.layers * layerTimeMs + overheadMs
  const linkLimitedRate = 1000 / linkTimeMs
  const anchored = anchoredRates(model)
  const useAnchored = usesRetentionRate(model)
  const effectiveRate = useAnchored
    ? Math.min(anchored.anchoredRate, linkLimitedRate)
    : linkLimitedRate
  const timeMs = 1000 / effectiveRate
  const retentionLabel = model.retentionMode === 'overhead' ? 'overhead' : 'anchored'
  return {
    fit: true,
    strategy: meta.strategy,
    link: l.id,
    retentionMode: model.retentionMode,
    shardEfficiency: model.shardEfficiency,
    fixedCostPerLayerMs: TP_FIXED_COST_PER_LAYER_MS,
    fixedCostMs: +anchored.fixedCostMs.toFixed(6),
    rate: +effectiveRate.toFixed(4),
    timeMs: +timeMs.toFixed(4),
    layerTimeMs: +layerTimeMs.toFixed(6),
    baseLayerTimeMs: +assignment.layerTimeMs.toFixed(6),
    effectiveLayerTimeMs: +((timeMs - overheadMs) / model.layers).toFixed(6),
    anchoredRate: +anchored.anchoredRate.toFixed(4),
    linkLimitedRate: +linkLimitedRate.toFixed(4),
    rateCappedBy: useAnchored && anchored.anchoredRate > linkLimitedRate ? 'link' : (useAnchored ? retentionLabel : 'bandwidth-or-ideal'),
    soloRates: anchored.soloRates.map(x => +x.toFixed(4)),
    allReducePerLayerMs: +allReducePerLayerMs.toFixed(6),
    allReduceTotalMs: +totalAllReduceMs.toFixed(4),
    overheadMs: +overheadMs.toFixed(4),
    allreduceCount: 2 * model.layers,
    allreduceMessageBytes: model.msgBytes,
    assignment: assignmentReport(model, assignment),
    granularity: granularityInfo(model, assignment),
    runtimeLabel: model.runtimeLabel
  }
}

// Hybrid: two contiguous pipeline groups, each running uneven TP on its own block of layers.
// Layer allocation is an exhaustive 1..layers-1 search; the group assignment for a given layer count
// is computed once per model because link cost does not change the best assignment.
function prepareHybridPlan(model) {
  if (model.n < 2) return null
  const all = Array.from({ length: model.n }, (_, i) => i)
  const split = Math.ceil(model.n / 2)
  const groups = [all.slice(0, split), all.slice(split)].map((indices, groupIndex) => {
    const view = subsetModel(model, indices)
    const entries = new Array(model.layers)
    for (let g = 1; g < model.layers; g++) {
      // A card in a g-layer group stores g/L of its TP share, so its share memory budget scales by L/g.
      const shareCapacityGB = view.capacityGB.map(c => c * model.layers / g)
      const search = unevenAssignment(view, { shareCapacityGB })
      if (!search.fit) { entries[g] = null; continue }
      const assn = search.assignment
      const actualMemoryGB = assn.memoryGB.map(m => m * g / model.layers)
      if (actualMemoryGB.some((m, i) => m > view.capacityGB[i] + 1e-9)) { entries[g] = null; continue }
      entries[g] = {
        layers: g, baseLayerTimeMs: assn.layerTimeMs, assignment: assn,
        actualMemoryGB, view, groupIndex, indices
      }
    }
    return { indices, groupIndex, view, entries }
  })
  return { groups, split }
}

function evaluateHybrid(model, plan, link) {
  if (!plan) return { fit: false, strategy: 'hybrid', reason: 'hybrid needs at least two cards',
    runtimeLabel: model.runtimeLabel }
  const l = typeof link === 'string' ? getLinkPreset(link) : link
  const g0 = plan.groups[0], g1 = plan.groups[1]
  const overheadMs = Math.max(...model.overheads)
  const ar0 = 2 * allReduceMs(model.msgBytes, g0.view.n, l)
  const ar1 = 2 * allReduceMs(model.msgBytes, g1.view.n, l)
  const boundaryMs = model.w.activation / l.bandwidth_GBps + 0.01
  // Anchored retention scales the group's sum of solo rates, then is capped by the group's
  // ideal link-limited layer time. Convert the resulting full-model time to a per-layer budget
  // (overhead is paid once for the whole pipeline, matching the existing hybrid timing).
  const anchoredLayerBudget = (view, entry, arPerLayer) => {
    if (!usesRetentionRate(view)) {
      return entry.baseLayerTimeMs + arPerLayer
    }
    const anchorRate = anchoredRates(view).anchoredRate
    const linkFullTime = model.layers * (entry.baseLayerTimeMs + arPerLayer) + overheadMs
    const fullTime = Math.min(1000 / anchorRate, linkFullTime)
    return Math.max(entry.baseLayerTimeMs + arPerLayer, (fullTime - overheadMs) / model.layers)
  }
  let best = null, anyMemoryFit = false
  for (let l0 = 1; l0 < model.layers; l0++) {
    const l1 = model.layers - l0
    const e0 = g0.entries[l0], e1 = g1.entries[l1]
    if (!e0 || !e1) continue
    anyMemoryFit = true
    const time0 = l0 * anchoredLayerBudget(g0.view, e0, ar0)
    const time1 = l1 * anchoredLayerBudget(g1.view, e1, ar1)
    const timeMs = time0 + time1 + boundaryMs + overheadMs
    if (!best || timeMs < best.timeMs - 1e-12) {
      best = {
        timeMs, l0, l1, e0, e1,
        allReduceTotalMs: l0 * ar0 + l1 * ar1,
        boundaryMs, overheadMs
      }
    }
  }
  if (!best) {
    return { fit: false, strategy: 'hybrid', runtimeLabel: model.runtimeLabel,
      reason: anyMemoryFit ? 'no feasible layer allocation' : 'no hybrid TP group assignment fits memory limits' }
  }
  const groupReport = (entry, layers, arPerLayer) => {
    const view = entry.view
    return {
      cards: view.cards.slice(),
      layers,
      layerTimeMs: +(entry.baseLayerTimeMs + arPerLayer).toFixed(6),
      baseLayerTimeMs: +entry.baseLayerTimeMs.toFixed(6),
      allReducePerLayerMs: +arPerLayer.toFixed(6),
      assignment: {
        cards: view.cards.slice(),
        heads: entry.assignment.heads.slice(),
        mlpColumns: entry.assignment.units.map(u => u * model.mlpStep),
        weightShare: entry.assignment.weightShare.map(x => +x.toFixed(6)),
        kvShare: entry.assignment.kvShare.map(x => +x.toFixed(6)),
        memoryGB: entry.actualMemoryGB.map(x => +x.toFixed(4)),
        capacityGB: view.capacityGB.map(x => +x.toFixed(4)),
        cardBaseTimeMs: entry.assignment.cardTimesMs.map(x => +x.toFixed(6))
      },
      granularity: granularityInfo(view, entry.assignment, { groupIndex: entry.groupIndex })
    }
  }
  return {
    fit: true,
    strategy: 'hybrid',
    link: l.id,
    retentionMode: model.retentionMode,
    shardEfficiency: model.shardEfficiency,
    fixedCostPerLayerMs: TP_FIXED_COST_PER_LAYER_MS,
    fixedCostMs: +(TP_FIXED_COST_PER_LAYER_MS * model.layers).toFixed(6),
    rate: +(1000 / best.timeMs).toFixed(4),
    timeMs: +best.timeMs.toFixed(4),
    layerTimeMs: +best.timeMs.toFixed(6),
    allReduceTotalMs: +best.allReduceTotalMs.toFixed(4),
    boundaryMs: +best.boundaryMs.toFixed(4),
    overheadMs: +best.overheadMs.toFixed(4),
    granularity: { clean: false, note: `two pipeline groups ${g0.indices.length}+${g1.indices.length}; layers split ${best.l0}+${best.l1}` },
    groups: [
      groupReport(best.e0, best.l0, ar0),
      groupReport(best.e1, best.l1, ar1)
    ],
    runtimeLabel: model.runtimeLabel
  }
}

function describeModel(model) {
  return {
    cards: model.cards.slice(), n: model.n,
    model: model.options.model, modelName: model.cfg.name,
    quant: model.options.quant, context: model.options.context,
    layers: model.layers, hidden: model.w.hidden,
    queryHeads: model.queryHeads,
    kvHeads: model.kvHeads,
    mlpColumns: model.mlpColumns, mlpStep: model.mlpStep,
    attentionWeightFraction: +model.attFrac.toFixed(6),
    mlpWeightFraction: +model.mlpFrac.toFixed(6),
    weightsGB: +model.weightsTotal.toFixed(6),
    kvCacheGB: +model.cacheTotal.toFixed(6),
    totalGB: +model.w.total.toFixed(6),
    reserveGB: model.w.reserve,
    allReduceMessageBytes: model.msgBytes,
    effBandwidthGBps: model.effBw.map(x => +x.toFixed(4)),
    retentionMode: model.retentionMode,
    shardEfficiency: model.shardEfficiency,
    fixedCostPerLayerMs: TP_FIXED_COST_PER_LAYER_MS,
    fixedCostMs: +(TP_FIXED_COST_PER_LAYER_MS * model.layers).toFixed(6),
    tflops: model.tflops.slice(),
    overheadMs: model.overheads.slice(),
    capacityGB: model.capacityGB.map(x => +x.toFixed(4)),
    crossVendor: model.crossVendor,
    runtimeLabel: model.runtimeLabel
  }
}

module.exports = {
  profiles, prices, defaults, models, planner,
  MODEL_CONFIGS, LINK_PRESETS, MLP_STEP, GIB,
  SHARD_EFFICIENCY, ANCHORED_RETENTION, LEGACY_SHARD_EFFICIENCY, RETENTION_MODES,
  DEFAULT_RETENTION_MODE,
  TP_FIXED_COST_27B_MS, TP_FIXED_COST_PER_LAYER_MS,
  getLinkPreset, modelConfig, allReduceMs, effBandwidth, runtimeSupport,
  soloRate, anchoredRates,
  createModel, subsetModel, evenAssignment, unevenAssignment,
  evaluateLayerSplit, evaluateTp, prepareHybridPlan, evaluateHybrid,
  describeModel, granularityInfo
}
