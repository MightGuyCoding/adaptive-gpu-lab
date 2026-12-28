'use strict'
// Rig tool: turns the tensor.js / planner simulation into ready llama.cpp commands.
// Simulation only; every speed is a calibrated-planner estimate (or a --measured value you supply).
const tp = require('./tensor.js')

// Draft models (sources: Hugging Face model cards; Q8_0 file size estimated as params * 8.5 bits / 8):
// - targets '7', '14', '32' (Qwen2.5 family): Qwen2.5-0.5B-Instruct, 0.49 B parameters
//   (Hugging Face model card Qwen/Qwen2.5-0.5B-Instruct), Q8_0 ~ 0.49 * 8.5 / 8 = 0.52 GB.
// - target '70' (Llama 3.3 70B): Llama-3.2-1B-Instruct, 1.24 B parameters
//   (model card meta-llama/Llama-3.2-1B-Instruct), Q8_0 ~ 1.24 * 8.5 / 8 = 1.32 GB.
const DRAFT_MODELS = {
  '7': { name: 'Qwen2.5-0.5B-Instruct', paramsB: 0.49, source: 'Hugging Face model card Qwen/Qwen2.5-0.5B-Instruct' },
  '14': { name: 'Qwen2.5-0.5B-Instruct', paramsB: 0.49, source: 'Hugging Face model card Qwen/Qwen2.5-0.5B-Instruct' },
  '32': { name: 'Qwen2.5-0.5B-Instruct', paramsB: 0.49, source: 'Hugging Face model card Qwen/Qwen2.5-0.5B-Instruct' },
  '70': { name: 'Llama-3.2-1B-Instruct', paramsB: 1.24, source: 'Hugging Face model card meta-llama/Llama-3.2-1B-Instruct' }
}

const QUANT_NAMES = ['Q4_K_M', 'Q5_K_M', 'Q8_0']
const DEFAULT_LINK = 'pcie3x16'
const DEFAULT_ACCEPTANCE = 0.65
const DRAFT_GB_PER_PARAM = 8.5 / 8
const ACCEPTANCE_NOTE = 'Leviathan et al. 2023 Table 3 report acceptance about 0.5-0.9 depending on model pair and task; measure yours'

function backendPrefix(backend) {
  const b = String(backend || '').toLowerCase()
  if (b === 'cuda') return 'CUDA'
  // HIP is llama.cpp's ROCm/HIP backend label.
  if (b === 'rocm' || b === 'hip') return 'ROCm'
  if (b === 'vulkan') return 'Vulkan'
  if (b === 'sycl') return 'SYCL'
  return 'Vulkan'
}

function deviceName(profile, index) {
  return backendPrefix(profile.backend) + index
}

// Integer percentages summing to 100 (largest remainder), used for -ts tensor shares.
function percentShares(weights) {
  const total = weights.reduce((a, b) => a + b, 0)
  if (!(total > 0)) return weights.map(() => 0)
  const raw = weights.map(w => 100 * w / total)
  const out = raw.map(Math.floor)
  let left = 100 - out.reduce((a, b) => a + b, 0)
  const order = raw.map((v, i) => ({ i, rem: v - out[i] }))
    .sort((a, b) => b.rem - a.rem || a.i - b.i)
  for (let k = 0; k < left; k++) out[order[k % order.length].i]++
  return out
}

function parseMeasured(text) {
  const out = {}
  for (const part of String(text).split(',')) {
    const s = part.trim()
    if (!s) continue
    const eq = s.indexOf('=')
    if (eq < 1) throw Error('measured value must look like id=tok/s: ' + s)
    const id = s.slice(0, eq).trim()
    const value = Number(s.slice(eq + 1).trim())
    if (!Number.isFinite(value) || value <= 0) throw Error('measured speed for ' + id + ' must be a positive number')
    out[id] = value
  }
  return out
}

function normalizeMeasured(raw, cards) {
  if (raw == null || raw === '') return null
  let map
  if (typeof raw === 'string') map = parseMeasured(raw)
  else if (typeof raw === 'object') {
    map = {}
    for (const [id, value] of Object.entries(raw)) map[id] = typeof value === 'string' ? Number(value) : value
  } else throw Error('measured must be an object or id=tok/s,... string')
  for (const [id, value] of Object.entries(map)) {
    if (!cards.includes(id)) throw Error('measured card id not in --cards: ' + id)
    if (!Number.isFinite(value) || value <= 0) throw Error('measured speed for ' + id + ' must be a positive number')
  }
  return Object.keys(map).length ? map : null
}

// Expected tokens per speculative step E = (1 - a^(g+1)) / (1 - a) (Leviathan et al. 2023).
function expectedTokens(acceptance, g) {
  if (acceptance === 1) return g + 1
  return (1 - Math.pow(acceptance, g + 1)) / (1 - acceptance)
}

function pickFastSlow(rates, n) {
  const fastestIndex = rates.reduce((best, v, i) => v > rates[best] ? i : best, 0)
  let slowestIndex = rates.reduce((best, v, i) => v < rates[best] ? i : best, 0)
  if (n > 1 && slowestIndex === fastestIndex) {
    // All rates tie: use a different card so moves still make sense.
    slowestIndex = fastestIndex === 0 ? 1 : 0
  }
  return { fastestIndex, slowestIndex }
}

function moveNeighbours(base, step, fastestIndex, slowestIndex) {
  const seen = new Set()
  const out = []
  const add = arr => {
    const key = arr.join('/')
    if (seen.has(key)) return
    seen.add(key)
    out.push(arr)
  }
  add(base.slice())
  if (fastestIndex !== slowestIndex) {
    const a = base.slice()
    if (a[slowestIndex] >= step) {
      a[slowestIndex] -= step
      a[fastestIndex] += step
      add(a)
    }
    const b = base.slice()
    if (b[fastestIndex] >= step) {
      b[fastestIndex] -= step
      b[slowestIndex] += step
      add(b)
    }
  }
  return out
}

function rigPlan(opts = {}) {
  const cards = Array.isArray(opts.cards) ? opts.cards.map(String) : null
  if (!cards || !cards.length) throw Error('cards must be a non-empty array of profile ids')
  for (const id of cards) {
    if (!Object.hasOwn(tp.profiles, id)) throw Error('unknown profile id: ' + id)
  }
  const modelKey = String(opts.model ?? tp.defaults.model)
  const quant = opts.quant ?? tp.defaults.quant
  const context = opts.context ?? tp.defaults.context
  const baseModel = tp.models[modelKey]
  const isMoe = Boolean(baseModel && baseModel.moe)
  let o = { ...tp.defaults, model: modelKey, quant, context }
  const linkId = opts.link || DEFAULT_LINK
  const acceptance = opts.acceptance ?? DEFAULT_ACCEPTANCE
  if (!(Number.isFinite(acceptance) && acceptance >= 0 && acceptance < 1)) {
    throw Error('acceptance must be in [0, 1)')
  }
  let draftMax = opts.draftMax
  if (draftMax !== undefined && draftMax !== null) {
    draftMax = Number(draftMax)
    if (!Number.isInteger(draftMax) || draftMax < 1) throw Error('draft-max must be a positive integer')
  }
  const measured = normalizeMeasured(opts.measured, cards)

  // MoE models: --n-cpu-moe N is the smallest N in 0..L that lets all layers stay on the cards.
  let cpuMoeN = null
  if (isMoe) {
    for (let n = 0; n <= baseModel.layers; n++) {
      const trialLab = tp.planner.workstation({ ...o, cpuMoe: n }, tp.profiles, tp.prices)
      const trial = trialLab.evaluate(cards, 'adaptive')
      if (trial && trial.cpuLayers === 0) {
        cpuMoeN = n
        break
      }
    }
    o = { ...o, cpuMoe: cpuMoeN ?? 0 }
  }
  const moeFlag = isMoe && cpuMoeN > 0 ? ' --n-cpu-moe ' + cpuMoeN : ''
  let model
  let tensorError = null
  try {
    model = tp.createModel(o, cards, linkId)
  } catch (err) {
    if (!isMoe || err.message !== 'tensor split for MoE models is not modelled') throw err
    tensorError = err.message
  }
  const link = tp.getLinkPreset(linkId)
  // Same workstation (o, profiles, prices) that tensor.js createModel builds.
  const lab = tp.planner.workstation(o, tp.profiles, tp.prices)
  if (!model) {
    const w = lab.w
    model = {
      options: o, cards: cards.slice(), profiles: tp.profiles, prices: tp.prices, lab, w,
      n: cards.length, layers: w.layers,
      retentionMode: tp.DEFAULT_RETENTION_MODE, shardEfficiency: tp.SHARD_EFFICIENCY,
      kvHeads: w.kv, queryHeads: 0,
      attFrac: null, mlpFrac: null, mlpColumns: 0, mlpUnits: 0, mlpStep: tp.MLP_STEP,
      weightsTotal: w.weights, cacheTotal: w.cache,
      layerWeightGB: w.weights / w.layers, layerKvGB: w.cache / w.layers,
      layerFlops: w.flops / w.layers,
      msgBytes: w.hidden * 2,
      effBw: cards.map(id => tp.effBandwidth(tp.profiles[id], o)),
      tflops: cards.map(id => tp.profiles[id].tflops),
      overheads: cards.map(id => tp.profiles[id].cal_overhead_ms ?? 0),
      capacityGB: cards.map(id => tp.profiles[id].vram_gb * tp.GIB - w.reserve),
      cfg: { name: w.name },
      crossVendor: false, runtimeLabel: tp.runtimeSupport(cards, tp.profiles)
    }
  }
  const L = model.layers
  const devs = cards.map((id, i) => {
    const p = tp.profiles[id]
    return { index: i, card: id, vendor: p.vendor, backend: p.backend, device: deviceName(p, i) }
  })
  const deviceNames = devs.map(d => d.device)
  const backends = [...new Set(cards.map(id => tp.profiles[id].backend))]
  const mixedWarn = backends.length > 1
    ? `WARNING: mixed backends (${backends.join(', ')}); device numbering/build needs care and cross-vendor tensor parallel is not supported by current runtimes.`
    : null

  // 1. Per-card speed: tensor.js soloRate on the all-card model, or --measured when given.
  const soloCards = cards.map((id, i) => {
    let predicted
    if (isMoe) {
      // MoE one-card rate: active-expert bytes read plus the serial CPU-expert time for this N.
      const memMs = (model.w.read / L) * 1000 / model.effBw[i]
      const computeMs = (model.w.flops / L) / model.tflops[i]
      predicted = 1000 / (L * Math.max(memMs, computeMs) + model.overheads[i] + (model.w.cpuMoeMs || 0))
    } else {
      predicted = tp.soloRate(model, i)
    }
    const isMeasured = Boolean(measured && Object.hasOwn(measured, id))
    const usedRate = isMeasured ? measured[id] : predicted
    return {
      index: i, card: id, device: deviceNames[i],
      soloRate: predicted, usedRate,
      source: isMeasured ? 'measured (--measured)'
        : isMoe ? 'predicted (planner MoE solo rate)' : 'predicted (tensor.js soloRate)'
    }
  })
  const usedRates = soloCards.map(c => c.usedRate)
  const anyMeasured = Boolean(measured)
  const soloSource = !anyMeasured
    ? isMoe ? 'predicted MoE solo rate from planner bytes read (active experts) and CPU-expert time'
      : 'predicted soloRate from tensor.js on the all-card model'
    : soloCards.every(c => c.source.startsWith('measured'))
      ? 'user --measured values'
      : isMoe ? 'mixed: --measured values where given, otherwise planner MoE solo rate'
        : 'mixed: --measured values where given, otherwise tensor.js soloRate'

  // 2. Layer split (-sm layer) using planner workstation evaluate(cards, 'adaptive').
  const r = lab.evaluate(cards, 'adaptive')
  let layer
  if (!r) {
    layer = {
      fit: false,
      reason: 'planner adaptive layer split does not fit (memory / CPU capacity)' +
        (mixedWarn ? '; mixed backends are rejected by the planner realistic policy' : ''),
      rate: null, rateSource: null, layers: null, cpuLayers: null, gpuLayers: null,
      ngl: null, ts: null, tsList: null, command: null, ppRate: null
    }
  } else {
    const layers = cards.map((_, i) => {
      const p = r.parts.find(x => x.index === i)
      return p ? p.n : 0
    })
    const cpuLayers = r.cpuLayers
    const gpuLayers = L - cpuLayers
    let layerRate = r.rate
    let layerRateSource = 'planner evaluate(cards, adaptive)'
    let recomputed = false
    if (measured && cpuLayers === 0) {
      const timeMs = layers.reduce((sum, n, i) => sum + n * 1000 / (usedRates[i] * L), 0)
      layerRate = timeMs > 0 ? 1000 / timeMs : 0
      layerRateSource = 'recomputed from measured per-card rates: sum(n_i * 1000 / (rate_i * L))'
      recomputed = true
    }
    const ngl = cpuLayers === 0 ? 99 : gpuLayers
    const ts = layers.join(',')
    layer = {
      fit: true,
      reason: null,
      plannerRate: r.rate,
      rate: layerRate,
      rateSource: layerRateSource,
      recomputedFromMeasured: recomputed,
      layers, cpuLayers, gpuLayers, ngl, ts, tsList: layers,
      ppRate: r.ppRate ?? null,
      cpuMoe: isMoe ? cpuMoeN : null,
      command: `llama-server -m MODEL.gguf -ngl ${ngl} -sm layer -ts ${ts} --device ${deviceNames.join(',')}${moeFlag}`
    }
  }

  // 3. Tensor split (-sm tensor) with tensor.js default 'overhead' retention rule.
  let tensor
  if (tensorError) {
    tensor = {
      fit: false, reason: tensorError,
      retentionMode: model.retentionMode, link: link.id, linkName: link.name,
      rate: null, rateSource: null, shares: null, ts: null, tsList: null,
      assignment: null, granularity: null, command: null, rowNote: null
    }
  } else {
    const uneven = tp.unevenAssignment(model)
    const tpResult = tp.evaluateTp(model, uneven.fit ? uneven.assignment : null, link,
      { strategy: 'uneven', reason: uneven.reason })
    if (!tpResult.fit) {
      tensor = {
        fit: false, reason: tpResult.reason || uneven.reason || 'no tensor-parallel assignment fits memory limits',
        retentionMode: model.retentionMode, link: link.id, linkName: link.name,
        rate: null, rateSource: null, shares: null, ts: null, tsList: null,
        assignment: null, granularity: null, command: null, rowNote: null
      }
    } else {
      const shareSource = measured
        ? 'proportional to --measured per-card speeds'
        : 'from unevenAssignment weightShare (tensor.js default overhead retention)'
      const rawShares = measured ? usedRates : uneven.assignment.weightShare
      const shares = percentShares(rawShares)
      const ts = shares.join(',')
      tensor = {
        fit: true, reason: null,
        retentionMode: model.retentionMode, link: link.id, linkName: link.name,
        linkBandwidth_GBps: link.bandwidth_GBps, linkLatency_us: link.latency_us,
        rate: tpResult.rate,
        rateSource: 'evaluateTp uneven assignment on ' + link.id + ' with retentionMode "' + model.retentionMode + '"',
        linkLimitedRate: tpResult.linkLimitedRate,
        rateCappedBy: tpResult.rateCappedBy,
        shares, shareSource,
        ts, tsList: shares,
        assignment: tpResult.assignment,
        granularity: tpResult.granularity,
        runtimeLabel: tpResult.runtimeLabel,
        rowNote: 'On builds without `-sm tensor`, `-sm row` is the older alternative with the same -ts; its speed is not separately validated here.',
        command: `llama-server -m MODEL.gguf -ngl 99 -sm tensor -ts ${ts} --device ${deviceNames.join(',')}`
      }
    }
  }

  let faster
  if (layer.fit && tensor.fit) {
    const mode = tensor.rate > layer.rate ? 'tensor' : 'layer'
    const rate = mode === 'tensor' ? tensor.rate : layer.rate
    const otherRate = mode === 'tensor' ? layer.rate : tensor.rate
    faster = {
      mode, rate, otherRate,
      marginPct: otherRate > 0 ? (rate - otherRate) / otherRate * 100 : 0,
      command: mode === 'tensor' ? tensor.command : layer.command
    }
  } else if (layer.fit) {
    faster = { mode: 'layer', rate: layer.rate, otherRate: null, marginPct: null, command: layer.command }
  } else if (tensor.fit) {
    faster = { mode: 'tensor', rate: tensor.rate, otherRate: null, marginPct: null, command: tensor.command }
  } else {
    faster = { mode: null, rate: null, otherRate: null, marginPct: null, command: null }
  }

  // 4. Weak card runs the draft model (speculative decoding).
  let weakIndex = 0
  for (let i = 1; i < cards.length; i++) {
    if (usedRates[i] < usedRates[weakIndex]) weakIndex = i
  }
  const draftDef = DRAFT_MODELS[modelKey] || null
  const targetIndices = cards.map((_, i) => i).filter(i => i !== weakIndex)
  let draft
  if (cards.length < 2) {
    draft = {
      skipped: true, reason: 'only one card: no separate weak card is available for the draft model',
      configured: Boolean(draftDef), weakIndex, weakCard: cards[weakIndex], weakDevice: deviceNames[weakIndex],
      acceptance, acceptanceNote: ACCEPTANCE_NOTE, command: null
    }
  } else if (!draftDef) {
    draft = {
      skipped: true, reason: `no draft model configured for target model '${modelKey}'`,
      configured: false, weakIndex, weakCard: cards[weakIndex], weakDevice: deviceNames[weakIndex],
      acceptance, acceptanceNote: ACCEPTANCE_NOTE, command: null
    }
  } else {
    const targetCards = targetIndices.map(i => cards[i])
    const targetDevices = targetIndices.map(i => deviceNames[i])
    const tr = lab.evaluate(targetCards, 'adaptive')
    if (!tr) {
      draft = {
        skipped: true,
        reason: 'target cards layer split does not fit (planner evaluate returned no fit): ' + targetCards.join(', '),
        configured: true, weakIndex, weakCard: cards[weakIndex], weakDevice: deviceNames[weakIndex],
        acceptance, acceptanceNote: ACCEPTANCE_NOTE, command: null
      }
    } else {
      const targetLayers = targetCards.map((_, j) => {
        const p = tr.parts.find(x => x.index === j)
        return p ? p.n : 0
      })
      let targetRate = tr.rate
      let targetRateSource = 'planner evaluate(target cards, adaptive) layer split'
      if (measured && tr.cpuLayers === 0) {
        const timeMs = targetIndices.reduce((sum, origIdx, j) =>
          sum + targetLayers[j] * 1000 / (usedRates[origIdx] * L), 0)
        targetRate = timeMs > 0 ? 1000 / timeMs : 0
        targetRateSource = 'recomputed from measured per-card rates on target cards'
      }
      const targetMs = 1000 / targetRate
      const wp = tp.profiles[cards[weakIndex]]
      const draftGB = draftDef.paramsB * DRAFT_GB_PER_PARAM
      const frac = wp.cal_r ?? (tp.defaults.eff / 100)
      const draftMs = draftGB * 1000 / (wp.memory_gbps * frac) + (wp.cal_overhead_ms ?? 0)
      const gs = draftMax !== undefined && draftMax !== null
        ? [draftMax]
        : [1, 2, 3, 4, 5, 6, 7, 8]
      const candidates = gs.map(g => {
        const E = expectedTokens(acceptance, g)
        const stepMs = g * draftMs + targetMs
        return { g, E, stepMs, rate: E * 1000 / stepMs }
      })
      let best = candidates[0]
      for (const c of candidates) if (c.rate > best.rate) best = c
      const targetNgl = tr.cpuLayers === 0 ? 99 : L - tr.cpuLayers
      const allCardsLayerRate = layer.fit ? layer.rate : null
      const command = `llama-server -m MODEL.gguf -md DRAFT.gguf -ngl ${targetNgl} -ngld 99 ` +
        `--device ${targetDevices.join(',')} --device-draft ${deviceNames[weakIndex]} ` +
        `-ts ${targetLayers.join(',')} --draft-max ${best.g}`
      draft = {
        skipped: false, reason: null, configured: true,
        weakIndex, weakCard: cards[weakIndex], weakDevice: deviceNames[weakIndex],
        draftModel: {
          name: draftDef.name, paramsB: draftDef.paramsB,
          draftGB, source: draftDef.source,
          q8_0: draftGB.toFixed(2) + ' GB (params * 8.5 bits / 8)'
        },
        draftGB, draftMs,
        acceptance,
        acceptanceNote: ACCEPTANCE_NOTE,
        verifyNote: 'verifying g+1 tokens costs one target decode step (true when decode is memory-bound at batch 1)',
        target: {
          cards: targetCards, devices: targetDevices, layers: targetLayers,
          ts: targetLayers.join(','),
          cpuLayers: tr.cpuLayers,
          ngl: targetNgl,
          rate: targetRate, rateSource: targetRateSource, targetMs
        },
        g: best.g,
        E: best.E,
        stepMs: best.stepMs,
        rate: best.rate,
        candidates,
        allCardsLayerRate,
        vsLayerPct: allCardsLayerRate > 0 ? (best.rate - allCardsLayerRate) / allCardsLayerRate * 100 : null,
        command
      }
    }
  }

  // 5. One copy per card (replicas).
  const replicaCards = cards.map((id, i) => {
    const res = lab.evaluate([id], 'adaptive')
    const fits = Boolean(res && res.cpuLayers === 0)
    return {
      index: i, card: id, device: deviceNames[i],
      fits,
      cpuLayers: res ? res.cpuLayers : null,
      rate: fits ? usedRates[i] : null,
      source: soloCards[i].source,
      port: 8080 + i,
      command: fits
        ? `llama-server -m MODEL.gguf -ngl 99 --device ${deviceNames[i]} --port ${8080 + i}${moeFlag}`
        : null
    }
  })
  const fittingReplicas = replicaCards.filter(c => c.fits)
  const replicas = {
    cards: replicaCards,
    fitting: fittingReplicas,
    perUserRates: fittingReplicas.map(c => c.rate),
    totalThroughput: fittingReplicas.reduce((a, c) => a + c.rate, 0),
    note: 'Only helps when several people/requests run at once; one user gets no speed-up.',
    reason: fittingReplicas.length ? null
      : 'no card can hold a full copy of the model with cpuLayers === 0'
  }

  // 6. Prompt/write split (info only).
  const { fastestIndex: strongestIndex, slowestIndex } = pickFastSlow(usedRates, cards.length)
  const aloneRes = lab.evaluate([cards[strongestIndex]], 'adaptive')
  const aloneFits = Boolean(aloneRes && aloneRes.cpuLayers === 0)
  const promptSplit = {
    strongestIndex,
    strongestCard: cards[strongestIndex],
    strongestDevice: deviceNames[strongestIndex],
    alone: {
      fit: aloneFits,
      cpuLayers: aloneRes ? aloneRes.cpuLayers : null,
      ppRate: aloneFits ? (aloneRes.ppRate ?? null) : null,
      reason: aloneFits ? null : 'model (or prompt phase) does not fit on the strongest card alone with cpuLayers === 0'
    },
    layer: {
      fit: layer.fit,
      ppRate: layer.fit ? layer.ppRate : null,
      reason: layer.fit ? null : layer.reason
    },
    note: 'llama.cpp has no flag to read the prompt on one card and write on others, so this is an estimate of what such a split could give, not a command.'
  }

  // 7. Self-tune recipe.
  const layerNeighbours = layer.fit
    ? moveNeighbours(layer.layers, 1, strongestIndex, slowestIndex)
    : []
  const tensorNeighbours = tensor.fit
    ? moveNeighbours(tensor.shares, 5, strongestIndex, slowestIndex)
    : []
  const layerSplits = layerNeighbours.map(a => a.join('/'))
  const tensorSplits = tensorNeighbours.map(a => a.join('/'))
  const uniqueCards = [...new Set(cards)]
  const measure = deviceNames.map(dev =>
    `llama-bench -m MODEL.gguf -ngl 99${moeFlag} -p 0 -n 128 --device ${dev}`)
  const rerunMeasured = uniqueCards.map(id => id + '=<tok/s>').join(',')
  const tune = {
    measure,
    rerun: `node rig.js --cards ${cards.join(',')} --model ${modelKey} --quant ${quant} ` +
      `--context ${context} --link ${link.id} --measured ${rerunMeasured}`,
    layerSplits,
    tensorSplits,
    benchLayerCommand: layerSplits.length
      ? `llama-bench -m MODEL.gguf -ngl 99${moeFlag} -sm layer -p 0 -n 128 -ts ${layerSplits.join(',')}`
      : null,
    benchTensorCommand: tensorSplits.length
      ? `llama-bench -m MODEL.gguf -ngl 99${moeFlag} -sm tensor -p 0 -n 128 -ts ${tensorSplits.join(',')}`
      : null,
    layerStep: 1,
    tensorStep: 5,
    note: 'llama-bench uses / inside one split and , between splits; flags can differ by build, check `llama-bench --help`'
  }

  return {
    tool: 'rig',
    cards,
    cardOrderNote: 'Order of --cards is the order llama.cpp numbers the devices.',
    deviceCheckNote: 'Check names with `llama-server --list-devices`.',
    model: {
      id: modelKey, name: model.cfg.name, quant,
      quantName: QUANT_NAMES[quant] ?? String(quant),
      context, layers: L,
      isMoe, cpuMoe: isMoe ? cpuMoeN : null,
      weightsGB: model.weightsTotal, kvCacheGB: model.cacheTotal,
      totalGB: model.w.total
    },
    devices: devs,
    deviceNames,
    mixedBackends: { mixed: backends.length > 1, backends, warning: mixedWarn },
    link: { id: link.id, name: link.name, bandwidth_GBps: link.bandwidth_GBps, latency_us: link.latency_us },
    measured: { given: anyMeasured, values: measured || {} },
    retentionMode: model.retentionMode,
    solo: { source: soloSource, cards: soloCards },
    layer,
    tensor,
    faster,
    draft,
    replicas,
    promptSplit,
    tune
  }
}

function fmt(x, digits = 2) {
  return Number.isFinite(x) ? x.toFixed(digits) : '—'
}

function formatRig(plan) {
  const lines = []
  const push = (...xs) => lines.push(...xs)
  const m = plan.model
  const devs = plan.devices.map(d => `${d.device}=${d.card}`).join(', ')

  push(`Rig plan: ${plan.cards.join(' + ')} · ${m.name} · ${m.quantName} · context ${m.context}`)
  push(plan.cardOrderNote)
  push(`Devices: ${devs}. ${plan.deviceCheckNote}`)
  if (plan.mixedBackends.warning) push(plan.mixedBackends.warning)
  push(`Simulation only: layer split from the calibrated planner, tensor split uses tensor.js default 'overhead' retention rule (retentionMode '${plan.retentionMode}').`)
  push('')

  // 1
  push('1. Per-card speed (solo decode)')
  for (const c of plan.solo.cards) {
    const detail = c.source.startsWith('measured')
      ? `user --measured value; predicted soloRate ${fmt(c.soloRate)} tok/s`
      : c.source
    const capacity = plan.replicas.cards[c.index].fits ? '' : ' [full GPU copy does not fit]'
    push(`   ${c.device} ${c.card}: ${fmt(c.usedRate)} tok/s (${detail})${capacity}`)
  }
  push(`   Source used: ${plan.solo.source}.`)
  push('')

  // 2
  push('2. Layer split (-sm layer)')
  if (!plan.layer.fit) {
    push(`   Skipped: ${plan.layer.reason}`)
  } else {
    push(`   Predicted: ${fmt(plan.layer.rate)} tok/s (${plan.layer.rateSource}).`)
    push(`   Layers (card order): ${plan.layer.layers.join(' / ')} · CPU layers: ${plan.layer.cpuLayers} · GPU layers: ${plan.layer.gpuLayers}`)
    push(`   -ngl ${plan.layer.ngl} -sm layer -ts ${plan.layer.ts} --device ${plan.deviceNames.join(',')}`)
    push(`   Command:`)
    push(`     ${plan.layer.command}`)
    if (plan.layer.recomputedFromMeasured) {
      push('   Layer-split time recomputed from --measured per-card rates: sum(n_i * 1000 / (rate_i * L)).')
    }
  }
  push('')

  // 3
  push('3. Tensor split (-sm tensor)')
  if (!plan.tensor.fit) {
    push(`   Skipped: ${plan.tensor.reason}`)
  } else {
    push(`   Retention rule: '${plan.tensor.retentionMode}' (tensor.js default); link: ${plan.tensor.linkName} (${plan.tensor.linkBandwidth_GBps} GB/s, ${plan.tensor.linkLatency_us} us).`)
    push(`   Predicted: ${fmt(plan.tensor.rate)} tok/s (${plan.tensor.rateSource}; link-limited rate ${fmt(plan.tensor.linkLimitedRate)} tok/s, capped by ${plan.tensor.rateCappedBy}).`)
    if (plan.tensor.assignment) {
      const a = plan.tensor.assignment
      push(`   Assignment: heads ${a.heads.join('/')} · MLP columns ${a.mlpColumns.join('/')} · weight shares ${a.weightShare.map(x => fmt(x, 3)).join('/')} · memory ${a.memoryGB.map(x => fmt(x, 2)).join('/')} GB`)
    }
    push(`   -ts ${plan.tensor.ts} (${plan.tensor.shareSource})`)
    push(`   Command:`)
    push(`     ${plan.tensor.command}`)
    push(`   ${plan.tensor.rowNote}`)
  }
  if (plan.mixedBackends.mixed) push(`   ${plan.mixedBackends.warning}`)
  if (plan.faster.mode) {
    const f = plan.faster
    const margin = f.marginPct == null ? '' : ` (${f.marginPct >= 0 ? '+' : ''}${fmt(f.marginPct, 1)}%)`
    const other = f.otherRate == null ? '' : ` vs ${fmt(f.otherRate)} tok/s for the other split`
    push(`   Predicted faster: ${f.mode} split at ${fmt(f.rate)} tok/s${other}${margin}.`)
    push(`   Ready command:`)
    push(`     ${f.command}`)
  } else {
    push('   Neither layer nor tensor split is predicted to fit.')
  }
  push('')

  // 4
  push('4. Weak card runs the draft model (speculative decoding)')
  if (plan.draft.skipped) {
    push(`   Weak card: ${plan.draft.weakDevice} ${plan.draft.weakCard}`)
    if (plan.draft.configured && plan.draft.draftModel) {
      push(`   Draft model: ${plan.draft.draftModel.name} (${plan.draft.draftModel.paramsB} B params, Q8_0 ~${plan.draft.draftModel.q8_0}; ${plan.draft.draftModel.source})`)
    }
    push(`   Skipped: ${plan.draft.reason}`)
  } else {
    const d = plan.draft
    push(`   Weak card: ${d.weakDevice} ${d.weakCard} (slowest card)`)
    push(`   Draft model: ${d.draftModel.name} (${d.draftModel.paramsB} B parameters, Q8_0 ~${d.draftModel.q8_0}; ${d.draftModel.source})`)
    push(`   Target on ${d.target.devices.join(', ')} (${d.target.cards.join(' + ')}): layer split ${d.target.layers.join('/')} layers, ${fmt(d.target.rate)} tok/s (${d.target.rateSource}), target step ${fmt(d.target.targetMs)} ms.`)
    push(`   Draft time per token on weak card: ${fmt(d.draftMs, 3)} ms = draftGB*1000/(memory_gbps*(cal_r ?? defaults.eff/100)) + (cal_overhead_ms ?? 0), with draftGB = ${fmt(d.draftGB, 3)} GB.`)
    push(`   ASSUMPTION: acceptance a = ${d.acceptance}. ${d.acceptanceNote}.`)
    push(`   ASSUMPTION: ${d.verifyNote}.`)
    push(`   Best g: ${d.g} → E = (1 - a^(g+1))/(1 - a) = ${fmt(d.E, 4)} tokens/step, step = g*draftMs + targetMs = ${fmt(d.stepMs, 2)} ms, speculative rate = ${fmt(d.rate)} tok/s.`)
    if (d.allCardsLayerRate != null) {
      push(`   Versus all-cards layer split ${fmt(d.allCardsLayerRate)} tok/s: ${d.vsLayerPct >= 0 ? '+' : ''}${fmt(d.vsLayerPct, 1)}%.`)
    }
    if (d.candidates.length > 1) {
      push(`   g candidates: ${d.candidates.map(c => `g=${c.g} ${fmt(c.rate)} tok/s`).join(', ')}`)
    }
    push(`   Command:`)
    push(`     ${d.command}`)
  }
  push('')

  // 5
  push('5. One copy per card (replicas)')
  if (!plan.replicas.fitting.length) {
    push(`   Skipped: ${plan.replicas.reason}`)
    for (const c of plan.replicas.cards) {
      push(`   ${c.device} ${c.card}: does not fit a full copy with cpuLayers === 0`)
    }
  } else {
    for (const c of plan.replicas.cards) {
      if (c.fits) push(`   ${c.device} ${c.card}: full copy fits (cpuLayers 0), per-user ${fmt(c.rate)} tok/s (${c.source})`)
      else push(`   ${c.device} ${c.card}: skipped, does not fit a full copy with cpuLayers === 0`)
    }
    push(`   Per-user speed: ${plan.replicas.perUserRates.map(x => fmt(x)).join(', ')} tok/s (unchanged solo rate per card).`)
    push(`   Total throughput: ${fmt(plan.replicas.totalThroughput)} tok/s (sum over cards holding a full copy).`)
    for (const c of plan.replicas.fitting) push(`     ${c.command}`)
  }
  push(`   ${plan.replicas.note}`)
  push('')

  // 6
  push('6. Prompt/write split (info only)')
  const ps = plan.promptSplit
  const aloneText = ps.alone.fit
    ? `${ps.alone.ppRate == null ? 'not available' : fmt(ps.alone.ppRate, 0) + ' tok/s (ppRate)'}`
    : `does not fit alone (${ps.alone.reason})`
  const layerText = ps.layer.fit
    ? `${ps.layer.ppRate == null ? 'not available' : fmt(ps.layer.ppRate, 0) + ' tok/s (ppRate)'}`
    : `not fitted (${ps.layer.reason})`
  push(`   Prompt-reading (ppRate): strongest card ${ps.strongestDevice} ${ps.strongestCard} alone ${aloneText}; all-cards layer split ${layerText}.`)
  push(`   ${ps.note}`)
  push('')

  // 7
  push('7. Self-tune recipe')
  push('   (a) Measure each card alone:')
  for (const cmd of plan.tune.measure) push(`       ${cmd}`)
  push('   (b) Rerun with the measured solo speeds:')
  push(`       ${plan.tune.rerun}`)
  push('   (c) Try the printed -ts and 2-3 neighbours in one run (move one layer for layer split or 5 points for tensor split from the slowest card to the fastest and back; keep the fastest):')
  if (plan.tune.benchLayerCommand) push(`       ${plan.tune.benchLayerCommand}`)
  if (plan.tune.benchTensorCommand) push(`       ${plan.tune.benchTensorCommand}`)
  push('       llama-bench uses `/` inside one split and `,` between splits.')
  push('       Flags can differ by build; check `llama-bench --help`.')
  return lines.join('\n') + '\n'
}

function parseArgs(argv) {
  const opts = {}
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--help' || a === '-h') {
      opts.help = true
      continue
    }
    if (!a.startsWith('--')) throw Error('unexpected argument: ' + a)
    const key = a.slice(2)
    const val = argv[i + 1]
    if (val === undefined || val.startsWith('--')) throw Error('missing value for ' + a)
    i++
    switch (key) {
      case 'cards': opts.cards = val.split(',').map(s => s.trim()).filter(Boolean); break
      case 'model': opts.model = val; break
      case 'quant': opts.quant = Number(val); break
      case 'context': opts.context = Number(val); break
      case 'link': opts.link = val; break
      case 'measured': opts.measured = parseMeasured(val); break
      case 'acceptance': opts.acceptance = Number(val); break
      case 'draft-max': opts.draftMax = Number(val); break
      default: throw Error('unknown option: ' + a)
    }
  }
  return opts
}

const MODEL_CHOICES = Object.keys(tp.models).filter(k => !tp.models[k].passes)
const USAGE = 'Usage: node rig.js --cards 3090,3060 [--model 32] [--quant 0] [--context 4096] ' +
  '[--link pcie3x16] [--measured 3090=31.5,3060=19] [--acceptance 0.65] [--draft-max N]\n' +
  'Models (--model): ' + MODEL_CHOICES.join(', ')

if (require.main === module) {
  try {
    const opts = parseArgs(process.argv.slice(2))
    if (opts.help) {
      console.log(USAGE)
    } else {
      console.log(formatRig(rigPlan(opts)))
    }
  } catch (e) {
    console.error('rig.js: ' + e.message)
    console.error(USAGE)
    process.exitCode = 1
  }
}

module.exports = { rigPlan, formatRig, DRAFT_MODELS, expectedTokens, parseArgs, parseMeasured }
