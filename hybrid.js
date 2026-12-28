'use strict'
// Hybrid policy: causal gate between the exact live rule on the current hybrid
// placement and the frozen statistical learned policy, both evaluated on the
// same liveRig context. Migration costs are charged by liveRig when a plan changes.
const learning = require('./learning.js')
const { liveRig, profiles } = require('./run_live.js')
const learnedWeights = require('./learned_weights.json')

const GATE_FEATURES = [
  'horizon', 'forced', 'stable', 'load0', 'load1', 'load2', 'loadMean', 'loadMax',
  'occ0', 'occ1', 'occ2', 'occTotal', 'loss0', 'loss1', 'loss2', 'lossTotal',
  'lossFracMean', 'vol12', 'vol24', 'meanLoad6', 'lossMean6', 'lossDelta6', 'pressureFlag'
]
const GATE_LOOKAHEAD = 8
const GATE_THRESHOLD = 0
const RIG_SETTINGS = { default: {}, mixed: { cards: ['3090', 'RX6800', 'A770'] } }

// Causal trailing load/pressure features from the current liveRig context only.
function gateFeatures(ctx) {
  const h = ctx.history, len = h.length, n = ctx.caps.length
  const loads = [0, 0, 0], occ = [0, 0, 0], loss = [0, 0, 0]
  let loadMean = 0, loadMax = 0, occTotal = 0, lossTotal = 0, lossFracSum = 0
  for (let i = 0; i < n; i++) {
    const load = ctx.frame[i][0] / 100
    if (i < 3) { loads[i] = load; occ[i] = ctx.frame[i][1] / 8 }
    loadMean += load
    if (load > loadMax) loadMax = load
    occTotal += ctx.frame[i][1]
    const l = Math.max(0, ctx.baseCaps[i] - ctx.caps[i])
    if (i < 3) loss[i] = l / 16
    lossTotal += l
    lossFracSum += l / Math.max(1, ctx.baseCaps[i])
  }
  loadMean = n ? loadMean / n : 0
  lossFracSum = n ? lossFracSum / n : 0

  let vol12 = 0, vol24 = 0
  for (let k = 1; k < len; k++) {
    let ch = false
    for (let i = 0; i < n; i++) {
      if (h[k].frame[i][0] !== h[k - 1].frame[i][0] || h[k].caps[i] !== h[k - 1].caps[i]) {
        ch = true; break
      }
    }
    if (ch) {
      if (k >= len - 12) vol12++
      if (k >= len - 24) vol24++
    }
  }

  const recent = h.slice(Math.max(0, len - 6))
  let meanLoad6 = 0, lossMean6 = 0
  for (const e of recent) {
    for (let i = 0; i < n; i++) {
      meanLoad6 += e.frame[i][0] / 100
      lossMean6 += Math.max(0, ctx.baseCaps[i] - e.caps[i]) / 16
    }
  }
  const rcount = Math.max(1, recent.length * n)
  meanLoad6 /= rcount; lossMean6 /= rcount
  const old = h[Math.max(0, len - 7)]
  let lossAgo6 = 0
  for (let i = 0; i < n; i++) lossAgo6 += Math.max(0, ctx.baseCaps[i] - old.caps[i])

  return [
    Math.min(ctx.horizon, 24) / 24,
    ctx.forced ? 1 : 0,
    Math.min(ctx.stable, 24) / 24,
    loads[0], loads[1], loads[2], loadMean, loadMax,
    occ[0], occ[1], occ[2], occTotal / 24,
    loss[0], loss[1], loss[2], lossTotal / 48,
    lossFracSum, vol12 / 12, vol24 / 24,
    meanLoad6, lossMean6, (lossTotal - lossAgo6) / 48,
    lossTotal > 0 ? 1 : 0
  ]
}

// Exact replica of live_engine.js's built-in 'live' decision rule, evaluated on ctx.
function liveRule(ctx) {
  if (!ctx.forced && !ctx.previous) return null
  const plan = ctx.current.plan
  const current = ctx.speedNow(plan)
  let best = ctx.forced ? -Infinity : 0
  let next = plan
  for (const p of ctx.available) {
    if (p === plan) continue
    const cost = ctx.moveCost(p).seconds
    const rate = ctx.speedNow(p)
    let gain = rate * (ctx.horizon - cost) - current * ctx.horizon
    if (!ctx.forced && ctx.previous) {
      gain = Math.min(gain,
        ctx.speedPrev(p) * (ctx.horizon - cost) - ctx.speedPrev(plan) * ctx.horizon)
    }
    if (gain > best + 1e-8) { best = gain; next = p }
  }
  if (next !== plan) return { plan: next, reason: ctx.forced ? 'VRAM' : 'payback' }
  return null
}

function gateScore(gate, x) {
  let s = gate.bias || 0
  for (let i = 0; i < x.length; i++) s += gate.weights[i] * x[i]
  return s
}

function createHybrid({ gate, learned = null } = {}) {
  const learnedDecide = learned || learning.createPolicy(learnedWeights)
  const stats = { ticks: 0, same: 0, contested: 0, gateUsed: 0, choseLive: 0, choseLearned: 0 }
  function decide(ctx) {
    const liveAct = liveRule(ctx)
    const learnedAct = learnedDecide(ctx) || null
    const livePlan = liveAct ? liveAct.plan : ctx.current.plan
    const learnedPlan = learnedAct ? learnedAct.plan : ctx.current.plan
    stats.ticks++
    if (livePlan === learnedPlan) {
      stats.same++
      if (livePlan === ctx.current.plan) return null
      return { plan: livePlan, reason: (liveAct && liveAct.reason) || (learnedAct && learnedAct.reason) || 'hybrid' }
    }
    stats.contested++
    stats.gateUsed++
    const x = gateFeatures(ctx)
    const learnedWins = gate ? gateScore(gate, x) > (gate.threshold ?? GATE_THRESHOLD) : false
    if (learnedWins) {
      stats.choseLearned++
      return learnedAct
    }
    stats.choseLive++
    return liveAct
  }
  return { decide, stats }
}

// One training pass: paired fixed-live and fixed-learned trajectories on identical
// training traces. Gate samples are contested causal states; targets are the
// subsequent relative token difference (learned - live) / (learned + live).
function trainGate({
  seconds = 90,
  patterns = learning.trainingPatterns(),
  seeds = Array.from({ length: 40 }, (_, i) => i + 1),
  configs = ['default', 'mixed']
} = {}) {
  const learnedDecide = learning.createPolicy(learnedWeights)
  const acc = learning.makeRegression(GATE_FEATURES.length)
  const xs = [], ys = [], rigCards = {}
  let episodes = 0, decidedTicks = 0, contestedTicks = 0

  for (const config of configs) {
    let mode = null, featureLog = null
    const rig = liveRig(profiles, {
      ...RIG_SETTINGS[config],
      learned: (ctx) => {
        if (mode === 'live') {
          const liveAct = liveRule(ctx)
          const learnedAct = learnedDecide(ctx) || null
          const pLive = liveAct ? liveAct.plan : ctx.current.plan
          const pLearned = learnedAct ? learnedAct.plan : ctx.current.plan
          decidedTicks++
          if (pLive !== pLearned) featureLog[ctx.second - 1] = gateFeatures(ctx)
          return liveAct
        }
        return mode === 'learned' ? learnedDecide(ctx) : null
      }
    })
    const n = rig.options.cards.length
    rigCards[config] = rig.options.cards.slice()
    for (const pattern of patterns) {
      for (const seed of seeds) {
        const frames = learning.generateEpisode(pattern, seed, n, learning.trainingFrame, seconds)
        const liveTok = new Float64Array(seconds), learnedTok = new Float64Array(seconds)
        featureLog = new Array(seconds).fill(null)

        mode = 'live'
        const sLive = rig.session()
        for (let t = 0; t < seconds; t++) liveTok[t] = sLive.tick(frames[t]).learned.tokens

        mode = 'learned'
        const sLearn = rig.session()
        for (let t = 0; t < seconds; t++) learnedTok[t] = sLearn.tick(frames[t]).learned.tokens

        for (let t = 0; t + GATE_LOOKAHEAD <= seconds; t++) {
          const feat = featureLog[t]
          if (!feat) continue
          let sumLive = 0, sumLearned = 0
          for (let k = 0; k < GATE_LOOKAHEAD; k++) {
            sumLive += liveTok[t + k]
            sumLearned += learnedTok[t + k]
          }
          const den = sumLive + sumLearned
          const y = den > 0 ? (sumLearned - sumLive) / den : 0
          learning.addSample(acc, feat, y)
          xs.push(feat); ys.push(y)
          contestedTicks++
        }
        episodes++
      }
    }
  }

  const model = learning.fitRegression(acc, 0.01)
  const gate = {
    version: 1,
    features: GATE_FEATURES.slice(),
    weights: model.weights,
    bias: model.bias,
    threshold: GATE_THRESHOLD,
    lookaheadSec: GATE_LOOKAHEAD,
    training: {
      episodes, patterns: patterns.slice(), configs: configs.slice(),
      seeds: seeds.slice(), seconds, decidedTicks, contestedTicks,
      rigs: Object.fromEntries(configs.map(c => [c, { cards: rigCards[c] }]))
    }
  }
  let mae = 0, baselineMae = 0, signOk = 0
  for (let i = 0; i < xs.length; i++) {
    const pred = learning.dotModel(model, xs[i])
    mae += Math.abs(pred - ys[i])
    baselineMae += Math.abs(ys[i])
    if ((pred > GATE_THRESHOLD) === (ys[i] > 0)) signOk++
  }
  const samples = ys.length
  gate.training.metrics = {
    samples,
    mae: samples ? mae / samples : 0,
    baselineMae: samples ? baselineMae / samples : 0,
    signAccuracy: samples ? signOk / samples : 0,
    labelMean: samples ? ys.reduce((a, b) => a + b, 0) / samples : 0
  }
  return { gate, stats: gate.training.metrics }
}

function loadGate(file) {
  const fs = require('node:fs')
  const gate = JSON.parse(fs.readFileSync(file, 'utf8'))
  if (!gate || !Array.isArray(gate.features) || !Array.isArray(gate.weights) ||
      gate.features.length !== gate.weights.length || gate.weights.length !== GATE_FEATURES.length)
    throw Error('Invalid frozen gate model')
  if (gate.features.join(',') !== GATE_FEATURES.join(','))
    throw Error('Gate feature schema mismatch')
  return gate
}

module.exports = {
  GATE_FEATURES, GATE_LOOKAHEAD, GATE_THRESHOLD, RIG_SETTINGS,
  gateFeatures, liveRule, gateScore, createHybrid, trainGate, loadGate
}
