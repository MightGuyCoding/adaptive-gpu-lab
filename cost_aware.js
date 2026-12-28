'use strict'
// Cost-aware causal controller wrapped around the frozen hybrid policy.
// It never suppresses mandatory (forced) moves. Voluntary moves are accepted
// only when the async cost model (setup, link transfer, contended old compute,
// sync, transfer bytes, churn risk) predicts a positive token advantage.
// Prefetch is pressure-forecast driven and gated by union memory safety plus
// an online false-alarm calibration from realized prediction outcomes.
const fs = require('node:fs')
const path = require('node:path')
const learning = require('./learning.js')
const telemetry = require('./telemetry.js')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const frozenWeights = require('./telemetry_weights.json')
const costWeights = require('./cost_weights.json')

const EPS = 1e-12
const DEFAULT_WEIGHTS_PATH = path.join(__dirname, 'telemetry_weights.json')

const DEFAULT_ABLATION = Object.freeze({
  forcedOverride: true, voluntaryVeto: true, prefetch: true
})

function normalizeOptions(weights = costWeights, overrides = {}) {
  const o = {
    enabled: true,
    ablation: { ...DEFAULT_ABLATION, ...(overrides.ablation || {}) },
    costModel: { ...weights.costModel, ...(overrides.costModel || {}) },
    prefetch: { ...weights.prefetch, ...(overrides.prefetch || {}) },
    voluntary: { ...weights.voluntary, ...(overrides.voluntary || {}) },
    forced: { ...weights.forced, ...(overrides.forced || {}) }
  }
  if (overrides.enabled !== undefined) o.enabled = overrides.enabled
  if (typeof o.enabled !== 'boolean') throw Error('enabled must be boolean')
  for (const key of Object.keys(DEFAULT_ABLATION))
    if (typeof o.ablation[key] !== 'boolean') throw Error(`ablation.${key} must be boolean`)
  for (const group of ['costModel', 'prefetch', 'voluntary', 'forced'])
    for (const [k, v] of Object.entries(o[group]))
      if (typeof v !== 'number' || !Number.isFinite(v) || v < 0)
        throw Error(`Invalid cost option ${group}.${k}`)
  if (o.costModel.contention > 1) throw Error('contention must be <= 1')
  return o
}

function planKey(plan) { return plan.layers.join('/') }
function planFitsCaps(plan, caps) {
  for (let i = 0; i < caps.length; i++) if (plan.layers[i] > caps[i]) return false
  return true
}
function unionSafe(plan, target, caps) {
  if (!planFitsCaps(plan, caps)) return false
  return asyncMigration.unionFits(plan.layers, target.layers, caps)
}
function splitMove(costSec, cm) {
  const C = Math.max(0, costSec)
  const setupSec = Math.min(C, Math.max(0, cm.setupMs / 1000))
  const afterSetup = Math.max(0, C - setupSec)
  const syncSec = Math.min(afterSetup, Math.max(0, cm.syncMs / 1000))
  return { setupSec, transferSec: Math.max(0, afterSetup - syncSec), syncSec, totalSec: C }
}
function moveTokens(sCur, sTarget, costSec, H, opts, blocking = false) {
  const C = Math.max(0, costSec)
  if (H <= 0) return 0
  if (blocking) return Math.max(0, H - C) * sTarget
  const p = splitMove(C, opts.costModel)
  const h = Math.min(H, C)
  let tokens = 0
  if (h > p.setupSec) {
    const tx = Math.min(p.transferSec, h - p.setupSec)
    tokens += tx * sCur * (1 - opts.costModel.contention)
    const rem = h - p.setupSec - tx
    if (rem > p.syncSec) tokens += (rem - p.syncSec) * sTarget
  }
  if (H > C) tokens += (H - C) * sTarget
  return tokens
}
// Tokens lost during the copy window compared with computing at sCur.
function copyLossTokens(sCur, costSec, opts, blocking = false) {
  const C = Math.max(0, costSec)
  if (blocking) return C * sCur
  const p = splitMove(C, opts.costModel)
  return (p.setupSec + p.syncSec + p.transferSec * opts.costModel.contention) * sCur
}

function validatePressureModel(weights) {
  if (!weights || !weights.pressure || !Array.isArray(weights.pressure.weights))
    throw Error('Frozen pressure model missing')
  if (!Array.isArray(weights.pressure.features) ||
      weights.pressure.features.length !== weights.pressure.weights.length)
    throw Error('Invalid frozen pressure model')
  if (weights.pressure.features.join(',') !== learning.PRESSURE_FEATURES.join(','))
    throw Error('Pressure feature schema mismatch')
}

function createCostAware({
  gate,
  weights = frozenWeights,
  options = {},
  costModel = costWeights,
  pressureModel = null
} = {}) {
  validatePressureModel(weights)
  const opts = normalizeOptions(costModel, options)
  const pmodel = pressureModel || weights.pressure
  validatePressureModel({ pressure: pmodel })
  const hybridPolicy = hybrid.createHybrid({ gate })

  const stats = {
    ticks: 0, enabled: opts.enabled,
    hybridVoluntaryAccepted: 0, hybridVoluntaryVetoed: 0,
    forcedTicks: 0, forcedTargetChanged: 0,
    prefetchAttempts: 0, prefetchLayers: 0, prefetchGb: 0,
    forecastRiskTicks: 0, riskTicks: 0,
    predictionOutcomes: 0, falseAlarms: 0,
    skipped: {
      disabled: 0, forced: 0, hybridActed: 0, noPredictedRisk: 0,
      weakRisk: 0, falseAlarmGuard: 0, cooldown: 0, noMoveGap: 0,
      noSafeCandidate: 0, slowSplit: 0, unprofitable: 0
    },
    unionViolations: 0
  }
  const attempts = []
  const moves = []          // recent returned moves {second, fromKey, toKey}
  const pendingPreds = []   // causal predictions awaiting realized outcomes
  const recentOutcomes = [] // booleans: true = false alarm
  let lastPrefetchSecond = -Infinity
  let lastMoveSecond = -Infinity
  let lastSeenPlanKey = null

  function churnInfo(targetKey, second, windowSec) {
    let reversals = 0, recent = 0
    for (const m of moves) {
      const dt = second - m.second
      if (dt < 0) continue
      if (dt <= windowSec) {
        recent++
        if (m.fromKey === targetKey || m.toKey === targetKey) reversals++
      }
    }
    return { recent, reversals }
  }
  function recordMove(ctx, fromKey, toKey, reason) {
    if (fromKey === toKey) return
    lastMoveSecond = ctx.second
    moves.push({ second: ctx.second, fromKey, toKey, reason })
    if (moves.length > 64) moves.shift()
  }

  function falseAlarmRate() {
    if (!recentOutcomes.length) return 0
    let n = 0
    for (const x of recentOutcomes) if (x) n++
    return n / recentOutcomes.length
  }
  function recordPrediction(ctx, forecast) {
    if (!forecast) return
    pendingPreds.push({ second: ctx.second, pred: forecast.pred.slice() })
    if (pendingPreds.length > 64) pendingPreds.shift()
  }
  // Score stored predictions only against caps already observed in ctx.history.
  function updatePredictionOutcomes(ctx, H, pf) {
    if (!pendingPreds.length) return
    while (pendingPreds.length) {
      const rec = pendingPreds[0]
      if (ctx.second - rec.second < H) break
      pendingPreds.shift()
      const actual = new Array(ctx.baseCaps.length).fill(0)
      let seen = 0
      for (const e of ctx.history) {
        if (e.second > rec.second && e.second <= rec.second + H) {
          seen++
          for (let i = 0; i < actual.length; i++) {
            const l = ctx.baseCaps[i] - e.caps[i]
            if (l > actual[i]) actual[i] = l
          }
        }
      }
      if (!seen) continue
      for (let i = 0; i < actual.length; i++) {
        if (rec.pred[i] >= pf.falseAlarmMinPred) {
          const fa = actual[i] < Math.max(pf.falseAlarmMinPred * 0.5,
            rec.pred[i] * pf.falseAlarmActualRatio)
          recentOutcomes.push(fa)
          if (recentOutcomes.length > pf.falseAlarmWindow) recentOutcomes.shift()
          stats.predictionOutcomes++
          if (fa) stats.falseAlarms++
        }
      }
    }
  }

  function forecastOf(ctx) {
    return telemetry.forecastFromHistory(ctx.history, ctx.baseCaps, pmodel)
  }

  function chooseForced(ctx, forecast, baseAct) {
    const cur = ctx.current.plan
    const H = Math.max(1, ctx.horizon)
    const f = opts.forced
    let best = null, bestScore = -Infinity
    for (const p of ctx.available) {
      if (p === cur) continue
      const cost = ctx.moveCost(p)
      const C = cost.seconds
      const sNow = ctx.speedNow(p)
      const sPrev = ctx.previous ? ctx.speedPrev(p) : sNow
      const sEff = (1 - f.prevSpeedWeight) * sNow + f.prevSpeedWeight * Math.min(sNow, sPrev)
      let score = sEff * Math.max(0, H - C)
      if (forecast) {
        let over = 0, minHead = Infinity
        for (let i = 0; i < cur.layers.length; i++) {
          const head = forecast.projCaps[i] - p.layers[i]
          if (head < 0) over -= head
          if (head < minHead) minHead = head
        }
        if (over > 0) score -= over * f.riskWeight * Math.min(H, f.riskHorizonSec) * sEff
        if (minHead <= 0) score -= f.edgePenalty * sEff
      }
      const ch = churnInfo(planKey(p), ctx.second, f.churnWindowSec)
      score -= ch.reversals * f.churnReversalPenalty * sEff * Math.max(C, 0.25)
      if (score > bestScore) { bestScore = score; best = { p, score } }
    }
    if (best) return best.p
    if (baseAct && ctx.available.includes(baseAct.plan) && baseAct.plan !== cur) return baseAct.plan
    for (const p of ctx.available) if (p !== cur) return p
    return null
  }

  function voluntaryAdvantage(ctx, target, forecast) {
    const cur = ctx.current.plan
    const H = ctx.horizon
    const cost = ctx.moveCost(target)
    const C = cost.seconds
    const sCur = ctx.current.speed
    const sNow = ctx.speedNow(target)
    const blockingNow = !unionSafe(cur, target, ctx.caps)
    const tokNow = moveTokens(sCur, sNow, C, H, opts, blockingNow)
    const netNow = tokNow - H * sCur
    let net = netNow
    if (ctx.previous) {
      const sCurPrev = ctx.current.speedPrev ?? sCur
      const sPrev = ctx.speedPrev(target)
      const tokPrev = moveTokens(sCurPrev, sPrev, C, H, opts, blockingNow)
      net = Math.min(net, tokPrev - H * sCurPrev)
    }
    const v = opts.voluntary
    const ch = churnInfo(planKey(target), ctx.second, v.churnWindowSec)
    const churnPen = (ch.reversals * v.churnReversalPenalty + ch.recent * v.churnRecentPenalty) * sCur * C
    const bytePen = v.gbPenaltySecPerGb * cost.gb * sCur
    const margin = v.minAdvantageSec * sCur + churnPen + bytePen
    return { profitable: net > margin, net, margin, cost }
  }

  function tryPrefetch(ctx, forecast) {
    const pf = opts.prefetch
    const plan = ctx.current.plan
    const H = ctx.horizon
    let predictedRisk = 0, strong = 0
    for (let i = 0; i < plan.layers.length; i++) {
      const over = plan.layers[i] - forecast.projCaps[i]
      if (over > 0) {
        predictedRisk += over
        const headroom = Math.max(0, ctx.caps[i] - plan.layers[i])
        const extraPred = forecast.pred[i] - forecast.loss[i] - headroom
        if (forecast.pred[i] >= pf.minPredLossLayers &&
            extraPred >= pf.minAdditionalLossLayers) strong += over
      }
    }
    if (predictedRisk > 0) stats.forecastRiskTicks++
    if (predictedRisk <= 0) { stats.skipped.noPredictedRisk++; return null }
    if (strong <= 0) { stats.skipped.weakRisk++; return null }
    const faRate = falseAlarmRate()
    const reliability = Math.max(0.1, 1 - pf.falseAlarmPenalty * faRate)
    const riskProb = Math.min(0.95,
      (pf.riskBase + pf.riskSlope * Math.min(2, predictedRisk)) * reliability)
    if (riskProb < pf.minRiskProb) { stats.skipped.falseAlarmGuard++; return null }
    if (ctx.second - lastPrefetchSecond < pf.cooldownSec) {
      stats.skipped.cooldown++; return null
    }
    if (ctx.second - lastMoveSecond < pf.minMoveGapSec) {
      stats.skipped.noMoveGap++; return null
    }
    stats.riskTicks++

    const curRate = ctx.current.speed
    const curPrevRate = ctx.current.speedPrev ?? curRate
    let best = null, bestScore = -Infinity
    let sawSafe = false, sawFast = false
    for (const p of ctx.available) {
      if (p === plan) continue
      if (!unionSafe(plan, p, ctx.caps)) continue
      if (!planFitsCaps(p, forecast.projCaps)) continue
      sawSafe = true
      const sNow = ctx.speedNow(p)
      const sPrev = ctx.previous ? ctx.speedPrev(p) : sNow
      if (sNow < curRate * pf.minSpeedRatio ||
          sPrev < curPrevRate * pf.minSpeedRatioPrev) continue
      sawFast = true
      const cost = ctx.moveCost(p)
      const C = cost.seconds
      const blocking = splitMove(C, opts.costModel).transferSec <= EPS
      const netNow = moveTokens(curRate, sNow, C, H, opts, blocking) - H * curRate
      let net = netNow, forcedLoss = C * curRate
      if (ctx.previous) {
        const netPrev = moveTokens(curPrevRate, sPrev, C, H, opts, blocking) - H * curPrevRate
        net = Math.min(net, netPrev)
        forcedLoss = Math.min(forcedLoss, C * curPrevRate)
      }
      // Expected advantage over waiting: proactive net plus risk-weighted saved
      // blocking forced copy (forced moves cannot overlap, so full C is lost).
      const adv = net + riskProb * forcedLoss
      const ch = churnInfo(planKey(p), ctx.second, pf.churnWindowSec)
      const churnPen = (ch.reversals * pf.churnReversalPenalty +
        ch.recent * pf.churnRecentPenalty) * curRate * Math.max(C, 0.25)
      const bytePen = pf.gbPenaltySecPerGb * cost.gb * curRate
      const margin = pf.minAdvantageSec * curRate + churnPen + bytePen
      if (adv <= margin) continue
      const score = adv - margin
      if (score > bestScore) {
        bestScore = score
        best = { p, cost, adv, margin, net, sNow, sPrev, riskProb, C, blocking }
      }
    }
    if (!best) {
      if (!sawSafe) stats.skipped.noSafeCandidate++
      else if (!sawFast) stats.skipped.slowSplit++
      else stats.skipped.unprofitable++
      return null
    }
    if (!unionSafe(plan, best.p, ctx.caps)) {
      stats.unionViolations++
      stats.skipped.noSafeCandidate++
      return null
    }
    stats.prefetchAttempts++
    stats.prefetchLayers += best.cost.layers
    stats.prefetchGb += best.cost.gb
    lastPrefetchSecond = ctx.second
    attempts.push({
      second: ctx.second,
      from: plan.layers.slice(),
      to: best.p.layers.slice(),
      caps: ctx.caps.slice(),
      projCaps: forecast.projCaps.slice(),
      unionSafe: true,
      predictedRisk,
      riskProb: best.riskProb,
      falseAlarmRate: faRate,
      costSec: best.C,
      gb: best.cost.gb,
      layers: best.cost.layers,
      advantage: best.adv,
      margin: best.margin
    })
    return { plan: best.p, reason: 'prefetch' }
  }

  function decide(ctx, mem) {
    stats.ticks++
    const baseAct = hybridPolicy.decide(ctx, mem) || null
    if (!opts.enabled) {
      stats.skipped.disabled++
      return baseAct
    }
    const plan = ctx.current.plan
    const key = planKey(plan)
    if (lastSeenPlanKey !== null && lastSeenPlanKey !== key) lastMoveSecond = ctx.second - 1
    lastSeenPlanKey = key

    const H = telemetry.PRESSURE_H
    updatePredictionOutcomes(ctx, H, opts.prefetch)
    const forecast = forecastOf(ctx)
    recordPrediction(ctx, forecast)

    if (ctx.forced) {
      stats.forcedTicks++
      // Ablation toggle: off returns the frozen hybrid action unchanged, while
      // still recording the actual move for churn/veto history.
      if (!opts.ablation.forcedOverride) {
        if (baseAct && baseAct.plan) recordMove(ctx, key, planKey(baseAct.plan), 'forced')
        return baseAct
      }
      const chosen = chooseForced(ctx, forecast, baseAct)
      if (!chosen) return baseAct // engine guarantees availability; keep parity fallback
      if (baseAct && chosen !== baseAct.plan) stats.forcedTargetChanged++
      recordMove(ctx, key, planKey(chosen), 'forced')
      return { plan: chosen, reason: 'VRAM' }
    }

    if (baseAct) {
      // Ablation toggle: veto off accepts every voluntary hybrid action.
      if (!opts.ablation.voluntaryVeto) {
        stats.hybridVoluntaryAccepted++
        stats.skipped.hybridActed++
        recordMove(ctx, key, planKey(baseAct.plan), baseAct.reason || 'hybrid')
        return baseAct
      }
      const adv = voluntaryAdvantage(ctx, baseAct.plan, forecast)
      if (adv.profitable) {
        stats.hybridVoluntaryAccepted++
        stats.skipped.hybridActed++
        recordMove(ctx, key, planKey(baseAct.plan), baseAct.reason || 'hybrid')
        return baseAct
      }
      stats.hybridVoluntaryVetoed++
    }
    // Ablation toggle: prefetch off leaves pure frozen hybrid behaviour.
    const pref = opts.ablation.prefetch ? tryPrefetch(ctx, forecast) : null
    if (pref) {
      recordMove(ctx, key, planKey(pref.plan), 'prefetch')
      return pref
    }
    return null
  }

  function summary() {
    return {
      ...stats,
      skipped: { ...stats.skipped },
      falseAlarmRate: falseAlarmRate(),
      hybrid: { ...hybridPolicy.stats },
      options: opts
    }
  }
  return { decide, stats, attempts, moves, summary, options: opts }
}

module.exports = {
  DEFAULT_WEIGHTS_PATH, DEFAULT_ABLATION,
  normalizeOptions, planKey, planFitsCaps, unionSafe, splitMove,
  moveTokens, copyLossTokens, validatePressureModel, createCostAware
}
