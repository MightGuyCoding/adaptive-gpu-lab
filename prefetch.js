'use strict'
// Causal proactive prefetch wrapper around the frozen hybrid policy.
// It forecasts VRAM pressure from the current/past observations only (frozen
// pressure model in learned_weights.json), and before pressure arrives moves
// the placement asynchronously to a plan that is safe for the per-slot memory
// union and predicted to remain feasible. The actual copy setup/link/sync and
// contended old-placement compute are charged by the normal engine + existing
// async_migration hook because the wrapper only returns a normal non-forced plan.
const learning = require('./learning.js')
const learnedWeights = require('./learned_weights.json')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')

const DEFAULT_PREFETCH_OPTIONS = Object.freeze({
  enabled: true,
  cooldownSec: 6,
  minPredLossLayers: 2.0,       // absolute predicted loss confidence threshold
  minAdditionalLossLayers: 1.0, // predicted excess over current loss + headroom
  minSpeedRatio: 0.92,          // target must not be a slow split under current load
  horizonSec: 12,               // payback horizon used for the false-positive guard
  allowLossFrac: 0.1,           // small estimated copy-cost loss allowed if pressure is real
  contention: 0.25,             // mirrors async_migration defaults for benefit estimate only
  setupMs: 40,
  syncMs: 10
})

function normalizePrefetchOptions(options = {}) {
  const o = { ...DEFAULT_PREFETCH_OPTIONS, ...options }
  if (typeof o.enabled !== 'boolean') throw Error('enabled must be boolean')
  for (const k of ['cooldownSec', 'minPredLossLayers', 'minAdditionalLossLayers',
    'minSpeedRatio', 'horizonSec', 'allowLossFrac', 'contention', 'setupMs', 'syncMs'])
    if (!Number.isFinite(o[k]) || o[k] < 0) throw Error('Invalid prefetch option ' + k)
  return o
}

function planKey(plan) {
  return plan.layers.join('/')
}

function planFitsCaps(plan, caps) {
  for (let i = 0; i < caps.length; i++) if (plan.layers[i] > caps[i]) return false
  return true
}

// Per-slot union safety for starting an asynchronous copy at this tick.
function unionSafeForPrefetch(currentPlan, targetPlan, caps) {
  for (let i = 0; i < caps.length; i++)
    if (currentPlan.layers[i] > caps[i]) return false
  return asyncMigration.unionFits(currentPlan.layers, targetPlan.layers, caps)
}

// Estimated tokens produced during a prefetch move over `horizon` seconds,
// using the same setup/transfer/sync split and old-placement contention rule
// as async_migration.js (defaults). Used only as a causal guard against slow
// splits / false positives, never as a cost substitute: the engine charges the
// real copy through the existing async hook.
function estimatedMoveTokens(sCur, sTarget, costSec, horizon, opts) {
  const C = Math.max(0, costSec)
  if (horizon <= 0) return 0
  const setup = Math.min(C, Math.max(0, opts.setupMs / 1000))
  const afterSetup = Math.max(0, C - setup)
  const sync = Math.min(afterSetup, Math.max(0, opts.syncMs / 1000))
  const transfer = Math.max(0, afterSetup - sync)
  const h = Math.min(horizon, C)
  let tokens = 0
  if (h > setup) {
    const tx = Math.min(transfer, h - setup)
    tokens += tx * sCur * (1 - opts.contention)
    const rem = h - setup - tx
    if (rem > sync) tokens += (rem - sync) * sTarget
  }
  if (horizon > C) tokens += (horizon - C) * sTarget
  return tokens
}

function createPrefetch({ gate, options = {}, weights = learnedWeights } = {}) {
  const opts = normalizePrefetchOptions(options)
  const hybridPolicy = hybrid.createHybrid({ gate })
  if (!weights || !weights.pressure || !Array.isArray(weights.pressure.weights))
    throw Error('Frozen pressure model missing')
  if (!Array.isArray(weights.pressure.features) ||
      weights.pressure.features.length !== weights.pressure.weights.length)
    throw Error('Invalid frozen pressure model')
  if (weights.pressure.features.join(',') !== learning.PRESSURE_FEATURES.join(','))
    throw Error('Pressure feature schema mismatch')

  const stats = {
    ticks: 0, enabled: opts.enabled,
    hybridMoves: 0, prefetchAttempts: 0, prefetchLayers: 0, prefetchGb: 0,
    forecastRiskTicks: 0, riskTicks: 0,
    skipped: {
      disabled: 0, forced: 0, hybridActed: 0, noPredictedRisk: 0,
      cooldown: 0, noSafeCandidate: 0, slowSplit: 0, falsePositiveGuard: 0,
      alreadySafe: 0
    },
    unionViolations: 0
  }
  const attempts = []
  let lastPrefetchSecond = -Infinity
  let lastMoveSecond = -Infinity
  let lastSeenPlanKey = null
  let lastPrefetchTargetKey = null

  function decide(ctx, mem) {
    stats.ticks++
    const baseAct = hybridPolicy.decide(ctx, mem) || null
    if (!opts.enabled) {
      stats.skipped.disabled++
      return baseAct
    }
    const plan = ctx.current.plan
    const key = planKey(plan)
    if (lastSeenPlanKey !== null && lastSeenPlanKey !== key) {
      // A move happened since the previous decision tick (hybrid or prefetch).
      lastMoveSecond = ctx.second - 1
    }
    lastSeenPlanKey = key
    if (baseAct) {
      stats.hybridMoves++
      stats.skipped.hybridActed++
      lastMoveSecond = ctx.second
      return baseAct
    }
    if (ctx.forced) {
      stats.skipped.forced++
      return null
    }
    if (ctx.second - lastMoveSecond < 1) {
      stats.skipped.cooldown++
      return null
    }

    // Causal pressure forecast from current+history only (frozen weights).
    const pressure = learning.pressurePredictFromHistory(
      ctx.history, ctx.baseCaps, weights.pressure)
    const cur = plan.layers
    const projCaps = pressure.projCaps
    let predictedRisk = 0
    let strongRisk = 0
    for (let i = 0; i < cur.length; i++) {
      const overProj = cur[i] - projCaps[i]
      if (overProj > 0) {
        predictedRisk += overProj
        // Confidence guard: the continuous forecast must clear an absolute
        // threshold and predict an incremental loss beyond current loss and the
        // placement's current headroom (not just rounding noise).
        const headroom = Math.max(0, ctx.caps[i] - cur[i])
        const extraPred = pressure.pred[i] - pressure.loss[i] - headroom
        if (pressure.pred[i] >= opts.minPredLossLayers &&
            extraPred >= opts.minAdditionalLossLayers) strongRisk += overProj
      }
    }
    if (predictedRisk > 0) stats.forecastRiskTicks++
    // Current placement already fits the projected caps: no need to prefetch.
    if (predictedRisk <= 0) {
      stats.skipped.noPredictedRisk++
      return null
    }
    if (strongRisk <= 0) {
      stats.skipped.falsePositiveGuard++
      return null
    }
    stats.riskTicks++
    if (ctx.second - lastPrefetchSecond < opts.cooldownSec) {
      stats.skipped.cooldown++
      return null
    }

    const curRate = ctx.current.speed
    const curPrevRate = ctx.current.speedPrev ?? curRate
    const H = opts.horizonSec
    let best = null
    let bestScore = -Infinity
    let sawSafe = false, sawFastEnough = false, sawBenefit = false
    for (const p of ctx.available) {
      if (p === plan) continue
      if (!planFitsCaps(p, projCaps)) continue
      if (!unionSafeForPrefetch(plan, p, ctx.caps)) continue
      sawSafe = true
      const cost = ctx.moveCost(p)
      const sNow = ctx.speedNow(p)
      // Slow split guard: target must not be much slower in the current regime.
      if (sNow < curRate * opts.minSpeedRatio) continue
      sawFastEnough = true
      // False-positive guard: estimated value of prefetching now over H seconds
      // vs holding the current placement if no pressure arrives. We allow the
      // projection to assume the predicted pressure would otherwise force a
      // blocking copy to this target at the start of the window, so the hurdle
      // is simply that the estimated move itself does not lose tokens over H.
      const prefTok = estimatedMoveTokens(curRate, sNow, cost.seconds, H, opts)
      const holdTok = H * curRate
      const net = prefTok - holdTok
      // Also compare against previous regime so a one-frame load dip does not
      // trigger a slow move (the wrapper uses current and past observations).
      const sPrev = ctx.previous ? ctx.speedPrev(p) : sNow
      const holdPrevTok = H * curPrevRate
      const prefPrevTok = estimatedMoveTokens(curPrevRate, sPrev, cost.seconds, H, opts)
      const netPrev = prefPrevTok - holdPrevTok
      const minNet = Math.min(net, netPrev)
      // If the target is faster/equal now, net can still be mildly negative due
      // to copy cost; accept if it is close to break-even under the predicted
      // pressure (move cost is bounded by predicted risk) but reject clearly
      // loss-making slow splits.
      const maxLoss = opts.allowLossFrac * curRate * Math.min(H, cost.seconds + 1)
      if (minNet < -maxLoss) continue
      sawBenefit = true
      const score = sNow * (H - cost.seconds) - curRate * H +
        0.001 * Math.min(sNow, sPrev)
      if (score > bestScore) { bestScore = score; best = { p, cost, sNow, sPrev, net, netPrev } }
    }
    if (!best) {
      if (!sawSafe) stats.skipped.noSafeCandidate++
      else if (!sawFastEnough) stats.skipped.slowSplit++
      else if (!sawBenefit) stats.skipped.falsePositiveGuard++
      else stats.skipped.noSafeCandidate++
      return null
    }
    const targetKey = planKey(best.p)
    if (lastPrefetchTargetKey === targetKey && ctx.second - lastPrefetchSecond < opts.cooldownSec * 2) {
      stats.skipped.cooldown++
      return null
    }
    // Double-check the invariant before issuing the prefetch.
    if (!unionSafeForPrefetch(plan, best.p, ctx.caps)) {
      stats.unionViolations++
      stats.skipped.noSafeCandidate++
      return null
    }
    stats.prefetchAttempts++
    stats.prefetchLayers += best.cost.layers
    stats.prefetchGb += best.cost.gb
    lastPrefetchSecond = ctx.second
    lastMoveSecond = ctx.second
    lastPrefetchTargetKey = targetKey
    const record = {
      second: ctx.second,
      from: plan.layers.slice(),
      to: best.p.layers.slice(),
      caps: ctx.caps.slice(),
      projCaps: projCaps.slice(),
      predictedRisk,
      predLoss: pressure.pred.slice(),
      costSec: best.cost.seconds,
      layers: best.cost.layers,
      gb: best.cost.gb,
      speedRatio: curRate > 0 ? best.sNow / curRate : 1,
      unionSafe: true
    }
    attempts.push(record)
    return { plan: best.p, reason: 'prefetch' }
  }

  function summary() {
    return {
      ...stats,
      skipped: { ...stats.skipped },
      hybrid: { ...hybridPolicy.stats }
    }
  }

  return { decide, stats, attempts, summary, options: opts }
}

module.exports = {
  DEFAULT_PREFETCH_OPTIONS, normalizePrefetchOptions, unionSafeForPrefetch,
  estimatedMoveTokens, createPrefetch
}
