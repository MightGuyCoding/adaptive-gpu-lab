'use strict'
// Fine-grained migration engine wrapped around the frozen hybrid policy.
// Every decision is recomputed from the current causal context only: when the
// hybrid proposes a move that changes more owned layers than the per-decision
// limit, search feasible available placements that lie on an ownership-monotone
// path toward the proposed target (no layer detours, no teleports). A single
// decision may change at most `cap` layer owners, except under mandatory memory
// pressure where the minimum actually feasible transfer is taken and overflow
// is recorded. Copy duration, bytes, setup/sync and contention are always paid
// through the unmodified live engine and async_migration tracker.
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const costAware = require('./cost_aware.js')

const FINE_CAPS = [1, 2, 4, 8, 16]
const DEFAULT_COST_OPTIONS = costAware.normalizeOptions()

function ownerAt(layers, layer) {
  let start = 0
  for (let i = 0; i < layers.length; i++) {
    if (layer < start + layers[i]) return i
    start += layers[i]
  }
  return layers.length - 1
}

function prefixBoundaries(layers) {
  const out = [0]
  let s = 0
  for (const n of layers) { s += n; out.push(s) }
  return out
}

// Classify cand relative to cur and target by owned layer. On-path means every
// layer owned differently in cur and target moves straight to its target slot
// (never to a third slot), no layer moves that already matches target, and at
// least one layer advances. Such a move changes exactly `moved` owners and
// strictly reduces ownership distance to target.
function pathInfo(curLayers, candLayers, targetLayers) {
  const bounds = Array.from(new Set([
    ...prefixBoundaries(curLayers),
    ...prefixBoundaries(candLayers),
    ...prefixBoundaries(targetLayers)
  ])).sort((a, b) => a - b)
  let moved = 0, advanced = 0
  for (let bi = 0; bi + 1 < bounds.length; bi++) {
    const a = bounds[bi], b = bounds[bi + 1]
    if (b <= a) continue
    const len = b - a
    const co = ownerAt(curLayers, a)
    const po = ownerAt(candLayers, a)
    const to = ownerAt(targetLayers, a)
    if (po === co) continue
    if (co === to) return { onPath: false, moved, advanced }
    if (po !== to) return { onPath: false, moved, advanced }
    moved += len
    advanced += len
  }
  return { onPath: moved > 0 && moved === advanced, moved, advanced }
}

function compareKey(a, b) { return a < b ? -1 : a > b ? 1 : 0 }

// List feasible on-path candidates from ctx.current.plan toward target.
// Uses only ctx.available, ctx.moveCost, ctx.speedNow and current caps.
function listPathCandidates(ctx, target) {
  const cur = ctx.current.plan
  const out = []
  for (const p of ctx.available) {
    if (p === cur || p === target) continue
    const info = pathInfo(cur.layers, p.layers, target.layers)
    if (!info.onPath) continue
    const cost = ctx.moveCost(p)
    if (cost.layers !== info.moved || cost.layers <= 0) continue
    out.push({ plan: p, moved: cost.layers, cost, speed: ctx.speedNow(p) })
  }
  return out
}

function addTargetCandidate(ctx, target) {
  const cur = ctx.current.plan
  const cost = ctx.moveCost(target)
  if (target === cur || !(cost.layers > 0)) return null
  return { plan: target, moved: cost.layers, cost, speed: ctx.speedNow(target) }
}

function isBlocking(ctx, fromLayers, toLayers) {
  return !asyncMigration.unionFits(fromLayers, toLayers, ctx.caps)
}

// Pure choice function. Returns null if there is nothing to do (or a fixed-cap
// voluntary decision has no split within its cap). Mandatory pressure always
// returns a feasible destination; if none fits the cap, the minimum actually
// feasible transfer is chosen and overflow is flagged.
function selectFineMove(ctx, act, { cap = Infinity, mode = 'fixed', costOptions = DEFAULT_COST_OPTIONS } = {}) {
  const cur = ctx.current.plan
  const target = act && act.plan ? act.plan : null
  if (target === cur) return null

  if (!target) {
    if (!ctx.forced) return null
    // Defensive fallback: mandatory pressure must always produce a feasible move.
    let best = null
    for (const p of ctx.available) {
      if (p === cur) continue
      const cost = ctx.moveCost(p)
      if (!(cost.layers > 0)) continue
      const speed = ctx.speedNow(p)
      if (!best || cost.layers < best.moved ||
          (cost.layers === best.moved && (speed > best.speed ||
            (speed === best.speed && compareKey(costAware.planKey(p), costAware.planKey(best.plan)) < 0))))
        best = { plan: p, moved: cost.layers, cost, speed }
    }
    if (!best) return null
    const overflow = Number.isFinite(cap) && best.moved > cap
    return {
      plan: best.plan, reason: 'VRAM', moved: best.moved, cost: best.cost,
      split: false, overflow, overflowLayers: overflow ? best.moved - cap : 0
    }
  }

  const targetCost = ctx.moveCost(target)
  const D = targetCost.layers
  if (!(D > 0)) return null

  const unchanged = { plan: target, reason: act.reason || 'hybrid', moved: D, cost: targetCost,
    split: false, overflow: false, overflowLayers: 0 }
  if (mode === 'uncapped') return unchanged
  if (mode === 'fixed' && D <= cap) return unchanged

  const candidates = listPathCandidates(ctx, target)

  if (mode === 'adaptive') {
    // Causal one-decision economics: actual transfer duration/gb come from the
    // engine; setup/sync/contention come from the frozen cost model. Compare
    // predicted tokens over the current causal horizon against holding current.
    const H = Math.max(0, ctx.horizon)
    const sCur = ctx.current.speed
    let best = null
    const all = candidates.concat([addTargetCandidate(ctx, target)].filter(Boolean))
    for (const c of all) {
      const blocking = isBlocking(ctx, cur.layers, c.plan.layers)
      const tok = costAware.moveTokens(sCur, c.speed, c.cost.seconds, H, costOptions, blocking)
      const net = tok - H * sCur
      const key = costAware.planKey(c.plan)
      if (!best || net > best.net + 1e-12 ||
          (Math.abs(net - best.net) <= 1e-12 &&
            (c.moved > best.moved || (c.moved === best.moved &&
              compareKey(key, best.key) < 0)))) {
        best = { ...c, net, key }
      }
    }
    if (!best) return unchanged
    const split = best.plan !== target
    return {
      plan: best.plan, reason: act.reason || 'hybrid', moved: best.moved, cost: best.cost,
      split, overflow: false, overflowLayers: 0, net: best.net
    }
  }

  // Fixed cap: direct move already within cap.
  if (D <= cap) return unchanged

  // Search on-path placements within cap; prefer largest ownership progress,
  // tie-break by current speed, lower copy seconds, lower gb, deterministic key.
  let best = null
  for (const c of candidates) {
    if (c.moved > cap) continue
    const key = costAware.planKey(c.plan)
    if (!best || c.moved > best.moved ||
        (c.moved === best.moved && (c.speed > best.speed + 1e-12 ||
          (Math.abs(c.speed - best.speed) <= 1e-12 &&
            (c.cost.seconds < best.cost.seconds - 1e-12 ||
              (Math.abs(c.cost.seconds - best.cost.seconds) <= 1e-12 &&
                (c.cost.gb < best.cost.gb - 1e-12 ||
                  (Math.abs(c.cost.gb - best.cost.gb) <= 1e-12 && compareKey(key, best.key) < 0)))))))) {
      best = { ...c, key }
    }
  }
  if (best) {
    return {
      plan: best.plan, reason: act.reason || 'hybrid', moved: best.moved, cost: best.cost,
      split: true, overflow: false, overflowLayers: 0
    }
  }

  if (ctx.forced) {
    // Mandatory pressure: never suppress. Choose the smallest actual ownership
    // transfer among feasible placements and record the cap overflow.
    let min = null
    for (const p of ctx.available) {
      if (p === cur) continue
      const cost = ctx.moveCost(p)
      if (!(cost.layers > 0)) continue
      const speed = ctx.speedNow(p)
      const key = costAware.planKey(p)
      if (!min || cost.layers < min.moved ||
          (cost.layers === min.moved && (speed > min.speed + 1e-12 ||
            (Math.abs(speed - min.speed) <= 1e-12 && compareKey(key, min.key) < 0))))
        min = { plan: p, moved: cost.layers, cost, speed, key }
    }
    if (!min) return null
    const overflow = min.moved > cap
    return {
      plan: min.plan, reason: 'VRAM', moved: min.moved, cost: min.cost,
      split: false, overflow, overflowLayers: overflow ? min.moved - cap : 0
    }
  }
  return null
}

function createFinePolicy({ gate, cap = Infinity, mode = 'fixed', learned = null, costOptions = DEFAULT_COST_OPTIONS } = {}) {
  if (mode !== 'fixed' && mode !== 'uncapped' && mode !== 'adaptive')
    throw Error('mode must be fixed, uncapped or adaptive')
  if (mode === 'fixed' && !(Number.isInteger(cap) && cap >= 1))
    throw Error('fixed mode requires a positive integer cap')
  const hybridPolicy = hybrid.createHybrid({ gate, learned })
  const stats = {
    ticks: 0, mode, cap: mode === 'fixed' ? cap : (mode === 'uncapped' ? null : 'adaptive'),
    proposedMoves: 0, proposedLayers: 0, decisionsMoved: 0,
    splitMoves: 0, directMoves: 0, forcedDecisions: 0, forcedOverflows: 0,
    overflow: 0, overflowLayers: 0, noCandidate: 0, capViolations: 0,
    movedLayers: 0, movedGb: 0, maxMovedLayers: 0,
    offPathSplits: 0
  }
  function decide(ctx, mem) {
    stats.ticks++
    const act = hybridPolicy.decide(ctx, mem) || null
    if (ctx.forced) stats.forcedDecisions++
    const cur = ctx.current.plan
    if (act && act.plan && act.plan !== cur) {
      const cost = ctx.moveCost(act.plan)
      stats.proposedMoves++
      stats.proposedLayers += cost.layers
    }
    const sel = selectFineMove(ctx, act, { cap, mode, costOptions })
    if (!sel) {
      if (act || ctx.forced) {
        // Distinguish a voluntary fixed-cap no-split from an ordinary hold.
        if (ctx.forced) {
          // Mandatory pressure with no feasible plan cannot happen in liveRig.
          stats.noCandidate++
        } else if (act && act.plan && act.plan !== cur) stats.noCandidate++
      }
      return null
    }
    stats.decisionsMoved++
    if (sel.split) stats.splitMoves++
    else stats.directMoves++
    if (sel.overflow) {
      stats.overflow++
      stats.overflowLayers += sel.overflowLayers
      if (ctx.forced) stats.forcedOverflows++
    }
    if (Number.isInteger(stats.cap) && sel.moved > stats.cap && !sel.overflow) stats.capViolations++
    if (sel.moved > stats.maxMovedLayers) stats.maxMovedLayers = sel.moved
    stats.movedLayers += sel.moved
    stats.movedGb += sel.cost.gb
    return { plan: sel.plan, reason: sel.reason }
  }
  function summary() {
    return {
      ...stats,
      hybrid: { ...hybridPolicy.stats }
    }
  }
  return { decide, stats, summary }
}

function createCappedFine({ gate, cap, learned = null, costOptions = DEFAULT_COST_OPTIONS } = {}) {
  return createFinePolicy({ gate, cap, mode: 'fixed', learned, costOptions })
}
function createAdaptiveFine({ gate, learned = null, costOptions = DEFAULT_COST_OPTIONS } = {}) {
  return createFinePolicy({ gate, cap: Infinity, mode: 'adaptive', learned, costOptions })
}
function createUncappedFine({ gate, learned = null } = {}) {
  return createFinePolicy({ gate, cap: Infinity, mode: 'uncapped', learned })
}

module.exports = {
  FINE_CAPS, DEFAULT_COST_OPTIONS, ownerAt, pathInfo, listPathCandidates,
  selectFineMove, createFinePolicy, createCappedFine, createAdaptiveFine, createUncappedFine
}
