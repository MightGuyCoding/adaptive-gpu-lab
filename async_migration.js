'use strict'
// Asynchronous (double-buffered) GPU layer migration observer for live_engine.js.
// It runs beside the frozen blocking schedule in one session: decisions and copy
// durations are unchanged; only the transfer portion of a safe copy may overlap
// compute at the OLD placement (with configurable compute contention).
const DEFAULT_ASYNC_OPTIONS = {
  overlap: true,
  contention: 0.25, // fraction of compute throughput lost during overlapped transfer
  syncMs: 10        // blocking synchronization tail reserved out of each copy
}
const EPS = 1e-12
const TIME_TOL = 1e-7

function normalizeOptions(options = {}) {
  const o = { ...DEFAULT_ASYNC_OPTIONS, ...options }
  if (typeof o.overlap !== 'boolean') throw Error('overlap must be boolean')
  if (!Number.isFinite(o.contention) || o.contention < 0 || o.contention > 1)
    throw Error('contention must be a finite fraction in [0, 1]')
  if (!Number.isFinite(o.syncMs) || o.syncMs < 0)
    throw Error('syncMs must be a finite nonnegative number')
  return o
}

function layerRanges(layers) {
  const out = []
  let start = 0
  for (const n of layers) {
    out.push([start, start + n])
    start += n
  }
  return out
}

// Per-slot resident layer count for the union of old and incoming contiguous
// layer intervals. A layer staying in the same slot is counted once; partially
// overlapping intervals are counted by their true union, not max(old, new).
function slotUnionLayers(oldLayers, newLayers) {
  if (!Array.isArray(oldLayers) || !Array.isArray(newLayers) ||
      oldLayers.length !== newLayers.length)
    throw Error('layer vectors must have matching slot counts')
  const a = layerRanges(oldLayers), b = layerRanges(newLayers)
  const out = new Array(oldLayers.length)
  for (let i = 0; i < oldLayers.length; i++) {
    const overlap = Math.max(0, Math.min(a[i][1], b[i][1]) - Math.max(a[i][0], b[i][0]))
    out[i] = oldLayers[i] + newLayers[i] - overlap
  }
  return out
}

function unionFits(oldLayers, newLayers, caps) {
  const union = slotUnionLayers(oldLayers, newLayers)
  for (let i = 0; i < union.length; i++) if (union[i] > caps[i]) return false
  return true
}

// Total copy duration stays exactly C. The head setup and tail synchronization
// remain blocking; the middle transfer window is overlapped when safe.
function splitCopy(costSeconds, setupMs, syncMs) {
  const C = Math.max(0, costSeconds)
  const setupSec = Math.min(C, Math.max(0, setupMs / 1000))
  const afterSetup = Math.max(0, C - setupSec)
  const syncSec = Math.min(afterSetup, Math.max(0, syncMs / 1000))
  return {
    setupSec,
    transferSec: Math.max(0, afterSetup - syncSec),
    syncSec,
    totalSec: C
  }
}

function planFits(plan, caps) {
  for (let i = 0; i < caps.length; i++) if (plan.layers[i] > caps[i]) return false
  return true
}

function speedOf(plan, extra) {
  let ms = plan.ms
  for (let i = 0; i < extra.length; i++) ms += plan.layers[i] * extra[i]
  return 1000 / ms
}

function buildTracker(info, opts) {
  const rigOptions = info.options
  const setupMs = rigOptions.setupMs
  let committed = info.initial

  let job = null // {from,to,cost,kind,phase,blockLeft|setupLeft,transferLeft,syncLeft}
  let tickTokens = 0
  let tickOverlap = 0
  let tickFallbackReasons = []

  const stats = {
    ticks: 0, tokens: 0, baselineTokens: 0, overlapTokens: 0,
    movesStarted: 0, movesCommitted: 0, asyncStarted: 0, blockingStarted: 0,
    overlapDisabledMoves: 0, gb: 0, layersMoved: 0, maxPendingSeconds: 0,
    overlapSeconds: 0, freeComputeSeconds: 0, setupSeconds: 0, syncSeconds: 0,
    fallbackBlockingSeconds: 0, checkSeconds: 0, pauseSeconds: 0,
    fallback: { forced: 0, staging: 0, pressure: 0, short: 0 }
  }

  function jobRemaining(j) {
    return j.kind === 'blocking' ? j.blockLeft : j.setupLeft + j.transferLeft + j.syncLeft
  }

  function finishJob() {
    if (!job) return
    committed = job.to
    job = null
    stats.movesCommitted++
  }

  function pressurizeIfNeeded(snap) {
    if (!job || job.kind !== 'async') return null
    const oldFits = planFits(committed, snap.caps)
    const stagingFits = oldFits && unionFits(committed.layers, job.to.layers, snap.caps)
    if (oldFits && stagingFits) return null
    stats.fallback.pressure++
    const rem = jobRemaining(job)
    job.kind = 'blocking'
    job.phase = 'blocking'
    job.blockLeft = rem
    job.setupLeft = job.transferLeft = job.syncLeft = 0
    return 'pressure'
  }

  function startJob(decision, snap) {
    const from = decision.oldPlan, to = decision.nextPlan, cost = decision.cost
    if (!cost) throw Error('Move decision missing copy cost')
    if (job) throw Error('Async job still active at new migration decision')
    if (from !== committed) throw Error('Committed placement diverged from baseline decision')
    stats.movesStarted++
    stats.gb += cost.gb
    stats.layersMoved += cost.layers
    if (cost.seconds > stats.maxPendingSeconds) stats.maxPendingSeconds = cost.seconds
    const C = cost.seconds
    let kind = 'async', fallback = null, parts = null
    if (!opts.overlap) {
      kind = 'blocking'
      stats.overlapDisabledMoves++
    } else if (decision.forced) {
      kind = 'blocking'; fallback = 'forced'; stats.fallback.forced++
    } else if (!unionFits(from.layers, to.layers, snap.caps)) {
      kind = 'blocking'; fallback = 'staging'; stats.fallback.staging++
    } else {
      parts = splitCopy(C, setupMs, opts.syncMs)
      if (parts.transferSec <= EPS) {
        kind = 'blocking'; fallback = 'short'; stats.fallback.short++
      }
    }
    if (kind === 'blocking') {
      stats.blockingStarted++
      job = {
        from, to, cost, kind, phase: 'blocking', blockLeft: C,
        setupLeft: 0, transferLeft: 0, syncLeft: 0, fallback
      }
    } else {
      stats.asyncStarted++
      job = {
        from, to, cost, kind, phase: 'setup',
        blockLeft: 0,
        setupLeft: parts.setupSec, transferLeft: parts.transferSec, syncLeft: parts.syncSec,
        fallback: null
      }
    }
    return fallback
  }

  function advanceJob(dt, snap, allowOverlap) {
    let remaining = dt
    while (remaining > EPS && job) {
      if (job.kind === 'blocking') {
        const step = Math.min(remaining, job.blockLeft)
        job.blockLeft -= step
        remaining -= step
        stats.fallbackBlockingSeconds += step
        if (job.blockLeft <= EPS) finishJob()
        continue
      }
      if (job.setupLeft > EPS) {
        job.phase = 'setup'
        const step = Math.min(remaining, job.setupLeft)
        job.setupLeft -= step
        remaining -= step
        stats.setupSeconds += step
        if (job.setupLeft <= EPS) {
          job.setupLeft = 0
          job.phase = job.transferLeft > EPS ? 'transfer' : (job.syncLeft > EPS ? 'sync' : 'done')
        }
        continue
      }
      if (job.transferLeft > EPS) {
        job.phase = 'transfer'
        const step = Math.min(remaining, job.transferLeft)
        job.transferLeft -= step
        remaining -= step
        if (allowOverlap) {
          if (!planFits(committed, snap.caps))
            throw Error('Async overlap compute attempted on infeasible placement')
          const tok = step * speedOf(committed, snap.extra) * (1 - opts.contention)
          tickTokens += tok
          stats.overlapTokens += tok
          stats.overlapSeconds += step
          tickOverlap += step
        } else {
          // Transfer wall time still passes, but no compute is allowed on a
          // paused or memory-infeasible tick.
          stats.fallbackBlockingSeconds += step
        }
        if (job.transferLeft <= EPS) {
          job.transferLeft = 0
          job.phase = job.syncLeft > EPS ? 'sync' : 'done'
        }
        continue
      }
      if (job.syncLeft > EPS) {
        job.phase = 'sync'
        const step = Math.min(remaining, job.syncLeft)
        job.syncLeft -= step
        remaining -= step
        stats.syncSeconds += step
        if (job.syncLeft <= EPS) {
          job.syncLeft = 0
          job.phase = 'done'
        }
        continue
      }
      if (jobRemaining(job) <= EPS) finishJob()
    }
    if (job && jobRemaining(job) <= EPS) finishJob()
    return remaining
  }

  function computeFree(plan, dt, snap) {
    if (dt <= EPS) return
    if (!planFits(plan, snap.caps))
      throw Error('Async free compute attempted on infeasible placement')
    tickTokens += dt * speedOf(plan, snap.extra)
    stats.freeComputeSeconds += dt
  }

  function tick(snap) {
    stats.ticks++
    stats.baselineTokens += snap.tokens
    tickTokens = 0
    tickOverlap = 0
    tickFallbackReasons = []

    // Memory-pressure event mid-copy (frame changed since copy started).
    const pressureReason = pressurizeIfNeeded(snap)
    if (pressureReason) tickFallbackReasons.push(pressureReason)

    const pStart = snap.pendingAtStart
    const decision = snap.decision

    if (decision) {
      // Decision ticks only occur when pStart < 1 and a feasible plan exists.
      const drainDur = Math.min(1, pStart)
      if (drainDur > 0) {
        if (!job) throw Error('Timeline mismatch: baseline pending copy has no async job')
        const left = advanceJob(drainDur, snap, !snap.paused)
        if (left > TIME_TOL || (job && jobRemaining(job) > TIME_TOL))
          throw Error('Timeline mismatch while draining copy before decision')
        if (job) finishJob()
      } else if (job) {
        if (jobRemaining(job) <= TIME_TOL) finishJob()
        else throw Error('Timeline mismatch: pending async job before decision')
      }
      stats.checkSeconds += decision.check
      if (decision.moved) {
        const fb = startJob(decision, snap)
        if (fb) tickFallbackReasons.push(fb)
      }
      let rem = 1 - decision.offset
      if (rem < 0 && rem > -TIME_TOL) rem = 0
      if (rem < -TIME_TOL) throw Error('Decision offset exceeds tick')
      if (rem > 0) {
        if (job) {
          const after = advanceJob(rem, snap, true)
          if (after > EPS) computeFree(committed, after, snap)
        } else {
          computeFree(committed, rem, snap)
        }
      }
    } else if (snap.paused) {
      // Pause after any in-flight copy reaches completion.
      if (pStart >= 1 - TIME_TOL) throw Error('Paused tick has full-tick pending copy')
      if (pStart > 0) {
        if (!job) throw Error('Timeline mismatch: paused pending copy has no async job')
        const left = advanceJob(pStart, snap, false)
        if (left > TIME_TOL || (job && jobRemaining(job) > TIME_TOL))
          throw Error('Timeline mismatch while draining copy into pause')
        if (job) finishJob()
      } else if (job) {
        if (jobRemaining(job) <= TIME_TOL) finishJob()
        else throw Error('Timeline mismatch: pending job while paused')
      }
      stats.pauseSeconds += snap.wait
    } else {
      // Baseline spent the whole tick blocking on copy ('copying').
      if (job) {
        const left = advanceJob(1, snap, true)
        if (left > TIME_TOL) throw Error('Timeline mismatch: async job finished inside a copying tick')
      } else {
        throw Error('Timeline mismatch: baseline copying tick has no async job')
      }
    }

    stats.tokens += tickTokens
    return {
      tokens: tickTokens,
      overlap: tickOverlap,
      fallback: tickFallbackReasons,
      committed: committed.layers.slice(),
      pending: job ? {
        target: job.to.layers.slice(),
        kind: job.kind,
        phase: job.phase,
        remaining: jobRemaining(job)
      } : null
    }
  }

  function summary() {
    const pending = job ? {
      target: job.to.layers.slice(),
      kind: job.kind,
      phase: job.phase,
      remaining: jobRemaining(job)
    } : null
    return {
      ticks: stats.ticks,
      tokens: stats.tokens,
      rate: stats.ticks ? stats.tokens / stats.ticks : 0,
      baselineTokens: stats.baselineTokens,
      baselineRate: stats.ticks ? stats.baselineTokens / stats.ticks : 0,
      overlapTokens: stats.overlapTokens,
      committed: committed.layers.slice(),
      pendingSeconds: job ? jobRemaining(job) : 0,
      pending,
      movesStarted: stats.movesStarted,
      movesCommitted: stats.movesCommitted,
      pendingMoves: stats.movesStarted - stats.movesCommitted,
      asyncMoves: stats.asyncStarted,
      blockingMoves: stats.blockingStarted,
      overlapDisabledMoves: stats.overlapDisabledMoves,
      gb: stats.gb,
      layersMoved: stats.layersMoved,
      overlapSeconds: stats.overlapSeconds,
      freeComputeSeconds: stats.freeComputeSeconds,
      setupSeconds: stats.setupSeconds,
      syncSeconds: stats.syncSeconds,
      fallbackBlockingSeconds: stats.fallbackBlockingSeconds,
      blockingSeconds: stats.setupSeconds + stats.syncSeconds + stats.fallbackBlockingSeconds,
      checkSeconds: stats.checkSeconds,
      pauseSeconds: stats.pauseSeconds,
      fallbacks: { ...stats.fallback },
      maxPendingSeconds: stats.maxPendingSeconds
    }
  }

  return { tick, summary }
}

function createAsyncTracker(info, options = {}) {
  return buildTracker(info, normalizeOptions(options))
}

function createAsyncHook(options = {}) {
  const opts = normalizeOptions(options)
  return (info) => buildTracker(info, opts)
}

function createAsyncHookGroup(namedOptions) {
  const entries = Object.entries(namedOptions).map(([name, o]) => [name, normalizeOptions(o)])
  return (info) => {
    const trackers = Object.fromEntries(entries.map(([name, o]) => [name, buildTracker(info, o)]))
    return {
      tick(snap) {
        const out = {}
        for (const [name, tr] of Object.entries(trackers)) out[name] = tr.tick(snap)
        return out
      },
      summary() {
        const out = {}
        for (const [name, tr] of Object.entries(trackers)) out[name] = tr.summary()
        return out
      }
    }
  }
}

module.exports = {
  DEFAULT_ASYNC_OPTIONS, normalizeOptions, slotUnionLayers, unionFits, splitCopy,
  createAsyncTracker, createAsyncHook, createAsyncHookGroup
}
