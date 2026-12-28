'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const { liveRig, profiles } = require('./run_live.js')
const learning = require('./learning.js')
const hybrid = require('./hybrid.js')
const am = require('./async_migration.js')
const gate = hybrid.loadGate('./hybrid_gate.json')
const GIB = learning.GIB

function close(a, b, tol = 1e-6, msg = '') {
  assert.ok(Math.abs(a - b) <= tol, `${msg} expected ${a} ~= ${b} (diff ${a - b})`)
}
function idleFrames(n) {
  return Array.from({ length: n }, () => [[0, 0], [0, 0], [0, 0]])
}
function runCustom(settings, asyncOptions, frames, decideFactory) {
  const decider = decideFactory()
  let rigRef = null
  rigRef = liveRig(profiles, {
    ...settings,
    learned: (ctx, mem) => decider.decide(ctx, mem, rigRef),
    asyncHook: asyncOptions === null ? undefined : am.createAsyncHook(asyncOptions)
  })
  const session = rigRef.session()
  const trace = frames.map(f => session.tick(f))
  return { rig: rigRef, decider, trace, summary: session.summary() }
}
function timeSum(s) {
  return s.overlapSeconds + s.freeComputeSeconds + s.setupSeconds + s.syncSeconds +
    s.fallbackBlockingSeconds + s.checkSeconds + s.pauseSeconds
}
function checkTimeAccounting(summary, seconds) {
  close(timeSum(summary.async), summary.async.ticks, 1e-8, 'async time accounting')
  close(summary.async.ticks, seconds, 1e-9, 'ticks')
}

test('slot union uses actual contiguous layer identity, not max(old, new)', () => {
  const union = am.slotUnionLayers([10, 10, 0], [8, 8, 4])
  assert.deepEqual(union, [10, 12, 4])
  assert.ok(union[1] > Math.max(10, 8), 'partial overlap exceeds max')
  assert.equal(union.reduce((a, b) => a + b, 0), 26)
  const maxVec = [10, 10, 4]
  assert.ok(maxVec.every((v, i) => v <= [10, 10, 4][i]))
  assert.equal(am.unionFits([10, 10, 0], [8, 8, 4], [10, 10, 4]), false)
  assert.equal(am.unionFits([10, 10, 0], [8, 8, 4], [10, 12, 4]), true)
})

test('copy split keeps total duration and reserves setup + sync blocking tails', () => {
  const p = am.splitCopy(1.12865, 40, 10)
  close(p.setupSec, 0.04, 1e-12)
  close(p.syncSec, 0.01, 1e-12)
  close(p.transferSec, 1.07865, 1e-12)
  close(p.setupSec + p.transferSec + p.syncSec, 1.12865, 1e-12)
  const short = am.splitCopy(0.03, 40, 10)
  close(short.setupSec + short.transferSec + short.syncSec, 0.03, 1e-12)
  assert.equal(short.transferSec, 0)
})

test('options validate contention and overlap controls', () => {
  assert.throws(() => am.normalizeOptions({ contention: -0.1 }))
  assert.throws(() => am.normalizeOptions({ contention: 1.1 }))
  assert.throws(() => am.normalizeOptions({ syncMs: -1 }))
  assert.throws(() => am.normalizeOptions({ overlap: 'no' }))
  assert.equal(am.normalizeOptions({}).contention, 0.25)
})

test('multi-second async copy: setup blocks, overlap uses old placement, atomic switch, no double count', () => {
  // link 0.5 GB/s makes a one-layer move take > 1 second.
  const settings = { link: 0.5 }
  const frames = idleFrames(3)
  function factory() {
    let chosen = null, cost = null, oldPlan = null
    return {
      get chosen() { return chosen }, get cost() { return cost }, get oldPlan() { return oldPlan },
      decide(ctx) {
        if (ctx.second !== 1) return null
        oldPlan = ctx.current.plan
        for (const p of ctx.available) {
          if (p === oldPlan) continue
          const c = ctx.moveCost(p)
          if (c.layers < 1) continue
          if (!am.unionFits(oldPlan.layers, p.layers, ctx.caps)) continue
          if (c.seconds <= 1.05) continue
          if (!chosen || c.seconds < cost.seconds) { chosen = p; cost = c }
        }
        return chosen
      }
    }
  }
  const asyncRun = runCustom(settings, { overlap: true, contention: 0.25, syncMs: 10 }, frames, factory)
  const zeroRun = runCustom(settings, { overlap: false }, frames, factory)
  const c0Run = runCustom(settings, { overlap: true, contention: 0, syncMs: 10 }, frames, factory)
  const c75Run = runCustom(settings, { overlap: true, contention: 0.75, syncMs: 10 }, frames, factory)
  const s = asyncRun.summary.async
  const cost = asyncRun.decider.cost
  const oldPlan = asyncRun.decider.oldPlan
  assert.ok(cost && cost.seconds > 1, 'need a multi-second copy')
  const expectedOverlap = cost.seconds - 0.04 - 0.01
  assert.equal(s.asyncMoves, 1)
  assert.equal(s.blockingMoves, 0)
  assert.equal(s.fallbacks.forced + s.fallbacks.staging + s.fallbacks.pressure + s.fallbacks.short, 0)
  close(s.setupSeconds, 0.04)
  close(s.syncSeconds, 0.01)
  close(s.overlapSeconds, expectedOverlap)
  assert.ok(s.overlapSeconds > 1, 'copy overlaps for multiple seconds')
  checkTimeAccounting(asyncRun.summary, 3)

  // At the first tick the job is still pending; committed stays OLD, target is new.
  const t0 = asyncRun.trace[0].async
  assert.ok(t0.pending && t0.pending.remaining > 0)
  assert.deepEqual(t0.committed, oldPlan.layers)
  assert.deepEqual(t0.pending.target, asyncRun.decider.chosen.layers)
  assert.equal(t0.pending.kind, 'async')
  // tick 0: decision check 0.002 + blocking setup 0.04, then overlap until tick end.
  const overlapTick0 = 1 - 0.002 - 0.04
  close(t0.overlap, overlapTick0, 1e-9)
  close(t0.tokens, overlapTick0 * (1000 / oldPlan.ms) * 0.75, 1e-6)
  // Next tick completes transfer + sync tail and switches atomically.
  const t1 = asyncRun.trace[1].async
  assert.equal(t1.pending, null)
  assert.deepEqual(t1.committed, asyncRun.decider.chosen.layers)
  // Total elapsed copy = baseline cost; remaining transfer + sync tail straddle ticks.
  close(s.overlapSeconds, expectedOverlap, 1e-9)
  close(s.tokens, asyncRun.summary.learned.tokens + s.overlapTokens, 1e-6)
  close(s.overlapTokens, expectedOverlap * (1000 / oldPlan.ms) * 0.75, 1e-6)

  // Contention sensitivity and zero-overlap control.
  close(c0Run.summary.async.overlapSeconds, s.overlapSeconds, 1e-9)
  close(c75Run.summary.async.overlapSeconds, s.overlapSeconds, 1e-9)
  close(c0Run.summary.async.tokens,
    c0Run.summary.learned.tokens + expectedOverlap * (1000 / oldPlan.ms), 1e-6)
  close(c75Run.summary.async.tokens,
    c75Run.summary.learned.tokens + expectedOverlap * (1000 / oldPlan.ms) * 0.25, 1e-6)
  assert.ok(c0Run.summary.async.tokens > asyncRun.summary.async.tokens)
  assert.ok(asyncRun.summary.async.tokens > c75Run.summary.async.tokens)
  const z = zeroRun.summary
  assert.equal(z.async.overlapSeconds, 0)
  assert.equal(z.async.overlapTokens, 0)
  assert.equal(z.async.asyncMoves, 0)
  assert.equal(z.async.blockingMoves, 1)
  close(z.async.tokens, z.learned.tokens, 1e-9)
  close(z.async.baselineTokens, z.learned.tokens, 1e-9)
  close(asyncRun.summary.learned.tokens, z.learned.tokens, 1e-9)
})

test('insufficient per-slot staging space falls back to blocking (union <= max would miss it)', () => {
  const frames = idleFrames(2)
  function factory() {
    let chosen = null, cost = null, oldPlan = null
    return {
      get chosen() { return chosen }, get cost() { return cost },
      decide(ctx) {
        if (ctx.second !== 1) return null
        oldPlan = ctx.current.plan
        for (const p of ctx.available) {
          if (p === oldPlan) continue
          const c = ctx.moveCost(p)
          if (c.layers < 1) continue
          const union = am.slotUnionLayers(oldPlan.layers, p.layers)
          const maxVec = oldPlan.layers.map((v, i) => Math.max(v, p.layers[i]))
          const fitsMax = maxVec.every((v, i) => v <= ctx.caps[i])
          const fitsUnion = union.every((v, i) => v <= ctx.caps[i])
          if (fitsMax && !fitsUnion) { chosen = p; cost = c; return p }
        }
        return null
      }
    }
  }
  const run = runCustom({}, { overlap: true, contention: 0.25, syncMs: 10 }, frames, factory)
  assert.ok(run.decider.chosen, 'must find a pair where max fits but union does not')
  const s = run.summary.async
  assert.equal(s.fallbacks.staging, 1)
  assert.equal(s.asyncMoves, 0)
  assert.equal(s.blockingMoves, 1)
  assert.equal(s.overlapSeconds, 0)
  assert.equal(s.overlapTokens, 0)
  close(s.tokens, run.summary.learned.tokens, 1e-9)
  close(s.blockingSeconds, run.decider.cost.seconds, 1e-9, 'fallback uses full blocking copy duration')
  checkTimeAccounting(run.summary, 2)
})

test('forced VRAM move falls back to existing blocking transfer', () => {
  const probe = liveRig(profiles)
  const base0 = profiles['3090'].vram_gb * GIB - probe.w.reserve
  const gb = base0 - 38.5 * probe.w.per // cap[0] = 38, below old plan slot0 = 45
  const frames = [
    [[0, gb], [0, 0], [0, 0]],
    [[0, 0], [0, 0], [0, 0]],
    [[0, 0], [0, 0], [0, 0]]
  ]
  function factory() {
    return {
      decide(ctx) {
        if (ctx.second !== 1) return null
        // A feasible split different from the infeasible current placement.
        return ctx.available.find(p => p.layers.join(',') !== ctx.current.plan.layers.join(',')) || null
      }
    }
  }
  const run = runCustom({}, { overlap: true, contention: 0.25, syncMs: 10 }, frames, factory)
  assert.equal(run.trace[0].learned.reason, 'VRAM')
  const s = run.summary.async
  assert.equal(s.fallbacks.forced, 1)
  assert.equal(s.asyncMoves, 0)
  assert.equal(s.blockingMoves, 1)
  assert.equal(s.overlapSeconds, 0)
  assert.equal(s.overlapTokens, 0)
  close(s.tokens, run.summary.learned.tokens, 1e-9)
  checkTimeAccounting(run.summary, 3)
})

test('memory pressure mid-copy falls back and never computes on an infeasible split', () => {
  const probe = liveRig(profiles)
  // slot 1 is a 3060; cap=19 fits old slot1=19 but union old+incoming=20 fails.
  const base1 = profiles['3060'].vram_gb * GIB - probe.w.reserve
  const gb1 = base1 - 19.5 * probe.w.per
  const frames = [
    [[0, 0], [0, 0], [0, 0]],
    [[0, 0], [0, gb1], [0, 0]],
    [[0, 0], [0, 0], [0, 0]],
    [[0, 0], [0, 0], [0, 0]]
  ]
  function factory() {
    let oldPlan = null, chosen = null
    return {
      decide(ctx) {
        if (ctx.second === 1) {
          oldPlan = ctx.current.plan
          for (const p of ctx.available) {
            if (p === oldPlan) continue
            const c = ctx.moveCost(p)
            if (c.layers !== 1) continue
            if (!am.unionFits(oldPlan.layers, p.layers, ctx.caps)) continue
            // Pick a one-layer shift into slot 1 so pressure can break staging.
            if (p.layers[1] === oldPlan.layers[1] + 1) { chosen = p; return p }
          }
          return null
        }
        if (ctx.forced) return ctx.available.find(p => p.layers.join(',') === oldPlan.layers.join(',')) || null
        return null
      }
    }
  }
  const run = runCustom({ link: 0.5 }, { overlap: true, contention: 0.25, syncMs: 10 }, frames, factory)
  assert.equal(run.trace[0].async.pending && run.trace[0].async.pending.kind, 'async')
  assert.ok(run.trace[0].async.overlap > 0)
  const s = run.summary.async
  assert.equal(s.fallbacks.pressure, 1)
  assert.ok(s.fallbacks.forced >= 1, 'forced move after baseline plan became infeasible')
  assert.ok(s.overlapSeconds < s.maxPendingSeconds - 0.04 - 0.01)
  close(s.tokens, run.summary.learned.tokens + s.overlapTokens, 1e-6)
  // Tick 1 pressure: remaining part of first job blocks; no overlapped compute then.
  assert.ok(run.trace[1].async.overlap < 1e-9)
  checkTimeAccounting(run.summary, 4)
})

test('mixed rig respects doubled cross-vendor link costs and pauses', () => {
  const settings = { cards: ['3090', 'RX6800', 'A770'] }
  const frames = idleFrames(6)
  function factory() {
    let chosen = null, cost = null
    return {
      get chosen() { return chosen }, get cost() { return cost },
      decide(ctx) {
        if (ctx.second !== 1) return null
        const old = ctx.current.plan
        for (const p of ctx.available) {
          if (p === old) continue
          const c = ctx.moveCost(p)
          if (c.layers < 1) continue
          if (!am.unionFits(old.layers, p.layers, ctx.caps)) continue
          if (!chosen || c.seconds < cost.seconds) { chosen = p; cost = c }
        }
        return chosen
      }
    }
  }
  const run = runCustom(settings, { overlap: true, contention: 0.25, syncMs: 10 }, frames, factory)
  assert.ok(run.decider.chosen, 'mixed move available')
  const c = run.decider.cost
  close(c.gb, c.layers * 2 * run.rig.w.per, 1e-9, 'mixed hops=2 traffic')
  close(c.seconds, 0.04 + c.gb / 12, 1e-12)
  const s = run.summary.async
  assert.equal(s.asyncMoves, 1)
  assert.equal(s.pendingSeconds, 0)
  assert.equal(s.fallbacks.forced + s.fallbacks.staging + s.fallbacks.pressure + s.fallbacks.short, 0)
  close(s.overlapSeconds, c.seconds - 0.04 - 0.01, 1e-9)
  close(s.tokens, run.summary.learned.tokens + s.overlapTokens, 1e-6)
  checkTimeAccounting(run.summary, 6)
})

test('pauses are respected: no async compute on a paused tick', () => {
  const frames = [
    [[0, 0], [0, 0], [0, 0]],
    [[0, 30], [0, 30], [0, 30]], // no placement fits: baseline pauses
    [[0, 0], [0, 0], [0, 0]]
  ]
  const factory = () => ({ decide() { return null } })
  const run = runCustom({}, { overlap: true, contention: 0, syncMs: 10 }, frames, factory)
  assert.equal(run.trace[1].learned.reason, 'paused')
  assert.equal(run.trace[1].async.tokens, 0)
  assert.ok(run.trace[1].async.overlap === 0)
  close(run.summary.async.pauseSeconds, run.trace[1].learned.wait, 1e-12)
  close(run.summary.async.tokens, run.summary.learned.tokens, 1e-9)
  checkTimeAccounting(run.summary, 3)
})

test('parity with original frozen hybrid and zero-overlap control on unseen seeds', () => {
  const seeds = [80001, 80002]
  const patterns = ['migration', 'cascade', 'random', 'variable']
  const configs = [['default', {}], ['mixed', hybrid.RIG_SETTINGS.mixed]]
  for (const [name, settings] of configs) {
    for (const pattern of patterns) {
      for (const seed of seeds) {
        const frames = learning.generateEpisode(pattern, seed, 3, learning.evalFrame, 60)
        function runOne(asyncOptions) {
          const holder = { current: null }
          const rig = liveRig(profiles, {
            ...settings,
            learned: (ctx, mem) => holder.current.decide(ctx, mem),
            ...(asyncOptions ? { asyncHook: am.createAsyncHook(asyncOptions) } : {})
          })
          holder.current = hybrid.createHybrid({ gate })
          const session = rig.session()
          const trace = []
          for (let t = 0; t < 60; t++) trace.push(session.tick(frames[t]))
          return { summary: session.summary(), trace }
        }
        const orig = runOne(null)
        const zero = runOne({ overlap: false })
        const prim = runOne({ overlap: true, contention: 0.25, syncMs: 10 })
        close(orig.summary.learned.tokens, zero.summary.learned.tokens, 1e-9, 'hook must not alter baseline (zero)')
        close(orig.summary.learned.tokens, prim.summary.learned.tokens, 1e-9, 'hook must not alter baseline (primary)')
        close(orig.summary.live.tokens, prim.summary.live.tokens, 1e-9, 'live reference parity')
        close(zero.summary.async.tokens, zero.summary.learned.tokens, 1e-9, 'zero control parity')
        close(zero.summary.async.baselineTokens, zero.summary.learned.tokens, 1e-12)
        assert.equal(zero.summary.async.overlapSeconds, 0)
        assert.equal(zero.summary.async.asyncMoves, 0)
        close(prim.summary.async.baselineTokens, prim.summary.learned.tokens, 1e-12)
        close(prim.summary.async.tokens,
          prim.summary.async.baselineTokens + prim.summary.async.overlapTokens, 1e-6,
          'no double counting')
        assert.ok(prim.summary.async.tokens >= prim.summary.async.baselineTokens - 1e-9)
        checkTimeAccounting(zero.summary, 60)
        checkTimeAccounting(prim.summary, 60)
        assert.equal(prim.summary.async.pendingMoves,
          prim.summary.async.movesStarted - prim.summary.async.movesCommitted)
        assert.equal(prim.summary.async.movesStarted, prim.summary.learned.moves)
        close(prim.summary.async.gb, prim.summary.learned.gb, 1e-9)
        // Per-tick committed placement must only change when a pending job completes.
        let prevCommitted = prim.trace[0].async.committed
        for (let t = 1; t < prim.trace.length; t++) {
          const a = prim.trace[t].async
          if (JSON.stringify(a.committed) !== JSON.stringify(prevCommitted)) {
            assert.ok(prim.trace[t - 1].async.pending || prim.trace[t].learned.moved > 0,
              `${name}/${pattern}/${seed} tick ${t} jumped without pending job or new move`)
          }
          prevCommitted = a.committed
        }
      }
    }
  }
})
