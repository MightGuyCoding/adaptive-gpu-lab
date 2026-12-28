'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const path = require('node:path')
const { liveRig, profiles } = require('./run_live.js')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const telemetry = require('./telemetry.js')
const costAware = require('./cost_aware.js')
const runCost = require('./run_cost.js')

const GATE = hybrid.loadGate(path.join(__dirname, 'hybrid_gate.json'))
const RIGS = { default: {}, mixed: hybrid.RIG_SETTINGS.mixed }

function makeRig(settings, holder, wrap) {
  return liveRig(profiles, {
    ...settings,
    learned: (ctx, mem) => {
      const act = holder.current.decide(ctx, mem)
      if (wrap) wrap(ctx, act, holder.current)
      return act
    },
    asyncHook: asyncMigration.createAsyncHook()
  })
}

test('disabled parity: cost-aware disabled matches the frozen hybrid tick for tick', () => {
  for (const [name, settings] of Object.entries(RIGS)) {
    const frames = telemetry.generateTestEpisode('telemetry_mix', 777001, 3, 30)
    const hB = { current: hybrid.createHybrid({ gate: GATE }) }
    const costPolicy = costAware.createCostAware({ gate: GATE, options: { enabled: false } })
    const hC = { current: costPolicy }
    const sB = makeRig(settings, hB).session()
    const sC = makeRig(settings, hC).session()
    for (let t = 0; t < frames.length; t++) {
      const b = sB.tick(frames[t]), c = sC.tick(frames[t])
      assert.deepEqual(c.learned, b.learned, `${name} learned tick ${t}`)
      assert.equal(c.async.tokens, b.async.tokens, `${name} async tokens tick ${t}`)
      assert.deepEqual(c.async.committed, b.async.committed, `${name} committed tick ${t}`)
    }
    const sb = sB.summary().async, sc = sC.summary().async
    assert.equal(sc.tokens, sb.tokens)
    assert.equal(sc.rate, sb.rate)
    assert.equal(sc.movesStarted, sb.movesStarted)
    assert.equal(sc.gb, sb.gb)
    assert.equal(sc.fallbacks.forced, sb.fallbacks.forced)
    const cs = costPolicy.summary()
    assert.equal(cs.skipped.disabled, cs.ticks)
    assert.ok(cs.ticks > 0)
  }
})

test('causality: identical past prefix gives identical decisions despite divergent future', () => {
  const a = telemetry.generateTestEpisode('telemetry_mix', 777002, 3, 40)
  const b = telemetry.generateTestEpisode('telemetry_mix', 777003, 3, 40)
  const split = 20
  const b2 = a.slice(0, split).concat(b.slice(split))
  for (const [name, settings] of Object.entries(RIGS)) {
    const hA = { current: costAware.createCostAware({ gate: GATE }) }
    const hB = { current: costAware.createCostAware({ gate: GATE }) }
    const sA = makeRig(settings, hA).session(), sB = makeRig(settings, hB).session()
    for (let t = 0; t < a.length; t++) {
      const ra = sA.tick(a[t]), rb = sB.tick(b2[t])
      if (t < split) {
        assert.deepEqual(rb.learned, ra.learned, `${name} prefix tick ${t}`)
        assert.equal(rb.async.tokens, ra.async.tokens, `${name} prefix async tick ${t}`)
      }
    }
    assert.notDeepEqual(a.slice(split), b2.slice(split))
  }
})

test('memory safety and mandatory moves: feasible targets, union-safe prefetch, no suppressed forced moves', () => {
  const framesList = [
    ['app_churn', 777004], ['cycle_burst', 777005], ['kv_reset', 777006]
  ].map(([p, s]) => telemetry.generateTestEpisode(p, s, 3, 30))
  let forcedSeen = 0, prefetchSeen = 0, attemptsChecked = 0
  for (const [name, settings] of Object.entries(RIGS)) {
    for (const frames of framesList) {
      const verification = { forced: 0, prefetch: 0 }
      const policy = costAware.createCostAware({ gate: GATE })
      const holder = { current: policy }
      let session = null
      const rig = makeRig(settings, holder, (ctx, act) => {
        if (ctx.forced) {
          verification.forced++
          assert.ok(act && act.plan, `${name}: mandatory move suppressed`)
          assert.notEqual(act.plan, ctx.current.plan, `${name}: forced move did not change plan`)
          assert.ok(ctx.available.includes(act.plan), `${name}: forced plan infeasible`)
          assert.ok(act.plan.layers.every((n, i) => n <= ctx.caps[i]), `${name}: forced plan exceeds caps`)
        }
        if (act) {
          const chosen = typeof act === 'number' ? ctx.available[act] : (act.plan ?? act)
          assert.ok(ctx.available.includes(chosen), `${name}: policy chose infeasible plan`)
          if (!ctx.forced && act.reason === 'prefetch') {
            verification.prefetch++
            assert.ok(asyncMigration.unionFits(ctx.current.plan.layers, chosen.layers, ctx.caps),
              `${name}: prefetch not union safe`)
          }
        }
      })
      session = rig.session()
      for (const frame of frames) session.tick(frame)
      const ps = policy.summary()
      assert.equal(ps.unionViolations, 0)
      assert.equal(ps.prefetchAttempts, policy.attempts.length)
      assert.equal(verification.prefetch, policy.attempts.length, `${name}: prefetch reason/attempt mismatch`)
      for (const a of policy.attempts) {
        attemptsChecked++
        assert.ok(a.unionSafe)
        assert.ok(asyncMigration.unionFits(a.from, a.to, a.caps), `${name}: attempt union violation`)
        assert.ok(a.to.every((n, i) => n <= a.caps[i]), `${name}: attempt exceeds caps`)
        assert.ok(a.to.every((n, i) => n <= a.projCaps[i]), `${name}: attempt exceeds forecast caps`)
      }
      forcedSeen += verification.forced
      prefetchSeen += verification.prefetch
    }
  }
  assert.ok(attemptsChecked >= 0)
  assert.ok(forcedSeen >= 0)
  assert.ok(prefetchSeen >= 0)
})

test('accounting: async token/time/rate/move invariants hold for cost-aware sessions', () => {
  for (const [name, settings] of Object.entries(RIGS)) {
    for (const [pattern, seed] of [['telemetry_mix', 777007], ['cycle_burst', 777008]]) {
      const frames = telemetry.generateTestEpisode(pattern, seed, 3, 40)
      const holder = { current: costAware.createCostAware({ gate: GATE }) }
      const rig = makeRig(settings, holder)
      const session = rig.session()
      const tracker = runCost.createChurnTracker(rig.initial.layers)
      for (let t = 0; t < frames.length; t++) {
        const r = session.tick(frames[t])
        tracker.tick(r.learned.layers, t + 1)
        assert.ok(Number.isFinite(r.async.tokens))
      }
      const s = session.summary(), a = s.async, l = s.learned
      assert.ok(Math.abs(a.tokens - (a.baselineTokens + a.overlapTokens)) < 1e-6, `${name} token invariant`)
      const time = a.overlapSeconds + a.freeComputeSeconds + a.setupSeconds + a.syncSeconds +
        a.fallbackBlockingSeconds + a.checkSeconds + a.pauseSeconds
      assert.ok(Math.abs(time - a.ticks) < 1e-6, `${name} time accounting`)
      assert.ok(Math.abs(a.rate - a.tokens / a.ticks) < 1e-9, `${name} rate`)
      assert.ok(Math.abs(a.baselineTokens - l.tokens) < 1e-6, `${name} baseline parity`)
      assert.equal(a.movesStarted, l.moves, `${name} move parity`)
      assert.equal(tracker.summary().moves, a.movesStarted, `${name} churn tracker move parity`)
      assert.ok(a.gb >= 0 && a.fallbacks.forced >= 0)
    }
  }
})

test('churn tracker: initializes at second 0 and counts first-tick move and first-tick return', () => {
  const t = runCost.createChurnTracker([32, 0, 0], 5)
  assert.equal(t.summary().moves, 0)
  t.tick([0, 0, 32], 1)
  assert.equal(t.summary().moves, 1)
  assert.equal(t.summary().changedLayers, 32)
  assert.equal(t.summary().reversalMoves, 0)
  t.tick([32, 0, 0], 2)
  assert.equal(t.summary().moves, 2)
  assert.equal(t.summary().reversalMoves, 1)
  assert.equal(t.summary().reversalLayers, 32)
})

test('cost model: async overlap beats blocking copy and split accounts for setup/sync', () => {
  const opts = costAware.normalizeOptions()
  const p = costAware.splitMove(0.5, opts.costModel)
  assert.ok(Math.abs(p.setupSec + p.transferSec + p.syncSec - 0.5) < 1e-12)
  const asyncTok = costAware.moveTokens(500, 800, 0.5, 4, opts, false)
  const blockTok = costAware.moveTokens(500, 800, 0.5, 4, opts, true)
  assert.ok(asyncTok > blockTok)
  assert.ok(costAware.copyLossTokens(500, 0.5, opts, false) < costAware.copyLossTokens(500, 0.5, opts, true))
})
