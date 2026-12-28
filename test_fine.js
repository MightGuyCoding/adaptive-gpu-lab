'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const path = require('node:path')
const { liveRig, profiles } = require('./run_live.js')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const telemetry = require('./telemetry.js')
const costAware = require('./cost_aware.js')
const fine = require('./fine_migration.js')
const runCost = require('./run_cost.js')
const runFine = require('./run_fine.js')

const GATE = hybrid.loadGate(path.join(__dirname, 'hybrid_gate.json'))
const RIGS = { default: {}, mixed: hybrid.RIG_SETTINGS.mixed }

function makeRig(settings, holder, wrap) {
  return liveRig(profiles, {
    ...settings,
    learned: (ctx, mem) => {
      const act = holder.current.decide(ctx, mem)
      if (wrap) wrap(ctx, act)
      return act
    },
    asyncHook: asyncMigration.createAsyncHook()
  })
}

function runTrace(policy, settings, frames, wrap) {
  const holder = { current: policy }
  const rig = makeRig(settings, holder, wrap)
  const session = rig.session()
  const tracker = runCost.createChurnTracker(rig.initial.layers, 5)
  const out = []
  for (let t = 0; t < frames.length; t++) {
    const r = session.tick(frames[t])
    tracker.tick(r.learned.layers, t + 1)
    out.push(r)
  }
  return { rig, session, results: out, summary: session.summary(), churn: tracker.summary() }
}

function fakeCtx({ forced = false, horizon = 4, caps = [8, 8, 8], curLayers = [8, 0, 0],
  targetLayers = [0, 0, 8], specs }) {
  const plan = layers => ({ layers, ms: 10 })
  const cur = plan(curLayers)
  const target = plan(targetLayers)
  const plans = specs.map(s => ({ plan: plan(s.layers), moved: s.moved, seconds: s.seconds, gb: s.gb, speed: s.speed }))
  const planByKey = {}
  for (const x of plans) planByKey[x.plan.layers.join('/')] = x.plan
  const map = new Map([[cur, { layers: 0, gb: 0, seconds: 0 }]])
  for (const x of plans) map.set(x.plan, { layers: x.moved, gb: x.gb, seconds: x.seconds })
  map.set(target, { layers: curLayers.reduce((a, b) => a + b, 0), gb: 0.4, seconds: 1.5 })
  const speeds = new Map([[cur, 10], [target, 100]])
  for (const x of plans) speeds.set(x.plan, x.speed)
  const targetSpec = specs.find(s => s.layers.join('/') === targetLayers.join('/'))
  if (targetSpec) map.set(target, { layers: targetSpec.moved, gb: targetSpec.gb, seconds: targetSpec.seconds })
  return {
    forced, horizon, caps,
    current: { plan: cur, layers: curLayers, speed: 10 },
    available: [cur, target, ...plans.map(x => x.plan)],
    targetPlan: target,
    planByKey,
    moveCost: p => map.get(p),
    speedNow: p => speeds.get(p)
  }
}

test('ablation toggles: defaults unchanged, full parity, off/off/off parity, independent switches', () => {
  assert.deepEqual(costAware.DEFAULT_ABLATION,
    { forcedOverride: true, voluntaryVeto: true, prefetch: true })
  assert.deepEqual(costAware.normalizeOptions().ablation,
    { forcedOverride: true, voluntaryVeto: true, prefetch: true })

  for (const [name, settings] of Object.entries(RIGS)) {
    const frames = telemetry.generateTestEpisode('telemetry_mix', 1500001, 3, 40)

    // Default cost_aware == explicit all-true ablation, tick for tick.
    const pDefault = costAware.createCostAware({ gate: GATE })
    const pExplicit = costAware.createCostAware({
      gate: GATE, options: { ablation: { forcedOverride: true, voluntaryVeto: true, prefetch: true } }
    })
    const sD = makeRig(settings, { current: pDefault }).session()
    const sE = makeRig(settings, { current: pExplicit }).session()
    for (let t = 0; t < frames.length; t++) {
      const d = sD.tick(frames[t]), e = sE.tick(frames[t])
      assert.deepEqual(e.learned, d.learned, `${name} default parity learned tick ${t}`)
      assert.equal(e.async.tokens, d.async.tokens, `${name} default parity tokens tick ${t}`)
      assert.deepEqual(e.async.committed, d.async.committed, `${name} default parity committed tick ${t}`)
    }
    assert.deepEqual(pExplicit.summary(), pDefault.summary(), `${name} default summary parity`)

    // Hybrid off/off/off == frozen hybrid baseline tick for tick.
    const pOff = costAware.createCostAware({
      gate: GATE, options: { ablation: { forcedOverride: false, voluntaryVeto: false, prefetch: false } }
    })
    const pHybrid = hybrid.createHybrid({ gate: GATE })
    const sO = makeRig(settings, { current: pOff }).session()
    const sH = makeRig(settings, { current: pHybrid }).session()
    const sumO = [], sumH = []
    for (let t = 0; t < frames.length; t++) {
      const o = sO.tick(frames[t]), h = sH.tick(frames[t])
      assert.deepEqual(o.learned, h.learned, `${name} 000 parity learned tick ${t}`)
      assert.equal(o.async.tokens, h.async.tokens, `${name} 000 parity tokens tick ${t}`)
      assert.deepEqual(o.async.committed, h.async.committed, `${name} 000 parity committed tick ${t}`)
    }
    const so = sO.summary(), sh = sH.summary()
    for (const k of ['tokens', 'movesStarted', 'gb', 'rate', 'layersMoved'])
      assert.equal(so.async[k], sh.async[k], `${name} 000 async summary ${k}`)
    assert.equal(so.async.fallbacks.forced, sh.async.fallbacks.forced)

    // All eight binary combinations run and expose exact toggle settings.
    for (const def of runFine.ABLATION_DEFS) {
      const p = costAware.createCostAware({ gate: GATE, options: { ablation: { ...def.ablation } } })
      const shortFrames = telemetry.generateTestEpisode('kv_reset', 1500001, 3, 25)
      const r = runTrace(p, settings, shortFrames)
      const ps = p.summary()
      for (const k of ['forcedOverride', 'voluntaryVeto', 'prefetch'])
        assert.equal(ps.options.ablation[k], def.ablation[k], `${name} ${def.name} option ${k}`)
      if (!def.ablation.prefetch) {
        assert.equal(ps.prefetchAttempts, 0, `${name} ${def.name} prefetch off has attempts`)
        assert.equal(p.attempts.length, 0)
      }
      assert.equal(ps.unionViolations, 0)
      assert.ok(Number.isFinite(r.summary.async.tokens))
    }
  }
})

test('forcedOverride off still records forced moves for churn/veto history', () => {
  for (const [name, settings] of Object.entries(RIGS)) {
    const frames = telemetry.generateTestEpisode('kv_reset', 777006, 3, 30)
    const p = costAware.createCostAware({
      gate: GATE, options: { ablation: { forcedOverride: false } }
    })
    const r = runTrace(p, settings, frames)
    const ps = p.summary()
    assert.ok(ps.forcedTicks > 0, `${name} expected forced ticks`)
    const forcedMoves = p.moves.filter(m => m.reason === 'forced')
    assert.ok(forcedMoves.length > 0, `${name} forced moves not recorded`)
    assert.equal(forcedMoves.length, ps.forcedTicks, `${name} forced move records`)
    assert.ok(forcedMoves.every(m => m.fromKey !== m.toKey))
    assert.ok(Number.isFinite(r.summary.async.tokens))
  }
})

test('fine cap feasibility and forced overflow selection', () => {
  const curLayers = [8, 0, 0], targetLayers = [0, 0, 8]
  const specs = [
    { layers: [7, 1, 0], moved: 1, seconds: 0.02, gb: 0.01, speed: 66 }, // off-path detour
    { layers: [6, 0, 2], moved: 2, seconds: 0.05, gb: 0.02, speed: 75 },
    { layers: [4, 0, 4], moved: 4, seconds: 0.08, gb: 0.04, speed: 90 },
    { layers: [2, 0, 6], moved: 6, seconds: 0.12, gb: 0.06, speed: 95 }
  ]
  const ctx = fakeCtx({ specs, curLayers, targetLayers })
  const target = ctx.targetPlan
  const act = { plan: target, reason: 'payback' }
  const byKey = k => ctx.planByKey[k]

  // Off-path candidate is rejected; fixed cap 1 has no on-path split -> hold.
  assert.equal(fine.pathInfo(curLayers, byKey('7/1/0').layers, targetLayers).onPath, false)
  assert.equal(fine.pathInfo(curLayers, byKey('6/0/2').layers, targetLayers).onPath, true)
  assert.equal(fine.selectFineMove(ctx, act, { cap: 1, mode: 'fixed' }), null)

  // Within cap choose largest ownership progress <= cap, split flagged.
  const cap2 = fine.selectFineMove(ctx, act, { cap: 2, mode: 'fixed' })
  assert.equal(cap2.plan, byKey('6/0/2'))
  assert.equal(cap2.moved, 2)
  assert.equal(cap2.split, true)
  assert.equal(cap2.overflow, false)
  const cap4 = fine.selectFineMove(ctx, act, { cap: 4, mode: 'fixed' })
  assert.equal(cap4.plan, byKey('4/0/4'))
  assert.equal(cap4.moved, 4)
  const cap5 = fine.selectFineMove(ctx, act, { cap: 5, mode: 'fixed' })
  assert.equal(cap5.plan, byKey('4/0/4'))
  assert.ok(cap5.moved <= 5)
  const cap16 = fine.selectFineMove(ctx, act, { cap: 16, mode: 'fixed' })
  assert.equal(cap16.plan, target)
  assert.equal(cap16.split, false)
  const uncapped = fine.selectFineMove(ctx, act, { mode: 'uncapped', cap: Infinity })
  assert.equal(uncapped.plan, target)
  assert.equal(uncapped.split, false)

  // Adaptive receives cap=Infinity from its factory but still evaluates splits.
  const adaptive = fine.selectFineMove(ctx, act, { mode: 'adaptive', cap: Infinity })
  assert.notEqual(adaptive.plan, target, 'adaptive must not bypass selection on Infinity cap')
  assert.equal(adaptive.plan, byKey('2/0/6'))
  assert.equal(adaptive.split, true)
  assert.equal(adaptive.moved, 6)
  assert.ok(adaptive.net > -Infinity)

  // Forced pressure with no on-path split within cap: take minimum actually
  // feasible transfer from all available and record overflow.
  const forcedCtx = fakeCtx({
    forced: true, specs: specs.filter(s => s.layers.join('/') !== '7/1/0'),
    curLayers, targetLayers
  })
  const forcedTarget = forcedCtx.targetPlan
  const ovf = fine.selectFineMove(forcedCtx, { plan: forcedTarget, reason: 'VRAM' }, { cap: 1, mode: 'fixed' })
  assert.ok(ovf)
  assert.equal(ovf.plan, forcedCtx.planByKey['6/0/2'])
  assert.equal(ovf.moved, 2)
  assert.equal(ovf.overflow, true)
  assert.equal(ovf.overflowLayers, 1)
  assert.ok(forcedCtx.available.includes(ovf.plan))

  // Forced pressure when an on-path split does fit cap: no overflow.
  const fit = fine.selectFineMove(forcedCtx, { plan: forcedTarget, reason: 'VRAM' }, { cap: 2, mode: 'fixed' })
  assert.equal(fit.plan, forcedCtx.planByKey['6/0/2'])
  assert.equal(fit.overflow, false)
  assert.equal(fit.overflowLayers, 0)

  // Integration: cap respected on voluntary moves, forced never suppressed,
  // overflow counted, and adaptive wrapper actually splits a large proposal.
  for (const [name, settings] of Object.entries(RIGS)) {
    const frames = telemetry.generateTestEpisode('telemetry_mix', 1500001, 3, 60)
    let sawOverflow = false, sawSplit = false
    for (const cap of [1, 2, 4, 8, 16]) {
      const policy = fine.createCappedFine({ gate: GATE, cap })
      const r = runTrace(policy, settings, frames, (ctx, act) => {
        if (ctx.forced) {
          assert.ok(act && act.plan && act.plan !== ctx.current.plan,
            `${name} cap${cap} suppressed mandatory move`)
        }
        if (act) {
          assert.ok(act.plan, `${name} cap${cap} action missing plan`)
          assert.ok(ctx.available.includes(act.plan), `${name} cap${cap} infeasible plan`)
          if (act.plan !== ctx.current.plan) {
            const moved = ctx.moveCost(act.plan).layers
            assert.ok(moved > 0)
            if (!ctx.forced) assert.ok(moved <= cap, `${name} cap${cap} voluntary move ${moved} > cap`)
          }
        }
      })
      const ps = policy.summary()
      assert.equal(ps.capViolations, 0)
      assert.equal(ps.overflow, ps.forcedOverflows)
      assert.equal(ps.movedLayers, r.summary.async.layersMoved, `${name} cap${cap} moved layers accounting`)
      if (ps.overflow > 0) sawOverflow = true
      if (ps.splitMoves > 0) sawSplit = true
    }
    assert.ok(sawSplit, `${name} expected at least one fixed-cap split`)
    assert.ok(sawOverflow, `${name} expected at least one forced cap overflow`)

    const adaptivePolicy = fine.createAdaptiveFine({ gate: GATE })
    const ar = runTrace(adaptivePolicy, settings, frames, (ctx, act) => {
      if (ctx.forced) assert.ok(act && act.plan && act.plan !== ctx.current.plan)
      if (act) assert.ok(act.plan && ctx.available.includes(act.plan))
    })
    const as = adaptivePolicy.summary()
    assert.equal(as.cap, 'adaptive')
    assert.ok(as.splitMoves > 0, `${name} adaptive wrapper did not split any large proposal`)
    assert.ok(as.directMoves > 0)
    assert.equal(as.capViolations, 0)
    assert.equal(as.movedLayers, ar.summary.async.layersMoved)
    assert.equal(as.overflow, 0)
  }
})

test('accounting: async token/time/rate/move and churn invariants across policy families', () => {
  const framesList = [
    telemetry.generateTestEpisode('telemetry_mix', 1500001, 3, 45),
    telemetry.generateTestEpisode('kv_reset', 1500002, 3, 45)
  ]
  for (const [name, settings] of Object.entries(RIGS)) {
    for (const frames of framesList) {
      const policies = [
        ['hybrid', () => hybrid.createHybrid({ gate: GATE })],
        ['abl_000', () => costAware.createCostAware({ gate: GATE, options: { ablation: { forcedOverride: false, voluntaryVeto: false, prefetch: false } } })],
        ['abl_111', () => costAware.createCostAware({ gate: GATE })],
        ['fine_cap1', () => fine.createCappedFine({ gate: GATE, cap: 1 })],
        ['fine_cap4', () => fine.createCappedFine({ gate: GATE, cap: 4 })],
        ['fine_uncapped', () => fine.createUncappedFine({ gate: GATE })],
        ['fine_adaptive', () => fine.createAdaptiveFine({ gate: GATE })]
      ]
      for (const [pname, make] of policies) {
        const policy = make()
        const r = runTrace(policy, settings, frames)
        const a = r.summary.async, l = r.summary.learned
        assert.ok(Math.abs(a.tokens - (a.baselineTokens + a.overlapTokens)) < 1e-6, `${name} ${pname} token invariant`)
        const time = a.overlapSeconds + a.freeComputeSeconds + a.setupSeconds + a.syncSeconds +
          a.fallbackBlockingSeconds + a.checkSeconds + a.pauseSeconds
        assert.ok(Math.abs(time - a.ticks) < 1e-6, `${name} ${pname} time accounting`)
        assert.ok(Math.abs(a.rate - a.tokens / a.ticks) < 1e-9, `${name} ${pname} rate`)
        assert.ok(Math.abs(a.baselineTokens - l.tokens) < 1e-6, `${name} ${pname} baseline parity`)
        assert.equal(a.movesStarted, l.moves, `${name} ${pname} move parity`)
        assert.equal(r.churn.moves, a.movesStarted, `${name} ${pname} churn move parity`)
        assert.ok(a.gb >= 0 && a.fallbacks.forced >= 0)
        assert.ok(Number.isFinite(a.tokens))
        if (pname.startsWith('fine_')) {
          const ps = policy.summary()
          assert.equal(ps.movedLayers, a.layersMoved, `${name} ${pname} layer accounting`)
          assert.ok(ps.movedGb >= 0)
        }
      }
    }
  }
})

test('causality: identical past prefix gives identical decisions despite divergent future', () => {
  const a = telemetry.generateTestEpisode('telemetry_mix', 1500001, 3, 35)
  const b = telemetry.generateTestEpisode('telemetry_mix', 1500002, 3, 35)
  const split = 18
  const b2 = a.slice(0, split).concat(b.slice(split))
  assert.notDeepEqual(a.slice(split), b2.slice(split))
  for (const [name, settings] of Object.entries(RIGS)) {
    for (const def of runFine.POLICY_DEFS) {
      const pA = runFine.createPolicyDef(def, GATE)
      const pB = runFine.createPolicyDef(def, GATE)
      const rA = runTrace(pA, settings, a)
      const rB = runTrace(pB, settings, b2)
      for (let t = 0; t < split; t++) {
        assert.deepEqual(rB.results[t].learned, rA.results[t].learned,
          `${name} ${def.name} prefix learned tick ${t}`)
        assert.equal(rB.results[t].async.tokens, rA.results[t].async.tokens,
          `${name} ${def.name} prefix async tokens tick ${t}`)
        assert.deepEqual(rB.results[t].async.committed, rA.results[t].async.committed,
          `${name} ${def.name} prefix committed tick ${t}`)
      }
    }
  }
})
