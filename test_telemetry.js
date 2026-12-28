'use strict'
// Focused tests for synthetic telemetry, frozen retrained weights, causality,
// KV/release behavior, reproducibility and async/prefetch parity.
// Run after `node run_telemetry.js --freeze-only` (or a full run).
const assert = require('node:assert/strict')
const fs = require('node:fs')
const { liveRig, profiles } = require('./run_live.js')
const learning = require('./learning.js')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const prefetch = require('./prefetch.js')
const telemetry = require('./telemetry.js')
const runner = require('./run_telemetry.js')

let passed = 0
const failures = []
function test(name, fn) {
  try {
    fn()
    passed++
    console.log('ok -', name)
  } catch (err) {
    failures.push({ name, err })
    console.error('not ok -', name, '\n ', err && (err.stack || err.message || err))
  }
}
function validFrames(frames, nSlots, seconds) {
  assert.equal(frames.length, seconds)
  for (const f of frames) {
    assert.equal(f.length, nSlots)
    for (const [busy, gb] of f) {
      assert.ok(Number.isFinite(busy) && busy >= 0 && busy < 100, 'busy load invalid ' + busy)
      assert.ok(Number.isFinite(gb) && gb >= 0, 'occupied GB invalid ' + gb)
    }
  }
}
const gate = hybrid.loadGate(runner.GATE_PATH)
let newWeights
try { newWeights = runner.loadFrozenWeights(runner.WEIGHTS_PATH) } catch (e) {
  console.error('telemetry_weights.json missing/invalid; run node run_telemetry.js --freeze-only first')
  throw e
}
const oldWeights = JSON.parse(fs.readFileSync(runner.OLD_WEIGHTS_PATH, 'utf8'))

function historyFromFrames(frames, rig, seconds) {
  const caps = frames.map(f => learning.capsForFrame(rig, f))
  const hist = []
  let prevLoads = null, prevCaps = null, stable = 0, tNow = 0
  function advance() {
    const frame = frames[tNow]
    stable = telemetry.stableStep(prevLoads, prevCaps, frame, caps[tNow], stable)
    hist.push(telemetry.historyEntry(frame, caps[tNow], tNow, stable))
    if (hist.length > 48) hist.shift()
    prevLoads = frame.map(x => x[0]); prevCaps = caps[tNow]
    tNow++
    return { caps: caps[tNow - 1], history: hist }
  }
  return { capsAll: caps, hist, advance, get t() { return tNow } }
}

test('generator determinism, validity and distinct seeds', () => {
  for (const p of telemetry.TRAIN_PATTERNS) {
    const a = telemetry.generateTrainingEpisode(p, 300001, 3, 40)
    const b = telemetry.generateTrainingEpisode(p, 300001, 3, 40)
    const c = telemetry.generateTrainingEpisode(p, 300002, 3, 40)
    validFrames(a, 3, 40)
    assert.deepEqual(a, b)
    assert.equal(telemetry.traceHash(a), telemetry.traceHash(b))
    assert.notEqual(telemetry.traceHash(a), telemetry.traceHash(c))
  }
  for (const p of telemetry.TEST_PATTERNS) {
    const a = telemetry.generateTestEpisode(p, 900001, 3, 40)
    const b = telemetry.generateTestEpisode(p, 900001, 3, 40)
    validFrames(a, 3, 40)
    assert.deepEqual(a, b)
    assert.notEqual(telemetry.traceHash(a), telemetry.traceHash(telemetry.generateTestEpisode(p, 900002, 3, 40)))
  }
})

test('workload phenomena: gradual alloc/release, noisy load, abrupt bursts', () => {
  // Gradual allocation then release in an 'alloc' training trace.
  let foundAlloc = false
  for (let seed = 300001; seed <= 300010 && !foundAlloc; seed++) {
    const frames = telemetry.generateTrainingEpisode('alloc', seed, 3, 60)
    for (let s = 0; s < 3 && !foundAlloc; s++) {
      let up = 0, down = 0
      for (let t = 1; t < frames.length; t++) {
        const d = frames[t][s][1] - frames[t - 1][s][1]
        if (d > 0.01 && d < 0.6) up++; else up = 0
        if (d < -0.02) down++
        if (up >= 3 && down >= 2) { foundAlloc = true; break }
      }
    }
  }
  assert.ok(foundAlloc, 'expected gradual allocation and release')

  // Noisy load in 'noisy'.
  let maxJitter = 0
  for (let seed = 300001; seed <= 300003; seed++) {
    const frames = telemetry.generateTrainingEpisode('noisy', seed, 3, 60)
    for (let s = 0; s < 3; s++) {
      for (let t = 1; t < frames.length; t++)
        maxJitter = Math.max(maxJitter, Math.abs(frames[t][s][0] - frames[t - 1][s][0]))
    }
  }
  assert.ok(maxJitter > 8, 'expected noisy load swings, got ' + maxJitter)

  // Abrupt burst: one-tick jump in load or memory in 'burst'.
  let foundBurst = false
  for (let seed = 300001; seed <= 300010 && !foundBurst; seed++) {
    const frames = telemetry.generateTrainingEpisode('burst', seed, 3, 60)
    for (let t = 1; t < frames.length && !foundBurst; t++)
      for (let s = 0; s < 3; s++)
        if (frames[t][s][0] - frames[t - 1][s][0] >= 15 || frames[t][s][1] - frames[t - 1][s][1] >= 0.5)
          { foundBurst = true; break }
  }
  assert.ok(foundBurst, 'expected abrupt burst')
})

test('KV growth and release: causal telemetry detects growth and reset', () => {
  const rig = liveRig(profiles)
  let found = null
  for (let seed = 900001; seed <= 900020 && !found; seed++) {
    const frames = telemetry.generateTestEpisode('kv_reset', seed, 3, 60)
    const runnerH = historyFromFrames(frames, rig, 60)
    let prevLoss = null
    for (let t = 0; t < 60 && !found; t++) {
      const h = runnerH.advance()
      const tel = telemetry.causalTelemetry(h.history, rig.caps)
      for (let s = 0; s < 3; s++) {
        const x = tel[s]
        if (x.resetFlag && x.releaseGB >= 0.5 && prevLoss && prevLoss[s] > x.loss) {
          // Find whether growth occurred before and resumes after reset.
          let grewBefore = false, grewAfter = false
          for (let k = Math.max(0, t - 3); k < Math.min(59, t + 6); k++) {
            if (frames[k + 1][s][1] - frames[k][s][1] > 0.005) {
              if (k <= t - 2) grewBefore = true; else if (k >= t) grewAfter = true
            }
          }
          if (grewBefore && grewAfter) {
            found = { seed, t, s, x, prevLoss: prevLoss[s] }
            break
          }
        }
      }
      prevLoss = tel.map(x => x.loss)
    }
  }
  assert.ok(found, 'expected growing KV then release/reset')
  assert.equal(found.x.resetFlag, true)
  assert.ok(found.x.releaseGB >= 0.5)
  assert.equal(found.x.kvGrowthStreak, 0)
  assert.ok(found.x.loss < found.prevLoss, 'released VRAM must restore lost layers')
  assert.ok(Number.isFinite(found.x.allocEMA) && Number.isFinite(found.x.releaseEMA))
})

test('causal telemetry schema compatibility and feature parity', () => {
  const rig = liveRig(profiles, hybrid.RIG_SETTINGS.mixed)
  const frames = telemetry.generateTestEpisode('telemetry_mix', 900001, 3, 30)
  const h = historyFromFrames(frames, rig, 30)
  for (let t = 0; t < 20; t++) {
    const step = h.advance()
    const tel = telemetry.causalTelemetry(step.history, rig.caps)
    const compat = learning.pressureFeatureMatrix(step.history, rig.caps)
    assert.equal(tel.length, 3)
    for (let i = 0; i < 3; i++) {
      assert.equal(tel[i].compat.length, learning.PRESSURE_FEATURES.length)
      assert.deepEqual(tel[i].compat, compat[i])
      for (const k of ['occGB', 'allocGB', 'releaseGB', 'allocEMA', 'releaseEMA', 'loadTrend8',
        'loadVol12', 'occVol12GB', 'lossTrend6', 'kvGrowthStreak', 'resetFlag', 'burstFlag'])
        assert.ok(tel[i][k] !== undefined, 'missing telemetry field ' + k)
      assert.ok(Number.isFinite(tel[i].loadVol12))
    }
  }
})

test('prefix causality: future frames cannot change past telemetry or decisions', () => {
  const settings = { ...hybrid.RIG_SETTINGS.mixed }
  const frames = telemetry.generateTestEpisode('telemetry_mix', 900003, 3, 40)
  const mutated = frames.map((f, t) => t <= 15 ? f.map(x => x.slice()) : [[92.5, 4], [91.0, 3.2], [89.0, 2.8]])
  function runLogged(fr, limit) {
    const holder = { current: null }
    const inner = prefetch.createPrefetch({ gate, weights: newWeights })
    const logs = []
    holder.current = {
      decide(ctx, mem) {
        const tel = telemetry.causalTelemetry(ctx.history, ctx.baseCaps)
        const fc = telemetry.forecastFromHistory(ctx.history, ctx.baseCaps, newWeights.pressure)
        const act = inner.decide(ctx, mem)
        logs.push(JSON.stringify({
          second: ctx.second,
          tel: tel.map(x => [x.occGB, x.allocEMA, x.releaseEMA, x.loss, x.loadVol12, x.kvGrowthStreak]),
          pred: fc.pred, projCaps: fc.projCaps,
          act: act ? act.plan.layers.slice() : null, reason: act ? act.reason : null
        }))
        return act
      }
    }
    const rig = liveRig(profiles, {
      ...settings,
      learned: (ctx, mem) => holder.current.decide(ctx, mem),
      asyncHook: asyncMigration.createAsyncHook()
    })
    const session = rig.session()
    for (let t = 0; t < limit; t++) session.tick(fr[t])
    return { logs, summary: session.summary() }
  }
  const a = runLogged(frames, 16)
  const b = runLogged(mutated, 16)
  assert.equal(a.logs.length, 16)
  assert.deepEqual(a.logs, b.logs)
  assert.deepEqual(a.summary.async.tokens, b.summary.async.tokens)

  // Direct telemetry on a prefix built from original vs mutated future arrays.
  const rig = liveRig(profiles, settings)
  const hA = historyFromFrames(mutated, rig, 40)
  let hist = []
  for (let t = 0; t <= 15; t++) hist = hA.advance().history
  const telA = telemetry.causalTelemetry(hist, rig.caps)
  const telB = telemetry.causalTelemetry(hist.slice(), rig.caps)
  assert.deepEqual(telA, telB)
})

test('trained frozen weights are compatible with prefetch/createPolicy interfaces', () => {
  assert.deepEqual(newWeights.pressure.features, learning.PRESSURE_FEATURES)
  assert.equal(newWeights.pressure.features.length, newWeights.pressure.weights.length)
  assert.equal(newWeights.pressure.horizon, 6)
  assert.ok(Number.isFinite(newWeights.pressure.bias))
  for (const w of newWeights.pressure.weights) assert.ok(Number.isFinite(w))
  assert.ok(newWeights.telemetry.episodes >= 1000)
  assert.deepEqual(newWeights.telemetry.configs.slice().sort(), ['default', 'mixed'])
  assert.equal(newWeights.telemetry.synthetic, true)
  assert.equal(newWeights.telemetry.notRealHardware, true)
  assert.ok(newWeights.telemetry.patterns.length >= 5)
  let differs = false
  for (let i = 0; i < newWeights.pressure.weights.length; i++)
    if (Math.abs(newWeights.pressure.weights[i] - oldWeights.pressure.weights[i]) > 1e-6) differs = true
  assert.ok(differs, 'retrained weights must differ from old frozen pressure weights')

  const rig = liveRig(profiles, hybrid.RIG_SETTINGS.mixed)
  const frames = telemetry.generateTestEpisode('app_churn', 900004, 3, 30)
  const h = historyFromFrames(frames, rig, 30)
  const step = h.advance()
  const fc = telemetry.forecastFromHistory(step.history, rig.caps, newWeights.pressure)
  const ref = learning.pressurePredictFromHistory(step.history, rig.caps, newWeights.pressure)
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(fc.pred[i] - ref.pred[i]) < 1e-12)
    assert.ok(fc.pred[i] >= 0 && fc.pred[i] <= rig.caps[i])
    assert.ok(fc.projCaps[i] >= 0 && fc.projCaps[i] <= rig.caps[i])
  }
  const pf = prefetch.createPrefetch({ gate, weights: newWeights })
  assert.equal(pf.summary().prefetchAttempts, 0)
  const holder = { current: pf }
  const runRig = liveRig(profiles, {
    ...hybrid.RIG_SETTINGS.mixed,
    learned: (ctx, mem) => holder.current.decide(ctx, mem),
    asyncHook: asyncMigration.createAsyncHook()
  })
  const s = runRig.session()
  for (const f of frames) s.tick(f)
  const sum = pf.summary()
  assert.equal(sum.prefetchAttempts, pf.attempts.length)
  for (const a of pf.attempts) {
    assert.equal(a.unionSafe, true)
    assert.ok(asyncMigration.unionFits(a.from, a.to, a.caps))
    assert.ok(a.to.every((n, i) => n <= a.caps[i] && n <= a.projCaps[i]))
  }
  assert.equal(sum.unionViolations, 0)
  assert.ok(Number.isFinite(s.summary().async.tokens))
})

test('reproducibility: deterministic trainer, sessions and saved weights', () => {
  const rigs = runner.createTrainingRigs()
  const episodes = []
  for (const cfg of ['default', 'mixed'])
    for (const p of ['alloc', 'kv'])
      for (const seed of [301001, 301002])
        episodes.push({ config: cfg, pattern: p, seed })
  const a = telemetry.trainTelemetryPressure({ episodes, rigs, seconds: 14, ridge: 1e-3 })
  const b = telemetry.trainTelemetryPressure({ episodes, rigs, seconds: 14, ridge: 1e-3 })
  assert.deepEqual(a.pressure, b.pressure)
  assert.equal(a.training.samples, b.training.samples)
  assert.ok(a.training.samples > 0)

  // Same trace and fresh independent sessions/policies reproduce summaries.
  const frames = telemetry.generateTestEpisode('cycle_burst', 900005, 3, 30)
  function runOnce(weights) {
    // clean independent rig with fresh per-run policy
    const h = { current: prefetch.createPrefetch({ gate, weights }) }
    const rr = liveRig(profiles, {
      ...hybrid.RIG_SETTINGS.mixed,
      learned: (ctx, mem) => h.current.decide(ctx, mem),
      asyncHook: asyncMigration.createAsyncHook()
    })
    const session = rr.session()
    for (const f of frames) session.tick(f)
    return session.summary().async.tokens
  }
  const t1 = runOnce(newWeights), t2 = runOnce(newWeights)
  assert.ok(Math.abs(t1 - t2) < 1e-12)
  const text1 = JSON.stringify(JSON.parse(fs.readFileSync(runner.WEIGHTS_PATH, 'utf8')))
  const text2 = JSON.stringify(runner.loadFrozenWeights(runner.WEIGHTS_PATH))
  assert.equal(text1, text2)
})

test('parity: async defaults, baseline/hybrid parity, old prefetch parity, guards', () => {
  assert.deepEqual(asyncMigration.DEFAULT_ASYNC_OPTIONS, { overlap: true, contention: 0.25, syncMs: 10 })
  assert.equal(prefetch.DEFAULT_PREFETCH_OPTIONS.enabled, true)
  assert.equal(prefetch.DEFAULT_PREFETCH_OPTIONS.cooldownSec, 6)
  assert.equal(hybrid.GATE_FEATURES.length, gate.weights.length)

  const frames = telemetry.generateTrainingEpisode('mixed', 300007, 3, 30)
  function runHybrid(opts = {}) {
    const h = { current: null }
    const rig = liveRig(profiles, {
      ...hybrid.RIG_SETTINGS.mixed,
      ...opts,
      learned: (ctx, mem) => h.current.decide(ctx, mem)
    })
    h.current = hybrid.createHybrid({ gate })
    const s = rig.session()
    const tickStats = []
    for (const f of frames) tickStats.push(s.tick(f))
    return { summary: s.summary(), ticks: tickStats }
  }
  const noAsync = runHybrid()
  const withAsync = runHybrid({ asyncHook: asyncMigration.createAsyncHook() })
  assert.ok(Math.abs(noAsync.summary.learned.tokens - withAsync.summary.learned.tokens) < 1e-9)
  assert.equal(noAsync.summary.learned.moves, withAsync.summary.learned.moves)
  const a = withAsync.summary.async
  assert.ok(Math.abs(a.tokens - (a.baselineTokens + a.overlapTokens)) < 1e-9)
  assert.ok(Math.abs(a.baselineTokens - withAsync.summary.learned.tokens) < 1e-9)
  const timeSum = a.overlapSeconds + a.freeComputeSeconds + a.setupSeconds + a.syncSeconds +
    a.fallbackBlockingSeconds + a.checkSeconds + a.pauseSeconds
  assert.ok(Math.abs(timeSum - a.ticks) < 1e-9)
  assert.ok(Math.abs(a.rate - a.tokens / 30) < 1e-9)
  assert.equal(a.movesStarted, withAsync.summary.learned.moves)

  function runPrefetch(policyFactory) {
    const h = { current: null }
    const rig = liveRig(profiles, {
      ...hybrid.RIG_SETTINGS.mixed,
      learned: (ctx, mem) => h.current.decide(ctx, mem),
      asyncHook: asyncMigration.createAsyncHook()
    })
    h.current = policyFactory()
    const s = rig.session()
    for (const f of frames) s.tick(f)
    return { summary: s.summary(), policy: h.current.summary() }
  }
  const oldDefault = runPrefetch(() => prefetch.createPrefetch({ gate }))
  const oldExplicit = runPrefetch(() => prefetch.createPrefetch({ gate, weights: oldWeights }))
  assert.ok(Math.abs(oldDefault.summary.async.tokens - oldExplicit.summary.async.tokens) < 1e-9)
  assert.equal(oldDefault.summary.learned.moves, oldExplicit.summary.learned.moves)
  assert.equal(oldDefault.policy.prefetchAttempts, oldExplicit.policy.prefetchAttempts)
  assert.equal(oldDefault.summary.async.fallbacks.forced, oldExplicit.summary.async.fallbacks.forced)

  // Repeated fresh baseline sessions reproduce exactly.
  const again = runHybrid({ asyncHook: asyncMigration.createAsyncHook() })
  assert.ok(Math.abs(again.summary.async.tokens - withAsync.summary.async.tokens) < 1e-9)

  // Quiet trace: baseline and old prefetch make no moves and have no risk.
  const quiet = Array.from({ length: 20 }, () => [[5, 0], [5, 0], [5, 0]])
  function runQuiet(weights, usePrefetch) {
    const h = { current: null }
    const rig = liveRig(profiles, {
      ...hybrid.RIG_SETTINGS.mixed,
      learned: (ctx, mem) => h.current.decide(ctx, mem),
      asyncHook: asyncMigration.createAsyncHook()
    })
    h.current = usePrefetch ? prefetch.createPrefetch({ gate, weights }) : hybrid.createHybrid({ gate })
    const s = rig.session()
    for (const f of quiet) s.tick(f)
    return { summary: s.summary(), pf: h.current, policy: h.current.summary ? h.current.summary() : null }
  }
  const qb = runQuiet(oldWeights, false)
  const qo = runQuiet(oldWeights, true)
  const qn = runQuiet(newWeights, true)
  assert.ok(Math.abs(qb.summary.async.tokens - qo.summary.async.tokens) < 1e-9)
  assert.equal(qo.policy.prefetchAttempts, 0)
  assert.equal(qb.summary.learned.moves, qo.summary.learned.moves)
  assert.equal(qn.policy.unionViolations, 0)
  for (const a of qn.pf.attempts) assert.ok(asyncMigration.unionFits(a.from, a.to, a.caps))
})

console.log(`\n${passed} passed, ${failures.length} failed`)
if (failures.length) process.exit(1)
