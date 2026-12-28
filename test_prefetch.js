'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const path = require('node:path')
const { liveRig, profiles } = require('./run_live.js')
const learning = require('./learning.js')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const prefetch = require('./prefetch.js')

const GATE_PATH = path.join(__dirname, 'hybrid_gate.json')
const GATE = hybrid.loadGate(GATE_PATH)

function makeRig(settings, holder) {
  const rig = liveRig(profiles, {
    ...settings,
    learned: (ctx, mem) => holder.current.decide(ctx, mem),
    asyncHook: asyncMigration.createAsyncHook()
  })
  return { rig, holder }
}

function runTrace(rigWrap, frames, policy) {
  rigWrap.holder.current = policy
  const session = rigWrap.rig.session()
  const ticks = []
  for (const frame of frames) ticks.push(session.tick(frame))
  return { ticks, summary: session.summary() }
}

// Locate a small dev trace (separate from all training/previous/final seeds)
// on which the frozen default prefetch policy actually issues a prefetch.
function findPrefetchRun() {
  const framesByKey = new Map()
  for (const pattern of ['cascade', 'migration', 'random', 'variable']) {
    for (let seed = 7001; seed <= 7040; seed++) {
      const frames = learning.generateEpisode(pattern, seed, 3, learning.evalFrame, 60)
      for (const [name, settings] of [['default', {}], ['mixed', hybrid.RIG_SETTINGS.mixed]]) {
        const holder = { current: null }
        const rig = makeRig(settings, holder)
        const policy = prefetch.createPrefetch({ gate: GATE })
        const out = runTrace(rig, frames, policy)
        if (policy.attempts.length > 0) {
          return { pattern, seed, config: name, frames, policy, ...out }
        }
      }
    }
  }
  throw Error('No prefetch-triggering dev trace found')
}

const TRIGGER = findPrefetchRun()

test('prefix causality: prefetch decisions depend only on current and past observations', () => {
  const firstPrefetchSecond = TRIGGER.policy.attempts[0].second
  const prefixLen = Math.min(60, firstPrefetchSecond + 5)
  const holder = { current: null }
  const rig = makeRig(
    TRIGGER.config === 'mixed' ? hybrid.RIG_SETTINGS.mixed : {}, holder)
  const prefixPolicy = prefetch.createPrefetch({ gate: GATE })
  const prefixOut = runTrace(rig, TRIGGER.frames.slice(0, prefixLen), prefixPolicy)

  // Same policy state up to prefixLen: decisions, placements, reasons, async
  // accounting and recorded prefetch attempts must match the full run exactly.
  for (let t = 0; t < prefixLen; t++) {
    assert.deepEqual(prefixOut.ticks[t].learned, TRIGGER.ticks[t].learned, `learned tick ${t}`)
    assert.deepEqual(prefixOut.ticks[t].async, TRIGGER.ticks[t].async, `async tick ${t}`)
  }
  assert.deepEqual(
    prefixPolicy.attempts,
    TRIGGER.policy.attempts.filter(a => a.second <= prefixLen))
  assert.ok(prefixPolicy.attempts.length >= 1, 'prefix includes a prefetch attempt')
  assert.ok(Math.abs(prefixOut.summary.async.tokens -
    (prefixOut.summary.async.baselineTokens + prefixOut.summary.async.overlapTokens)) < 1e-6)

  // Changing only frames after the prefix must not change the prefix decisions.
  const altered = TRIGGER.frames.slice(0, prefixLen).concat(
    TRIGGER.frames.slice(prefixLen).map((f, i) => [[(f[0][0] + 7 * (i + 1)) % 90, f[0][1]],
      [(f[1][0] + 11) % 90, f[1][1]], [(f[2][0] + 13) % 90, f[2][1]]]))
  const holder2 = { current: null }
  const rig2 = makeRig(
    TRIGGER.config === 'mixed' ? hybrid.RIG_SETTINGS.mixed : {}, holder2)
  const policy2 = prefetch.createPrefetch({ gate: GATE })
  const alteredOut = runTrace(rig2, altered, policy2)
  for (let t = 0; t < prefixLen; t++) {
    assert.deepEqual(alteredOut.ticks[t].learned, TRIGGER.ticks[t].learned)
    assert.deepEqual(alteredOut.ticks[t].async, TRIGGER.ticks[t].async)
  }
  assert.deepEqual(policy2.attempts.filter(a => a.second <= prefixLen),
    prefixPolicy.attempts)
})

test('safe prefetch: per-slot union, feasibility, and normal async costs on every attempt', () => {
  const p = TRIGGER.policy
  assert.ok(p.attempts.length > 0)
  assert.equal(p.stats.unionViolations, 0)
  assert.equal(p.stats.prefetchAttempts, p.attempts.length)
  assert.equal(p.summary().hybrid !== undefined, true)

  let lastSecond = -Infinity
  for (const a of p.attempts) {
    assert.ok(a.second > lastSecond, 'attempts are ordered')
    lastSecond = a.second
    assert.equal(a.unionSafe, true)
    assert.ok(asyncMigration.unionFits(a.from, a.to, a.caps),
      'old/new per-slot union fits current caps')
    assert.ok(a.to.every((n, i) => n <= a.caps[i]), 'target fits current caps')
    assert.ok(a.to.every((n, i) => n <= a.projCaps[i]), 'target fits projected caps')
    assert.ok(a.from.some((n, i) => n !== a.to[i]), 'prefetch changes placement')
    assert.ok(a.costSec > 0 && a.layers > 0, 'copy cost/layers present')
    assert.ok(a.speedRatio >= p.options.minSpeedRatio - 1e-9, 'slow-split guard held')
    assert.ok(a.predLoss.every(v => Number.isFinite(v)))
    assert.ok(a.predictedRisk >= 1)
  }
  assert.deepEqual(
    prefetch.unionSafeForPrefetch(
      { layers: [32, 16, 16] }, { layers: [24, 16, 24] }, [32, 24, 24]),
    asyncMigration.unionFits([32, 16, 16], [24, 16, 24], [32, 24, 24]))
  assert.equal(prefetch.unionSafeForPrefetch(
    { layers: [32, 16, 16] }, { layers: [24, 16, 24] }, [32, 23, 24]), false)

  const prefTicks = TRIGGER.ticks.filter(t => t.learned.reason === 'prefetch')
  assert.equal(prefTicks.length, p.attempts.length,
    'every wrapper attempt is executed as a normal non-forced prefetch move')
  for (const t of prefTicks) {
    assert.ok(t.learned.moved > 0 && t.learned.gb > 0)
    assert.ok(!t.async.fallback.includes('forced'), 'prefetch start is not a forced fallback')
    assert.ok(!t.async.fallback.includes('staging'), 'prefetch start has a safe union')
  }

  const s = TRIGGER.summary.async
  assert.ok(Math.abs(s.tokens - (s.baselineTokens + s.overlapTokens)) < 1e-6)
  assert.equal(s.movesStarted, TRIGGER.summary.learned.moves)
  const timeSum = s.overlapSeconds + s.freeComputeSeconds + s.setupSeconds +
    s.syncSeconds + s.fallbackBlockingSeconds + s.checkSeconds + s.pauseSeconds
  assert.ok(Math.abs(timeSum - s.ticks) < 1e-7)
  assert.ok(s.setupSeconds > 0 && s.syncSeconds > 0,
    'existing async hook charges setup and sync tails')
  assert.ok(s.overlapSeconds > 0 && s.overlapTokens > 0,
    'transfer overlaps compute at the old placement with contention')
})

test('disabled parity: wrapper with enabled=false is identical to frozen hybrid', () => {
  const patterns = ['cascade', 'migration', 'random']
  let checkedRuns = 0, checkedTicks = 0
  for (const pattern of patterns) {
    for (const seed of [7001, 7002]) {
      const frames = learning.generateEpisode(pattern, seed, 3, learning.evalFrame, 60)
      for (const [name, settings] of [['default', {}], ['mixed', hybrid.RIG_SETTINGS.mixed]]) {
        const baseHolder = { current: null }
        const baseRig = makeRig(settings, baseHolder)
        const basePolicy = hybrid.createHybrid({ gate: GATE })
        const baseOut = runTrace(baseRig, frames, basePolicy)

        const offHolder = { current: null }
        const offRig = makeRig(settings, offHolder)
        const offPolicy = prefetch.createPrefetch({ gate: GATE, options: { enabled: false } })
        const offOut = runTrace(offRig, frames, offPolicy)

        assert.equal(offPolicy.attempts.length, 0)
        assert.equal(offPolicy.stats.prefetchAttempts, 0)
        assert.equal(offPolicy.stats.skipped.disabled, offPolicy.stats.ticks)
        assert.ok(offPolicy.stats.ticks > 0)
        for (let t = 0; t < frames.length; t++) {
          assert.deepEqual(offOut.ticks[t].learned, baseOut.ticks[t].learned,
            `disabled parity ${name}/${pattern}/${seed} tick ${t}`)
          assert.deepEqual(offOut.ticks[t].async, baseOut.ticks[t].async)
          assert.deepEqual(offOut.ticks[t].caps, baseOut.ticks[t].caps)
        }
        assert.deepEqual(offOut.summary.async, baseOut.summary.async)
        assert.equal(offOut.summary.async.tokens, baseOut.summary.async.tokens)
        checkedRuns++; checkedTicks += frames.length
      }
    }
  }
  assert.equal(checkedRuns, 12)
  assert.ok(checkedTicks === 12 * 60)

  // Input validation and schema guard are fail-fast.
  assert.throws(() => prefetch.createPrefetch({ gate: GATE, options: { enabled: 'yes' } }))
  assert.throws(() => prefetch.createPrefetch({ gate: GATE, weights: { pressure: { features: [], weights: [] } } }))
})
