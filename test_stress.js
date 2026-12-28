'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const stress = require('./run_stress.js')
const hybrid = require('./hybrid.js')
const fineMigration = require('./fine_migration.js')
const asyncMigration = require('./async_migration.js')
const telemetry = require('./telemetry.js')

const setting = name => stress.SETTINGS.find(s => s.name === name)

test('stress constants and setting sweeps change one factor at a time', () => {
  assert.equal(stress.SECONDS, 60)
  assert.deepEqual(stress.PATTERNS, telemetry.TEST_PATTERNS)
  assert.equal(stress.PATTERNS.length, 5)
  assert.equal(stress.SEEDS.length, 100)
  assert.equal(stress.SEEDS[0], 2000001)
  assert.equal(stress.SEEDS[99], 2000100)
  assert.equal(stress.OLD_SEED_RANGE.first, 1500001)
  assert.equal(stress.OLD_SEED_RANGE.count, 402)
  assert.equal(stress.OLD_SEED_RANGE.first + stress.OLD_SEED_RANGE.count - 1, 1500402)
  assert.deepEqual(stress.SETTINGS.map(s => s.name), [
    'link3', 'link6', 'link12', 'link24',
    'contention50', 'contention75',
    'overhead2', 'overhead5', 'overhead10', 'overhead20'
  ])

  for (const [name, link] of [['link3', 3], ['link6', 6], ['link12', 12], ['link24', 24]]) {
    const s = setting(name)
    assert.equal(s.link, link)
    assert.equal(s.challengerExtraMs, 0)
    assert.equal(s.baselineExtraMs, 0)
    assert.deepEqual(stress.normalizedAsyncOptions(s), asyncMigration.DEFAULT_ASYNC_OPTIONS)
    const base = stress.effectiveRigSettings(s, 'default', 'baseline')
    const chal = stress.effectiveRigSettings(s, 'default', 'challenger')
    assert.deepEqual(base, chal)
    assert.equal(base.decisionMs, 2)
  }

  // Actual async contention options for both calls; adaptive model stays default.
  assert.equal(fineMigration.DEFAULT_COST_OPTIONS.costModel.contention, 0.25)
  for (const [name, contention] of [['contention50', 0.50], ['contention75', 0.75]]) {
    const s = setting(name)
    assert.equal(s.link, 12)
    assert.equal(s.challengerExtraMs, 0)
    const opts = stress.normalizedAsyncOptions(s)
    assert.deepEqual(opts, { ...asyncMigration.DEFAULT_ASYNC_OPTIONS, contention })
    assert.equal(stress.effectiveRigSettings(s, 'default', 'baseline').decisionMs, 2)
    assert.equal(stress.effectiveRigSettings(s, 'default', 'challenger').decisionMs, 2)
    assert.equal(fineMigration.DEFAULT_COST_OPTIONS.costModel.contention, 0.25)
  }

  // Extra controller overhead applies only to challenger decisionMs over 2 ms.
  for (const extra of [2, 5, 10, 20]) {
    const s = setting('overhead' + extra)
    assert.equal(s.link, 12)
    assert.equal(s.extraOverheadMs, extra)
    assert.equal(stress.normalizedAsyncOptions(s).contention, 0.25)
    const base = stress.effectiveRigSettings(s, 'default', 'baseline')
    const chal = stress.effectiveRigSettings(s, 'default', 'challenger')
    assert.equal(base.decisionMs, 2)
    assert.equal(chal.decisionMs, 2 + extra)
    assert.equal(base.link, chal.link)
    assert.deepEqual(base.cards, chal.cards)
  }

  // Same baseline settings across link12 default and all overhead settings.
  const base12 = stress.baselineSignature(setting('link12'), 'default')
  for (const extra of [2, 5, 10, 20])
    assert.equal(stress.baselineSignature(setting('overhead' + extra), 'default'), base12)
  assert.notEqual(stress.baselineSignature(setting('link3'), 'default'), base12)
  assert.notEqual(stress.baselineSignature(setting('contention50'), 'default'), base12)
  // Challenger overhead rig differs from default challenger rig and baseline rig.
  const chal12 = stress.rigSignature(setting('link12'), 'default', 'challenger')
  const chal20 = stress.rigSignature(setting('overhead20'), 'default', 'challenger')
  const base20 = stress.rigSignature(setting('overhead20'), 'default', 'baseline')
  assert.notEqual(chal20, chal12)
  assert.notEqual(chal20, base20)
})

test('break-even bracket interpolation and absent brackets', () => {
  const crossing = stress.computeBreakEven([
    { extraMs: 0, gainPct: 1.0 },
    { extraMs: 2, gainPct: 0.5 },
    { extraMs: 5, gainPct: -0.2 },
    { extraMs: 10, gainPct: -0.6 }
  ])
  assert.equal(crossing.exists, true)
  assert.equal(crossing.bracket.low.extraMs, 2)
  assert.equal(crossing.bracket.high.extraMs, 5)
  assert.equal(crossing.direction, 'positiveToNegative')
  assert.ok(Math.abs(crossing.interpolatedMs - (2 + 3 * 0.5 / 0.7)) < 1e-5)

  const allPositive = stress.computeBreakEven([
    { extraMs: 0, gainPct: 2 }, { extraMs: 2, gainPct: 1 }, { extraMs: 20, gainPct: 0.1 }
  ])
  assert.equal(allPositive.exists, false)
  assert.equal(allPositive.reason, 'allPositiveUpToMaxTestedOverhead')
  assert.equal(allPositive.bracket, null)

  const allNegative = stress.computeBreakEven([
    { extraMs: 0, gainPct: -2 }, { extraMs: 2, gainPct: -1 }
  ])
  assert.equal(allNegative.exists, false)
  assert.equal(allNegative.reason, 'allNegativeFromMinTestedOverhead')

  const exactZero = stress.computeBreakEven([
    { extraMs: 0, gainPct: 1 }, { extraMs: 5, gainPct: 0 }, { extraMs: 10, gainPct: -1 }
  ])
  assert.equal(exactZero.exists, true)
  assert.equal(exactZero.interpolatedMs, 5)
  assert.equal(exactZero.bracket.low.extraMs, 5)
  assert.equal(exactZero.bracket.high.extraMs, 5)
})

test('trace hash verification checks uniqueness and disjoint old seeds', () => {
  const patterns = ['random']
  const seconds = 3
  const newHashes = [2000001, 2000002].map(seed => {
    const frames = telemetry.generateTestEpisode('random', seed, 3, seconds)
    return telemetry.traceHash(frames)
  })
  const res = stress.verifyHashes({
    newHashes, patterns, seconds, oldSeedRange: { first: 1500001, count: 2 }, nSlots: 3
  })
  assert.equal(res.ok, true)
  assert.equal(res.newHashesUnique, true)
  assert.equal(res.uniqueNewTraceHashes, 2)
  assert.equal(res.oldSeeds.first, 1500001)
  assert.equal(res.oldSeeds.last, 1500002)
  assert.equal(res.oldTraceCount, 2)
  assert.equal(res.oldHashesUnique, true)
  assert.equal(res.overlapWithOldSeeds, 0)
  assert.equal(res.disjointFromOldSeeds, true)

  const duplicate = stress.verifyHashes({
    newHashes: [newHashes[0], newHashes[0]], patterns, seconds,
    oldSeedRange: { first: 1500001, count: 1 }, nSlots: 3
  })
  assert.equal(duplicate.newHashesUnique, false)
  assert.equal(duplicate.ok, false)

  const oldFrames = telemetry.generateTestEpisode('random', 1500001, 3, seconds)
  const overlap = stress.verifyHashes({
    newHashes: [telemetry.traceHash(oldFrames)], patterns, seconds,
    oldSeedRange: { first: 1500001, count: 1 }, nSlots: 3
  })
  assert.equal(overlap.overlapWithOldSeeds, 1)
  assert.equal(overlap.disjointFromOldSeeds, false)
  assert.equal(overlap.ok, false)
})

test('async summary invariant checker catches accounting errors', () => {
  const learned = { tokens: 900, moves: 2, gb: 1.5 }
  const good = {
    ticks: 4, tokens: 1000, baselineTokens: 900, overlapTokens: 100, rate: 250,
    overlapSeconds: 0.4, freeComputeSeconds: 2.6, setupSeconds: 0.2, syncSeconds: 0.1,
    fallbackBlockingSeconds: 0.1, checkSeconds: 0.6, pauseSeconds: 0, movesStarted: 2, gb: 1.5
  }
  assert.deepEqual(stress.checkAsyncSummary(good, learned, 4), [])
  const bad = { ...good, overlapTokens: 90, movesStarted: 3 }
  const errors = stress.checkAsyncSummary(bad, learned, 4)
  assert.ok(errors.some(e => e.label === 'tokensIdentity'))
  assert.ok(errors.some(e => e.label === 'movesParity'))
})

test('evaluator uses fresh policies, paired rigs/frames, baseline caching, and invariants', () => {
  const gate = hybrid.loadGate(stress.GATE_PATH)
  const frames = telemetry.generateTestEpisode('random', 2000001, 3, 6)
  const ev = stress.createEvaluator({ gate, configNames: ['default'], seconds: 6 })
  const r1 = ev.evaluateEpisode('random', 2000001, frames)
  assert.equal(r1.pairs.length, stress.SETTINGS.length)
  assert.equal(r1.sessionsRun, 16) // 6 unique baseline settings + 10 challenger sessions
  assert.equal(r1.baselineCacheHits, 4)
  assert.equal(ev.checks.sessionsChecked, 16)
  assert.equal(ev.checks.invariantViolations, 0)
  assert.equal(ev.checks.maxInvariantError < 1e-6, true)
  assert.equal(ev.checks.maxTimeAccountingError < 1e-7, true)
  assert.equal(ev.checks.maxBaselineParityError < 1e-9, true)
  assert.equal(ev.checks.maxMovesParityError, 0)

  const byName = Object.fromEntries(r1.pairs.map(p => [p.setting, p]))
  assert.deepEqual(byName.overhead2.baseline, byName.link12.baseline)
  assert.deepEqual(byName.overhead20.baseline, byName.link12.baseline)
  for (const p of r1.pairs) {
    for (const m of [p.baseline, p.challenger]) {
      assert.ok(Number.isFinite(m.tokens) && m.tokens >= 0)
      assert.ok(Number.isFinite(m.tokensPerSecond))
      assert.equal(m.seconds, 6)
      assert.ok(Number.isFinite(m.gb) && m.gb >= 0)
      assert.ok(Number.isInteger(m.moves) && m.moves >= 0)
      assert.ok(Number.isInteger(m.forced) && m.forced >= 0)
    }
  }

  // A second evaluation on the same rigs uses fresh policy objects and is
  // deterministic on the same frames.
  const r2 = ev.evaluateEpisode('random', 2000001, frames)
  assert.deepEqual(r2.pairs, r1.pairs)
  assert.equal(r2.sessionsRun, 16)
  assert.equal(r2.baselineCacheHits, 4)
  assert.equal(ev.checks.sessionsChecked, 32)
  assert.equal(ev.checks.invariantViolations, 0)
})

test('tiny end-to-end runStress completes counts, caching, and incremental results', async () => {
  const out = await stress.runStress({
    patterns: ['random'],
    seeds: [2000001],
    seconds: 4,
    configNames: ['default'],
    workerCount: 1,
    oldSeeds: { first: 1500001, count: 1 },
    resultsPath: null,
    incremental: true,
    quiet: true
  })
  assert.equal(out.meta.status, 'complete')
  assert.equal(out.meta.ok, true)
  assert.equal(out.verification.ok, true)
  assert.equal(out.checks.ok, true)
  assert.equal(out.verification.counts.ok, true)
  assert.equal(out.verification.counts.pairedComparisons, 10)
  assert.equal(out.verification.counts.independentSessionsExecuted, 16)
  assert.equal(out.verification.counts.baselineCacheHits, 4)
  assert.equal(out.checks.sessionsChecked, 16)
  assert.equal(out.verification.newHashesUnique, true)
  assert.equal(out.verification.overlapWithOldSeeds, 0)
  assert.equal(out.results.settings.link12.overall.n, 1)
  assert.equal(out.results.settings.overhead20.overall.n, 1)
  assert.deepEqual(
    out.results.settings.overhead20.overall.totalAsyncTokens.baseline,
    out.results.settings.link12.overall.totalAsyncTokens.baseline
  )
  assert.ok(out.breakEvenOverhead && typeof out.breakEvenOverhead.overall.exists === 'boolean')
})
