'use strict'
// Retrain the 6s future peak lost-layer pressure predictor on synthetic
// telemetry traces, freeze telemetry_weights.json, then compare three
// independent sessions on identical frames:
//   1. baseline: frozen hybrid, no prefetch
//   2. old prefetch: prefetch.createPrefetch({gate}) with learned_weights.json
//   3. retrained prefetch: prefetch.createPrefetch({gate, weights: telemetry_weights.json})
// All three use async_migration.createAsyncHook() defaults and report
// async summary.tokens / rates (never the blocking learned totals).
const fs = require('node:fs')
const path = require('node:path')
const { liveRig, profiles } = require('./run_live.js')
const learning = require('./learning.js')
const learnedWeights = require('./learned_weights.json')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const prefetch = require('./prefetch.js')
const telemetry = require('./telemetry.js')

const GATE_PATH = path.join(__dirname, 'hybrid_gate.json')
const OLD_WEIGHTS_PATH = path.join(__dirname, 'learned_weights.json')
const WEIGHTS_PATH = path.join(__dirname, 'telemetry_weights.json')
const RESULTS_PATH = path.join(__dirname, 'telemetry_results.json')

const SECONDS = 60
const TRAIN_SEEDS_PER_CONFIG = 100
const TRAIN_SEED_RANGES = {
  default: { first: 300001, count: TRAIN_SEEDS_PER_CONFIG },
  mixed: { first: 400001, count: TRAIN_SEEDS_PER_CONFIG }
}
const TEST_PATTERNS = telemetry.TEST_PATTERNS.slice()
const HELD_OUT_PATTERNS = telemetry.HELD_OUT_PATTERNS.slice()
const TEST_SEEDS = Array.from({ length: 400 }, (_, i) => 900001 + i) // 900001..900400
const CONFIGS = [['default', {}], ['mixed', hybrid.RIG_SETTINGS.mixed]]

function rnd(x, d = 6) {
  if (!Number.isFinite(x)) return 0
  const v = Number(x.toFixed(d))
  return Object.is(v, -0) ? 0 : v
}

function buildTrainingEpisodes() {
  const episodes = []
  for (const [config] of CONFIGS) {
    const range = TRAIN_SEED_RANGES[config]
    for (const pattern of telemetry.TRAIN_PATTERNS)
      for (let i = 0; i < range.count; i++)
        episodes.push({ config, pattern, seed: range.first + i })
  }
  return episodes
}

function createTrainingRigs() {
  const rigs = {}
  for (const [name, settings] of CONFIGS)
    rigs[name] = liveRig(profiles, { ...settings })
  return rigs
}

function freezeWeights({ seconds = SECONDS, ridge = 1e-3 } = {}) {
  const episodes = buildTrainingEpisodes()
  const rigs = createTrainingRigs()
  const trained = telemetry.trainTelemetryPressure({
    episodes, rigs, seconds, ridge, returnHashes: true
  })
  if (!trained.traceHashes || trained.traceHashes.size < 1000)
    throw Error('Training traces must be >=1000 distinct: ' + (trained.traceHashes && trained.traceHashes.size))
  const weights = {
    version: 4,
    pressureH: telemetry.PRESSURE_H,
    moveW: learning.MOVE_W,
    pressure: trained.pressure,
    // Kept structurally compatible with learned_weights.json. The hybrid policy
    // remains frozen; only the pressure predictor above is retrained.
    move: JSON.parse(JSON.stringify(learnedWeights.move)),
    forced: JSON.parse(JSON.stringify(learnedWeights.forced)),
    shortlist: JSON.parse(JSON.stringify(learnedWeights.shortlist)),
    telemetry: {
      synthetic: true,
      notRealHardware: true,
      featureSchema: 'learning.PRESSURE_FEATURES',
      horizonSec: telemetry.PRESSURE_H,
      ridge,
      seconds,
      patterns: telemetry.TRAIN_PATTERNS.slice(),
      configs: CONFIGS.map(([name]) => name),
      seedRanges: JSON.parse(JSON.stringify(TRAIN_SEED_RANGES)),
      episodes: trained.training.episodes,
      samples: trained.training.samples,
      uniqueTraceHashes: trained.traceHashes.size
    },
    training: {
      episodes: trained.training.episodes,
      pressureEpisodes: trained.training.episodes,
      pressureSamples: trained.training.samples,
      patterns: telemetry.TRAIN_PATTERNS.slice(),
      configs: CONFIGS.map(([name]) => name),
      seconds,
      seedRanges: JSON.parse(JSON.stringify(TRAIN_SEED_RANGES)),
      ridge,
      synthetic: true
    }
  }
  return { weights, traceHashes: trained.traceHashes, training: trained.training }
}

function loadFrozenWeights(file = WEIGHTS_PATH) {
  const weights = JSON.parse(fs.readFileSync(file, 'utf8'))
  if (!weights || !weights.pressure || !Array.isArray(weights.pressure.weights))
    throw Error('Frozen telemetry weights missing pressure model')
  if (!Array.isArray(weights.pressure.features) ||
      weights.pressure.features.length !== weights.pressure.weights.length)
    throw Error('Invalid frozen telemetry pressure model')
  if (weights.pressure.features.join(',') !== learning.PRESSURE_FEATURES.join(','))
    throw Error('Telemetry pressure feature schema mismatch')
  if (weights.pressure.horizon !== learning.PRESSURE_H)
    throw Error('Telemetry pressure horizon mismatch')
  if (!weights.telemetry || weights.telemetry.synthetic !== true || weights.telemetry.notRealHardware !== true)
    throw Error('Frozen weights missing synthetic/not-real-hardware metadata')
  if (!(weights.telemetry.episodes >= 1000))
    throw Error('Frozen weights trained on fewer than 1000 traces')
  return weights
}

function oldTrainingHashes(seconds) {
  const hashes = new Set()
  const t = learnedWeights.training
  if (!t || !t.patterns) return hashes
  const first = t.seedFirst ?? 1
  const last = t.seedLast ?? (Array.isArray(t.seeds) ? t.seeds[t.seeds.length - 1] : 200)
  const seeds = Array.isArray(t.seeds) ? t.seeds : Array.from({ length: Math.max(0, last - first + 1) }, (_, i) => first + i)
  const sec = Math.min(t.seconds || 90, seconds)
  for (const pattern of t.patterns)
    for (const seed of seeds)
      hashes.add(telemetry.traceHash(learning.generateEpisode(pattern, seed, 3, learning.trainingFrame, sec)))
  return hashes
}

function trainingHashesFor(seconds, episodes = buildTrainingEpisodes()) {
  const hashes = new Set()
  for (const ep of episodes)
    hashes.add(telemetry.traceHash(telemetry.generateTrainingEpisode(ep.pattern, ep.seed, 3, seconds)))
  return hashes
}

function emptyThroughputBucket() {
  return {
    n: 0,
    tokens: { base: 0, old: 0, ret: 0 },
    rates: { base: 0, old: 0, ret: 0 },
    pair: {
      retVsBase: { wins: 0, ties: 0, losses: 0, sumPct: 0 },
      retVsOld: { wins: 0, ties: 0, losses: 0, sumPct: 0 },
      oldVsBase: { wins: 0, ties: 0, losses: 0, sumPct: 0 }
    },
    forced: { base: 0, old: 0, ret: 0 },
    forcedGb: { base: 0, old: 0, ret: 0 },
    pressureFallback: { base: 0, old: 0, ret: 0 },
    stagingFallback: { base: 0, old: 0, ret: 0 },
    shortFallback: { base: 0, old: 0, ret: 0 },
    moves: { base: 0, old: 0, ret: 0 },
    gb: { base: 0, old: 0, ret: 0 },
    attempts: { old: 0, ret: 0 },
    attemptLayers: { old: 0, ret: 0 },
    attemptGb: { old: 0, ret: 0 },
    asyncOverlap: { base: 0, old: 0, ret: 0 }
  }
}

function pairClassify(bucket, a, b) {
  const diff = a - b
  if (diff > 1e-9) bucket.wins++
  else if (diff < -1e-9) bucket.losses++
  else bucket.ties++
  bucket.sumPct += b > 0 ? 100 * (a / b - 1) : 0
}
function addThroughputRun(b, run) {
  b.n++
  b.tokens.base += run.base.tokens; b.tokens.old += run.old.tokens; b.tokens.ret += run.ret.tokens
  b.rates.base += run.base.rate; b.rates.old += run.old.rate; b.rates.ret += run.ret.rate
  pairClassify(b.pair.retVsBase, run.ret.tokens, run.base.tokens)
  pairClassify(b.pair.retVsOld, run.ret.tokens, run.old.tokens)
  pairClassify(b.pair.oldVsBase, run.old.tokens, run.base.tokens)
  b.forced.base += run.base.forced; b.forced.old += run.old.forced; b.forced.ret += run.ret.forced
  b.forcedGb.base += run.base.forcedGb; b.forcedGb.old += run.old.forcedGb
  b.forcedGb.ret += run.ret.forcedGb
  b.pressureFallback.base += run.base.pressure; b.pressureFallback.old += run.old.pressure
  b.pressureFallback.ret += run.ret.pressure
  b.stagingFallback.base += run.base.staging; b.stagingFallback.old += run.old.staging
  b.stagingFallback.ret += run.ret.staging
  b.shortFallback.base += run.base.short; b.shortFallback.old += run.old.short
  b.shortFallback.ret += run.ret.short
  b.moves.base += run.base.moves; b.moves.old += run.old.moves; b.moves.ret += run.ret.moves
  b.gb.base += run.base.gb; b.gb.old += run.old.gb; b.gb.ret += run.ret.gb
  b.attempts.old += run.old.attempts; b.attempts.ret += run.ret.attempts
  b.attemptLayers.old += run.old.attemptLayers; b.attemptLayers.ret += run.ret.attemptLayers
  b.attemptGb.old += run.old.attemptGb; b.attemptGb.ret += run.ret.attemptGb
  b.asyncOverlap.base += run.base.overlap; b.asyncOverlap.old += run.old.overlap
  b.asyncOverlap.ret += run.ret.overlap
}
function finalizePair(p, n) {
  return {
    wins: p.wins, ties: p.ties, losses: p.losses,
    meanPairedGainPct: rnd(p.sumPct / (n || 1), 4)
  }
}
function finalizePairRatio(p, aTokens, bTokens, n) {
  return {
    ratio: rnd(bTokens > 0 ? aTokens / bTokens : 0, 6),
    gainPct: rnd(bTokens > 0 ? 100 * (aTokens / bTokens - 1) : 0, 4),
    wins: p.wins, ties: p.ties, losses: p.losses,
    meanPairedGainPct: rnd(p.sumPct / (n || 1), 4)
  }
}
function finalizeThroughput(b) {
  const n = b.n || 1
  const mean = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, rnd(v / n, 6)]))
  return {
    n: b.n,
    throughput: {
      baseline: { rate: rnd(b.rates.base / n, 6), tokens: rnd(b.tokens.base / n, 4) },
      old: { rate: rnd(b.rates.old / n, 6), tokens: rnd(b.tokens.old / n, 4) },
      retrained: { rate: rnd(b.rates.ret / n, 6), tokens: rnd(b.tokens.ret / n, 4) },
      retrainedVsBaseline: {
        ...finalizePairRatio(b.pair.retVsBase, b.tokens.ret, b.tokens.base, n),
        ratio: rnd(b.tokens.base > 0 ? b.tokens.ret / b.tokens.base : 0, 6),
        gainPct: rnd(b.tokens.base > 0 ? 100 * (b.tokens.ret / b.tokens.base - 1) : 0, 4),
        wins: b.pair.retVsBase.wins, ties: b.pair.retVsBase.ties, losses: b.pair.retVsBase.losses,
        meanPairedGainPct: rnd(b.pair.retVsBase.sumPct / n, 4)
      },
      retrainedVsOld: {
        ratio: rnd(b.tokens.old > 0 ? b.tokens.ret / b.tokens.old : 0, 6),
        gainPct: rnd(b.tokens.old > 0 ? 100 * (b.tokens.ret / b.tokens.old - 1) : 0, 4),
        wins: b.pair.retVsOld.wins, ties: b.pair.retVsOld.ties, losses: b.pair.retVsOld.losses,
        meanPairedGainPct: rnd(b.pair.retVsOld.sumPct / n, 4)
      },
      oldVsBaseline: {
        ratio: rnd(b.tokens.base > 0 ? b.tokens.old / b.tokens.base : 0, 6),
        gainPct: rnd(b.tokens.base > 0 ? 100 * (b.tokens.old / b.tokens.base - 1) : 0, 4),
        wins: b.pair.oldVsBase.wins, ties: b.pair.oldVsBase.ties, losses: b.pair.oldVsBase.losses,
        meanPairedGainPct: rnd(b.pair.oldVsBase.sumPct / n, 4)
      }
    },
    forcedMoves: {
      baseline: b.forced.base, old: b.forced.old, retrained: b.forced.ret,
      netReductionRetrainedVsBaseline: b.forced.base - b.forced.ret,
      netReductionRetrainedVsOld: b.forced.old - b.forced.ret,
      netReductionPctRetrainedVsBaseline: rnd(b.forced.base > 0 ? 100 * (b.forced.base - b.forced.ret) / b.forced.base : 0, 4),
      netReductionPctRetrainedVsOld: rnd(b.forced.old > 0 ? 100 * (b.forced.old - b.forced.ret) / b.forced.old : 0, 4),
      perRun: { baseline: rnd(b.forced.base / n, 4), old: rnd(b.forced.old / n, 4), retrained: rnd(b.forced.ret / n, 4) }
    },
    forcedGb: {
      baseline: rnd(b.forcedGb.base, 4), old: rnd(b.forcedGb.old, 4), retrained: rnd(b.forcedGb.ret, 4),
      netReductionRetrainedVsBaseline: rnd(b.forcedGb.base - b.forcedGb.ret, 4),
      netReductionRetrainedVsOld: rnd(b.forcedGb.old - b.forcedGb.ret, 4),
      netReductionPctRetrainedVsBaseline: rnd(b.forcedGb.base > 0 ? 100 * (b.forcedGb.base - b.forcedGb.ret) / b.forcedGb.base : 0, 4),
      netReductionPctRetrainedVsOld: rnd(b.forcedGb.old > 0 ? 100 * (b.forcedGb.old - b.forcedGb.ret) / b.forcedGb.old : 0, 4)
    },
    totalMoves: {
      baseline: b.moves.base, old: b.moves.old, retrained: b.moves.ret,
      perRun: mean(b.moves),
      extraRetrainedVsBaseline: b.moves.ret - b.moves.base,
      extraRetrainedVsOld: b.moves.ret - b.moves.old
    },
    totalGb: {
      baseline: rnd(b.gb.base, 4), old: rnd(b.gb.old, 4), retrained: rnd(b.gb.ret, 4),
      perRun: {
        baseline: rnd(b.gb.base / n, 4), old: rnd(b.gb.old / n, 4), retrained: rnd(b.gb.ret / n, 4)
      },
      extraRetrainedVsBaseline: rnd(b.gb.ret - b.gb.base, 4),
      extraRetrainedVsOld: rnd(b.gb.ret - b.gb.old, 4)
    },
    prefetchAttempts: {
      old: { total: b.attempts.old, perRun: rnd(b.attempts.old / n, 4), layers: b.attemptLayers.old, gb: rnd(b.attemptGb.old, 4) },
      retrained: { total: b.attempts.ret, perRun: rnd(b.attempts.ret / n, 4), layers: b.attemptLayers.ret, gb: rnd(b.attemptGb.ret, 4) }
    },
    asyncOverlapTokens: {
      baseline: rnd(b.asyncOverlap.base, 4), old: rnd(b.asyncOverlap.old, 4), retrained: rnd(b.asyncOverlap.ret, 4)
    },
    fallbacks: {
      midCopyPressure: { baseline: b.pressureFallback.base, old: b.pressureFallback.old, retrained: b.pressureFallback.ret },
      staging: { baseline: b.stagingFallback.base, old: b.stagingFallback.old, retrained: b.stagingFallback.ret },
      short: { baseline: b.shortFallback.base, old: b.shortFallback.old, retrained: b.shortFallback.ret }
    }
  }
}

function emptyForecastBucket() {
  return { n: 0, oldAbs: 0, oldSq: 0, newAbs: 0, newSq: 0, persistAbs: 0, persistSq: 0 }
}
function finalizeForecast(b) {
  const n = b.n || 1
  const mae = (a) => a / n
  const rmse = (s) => Math.sqrt(s / n)
  const oldMae = mae(b.oldAbs), newMae = mae(b.newAbs), pMae = mae(b.persistAbs)
  const oldRmse = rmse(b.oldSq), newRmse = rmse(b.newSq), pRmse = rmse(b.persistSq)
  const imp = (a, base) => base > 0 ? 100 * (1 - a / base) : (a === 0 ? 0 : -100)
  return {
    predictions: b.n,
    horizonSec: telemetry.PRESSURE_H,
    unit: 'lost layers',
    retrained: { mae: rnd(newMae, 6), rmse: rnd(newRmse, 6) },
    old: { mae: rnd(oldMae, 6), rmse: rnd(oldRmse, 6) },
    persistence: { mae: rnd(pMae, 6), rmse: rnd(pRmse, 6) },
    improvementPct: {
      retrainedVsOldMae: rnd(imp(newMae, oldMae), 4),
      retrainedVsOldRmse: rnd(imp(newRmse, oldRmse), 4),
      retrainedVsPersistenceMae: rnd(imp(newMae, pMae), 4),
      retrainedVsPersistenceRmse: rnd(imp(newRmse, pRmse), 4),
      oldVsPersistenceMae: rnd(imp(oldMae, pMae), 4),
      oldVsPersistenceRmse: rnd(imp(oldRmse, pRmse), 4)
    }
  }
}

const POLICY_TOTAL_KEYS = ['ticks', 'hybridMoves', 'prefetchAttempts', 'prefetchLayers',
  'prefetchGb', 'forecastRiskTicks', 'riskTicks', 'unionViolations']

function runBenchmark({ gate = hybrid.loadGate(GATE_PATH), newWeights = loadFrozenWeights(),
  seconds = SECONDS, oldWeights = learnedWeights } = {}) {
  const rigs = {}
  for (const [name, settings] of CONFIGS) {
    const baseHolder = { current: null }, oldHolder = { current: null }, newHolder = { current: null }
    const baseRig = liveRig(profiles, { ...settings, learned: (ctx, mem) => baseHolder.current.decide(ctx, mem), asyncHook: asyncMigration.createAsyncHook() })
    const oldRig = liveRig(profiles, { ...settings, learned: (ctx, mem) => oldHolder.current.decide(ctx, mem), asyncHook: asyncMigration.createAsyncHook() })
    const newRig = liveRig(profiles, { ...settings, learned: (ctx, mem) => newHolder.current.decide(ctx, mem), asyncHook: asyncMigration.createAsyncHook() })
    rigs[name] = { baseRig, oldRig, newRig, baseHolder, oldHolder, newHolder }
  }
  const nSlots = rigs.default.baseRig.options.cards.length

  // Verification hashes: test uniqueness and disjointness from our training
  // traces and from the old learned_weights training traces.
  const trainEpisodes = buildTrainingEpisodes()
  const trainHashes = trainingHashesFor(seconds, trainEpisodes)
  const oldTrainHashes = oldTrainingHashes(seconds)
  const evalHashes = new Set()

  const overall = emptyThroughputBucket()
  const byRig = {}, byPattern = {}, byRigPattern = {}
  for (const [name] of CONFIGS) byRig[name] = emptyThroughputBucket()
  for (const pattern of TEST_PATTERNS) byPattern[pattern] = emptyThroughputBucket()
  for (const [name] of CONFIGS) for (const pattern of TEST_PATTERNS)
    byRigPattern[`${name}:${pattern}`] = emptyThroughputBucket()

  const fOverall = emptyForecastBucket()
  const fByRig = {}, fByPattern = {}, fByRigPattern = {}
  for (const [name] of CONFIGS) fByRig[name] = emptyForecastBucket()
  for (const pattern of TEST_PATTERNS) fByPattern[pattern] = emptyForecastBucket()
  for (const [name] of CONFIGS) for (const pattern of TEST_PATTERNS)
    fByRigPattern[`${name}:${pattern}`] = emptyForecastBucket()

  const policyTotals = {
    old: Object.fromEntries(POLICY_TOTAL_KEYS.map(k => [k, 0])),
    retrained: Object.fromEntries(POLICY_TOTAL_KEYS.map(k => [k, 0]))
  }
  const skippedTotals = { old: {}, retrained: {} }
  const checks = {
    pairedComparisons: 0,
    independentSessions: 0,
    prefetchAttemptsChecked: 0,
    unsafePrefetchAttempts: 0,
    unionViolations: 0,
    prefetchReasonTicksOld: 0,
    prefetchReasonTicksRetrained: 0,
    prefetchReasonMismatchOld: 0,
    prefetchReasonMismatchRetrained: 0,
    attemptSummaryMismatchOld: 0,
    attemptSummaryMismatchRetrained: 0,
    maxInvariantError: 0,
    maxTimeAccountingError: 0,
    maxBaselineParityError: 0,
    maxRateError: 0,
    maxMovesParityError: 0
  }

  function addForecast(bucket, oldPred, newPred, persist, actual) {
    bucket.n++
    bucket.oldAbs += Math.abs(oldPred - actual); bucket.oldSq += (oldPred - actual) ** 2
    bucket.newAbs += Math.abs(newPred - actual); bucket.newSq += (newPred - actual) ** 2
    bucket.persistAbs += Math.abs(persist - actual); bucket.persistSq += (persist - actual) ** 2
  }

  function checkAsync(s, learnedState) {
    checks.maxInvariantError = Math.max(checks.maxInvariantError,
      Math.abs(s.tokens - (s.baselineTokens + s.overlapTokens)))
    const timeSum = s.overlapSeconds + s.freeComputeSeconds + s.setupSeconds +
      s.syncSeconds + s.fallbackBlockingSeconds + s.checkSeconds + s.pauseSeconds
    checks.maxTimeAccountingError = Math.max(checks.maxTimeAccountingError, Math.abs(timeSum - s.ticks))
    checks.maxRateError = Math.max(checks.maxRateError, Math.abs(s.rate - s.tokens / seconds))
    checks.maxBaselineParityError = Math.max(checks.maxBaselineParityError,
      Math.abs(s.baselineTokens - learnedState.tokens))
    checks.maxMovesParityError = Math.max(checks.maxMovesParityError,
      Math.abs(s.movesStarted - learnedState.moves))
  }

  function checkPrefetch(policy, pf, reasonTicks, label) {
    if (pf.prefetchAttempts !== policy.attempts.length)
      checks['attemptSummaryMismatch' + label]++
    if (reasonTicks !== pf.prefetchAttempts)
      checks['prefetchReasonMismatch' + label]++
    checks.unionViolations += pf.unionViolations
    for (const a of policy.attempts) {
      checks.prefetchAttemptsChecked++
      const safeUnion = asyncMigration.unionFits(a.from, a.to, a.caps)
      const fitsNow = a.to.every((n, i) => n <= a.caps[i])
      const fitsProj = a.to.every((n, i) => n <= a.projCaps[i])
      if (!a.unionSafe || !safeUnion || !fitsNow || !fitsProj) checks.unsafePrefetchAttempts++
    }
    const lk = label.toLowerCase()
    const keys = Object.keys(pf.skipped)
    for (const k of keys) skippedTotals[lk][k] = (skippedTotals[lk][k] || 0) + (pf.skipped[k] || 0)
    for (const k of POLICY_TOTAL_KEYS) policyTotals[lk][k] += pf[k] || 0
  }

  for (const pattern of TEST_PATTERNS) {
    for (const seed of TEST_SEEDS) {
      const frames = telemetry.generateTestEpisode(pattern, seed, nSlots, seconds)
      evalHashes.add(telemetry.traceHash(frames))
      for (const [configName] of CONFIGS) {
        const r = rigs[configName]
        const basePolicy = hybrid.createHybrid({ gate })
        const oldPolicy = prefetch.createPrefetch({ gate })
        const newPolicy = prefetch.createPrefetch({ gate, weights: newWeights })
        r.baseHolder.current = basePolicy; r.oldHolder.current = oldPolicy; r.newHolder.current = newPolicy
        const bSession = r.baseRig.session(), oSession = r.oldRig.session(), nSession = r.newRig.session()
        const capsAll = frames.map(f => learning.capsForFrame(r.baseRig, f))
        const baseCaps = r.baseRig.caps
        const history = []
        let prevLoads = null, prevCaps = null, stable = 0
        let baseForcedGb = 0, oldForcedGb = 0, retForcedGb = 0
        let oldPrefetchReasonTicks = 0, newPrefetchReasonTicks = 0
        for (let t = 0; t < seconds; t++) {
          const frame = frames[t]
          const br = bSession.tick(frame), orr = oSession.tick(frame), nr = nSession.tick(frame)
          if (br.learned.reason === 'VRAM') baseForcedGb += br.learned.gb
          if (orr.learned.reason === 'VRAM') oldForcedGb += orr.learned.gb
          if (nr.learned.reason === 'VRAM') retForcedGb += nr.learned.gb
          if (orr.learned.reason === 'prefetch') oldPrefetchReasonTicks++
          if (nr.learned.reason === 'prefetch') newPrefetchReasonTicks++

          // Causal history identical to live_engine.js; future caps are used
          // only after this block to score the forecast label.
          stable = telemetry.stableStep(prevLoads, prevCaps, frame, capsAll[t], stable)
          history.push(telemetry.historyEntry(frame, capsAll[t], t, stable))
          if (history.length > 48) history.shift()
          prevLoads = frame.map(x => x[0]); prevCaps = capsAll[t]
          if (t + telemetry.PRESSURE_H < seconds) {
            const feats = learning.pressureFeatureMatrix(history, baseCaps)
            const cur = history[history.length - 1]
            for (let i = 0; i < baseCaps.length; i++) {
              let actual = 0
              for (let k = 1; k <= telemetry.PRESSURE_H; k++) {
                const l = baseCaps[i] - capsAll[t + k][i]
                if (l > actual) actual = l
              }
              const oldRaw = learning.dotModel(oldWeights.pressure, feats[i])
              const newRaw = learning.dotModel(newWeights.pressure, feats[i])
              const oldPred = Math.max(0, Math.min(baseCaps[i], oldRaw))
              const newPred = Math.max(0, Math.min(baseCaps[i], newRaw))
              const persist = Math.max(0, Math.min(baseCaps[i], baseCaps[i] - cur.caps[i]))
              addForecast(fOverall, oldPred, newPred, persist, actual)
              addForecast(fByRig[configName], oldPred, newPred, persist, actual)
              addForecast(fByPattern[pattern], oldPred, newPred, persist, actual)
              addForecast(fByRigPattern[`${configName}:${pattern}`], oldPred, newPred, persist, actual)
            }
          }
        }
        const bs = bSession.summary(), os = oSession.summary(), ns = nSession.summary()
        const base = bs.async, old = os.async, ret = ns.async
        const oldPf = oldPolicy.summary(), newPf = newPolicy.summary()
        checks.pairedComparisons++
        checks.independentSessions += 3
        checkAsync(base, bs.learned)
        checkAsync(old, os.learned)
        checkAsync(ret, ns.learned)
        checkPrefetch(oldPolicy, oldPf, oldPrefetchReasonTicks, 'Old')
        checkPrefetch(newPolicy, newPf, newPrefetchReasonTicks, 'Retrained')
        checks.prefetchReasonTicksOld += oldPrefetchReasonTicks
        checks.prefetchReasonTicksRetrained += newPrefetchReasonTicks

        const run = {
          base: {
            tokens: base.tokens, rate: base.rate, forced: base.fallbacks.forced,
            forcedGb: baseForcedGb, pressure: base.fallbacks.pressure,
            staging: base.fallbacks.staging, short: base.fallbacks.short,
            moves: bs.learned.moves, gb: bs.learned.gb, attempts: 0,
            attemptLayers: 0, attemptGb: 0, overlap: base.overlapTokens
          },
          old: {
            tokens: old.tokens, rate: old.rate, forced: old.fallbacks.forced,
            forcedGb: oldForcedGb, pressure: old.fallbacks.pressure,
            staging: old.fallbacks.staging, short: old.fallbacks.short,
            moves: os.learned.moves, gb: os.learned.gb,
            attempts: oldPf.prefetchAttempts, attemptLayers: oldPf.prefetchLayers,
            attemptGb: oldPf.prefetchGb, overlap: old.overlapTokens
          },
          ret: {
            tokens: ret.tokens, rate: ret.rate, forced: ret.fallbacks.forced,
            forcedGb: retForcedGb, pressure: ret.fallbacks.pressure,
            staging: ret.fallbacks.staging, short: ret.fallbacks.short,
            moves: ns.learned.moves, gb: ns.learned.gb,
            attempts: newPf.prefetchAttempts, attemptLayers: newPf.prefetchLayers,
            attemptGb: newPf.prefetchGb, overlap: ret.overlapTokens
          }
        }
        addThroughputRun(overall, run)
        addThroughputRun(byRig[configName], run)
        addThroughputRun(byPattern[pattern], run)
        addThroughputRun(byRigPattern[`${configName}:${pattern}`], run)
      }
    }
  }

  let overlapWithTraining = 0, overlapWithOldTraining = 0
  for (const h of evalHashes) {
    if (trainHashes.has(h)) overlapWithTraining++
    if (oldTrainHashes.has(h)) overlapWithOldTraining++
  }
  const expectedTraces = TEST_PATTERNS.length * TEST_SEEDS.length
  const verification = {
    seconds,
    testPatterns: TEST_PATTERNS.slice(),
    heldOutGenerators: HELD_OUT_PATTERNS.slice(),
    oldRandomControlIncluded: TEST_PATTERNS.includes('random'),
    seeds: { first: TEST_SEEDS[0], last: TEST_SEEDS[TEST_SEEDS.length - 1], count: TEST_SEEDS.length },
    traceCount: expectedTraces,
    uniqueTraceHashes: evalHashes.size,
    trainingTraceCount: trainEpisodes.length,
    uniqueTrainingTraceHashes: trainHashes.size,
    trainingSeedRanges: JSON.parse(JSON.stringify(TRAIN_SEED_RANGES)),
    overlapWithTraining,
    overlapWithOldTraining,
    oldTrainingHashesCompared: oldTrainHashes.size,
    pairedComparisons: checks.pairedComparisons,
    independentSessions: checks.independentSessions,
    ok: evalHashes.size === expectedTraces && expectedTraces === 2000 &&
      trainEpisodes.length >= 1000 && trainHashes.size >= 1000 &&
      checks.pairedComparisons === 4000 && checks.independentSessions === 12000 &&
      TEST_PATTERNS.includes('random') && HELD_OUT_PATTERNS.length >= 1 &&
      overlapWithTraining === 0 && overlapWithOldTraining === 0
  }

  let checksOk = checks.pairedComparisons === 4000 &&
    checks.unsafePrefetchAttempts === 0 && checks.unionViolations === 0 &&
    checks.prefetchReasonMismatchOld === 0 && checks.prefetchReasonMismatchRetrained === 0 &&
    checks.attemptSummaryMismatchOld === 0 && checks.attemptSummaryMismatchRetrained === 0 &&
    checks.maxInvariantError < 1e-6 && checks.maxTimeAccountingError < 1e-7 &&
    checks.maxBaselineParityError < 1e-9 && checks.maxRateError < 1e-9 &&
    checks.maxMovesParityError < 1e-9 && fOverall.n === 2000 * 2 * (seconds - 6) * nSlots
  for (const k of ['maxInvariantError', 'maxTimeAccountingError', 'maxBaselineParityError', 'maxRateError', 'maxMovesParityError'])
    checks[k] = rnd(checks[k], 12)
  checks.ok = checksOk

  const finalizeAll = (obj, fn) => Object.fromEntries(
    Object.entries(obj).map(([k, v]) => [k, fn(v)]))

  return {
    meta: {
      mode: 'eval-frozen',
      synthetic: true,
      notRealHardware: true,
      seconds,
      testPatterns: TEST_PATTERNS.slice(),
      heldOutGenerators: HELD_OUT_PATTERNS.slice(),
      oldRandomControl: 'learning.evalFrame("random", ...)',
      seeds: verification.seeds,
      configs: CONFIGS.map(([name]) => name),
      rigs: {
        default: { cards: rigs.default.baseRig.options.cards.slice() },
        mixed: { cards: rigs.mixed.baseRig.options.cards.slice() }
      },
      sessions: {
        baseline: 'unchanged frozen hybrid.createHybrid({gate}) with no prefetch + async_migration.createAsyncHook() defaults',
        oldPrefetch: 'prefetch.createPrefetch({gate}) using learned_weights.json + async_migration.createAsyncHook() defaults',
        retrainedPrefetch: 'prefetch.createPrefetch({gate, weights: telemetry_weights.json}) + async_migration.createAsyncHook() defaults'
      },
      throughputMetric: 'async summary.tokens and summary.rate (never blocking learned tokens)',
      asyncOptions: { ...asyncMigration.DEFAULT_ASYNC_OPTIONS },
      prefetchOptions: { ...prefetch.DEFAULT_PREFETCH_OPTIONS },
      gateFile: path.basename(GATE_PATH),
      oldWeightsFile: path.basename(OLD_WEIGHTS_PATH),
      retrainedWeightsFile: path.basename(WEIGHTS_PATH),
      hybridFrozen: true,
      prefetchGuardsUnchanged: true,
      noTuningOnFinal: true,
      seedDisjointness: 'new training 300001..300100 (default) and 400001..400100 (mixed); final test 900001..900400; old training 1..200; old test ranges not reused'
    },
    verification,
    checks,
    policyStats: { totals: policyTotals, skipped: skippedTotals },
    forecast: {
      overall: finalizeForecast(fOverall),
      byRig: finalizeAll(fByRig, finalizeForecast),
      byPattern: finalizeAll(fByPattern, finalizeForecast),
      byRigPattern: finalizeAll(fByRigPattern, finalizeForecast)
    },
    throughput: {
      overall: finalizeThroughput(overall),
      byRig: finalizeAll(byRig, finalizeThroughput),
      byPattern: finalizeAll(byPattern, finalizeThroughput),
      byRigPattern: finalizeAll(byRigPattern, finalizeThroughput)
    }
  }
}

function parseArgs(argv = []) {
  const out = { evalOnly: false, freezeOnly: false }
  for (const a of argv) {
    if (a === '--eval-only') out.evalOnly = true
    else if (a === '--freeze-only') out.freezeOnly = true
    else throw Error('Unknown argument ' + a)
  }
  if (out.evalOnly && out.freezeOnly) throw Error('Use either --eval-only or --freeze-only')
  return out
}

function summaryLine(b) {
  const t = b.throughput
  return `rates=${t.baseline.rate.toFixed(6)}/${t.old.rate.toFixed(6)}/${t.retrained.rate.toFixed(6)} ` +
    `retVsBase=${t.retrainedVsBaseline.gainPct.toFixed(3)}% (${t.retrainedVsBaseline.wins}/${t.retrainedVsBaseline.ties}/${t.retrainedVsBaseline.losses}) ` +
    `retVsOld=${t.retrainedVsOld.gainPct.toFixed(3)}% (${t.retrainedVsOld.wins}/${t.retrainedVsOld.ties}/${t.retrainedVsOld.losses}) ` +
    `forced=${b.forcedMoves.baseline}/${b.forcedMoves.old}/${b.forcedMoves.retrained} ` +
    `netForcedVsBase=${b.forcedMoves.netReductionRetrainedVsBaseline} ` +
    `moves=${b.totalMoves.baseline}/${b.totalMoves.old}/${b.totalMoves.retrained} ` +
    `gb=${b.totalGb.baseline.toFixed(1)}/${b.totalGb.old.toFixed(1)}/${b.totalGb.retrained.toFixed(1)} ` +
    `attempts=${b.prefetchAttempts.old.total}/${b.prefetchAttempts.retrained.total}`
}

function forecastLine(f) {
  return `newMAE=${f.retrained.mae.toFixed(4)} oldMAE=${f.old.mae.toFixed(4)} persistMAE=${f.persistence.mae.toFixed(4)} ` +
    `newRMSE=${f.retrained.rmse.toFixed(4)} oldRMSE=${f.old.rmse.toFixed(4)} persistRMSE=${f.persistence.rmse.toFixed(4)} ` +
    `vsOld(MAE)=${f.improvementPct.retrainedVsOldMae.toFixed(2)}% vsPersist(MAE)=${f.improvementPct.retrainedVsPersistenceMae.toFixed(2)}%`
}

function main() {
  const args = parseArgs(process.argv.slice(2))
  let weights
  if (args.evalOnly) {
    weights = loadFrozenWeights(WEIGHTS_PATH)
    console.log('loaded frozen', path.basename(WEIGHTS_PATH), JSON.stringify(weights.telemetry))
  } else {
    const frozen = freezeWeights()
    fs.writeFileSync(WEIGHTS_PATH, JSON.stringify(frozen.weights, null, 2))
    weights = frozen.weights
    console.log('froze weights', JSON.stringify(weights.telemetry))
    if (args.freezeOnly) return
  }
  const gate = hybrid.loadGate(GATE_PATH)
  const results = runBenchmark({ gate, newWeights: weights })
  results.meta.mode = args.evalOnly ? 'eval-only (frozen weights)' : 'train+frozen+benchmark'
  fs.writeFileSync(RESULTS_PATH, JSON.stringify(results, null, 2))
  console.log('verification', JSON.stringify(results.verification))
  console.log('checks', JSON.stringify(results.checks))
  console.log('forecastOverall', forecastLine(results.forecast.overall))
  console.log('overall', summaryLine(results.throughput.overall))
  for (const [k, v] of Object.entries(results.throughput.byRig))
    console.log('rig', k, summaryLine(v), '| forecast', forecastLine(results.forecast.byRig[k]))
  for (const [k, v] of Object.entries(results.throughput.byPattern))
    console.log('pattern', k, summaryLine(v), '| forecast', forecastLine(results.forecast.byPattern[k]))
  console.log('wrote', path.basename(WEIGHTS_PATH), path.basename(RESULTS_PATH))
  if (!results.verification.ok)
    throw Error('Verification failed: ' + JSON.stringify(results.verification))
  if (!results.checks.ok)
    throw Error('Checks failed: ' + JSON.stringify(results.checks))
}

if (require.main === module) main()

module.exports = {
  GATE_PATH, OLD_WEIGHTS_PATH, WEIGHTS_PATH, RESULTS_PATH, SECONDS,
  TRAIN_SEEDS_PER_CONFIG, TRAIN_SEED_RANGES, TEST_PATTERNS, HELD_OUT_PATTERNS, TEST_SEEDS, CONFIGS,
  buildTrainingEpisodes, createTrainingRigs, freezeWeights, loadFrozenWeights,
  oldTrainingHashes, trainingHashesFor, runBenchmark, parseArgs, main
}
