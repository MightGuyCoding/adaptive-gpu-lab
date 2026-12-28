'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const { liveRig, profiles } = require('./run_live.js')
const learning = require('./learning.js')
const learnedWeights = require('./learned_weights.json')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const prefetch = require('./prefetch.js')

const GATE_PATH = path.join(__dirname, 'hybrid_gate.json')
const RESULTS_PATH = path.join(__dirname, 'prefetch_results.json')
const SECONDS = 60
const PATTERNS = ['migration', 'cascade', 'random', 'variable']
const SEEDS = Array.from({ length: 500 }, (_, i) => i + 110001) // 110001..110500
const CONFIGS = [['default', {}], ['mixed', hybrid.RIG_SETTINGS.mixed]]
const PREVIOUS_RANGES = [
  { patterns: learning.testPatterns(), seeds: Array.from({ length: 240 }, (_, i) => i + 1001) },
  { patterns: PATTERNS, seeds: Array.from({ length: 500 }, (_, i) => i + 50001) },
  { patterns: PATTERNS, seeds: Array.from({ length: 500 }, (_, i) => i + 80001) }
]

function rnd(x, d = 6) {
  if (!Number.isFinite(x)) return 0
  const v = Number(x.toFixed(d))
  return Object.is(v, -0) ? 0 : v
}

function traceHash(frames) {
  const h = crypto.createHash('sha256')
  for (const f of frames) h.update(f.map(x => `${x[0]},${x[1]}`).join(';') + '|')
  return h.digest('hex')
}

function trainingTraceHashes(seconds, nSlots) {
  const hashes = new Set()
  function addSet(patterns, seeds, rigs, fn, sec) {
    if (!patterns || !seeds || !seeds.length) return
    const prefixSeconds = Math.min(sec || 90, seconds)
    const rigList = rigs ? Object.values(rigs) : [{ cards: new Array(nSlots).fill('card') }]
    for (const info of rigList) {
      const n = info.cards ? info.cards.length : nSlots
      for (const pattern of patterns)
        for (const seed of seeds)
          hashes.add(traceHash(learning.generateEpisode(pattern, seed, n, fn, prefixSeconds)))
    }
  }
  const gate = hybrid.loadGate(GATE_PATH)
  if (gate.training && gate.training.patterns && gate.training.seeds)
    addSet(gate.training.patterns, gate.training.seeds, gate.training.rigs,
      learning.trainingFrame, gate.training.seconds || 90)
  const lw = learnedWeights.training
  if (lw && lw.patterns) {
    const first = lw.seedFirst ?? 1
    const last = lw.seedLast ?? (Array.isArray(lw.seeds) ? lw.seeds[lw.seeds.length - 1] : lw.seeds ?? 200)
    const seeds = Array.isArray(lw.seeds) ? lw.seeds :
      Array.from({ length: Math.max(0, last - first + 1) }, (_, i) => first + i)
    addSet(lw.patterns, seeds, null, learning.trainingFrame, lw.seconds || 90)
  }
  return hashes
}

function previousTestHashes(seconds, nSlots) {
  const hashes = new Set()
  const ranges = {}
  for (const range of PREVIOUS_RANGES) {
    const set = new Set()
    for (const pattern of range.patterns)
      for (const seed of range.seeds)
        set.add(traceHash(learning.generateEpisode(pattern, seed, nSlots, learning.evalFrame, seconds)))
    for (const h of set) hashes.add(h)
    ranges[`${range.seeds[0]}..${range.seeds[range.seeds.length - 1]}`] = {
      seeds: range.seeds.length, patterns: range.patterns.slice(), uniqueHashes: set.size
    }
  }
  return { hashes, ranges }
}

function emptyBucket() {
  return {
    n: 0, baselineTokens: 0, prefetchTokens: 0, wins: 0, ties: 0, losses: 0,
    baselineRate: 0, prefetchRate: 0,
    baselineForced: 0, prefetchForced: 0,
    baselineForcedGb: 0, prefetchForcedGb: 0,
    baselinePressure: 0, prefetchPressure: 0,
    baselineStaging: 0, prefetchStaging: 0,
    baselineShort: 0, prefetchShort: 0,
    prefetchAttempts: 0, prefetchAttemptLayers: 0, prefetchAttemptGb: 0,
    baselineMoves: 0, prefetchMoves: 0, baselineGb: 0, prefetchGb: 0,
    confirmedEvents: 0, confirmedGb: 0, runsWithConfirmed: 0
  }
}

const POLICY_TOTAL_KEYS = ['ticks', 'hybridMoves', 'prefetchAttempts', 'prefetchLayers',
  'prefetchGb', 'forecastRiskTicks', 'riskTicks', 'unionViolations']

function addRun(b, run) {
  b.n++
  b.baselineTokens += run.baseTokens
  b.prefetchTokens += run.prefTokens
  const diff = run.prefTokens - run.baseTokens
  if (diff > 1e-9) b.wins++
  else if (diff < -1e-9) b.losses++
  else b.ties++
  b.baselineRate += run.baseRate
  b.prefetchRate += run.prefRate
  b.baselineForced += run.baseFallbacks.forced
  b.prefetchForced += run.prefFallbacks.forced
  b.baselineForcedGb += run.baseForcedGb
  b.prefetchForcedGb += run.prefForcedGb
  b.baselinePressure += run.baseFallbacks.pressure
  b.prefetchPressure += run.prefFallbacks.pressure
  b.baselineStaging += run.baseFallbacks.staging
  b.prefetchStaging += run.prefFallbacks.staging
  b.baselineShort += run.baseFallbacks.short
  b.prefetchShort += run.prefFallbacks.short
  b.prefetchAttempts += run.pf.prefetchAttempts
  b.prefetchAttemptLayers += run.pf.prefetchLayers
  b.prefetchAttemptGb += run.pf.prefetchGb
  b.baselineMoves += run.baseMoves
  b.prefetchMoves += run.prefMoves
  b.baselineGb += run.baseGb
  b.prefetchGb += run.prefGb
  b.confirmedEvents += run.confirmedEvents
  b.confirmedGb += run.confirmedGb
  if (run.confirmedEvents > 0) b.runsWithConfirmed++
}

function finalizeBucket(b, seconds) {
  const n = b.n || 1
  const forcedRed = b.baselineForced - b.prefetchForced
  const forcedGbRed = b.baselineForcedGb - b.prefetchForcedGb
  const extraMoves = b.prefetchMoves - b.baselineMoves
  const extraGb = b.prefetchGb - b.baselineGb
  return {
    n: b.n,
    throughput: {
      ratio: rnd(b.baselineTokens > 0 ? b.prefetchTokens / b.baselineTokens : 0, 6),
      gainPct: rnd(b.baselineTokens > 0 ? 100 * (b.prefetchTokens / b.baselineTokens - 1) : 0, 4),
      baselineRate: rnd(b.baselineRate / n, 6),
      prefetchRate: rnd(b.prefetchRate / n, 6),
      wins: b.wins, ties: b.ties, losses: b.losses
    },
    fallbackForced: {
      baseline: b.baselineForced,
      prefetch: b.prefetchForced,
      netReduction: forcedRed,
      netReductionPct: rnd(b.baselineForced > 0 ? 100 * forcedRed / b.baselineForced : 0, 4),
      perRun: { baseline: rnd(b.baselineForced / n, 4), prefetch: rnd(b.prefetchForced / n, 4) }
    },
    forcedGb: {
      baseline: rnd(b.baselineForcedGb, 4),
      prefetch: rnd(b.prefetchForcedGb, 4),
      netReduction: rnd(forcedGbRed, 4),
      netReductionPct: rnd(b.baselineForcedGb > 0 ? 100 * forcedGbRed / b.baselineForcedGb : 0, 4)
    },
    prefetchAttempts: {
      total: b.prefetchAttempts,
      perRun: rnd(b.prefetchAttempts / n, 4),
      layers: b.prefetchAttemptLayers,
      gb: rnd(b.prefetchAttemptGb, 4)
    },
    extraMoves: {
      total: extraMoves,
      perRun: rnd(extraMoves / n, 4),
      baseline: b.baselineMoves,
      prefetch: b.prefetchMoves
    },
    extraGb: {
      total: rnd(extraGb, 4),
      perRun: rnd(extraGb / n, 4),
      baseline: rnd(b.baselineGb, 4),
      prefetch: rnd(b.prefetchGb, 4)
    },
    midCopyPressure: {
      baseline: b.baselinePressure,
      prefetch: b.prefetchPressure,
      delta: b.prefetchPressure - b.baselinePressure,
      perRun: { baseline: rnd(b.baselinePressure / n, 4), prefetch: rnd(b.prefetchPressure / n, 4) }
    },
    otherFallbacks: {
      staging: { baseline: b.baselineStaging, prefetch: b.prefetchStaging },
      short: { baseline: b.baselineShort, prefetch: b.prefetchShort }
    },
    confirmedAvoidance: {
      pairedForcedTicksAvoided: b.confirmedEvents,
      forcedGbAtThoseTicks: rnd(b.confirmedGb, 4),
      runsAffected: b.runsWithConfirmed,
      definition: 'timing-sensitive paired tick difference: baseline forced-move tick where the prefetch run was not forced and had already issued a prefetch move; this is not confirmed causal avoidance'
    }
  }
}

function runBenchmark({ gate = hybrid.loadGate(GATE_PATH), seconds = SECONDS } = {}) {
  const rigs = {}
  for (const [name, settings] of CONFIGS) {
    const baseHolder = { current: null }, prefHolder = { current: null }
    const baseRig = liveRig(profiles, {
      ...settings,
      learned: (ctx, mem) => baseHolder.current.decide(ctx, mem),
      asyncHook: asyncMigration.createAsyncHook()
    })
    const prefRig = liveRig(profiles, {
      ...settings,
      learned: (ctx, mem) => prefHolder.current.decide(ctx, mem),
      asyncHook: asyncMigration.createAsyncHook()
    })
    rigs[name] = { baseRig, prefRig, baseHolder, prefHolder }
  }
  const nSlots = rigs.default.baseRig.options.cards.length
  const trainingHashes = trainingTraceHashes(seconds, nSlots)
  const prev = previousTestHashes(seconds, nSlots)
  const previousHashes = prev.hashes
  const evalHashes = new Set()

  const overall = emptyBucket()
  const byRig = {}, byPattern = {}, byRigPattern = {}
  for (const [name] of CONFIGS) byRig[name] = emptyBucket()
  for (const pattern of PATTERNS) byPattern[pattern] = emptyBucket()
  for (const [name] of CONFIGS) for (const pattern of PATTERNS)
    byRigPattern[`${name}:${pattern}`] = emptyBucket()

  const policyTotals = Object.fromEntries(POLICY_TOTAL_KEYS.map(k => [k, 0]))
  const skippedTotals = {}
  let skippedKeys = null
  const checks = {
    pairedRuns: 0,
    prefetchAttemptsChecked: 0,
    unsafePrefetchAttempts: 0,
    unionViolations: 0,
    prefetchReasonTicks: 0,
    prefetchAttemptMismatch: 0,
    attemptSummaryMismatch: 0,
    maxInvariantError: 0,
    maxTimeAccountingError: 0,
    maxBaselineParityError: 0,
    maxRateError: 0,
    baselineAsyncRateReference: 12.769658,
    baselineAsyncRate: 0,
    baselineAsyncRateError: 0
  }

  for (const pattern of PATTERNS) {
    for (const seed of SEEDS) {
      const frames = learning.generateEpisode(pattern, seed, nSlots, learning.evalFrame, seconds)
      evalHashes.add(traceHash(frames))
      for (const [configName] of CONFIGS) {
        const { baseRig, prefRig, baseHolder, prefHolder } = rigs[configName]
        const basePolicy = hybrid.createHybrid({ gate })
        const prefPolicy = prefetch.createPrefetch({ gate })
        baseHolder.current = basePolicy
        prefHolder.current = prefPolicy
        const bSession = baseRig.session(), pSession = prefRig.session()
        let baseForcedGb = 0, prefForcedGb = 0
        let confirmedEvents = 0, confirmedGb = 0, prefSeen = false
        let prefReasonTicks = 0
        for (let t = 0; t < seconds; t++) {
          const frame = frames[t]
          const br = bSession.tick(frame)
          const pr = pSession.tick(frame)
          if (br.learned.reason === 'VRAM') baseForcedGb += br.learned.gb
          if (pr.learned.reason === 'VRAM') prefForcedGb += pr.learned.gb
          if (pr.learned.reason === 'prefetch') { prefReasonTicks++; prefSeen = true }
          if (br.learned.reason === 'VRAM' && pr.learned.reason !== 'VRAM' && prefSeen) {
            confirmedEvents++
            confirmedGb += br.learned.gb
          }
        }
        const bs = bSession.summary(), ps = pSession.summary()
        const base = bs.async, pref = ps.async
        const pf = prefPolicy.summary()
        checks.pairedRuns++
        checks.prefetchReasonTicks += prefReasonTicks
        for (const s of [base, pref]) {
          checks.maxInvariantError = Math.max(checks.maxInvariantError,
            Math.abs(s.tokens - (s.baselineTokens + s.overlapTokens)))
          const timeSum = s.overlapSeconds + s.freeComputeSeconds + s.setupSeconds +
            s.syncSeconds + s.fallbackBlockingSeconds + s.checkSeconds + s.pauseSeconds
          checks.maxTimeAccountingError = Math.max(checks.maxTimeAccountingError,
            Math.abs(timeSum - s.ticks))
          checks.maxRateError = Math.max(checks.maxRateError,
            Math.abs(s.rate - s.tokens / seconds))
        }
        checks.maxBaselineParityError = Math.max(checks.maxBaselineParityError,
          Math.abs(base.baselineTokens - bs.learned.tokens))
        if (pf.prefetchAttempts !== prefPolicy.attempts.length) {
          checks.attemptSummaryMismatch++
        }
        if (prefReasonTicks !== pf.prefetchAttempts) checks.prefetchAttemptMismatch++
        checks.unionViolations += pf.unionViolations
        for (const a of prefPolicy.attempts) {
          checks.prefetchAttemptsChecked++
          const safeUnion = asyncMigration.unionFits(a.from, a.to, a.caps)
          const fitsNow = a.to.every((n, i) => n <= a.caps[i])
          const fitsProj = a.to.every((n, i) => n <= a.projCaps[i])
          if (!a.unionSafe || !safeUnion || !fitsNow || !fitsProj) checks.unsafePrefetchAttempts++
        }
        for (const k of POLICY_TOTAL_KEYS) policyTotals[k] += pf[k] || 0
        if (!skippedKeys) skippedKeys = Object.keys(pf.skipped)
        for (const k of skippedKeys) skippedTotals[k] = (skippedTotals[k] || 0) + (pf.skipped[k] || 0)

        const run = {
          baseTokens: base.tokens, prefTokens: pref.tokens,
          baseRate: base.rate, prefRate: pref.rate,
          baseFallbacks: base.fallbacks, prefFallbacks: pref.fallbacks,
          baseForcedGb, prefForcedGb, pf,
          baseMoves: bs.learned.moves, prefMoves: ps.learned.moves,
          baseGb: bs.learned.gb, prefGb: ps.learned.gb,
          confirmedEvents, confirmedGb
        }
        addRun(overall, run)
        addRun(byRig[configName], run)
        addRun(byPattern[pattern], run)
        addRun(byRigPattern[`${configName}:${pattern}`], run)
      }
    }
  }

  let overlapWithTraining = 0, overlapWithPreviousTests = 0
  for (const h of evalHashes) {
    if (trainingHashes.has(h)) overlapWithTraining++
    if (previousHashes.has(h)) overlapWithPreviousTests++
  }
  const expectedTraces = PATTERNS.length * SEEDS.length
  const verification = {
    seconds,
    patterns: PATTERNS.slice(),
    seeds: { first: SEEDS[0], last: SEEDS[SEEDS.length - 1], count: SEEDS.length },
    traceCount: expectedTraces,
    uniqueTraceHashes: evalHashes.size,
    overlapWithTraining,
    overlapWithPreviousTests,
    trainingHashesCompared: trainingHashes.size,
    previousTestHashesCompared: previousHashes.size,
    previousTestRanges: prev.ranges,
    pairedRuns: checks.pairedRuns,
    ok: evalHashes.size === expectedTraces && expectedTraces === 2000 &&
      checks.pairedRuns === 4000 && overlapWithTraining === 0 && overlapWithPreviousTests === 0
  }
  checks.baselineAsyncRate = overall.baselineRate / (overall.n || 1)
  checks.baselineAsyncRateError = Math.abs(checks.baselineAsyncRate - checks.baselineAsyncRateReference)
  const checksOk = checks.pairedRuns === 4000 &&
    checks.unsafePrefetchAttempts === 0 && checks.unionViolations === 0 &&
    checks.prefetchAttemptMismatch === 0 && checks.attemptSummaryMismatch === 0 &&
    checks.maxInvariantError < 1e-6 && checks.maxTimeAccountingError < 1e-7 &&
    checks.maxBaselineParityError < 1e-9 && checks.maxRateError < 1e-9 &&
    checks.baselineAsyncRateError < 1e-4
  checks.maxInvariantError = rnd(checks.maxInvariantError, 12)
  checks.maxTimeAccountingError = rnd(checks.maxTimeAccountingError, 12)
  checks.maxBaselineParityError = rnd(checks.maxBaselineParityError, 12)
  checks.maxRateError = rnd(checks.maxRateError, 12)
  checks.baselineAsyncRate = rnd(checks.baselineAsyncRate, 6)
  checks.baselineAsyncRateError = rnd(checks.baselineAsyncRateError, 9)
  checks.ok = checksOk

  const finalizeAll = obj => Object.fromEntries(
    Object.entries(obj).map(([k, v]) => [k, finalizeBucket(v, seconds)]))

  return {
    meta: {
      mode: 'single-pass-frozen',
      seconds,
      patterns: PATTERNS.slice(),
      seeds: verification.seeds,
      configs: CONFIGS.map(([name]) => name),
      rigs: {
        default: { cards: rigs.default.baseRig.options.cards.slice() },
        mixed: { cards: rigs.mixed.baseRig.options.cards.slice() }
      },
      baseline: 'unchanged frozen hybrid.createHybrid({gate}) with async_migration.createAsyncHook() defaults',
      policy: 'causal safe prefetch wrapper around frozen hybrid with async_migration.createAsyncHook() defaults',
      asyncOptions: { ...asyncMigration.DEFAULT_ASYNC_OPTIONS },
      prefetchOptions: { ...prefetch.DEFAULT_PREFETCH_OPTIONS },
      gateFile: path.basename(GATE_PATH),
      weightsFile: 'learned_weights.json',
      noRetraining: true,
      noTuningOnFinal: true,
      seedDisjointness: 'training seeds 1..200 / gate 1..40; previous 1001..1240, 50001..50500, 80001..80500; final 110001..110500'
    },
    verification,
    checks,
    policyStats: { total: policyTotals, skipped: skippedTotals },
    overall: finalizeBucket(overall, seconds),
    byRig: finalizeAll(byRig),
    byPattern: finalizeAll(byPattern),
    byRigPattern: finalizeAll(byRigPattern)
  }
}

function summaryLine(b) {
  return `rates=${b.throughput.baselineRate.toFixed(6)}->${b.throughput.prefetchRate.toFixed(6)} ` +
    `gain=${b.throughput.gainPct.toFixed(3)}% ratio=${b.throughput.ratio.toFixed(5)} ` +
    `W/T/L=${b.throughput.wins}/${b.throughput.ties}/${b.throughput.losses} ` +
    `forced=${b.fallbackForced.baseline}->${b.fallbackForced.prefetch} ` +
    `(${b.fallbackForced.netReduction}, ${b.fallbackForced.netReductionPct.toFixed(2)}%) ` +
    `fgGb=${b.forcedGb.baseline.toFixed(1)}->${b.forcedGb.prefetch.toFixed(1)} ` +
    `att=${b.prefetchAttempts.total} extraMoves=${b.extraMoves.total} extraGb=${b.extraGb.total.toFixed(2)} ` +
    `midPress=${b.midCopyPressure.baseline}->${b.midCopyPressure.prefetch} ` +
    `confirmed=${b.confirmedAvoidance.pairedForcedTicksAvoided}`
}

function main() {
  const gate = hybrid.loadGate(GATE_PATH)
  const results = runBenchmark({ gate })
  fs.writeFileSync(RESULTS_PATH, JSON.stringify(results))
  console.log('verification', JSON.stringify(results.verification))
  console.log('checks', JSON.stringify(results.checks))
  console.log('overall', summaryLine(results.overall))
  for (const [k, v] of Object.entries(results.byRig)) console.log('rig', k, summaryLine(v))
  for (const [k, v] of Object.entries(results.byPattern)) console.log('pattern', k, summaryLine(v))
  for (const [k, v] of Object.entries(results.byRigPattern)) console.log('rigPattern', k, summaryLine(v))
  console.log('policySkipped', JSON.stringify(results.policyStats.skipped))
  if (!results.verification.ok)
    throw Error('Workload hash verification failed: ' + JSON.stringify(results.verification))
  if (!results.checks.ok)
    throw Error('Prefetch checks failed: ' + JSON.stringify(results.checks))
  console.log('wrote', path.basename(RESULTS_PATH))
}

if (require.main === module) main()

module.exports = {
  GATE_PATH, RESULTS_PATH, SECONDS, PATTERNS, SEEDS, CONFIGS, PREVIOUS_RANGES,
  traceHash, trainingTraceHashes, previousTestHashes, runBenchmark, main
}
