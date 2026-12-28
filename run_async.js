'use strict'
const fs = require('node:fs')
const path = require('node:path')
const { liveRig, profiles } = require('./run_live.js')
const learning = require('./learning.js')
const learnedWeights = require('./learned_weights.json')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const { traceHash } = require('./run_hybrid.js')

const GATE_PATH = path.join(__dirname, 'hybrid_gate.json')
const RESULTS_PATH = path.join(__dirname, 'async_results.json')
const SECONDS = 60
const PATTERNS = ['migration', 'cascade', 'random', 'variable']
const SEEDS = Array.from({ length: 500 }, (_, i) => i + 80001) // 80001..80500
const PREV_SEEDS = Array.from({ length: 500 }, (_, i) => i + 50001) // 50001..50500
const VARIANTS = {
  contention0: { overlap: true, contention: 0, syncMs: 10 },
  contention25: { overlap: true, contention: 0.25, syncMs: 10 },
  contention50: { overlap: true, contention: 0.5, syncMs: 10 },
  contention75: { overlap: true, contention: 0.75, syncMs: 10 },
  zeroOverlap: { overlap: false }
}
const PRIMARY = 'contention25'

function rnd(x, d = 6) {
  if (!Number.isFinite(x)) return 0
  const v = Number(x.toFixed(d))
  return Object.is(v, -0) ? 0 : v
}

function emptyBucket() {
  return {
    n: 0, baselineTokens: 0, asyncTokens: 0, wins: 0, ties: 0, losses: 0,
    overlapSeconds: 0, overlapTokens: 0, movesStarted: 0, asyncMoves: 0, blockingMoves: 0,
    fallback: { forced: 0, staging: 0, pressure: 0, short: 0 }
  }
}

function addToBucket(b, baselineTokens, s) {
  b.n++
  b.baselineTokens += baselineTokens
  b.asyncTokens += s.tokens
  const diff = s.tokens - baselineTokens
  if (diff > 1e-9) b.wins++
  else if (diff < -1e-9) b.losses++
  else b.ties++
  b.overlapSeconds += s.overlapSeconds
  b.overlapTokens += s.overlapTokens
  b.movesStarted += s.movesStarted
  b.asyncMoves += s.asyncMoves
  b.blockingMoves += s.blockingMoves
  b.fallback.forced += s.fallbacks.forced
  b.fallback.staging += s.fallbacks.staging
  b.fallback.pressure += s.fallbacks.pressure
  b.fallback.short += s.fallbacks.short
}

function finalizeBucket(b) {
  const n = b.n || 1
  return {
    n: b.n,
    throughputRatio: rnd(b.baselineTokens > 0 ? b.asyncTokens / b.baselineTokens : 0, 6),
    wins: b.wins, ties: b.ties, losses: b.losses,
    baselineRate: rnd(b.baselineTokens / n / SECONDS, 6),
    asyncRate: rnd(b.asyncTokens / n / SECONDS, 6),
    overlapSeconds: rnd(b.overlapSeconds, 4),
    overlapSecPerRun: rnd(b.overlapSeconds / n, 6),
    overlapTokens: rnd(b.overlapTokens, 4),
    moves: { started: b.movesStarted, async: b.asyncMoves, blocking: b.blockingMoves },
    movesPerRun: {
      started: rnd(b.movesStarted / n, 4),
      async: rnd(b.asyncMoves / n, 4),
      blocking: rnd(b.blockingMoves / n, 4)
    },
    fallbacks: { ...b.fallback }
  }
}

function finalizeMap(obj) {
  return Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, finalizeBucket(v)]))
}

function trainingTraceHashes(gate, evalSeconds, nCardsByConfig) {
  const hashes = new Set()
  function addSet(patterns, seeds, rigs, seconds) {
    if (!patterns || !seeds || !seeds.length || !rigs) return
    const prefixSeconds = Math.min(seconds || 90, evalSeconds)
    for (const info of Object.values(rigs)) {
      const n = info.cards ? info.cards.length : 3
      for (const pattern of patterns) {
        for (const seed of seeds) {
          const frames = learning.generateEpisode(pattern, seed, n, learning.trainingFrame, prefixSeconds)
          hashes.add(traceHash(frames))
        }
      }
    }
  }
  if (gate && gate.training && gate.training.patterns && gate.training.seeds) {
    const rigs = gate.training.rigs ||
      Object.fromEntries(Object.keys(nCardsByConfig).map(c => [c, { cards: new Array(nCardsByConfig[c]).fill('card') }]))
    addSet(gate.training.patterns, gate.training.seeds, rigs, gate.training.seconds || 90)
  }
  const lw = learnedWeights.training
  if (lw && lw.patterns) {
    const first = lw.seedFirst ?? 1
    const last = lw.seedLast ?? (Array.isArray(lw.seeds) ? lw.seeds[lw.seeds.length - 1] : lw.seeds ?? 200)
    const seeds = Array.isArray(lw.seeds) ? lw.seeds :
      Array.from({ length: Math.max(0, last - first + 1) }, (_, i) => first + i)
    const lwConfigs = lw.configs || Object.keys(nCardsByConfig)
    const rigs = Object.fromEntries(lwConfigs.map(c => [c, { cards: new Array(nCardsByConfig[c] || 3).fill('card') }]))
    addSet(lw.patterns, seeds, rigs, lw.seconds || 90)
  }
  return hashes
}

function previousTestHashes(seconds, nSlots) {
  const hashes = new Set()
  for (const pattern of PATTERNS) {
    for (const seed of PREV_SEEDS) {
      const frames = learning.generateEpisode(pattern, seed, nSlots, learning.evalFrame, seconds)
      hashes.add(traceHash(frames))
    }
  }
  return hashes
}

function runBenchmark({ gate = hybrid.loadGate(GATE_PATH), seconds = SECONDS } = {}) {
  const configs = [['default', {}], ['mixed', hybrid.RIG_SETTINGS.mixed]]
  const rigs = {}
  for (const [name, settings] of configs) {
    const holder = { current: null }
    const rig = liveRig(profiles, {
      ...settings,
      learned: (ctx, mem) => holder.current.decide(ctx, mem),
      asyncHook: asyncMigration.createAsyncHookGroup(VARIANTS)
    })
    rigs[name] = { rig, holder }
  }
  const nSlots = rigs.default.rig.options.cards.length
  const nCardsByConfig = Object.fromEntries(configs.map(([name]) => [name, rigs[name].rig.options.cards.length]))

  const trainingHashes = trainingTraceHashes(gate, seconds, nCardsByConfig)
  const previousHashes = previousTestHashes(seconds, nSlots)
  const evalHashes = new Set()

  const accum = {}
  for (const v of Object.keys(VARIANTS)) {
    accum[v] = { overall: emptyBucket(), byRig: {}, byPattern: {}, byRigPattern: {} }
    for (const [name] of configs) accum[v].byRig[name] = emptyBucket()
    for (const p of PATTERNS) accum[v].byPattern[p] = emptyBucket()
    for (const [name] of configs) for (const p of PATTERNS)
      accum[v].byRigPattern[`${name}:${p}`] = emptyBucket()
  }

  const checks = {
    pairedComparisons: 0,
    variantComparisons: 0,
    maxInvariantError: 0,
    maxBaselineParityError: 0,
    maxTimeAccountingError: 0,
    moveCountMismatch: 0,
    zeroOverlapMaxTokenDiff: 0,
    pendingAtEndPrimary: 0
  }

  for (const pattern of PATTERNS) {
    for (const seed of SEEDS) {
      const frames = learning.generateEpisode(pattern, seed, nSlots, learning.evalFrame, seconds)
      evalHashes.add(traceHash(frames))
      for (const [configName] of configs) {
        const { rig, holder } = rigs[configName]
        const policy = hybrid.createHybrid({ gate })
        holder.current = policy
        const session = rig.session()
        for (let t = 0; t < seconds; t++) session.tick(frames[t])
        const summary = session.summary()
        const base = summary.learned
        const baseTokens = base.tokens
        for (const variant of Object.keys(VARIANTS)) {
          const s = summary.async[variant]
          checks.variantComparisons++
          if (variant === PRIMARY) checks.pairedComparisons++
          checks.maxInvariantError = Math.max(checks.maxInvariantError,
            Math.abs(s.tokens - (s.baselineTokens + s.overlapTokens)))
          checks.maxBaselineParityError = Math.max(checks.maxBaselineParityError,
            Math.abs(s.baselineTokens - baseTokens))
          const timeSum = s.overlapSeconds + s.freeComputeSeconds + s.setupSeconds +
            s.syncSeconds + s.fallbackBlockingSeconds + s.checkSeconds + s.pauseSeconds
          checks.maxTimeAccountingError = Math.max(checks.maxTimeAccountingError,
            Math.abs(timeSum - s.ticks))
          if (s.movesStarted !== base.moves) checks.moveCountMismatch++
          if (variant === 'zeroOverlap')
            checks.zeroOverlapMaxTokenDiff = Math.max(checks.zeroOverlapMaxTokenDiff,
              Math.abs(s.tokens - baseTokens))
          if (variant === PRIMARY && s.pendingSeconds > 1e-9) checks.pendingAtEndPrimary++
          const a = accum[variant]
          addToBucket(a.overall, baseTokens, s)
          addToBucket(a.byRig[configName], baseTokens, s)
          addToBucket(a.byPattern[pattern], baseTokens, s)
          addToBucket(a.byRigPattern[`${configName}:${pattern}`], baseTokens, s)
        }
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
    previousTestSeeds: { first: PREV_SEEDS[0], last: PREV_SEEDS[PREV_SEEDS.length - 1], count: PREV_SEEDS.length },
    prefixSeconds: seconds,
    ok: evalHashes.size === expectedTraces && expectedTraces === 2000 &&
      overlapWithTraining === 0 && overlapWithPreviousTests === 0
  }
  const checksOk = checks.pairedComparisons === 4000 && checks.variantComparisons === 20000 &&
    checks.maxInvariantError < 1e-6 && checks.maxBaselineParityError < 1e-9 &&
    checks.maxTimeAccountingError < 1e-7 && checks.moveCountMismatch === 0 &&
    checks.zeroOverlapMaxTokenDiff < 1e-6

  const p = accum[PRIMARY]
  const sensitivity = { overall: {}, byRig: {} }
  for (const [name] of configs) sensitivity.byRig[name] = {}
  for (const variant of Object.keys(VARIANTS)) {
    sensitivity.overall[variant] = finalizeBucket(accum[variant].overall)
    for (const [name] of configs)
      sensitivity.byRig[name][variant] = finalizeBucket(accum[variant].byRig[name])
  }

  return {
    meta: {
      mode: 'single-pass',
      seconds, patterns: PATTERNS.slice(), seeds: { first: SEEDS[0], last: SEEDS[SEEDS.length - 1], count: SEEDS.length },
      rigs: {
        default: { cards: rigs.default.rig.options.cards.slice() },
        mixed: { cards: rigs.mixed.rig.options.cards.slice() }
      },
      primaryVariant: PRIMARY,
      variants: VARIANTS,
      pairCount: checks.pairedComparisons,
      variantComparisons: checks.variantComparisons,
      comparisonsPerVariant: checks.pairedComparisons,
      baseline: 'frozen hybrid.createHybrid({gate}) blocking transfers via liveRig learned callback',
      noRetraining: true,
      syncMsNote: 'setup and sync tail block; only middle transfer overlaps',
      verification
    },
    primary: {
      overall: finalizeBucket(p.overall),
      byRig: finalizeMap(p.byRig),
      byPattern: finalizeMap(p.byPattern),
      byRigPattern: finalizeMap(p.byRigPattern)
    },
    sensitivity,
    checks: {
      ...checks,
      maxInvariantError: rnd(checks.maxInvariantError, 9),
      maxBaselineParityError: rnd(checks.maxBaselineParityError, 12),
      maxTimeAccountingError: rnd(checks.maxTimeAccountingError, 12),
      zeroOverlapMaxTokenDiff: rnd(checks.zeroOverlapMaxTokenDiff, 12),
      ok: checksOk
    }
  }
}

function fmtBucket(b) {
  return `ratio=${b.throughputRatio.toFixed(4)} W/T/L=${b.wins}/${b.ties}/${b.losses} ` +
    `overlap=${b.overlapSecPerRun.toFixed(3)}s/run fallback=${JSON.stringify(b.fallbacks)}`
}

function main() {
  const gate = hybrid.loadGate(GATE_PATH)
  const results = runBenchmark({ gate })
  fs.writeFileSync(RESULTS_PATH, JSON.stringify(results, null, 2))
  const v = results.meta.verification
  console.log('verification', JSON.stringify(v))
  console.log('checks', JSON.stringify(results.checks))
  console.log('primary overall', fmtBucket(results.primary.overall))
  for (const [name, b] of Object.entries(results.primary.byRig))
    console.log('primary rig', name, fmtBucket(b))
  for (const [name, b] of Object.entries(results.primary.byPattern))
    console.log('primary pattern', name, fmtBucket(b))
  console.log('sensitivity overall')
  for (const [name, b] of Object.entries(results.sensitivity.overall))
    console.log(' ', name, fmtBucket(b))
  if (!v.ok) throw Error('Workload hash verification failed: ' + JSON.stringify(v))
  if (!results.checks.ok) throw Error('Async checks failed: ' + JSON.stringify(results.checks))
  console.log('wrote', path.basename(RESULTS_PATH))
}

if (require.main === module) main()

module.exports = {
  GATE_PATH, RESULTS_PATH, SECONDS, PATTERNS, SEEDS, PREV_SEEDS, VARIANTS, PRIMARY,
  trainingTraceHashes, previousTestHashes, runBenchmark, main
}
