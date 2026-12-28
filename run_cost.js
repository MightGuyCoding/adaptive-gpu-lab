'use strict'
// One full frozen benchmark: four independent sessions on identical frames
// (frozen async hybrid no prefetch, old prefetch, telemetry retrained prefetch,
// cost-aware) over 2000 fresh unseen 60s traces per rig configuration.
const fs = require('node:fs')
const path = require('node:path')
const { liveRig, profiles } = require('./run_live.js')
const learning = require('./learning.js')
const learnedWeights = require('./learned_weights.json')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const prefetch = require('./prefetch.js')
const telemetry = require('./telemetry.js')
const costAware = require('./cost_aware.js')
const runTelemetry = require('./run_telemetry.js')

const GATE_PATH = path.join(__dirname, 'hybrid_gate.json')
const WEIGHTS_PATH = path.join(__dirname, 'telemetry_weights.json')
const RESULTS_PATH = path.join(__dirname, 'cost_results.json')
const SECONDS = 60
const PATTERNS = telemetry.TEST_PATTERNS.slice()
const SEEDS = Array.from({ length: 400 }, (_, i) => 1200001 + i)
const PRIOR_SEEDS = Array.from({ length: 400 }, (_, i) => 900001 + i)
const CONFIGS = [['default', {}], ['mixed', hybrid.RIG_SETTINGS.mixed]]
const POLICY_NAMES = ['base', 'old', 'ret', 'cost']
const CHURN_WINDOW_SEC = 5

function rnd(x, d = 6) {
  if (!Number.isFinite(x)) return 0
  const v = Number(x.toFixed(d))
  return Object.is(v, -0) ? 0 : v
}

function createChurnTracker(initialLayers = null, windowSec = CHURN_WINDOW_SEC) {
  let total = 0, owner = null, prevOwner = null, lastChange = null
  const out = { moves: 0, changedLayers: 0, reversalMoves: 0, reversalLayers: 0 }
  function ownership(layers) {
    const now = []
    for (let slot = 0; slot < layers.length; slot++)
      for (let k = 0; k < layers[slot]; k++) now.push(slot)
    return now
  }
  function initOwner(layers) {
    owner = ownership(layers)
    total = owner.length
    prevOwner = new Array(total).fill(-1)
    lastChange = new Array(total).fill(-1)
  }
  if (initialLayers) initOwner(initialLayers)
  function tick(layers, second) {
    const now = ownership(layers)
    if (!owner) { initOwner(layers); return }
    let changed = 0, rev = 0
    for (let l = 0; l < total; l++) {
      if (now[l] === owner[l]) continue
      changed++
      if (lastChange[l] >= 0 && second - lastChange[l] <= windowSec && prevOwner[l] === now[l]) rev++
    }
    if (changed > 0) {
      out.moves++; out.changedLayers += changed
      out.reversalLayers += rev
      if (rev > 0) out.reversalMoves++
      for (let l = 0; l < total; l++) {
        if (now[l] !== owner[l]) { prevOwner[l] = owner[l]; lastChange[l] = second }
      }
    }
    owner = now
  }
  return { tick, summary: () => ({ ...out }) }
}

function emptyBucket() {
  const z = () => Object.fromEntries(POLICY_NAMES.map(p => [p, 0]))
  return {
    n: 0,
    tokens: z(), rates: z(), movesStarted: z(), gb: z(), forced: z(), forcedGb: z(),
    fallbacks: { pressure: z(), staging: z(), short: z() },
    churn: { reversalMoves: z(), reversalLayers: z(), changedLayers: z() },
    pair: {
      costVsBase: { wins: 0, ties: 0, losses: 0, sumPct: 0 },
      costVsOld: { wins: 0, ties: 0, losses: 0, sumPct: 0 },
      costVsRet: { wins: 0, ties: 0, losses: 0, sumPct: 0 }
    }
  }
}
function pairClassify(p, a, b) {
  const d = a - b
  if (d > 1e-9) p.wins++
  else if (d < -1e-9) p.losses++
  else p.ties++
  p.sumPct += b > 0 ? 100 * (a / b - 1) : 0
}
function addRun(b, run) {
  b.n++
  for (const p of POLICY_NAMES) {
    const r = run[p]
    b.tokens[p] += r.tokens
    b.rates[p] += r.rate
    b.movesStarted[p] += r.movesStarted
    b.gb[p] += r.gb
    b.forced[p] += r.forced
    b.forcedGb[p] += r.forcedGb
    b.fallbacks.pressure[p] += r.pressure
    b.fallbacks.staging[p] += r.staging
    b.fallbacks.short[p] += r.short
    b.churn.reversalMoves[p] += r.reversalMoves
    b.churn.reversalLayers[p] += r.reversalLayers
    b.churn.changedLayers[p] += r.changedLayers
  }
  pairClassify(b.pair.costVsBase, run.cost.tokens, run.base.tokens)
  pairClassify(b.pair.costVsOld, run.cost.tokens, run.old.tokens)
  pairClassify(b.pair.costVsRet, run.cost.tokens, run.ret.tokens)
}
function finalizePair(p, costTokens, otherTokens, n) {
  return {
    wins: p.wins, ties: p.ties, losses: p.losses,
    meanPairedGainPct: rnd(p.sumPct / (n || 1), 4),
    totalTokenRatio: rnd(otherTokens > 0 ? costTokens / otherTokens : 0, 6),
    totalTokenGainPct: rnd(otherTokens > 0 ? 100 * (costTokens / otherTokens - 1) : 0, 4)
  }
}
function finalizeBucket(b) {
  const n = b.n || 1
  const avg = obj => Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, rnd(v / n, 6)]))
  const throughput = {}
  for (const p of POLICY_NAMES) throughput[p] = {
    rate: rnd(b.rates[p] / n, 6), tokens: rnd(b.tokens[p] / n, 4)
  }
  const totalTokens = Object.fromEntries(POLICY_NAMES.map(p => [p, rnd(b.tokens[p], 4)]))
  return {
    n: b.n,
    totalTokens,
    throughput,
    costVsBase: finalizePair(b.pair.costVsBase, b.tokens.cost, b.tokens.base, n),
    costVsOld: finalizePair(b.pair.costVsOld, b.tokens.cost, b.tokens.old, n),
    costVsRet: finalizePair(b.pair.costVsRet, b.tokens.cost, b.tokens.ret, n),
    movesStarted: { ...b.movesStarted, perRun: avg(b.movesStarted) },
    gb: { total: Object.fromEntries(POLICY_NAMES.map(p => [p, rnd(b.gb[p], 4)])), perRun: avg(b.gb) },
    forced: { total: { ...b.forced }, perRun: avg(b.forced) },
    forcedGb: { total: Object.fromEntries(POLICY_NAMES.map(p => [p, rnd(b.forcedGb[p], 4)])) },
    fallbacks: Object.fromEntries(Object.entries(b.fallbacks).map(([k, v]) => [k, { ...v }])),
    churn: {
      definition: `layer-ownership rapid reversal: changed layer returns to its prior slot within ${CHURN_WINDOW_SEC}s`,
      reversalMoves: { total: { ...b.churn.reversalMoves }, perRun: avg(b.churn.reversalMoves) },
      reversalLayers: { total: { ...b.churn.reversalLayers }, perRun: avg(b.churn.reversalLayers) },
      movedLayers: { total: { ...b.churn.changedLayers }, perRun: avg(b.churn.changedLayers) }
    }
  }
}

function computeVerification(seconds) {
  const evalHashes = new Set()
  for (const pattern of PATTERNS)
    for (const seed of SEEDS)
      evalHashes.add(telemetry.traceHash(telemetry.generateTestEpisode(pattern, seed, 3, seconds)))
  const priorTestHashes = new Set()
  for (const pattern of PATTERNS)
    for (const seed of PRIOR_SEEDS)
      priorTestHashes.add(telemetry.traceHash(telemetry.generateTestEpisode(pattern, seed, 3, seconds)))
  const trainEpisodes = runTelemetry.buildTrainingEpisodes()
  const trainHashes = runTelemetry.trainingHashesFor(seconds, trainEpisodes)
  const oldTrainHashes = runTelemetry.oldTrainingHashes(seconds)
  let overlapPriorTest = 0, overlapTraining = 0, overlapOldTraining = 0
  for (const h of evalHashes) {
    if (priorTestHashes.has(h)) overlapPriorTest++
    if (trainHashes.has(h)) overlapTraining++
    if (oldTrainHashes.has(h)) overlapOldTraining++
  }
  const expected = PATTERNS.length * SEEDS.length
  return {
    seconds,
    testPatterns: PATTERNS.slice(),
    seeds: { first: SEEDS[0], last: SEEDS[SEEDS.length - 1], count: SEEDS.length },
    priorTestSeeds: { first: PRIOR_SEEDS[0], last: PRIOR_SEEDS[PRIOR_SEEDS.length - 1], count: PRIOR_SEEDS.length },
    traceCount: expected,
    uniqueTraceHashes: evalHashes.size,
    priorTestTraceHashes: priorTestHashes.size,
    overlapWithPriorTest: overlapPriorTest,
    trainingTraceCount: trainEpisodes.length,
    uniqueTrainingTraceHashes: trainHashes.size,
    overlapWithTraining: overlapTraining,
    oldTrainingTraceHashes: oldTrainHashes.size,
    overlapWithOldTraining: overlapOldTraining,
    ok: evalHashes.size === expected && expected === 2000 &&
      trainHashes.size === trainEpisodes.length && trainHashes.size >= 1000 &&
      overlapPriorTest === 0 && overlapTraining === 0 && overlapOldTraining === 0
  }
}

function runBenchmark({
  gate = hybrid.loadGate(GATE_PATH),
  oldWeights = learnedWeights,
  newWeights = runTelemetry.loadFrozenWeights(WEIGHTS_PATH),
  seconds = SECONDS
} = {}) {
  const rigs = {}
  for (const [name, settings] of CONFIGS) {
    const makeHolder = () => ({ current: null })
    const holders = Object.fromEntries(POLICY_NAMES.map(p => [p, makeHolder()]))
    const asyncHook = asyncMigration.createAsyncHook()
    const made = {}
    for (const p of POLICY_NAMES) {
      const learned = p === 'cost'
        ? (ctx, mem) => {
          const act = holders.cost.current.decide(ctx, mem)
          if (ctx.forced) {
            if (!act || !act.plan || act.plan === ctx.current.plan) checks.forcedSuppressed++
            else if (!ctx.available.includes(act.plan)) checks.forcedInfeasible++
          }
          return act
        }
        : (ctx, mem) => holders[p].current.decide(ctx, mem)
      made[p] = liveRig(profiles, { ...settings, learned, asyncHook })
    }
    rigs[name] = { holders, made, settings }
  }
  const nSlots = rigs.default.made.base.options.cards.length
  const overall = emptyBucket()
  const byRig = {}, byPattern = {}, byRigPattern = {}
  for (const [name] of CONFIGS) byRig[name] = emptyBucket()
  for (const p of PATTERNS) byPattern[p] = emptyBucket()
  for (const [name] of CONFIGS) for (const p of PATTERNS)
    byRigPattern[`${name}:${p}`] = emptyBucket()

  const breakdown = {
    ticks: 0, hybridVoluntaryAccepted: 0, hybridVoluntaryVetoed: 0,
    forcedTicks: 0, forcedTargetChanged: 0, prefetchAttempts: 0,
    prefetchLayers: 0, prefetchGb: 0, forecastRiskTicks: 0, riskTicks: 0,
    predictionOutcomes: 0, falseAlarms: 0, falseAlarmRateSum: 0,
    skipped: {}, unionViolations: 0
  }
  const checks = {
    pairedComparisons: 0, independentSessions: 0, attemptsChecked: 0,
    unsafeAttempts: 0, prefetchReasonMismatch: 0, attemptSummaryMismatch: 0,
    costForcedTicks: 0, forcedSuppressed: 0, forcedInfeasible: 0,
    churnMovesMismatch: 0,
    maxInvariantError: 0, maxTimeAccountingError: 0, maxBaselineParityError: 0,
    maxRateError: 0, maxMovesParityError: 0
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

  for (const pattern of PATTERNS) {
    for (const seed of SEEDS) {
      const frames = telemetry.generateTestEpisode(pattern, seed, nSlots, seconds)
      for (const [configName] of CONFIGS) {
        const r = rigs[configName]
        const basePolicy = hybrid.createHybrid({ gate })
        const oldPolicy = prefetch.createPrefetch({ gate, weights: oldWeights })
        const retPolicy = prefetch.createPrefetch({ gate, weights: newWeights })
        const costPolicy = costAware.createCostAware({ gate, weights: newWeights })
        r.holders.base.current = basePolicy
        r.holders.old.current = oldPolicy
        r.holders.ret.current = retPolicy
        r.holders.cost.current = costPolicy
        const sessions = {
          base: r.made.base.session(), old: r.made.old.session(),
          ret: r.made.ret.session(), cost: r.made.cost.session()
        }
        const churn = Object.fromEntries(POLICY_NAMES.map(p => [p, createChurnTracker(r.made[p].initial.layers)]))
        const forcedGb = { base: 0, old: 0, ret: 0, cost: 0 }
        let prefetchReasonTicks = 0
        for (let t = 0; t < seconds; t++) {
          const res = {
            base: sessions.base.tick(frames[t]),
            old: sessions.old.tick(frames[t]),
            ret: sessions.ret.tick(frames[t]),
            cost: sessions.cost.tick(frames[t])
          }
          for (const p of POLICY_NAMES) {
            const l = res[p].learned
            if (l.reason === 'VRAM') forcedGb[p] += l.gb
            if (p === 'cost' && l.reason === 'prefetch') prefetchReasonTicks++
            churn[p].tick(l.layers, t + 1)
          }
        }
        const summaries = Object.fromEntries(POLICY_NAMES.map(p => [p, sessions[p].summary()]))
        checks.pairedComparisons++
        checks.independentSessions += 4
        for (const p of POLICY_NAMES) checkAsync(summaries[p].async, summaries[p].learned)

        const cps = costPolicy.summary()
        if (cps.prefetchAttempts !== costPolicy.attempts.length) checks.attemptSummaryMismatch++
        if (prefetchReasonTicks !== costPolicy.attempts.length) checks.prefetchReasonMismatch++
        checks.costForcedTicks += cps.forcedTicks
        for (const a of costPolicy.attempts) {
          checks.attemptsChecked++
          const safe = asyncMigration.unionFits(a.from, a.to, a.caps) &&
            a.to.every((n, i) => n <= a.caps[i]) && a.to.every((n, i) => n <= a.projCaps[i])
          if (!a.unionSafe || !safe) checks.unsafeAttempts++
        }
        for (const k of Object.keys(cps.skipped))
          breakdown.skipped[k] = (breakdown.skipped[k] || 0) + cps.skipped[k]
        for (const k of ['ticks', 'hybridVoluntaryAccepted', 'hybridVoluntaryVetoed', 'forcedTicks',
          'forcedTargetChanged', 'prefetchAttempts', 'prefetchLayers', 'prefetchGb',
          'forecastRiskTicks', 'riskTicks', 'predictionOutcomes', 'falseAlarms', 'unionViolations'])
          breakdown[k] += cps[k] || 0
        breakdown.falseAlarmRateSum += cps.falseAlarmRate || 0

        const run = {}
        for (const p of POLICY_NAMES) {
          const a = summaries[p].async
          const ch = churn[p].summary()
          if (ch.moves !== a.movesStarted) checks.churnMovesMismatch++
          run[p] = {
            tokens: a.tokens, rate: a.rate, movesStarted: a.movesStarted, gb: a.gb,
            forced: a.fallbacks.forced, forcedGb: forcedGb[p],
            pressure: a.fallbacks.pressure, staging: a.fallbacks.staging, short: a.fallbacks.short,
            reversalMoves: ch.reversalMoves, reversalLayers: ch.reversalLayers,
            changedLayers: ch.changedLayers
          }
        }
        addRun(overall, run)
        addRun(byRig[configName], run)
        addRun(byPattern[pattern], run)
        addRun(byRigPattern[`${configName}:${pattern}`], run)
      }
    }
  }
  breakdown.falseAlarmRate = rnd(breakdown.falseAlarmRateSum / Math.max(1, checks.pairedComparisons), 6)
  checks.attemptsOk = checks.prefetchReasonMismatch === 0 && checks.attemptSummaryMismatch === 0
  checks.ok = checks.pairedComparisons === 4000 && checks.independentSessions === 16000 &&
    checks.unsafeAttempts === 0 && checks.prefetchReasonMismatch === 0 &&
    checks.attemptSummaryMismatch === 0 && checks.forcedSuppressed === 0 &&
    checks.forcedInfeasible === 0 && checks.churnMovesMismatch === 0 &&
    checks.maxInvariantError < 1e-6 &&
    checks.maxTimeAccountingError < 1e-7 && checks.maxBaselineParityError < 1e-9 &&
    checks.maxRateError < 1e-9 && checks.maxMovesParityError < 1e-9
  for (const k of ['maxInvariantError', 'maxTimeAccountingError', 'maxBaselineParityError', 'maxRateError', 'maxMovesParityError'])
    checks[k] = rnd(checks[k], 12)
  const verification = computeVerification(seconds)
  const finalizeMap = (o, fn) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, fn(v)]))
  return {
    meta: {
      mode: 'single-full-frozen-benchmark',
      synthetic: true, notRealHardware: true, seconds,
      testPatterns: PATTERNS.slice(), seeds: { first: SEEDS[0], last: SEEDS[SEEDS.length - 1], count: SEEDS.length },
      configs: CONFIGS.map(([name]) => name),
      rigs: {
        default: { cards: rigs.default.made.base.options.cards.slice() },
        mixed: { cards: rigs.mixed.made.base.options.cards.slice() }
      },
      sessions: {
        base: 'frozen hybrid.createHybrid({gate}) no prefetch',
        old: 'prefetch.createPrefetch({gate}) with learned_weights.json',
        ret: 'prefetch.createPrefetch({gate, weights: telemetry_weights.json})',
        cost: 'cost_aware.createCostAware({gate, weights: telemetry_weights.json})'
      },
      asyncOptions: { ...asyncMigration.DEFAULT_ASYNC_OPTIONS },
      costWeightsFile: 'cost_weights.json',
      costOptions: costAware.normalizeOptions(),
      throughputMetric: 'summary.async.tokens and summary.async.rate on independent sessions with identical frames',
      extraComputeCaveat: 'Cost-aware controller adds per-decision forecast/cost feature computation in the CPU simulator; this extra compute time is not charged to simulated GPU decode time or tokens.',
      noTuningOnFinal: true,
      churnProxy: `layer-ownership rapid reversal within ${CHURN_WINDOW_SEC}s`
    },
    verification,
    checks,
    decisionBreakdown: breakdown,
    throughput: {
      overall: finalizeBucket(overall),
      byRig: finalizeMap(byRig, finalizeBucket),
      byPattern: finalizeMap(byPattern, finalizeBucket),
      byRigPattern: finalizeMap(byRigPattern, finalizeBucket)
    }
  }
}

function summaryLine(b) {
  const t = b.throughput
  const g = (k) => `${k}=${b[k].totalTokenGainPct >= 0 ? '+' : ''}${b[k].totalTokenGainPct}% ` +
    `(${b[k].wins}/${b[k].ties}/${b[k].losses})`
  return `rates=${t.base.rate.toFixed(4)}/${t.old.rate.toFixed(4)}/${t.ret.rate.toFixed(4)}/${t.cost.rate.toFixed(4)} ` +
    `costVsBase ${g('costVsBase')} costVsOld ${g('costVsOld')} costVsRet ${g('costVsRet')} ` +
    `moves=${POLICY_NAMES.map(p => b.movesStarted[p]).join('/')} ` +
    `gb=${POLICY_NAMES.map(p => b.gb.total[p].toFixed(1)).join('/')} ` +
    `forced=${POLICY_NAMES.map(p => b.forced.total[p]).join('/')} ` +
    `revMoves=${POLICY_NAMES.map(p => b.churn.reversalMoves.total[p]).join('/')}`
}

function main() {
  const results = runBenchmark()
  fs.writeFileSync(RESULTS_PATH, JSON.stringify(results, null, 2))
  console.log('verification', JSON.stringify(results.verification))
  console.log('checks', JSON.stringify(results.checks))
  console.log('breakdown', JSON.stringify(results.decisionBreakdown))
  console.log('overall', summaryLine(results.throughput.overall))
  for (const [k, v] of Object.entries(results.throughput.byRig))
    console.log('rig', k, summaryLine(v))
  for (const [k, v] of Object.entries(results.throughput.byPattern))
    console.log('pattern', k, summaryLine(v))
  console.log('wrote', path.basename(RESULTS_PATH))
  if (!results.verification.ok) throw Error('Verification failed')
  if (!results.checks.ok) throw Error('Checks failed: ' + JSON.stringify(results.checks))
}

if (require.main === module) main()

module.exports = {
  GATE_PATH, WEIGHTS_PATH, RESULTS_PATH, SECONDS, PATTERNS, SEEDS, PRIOR_SEEDS, CONFIGS,
  POLICY_NAMES, CHURN_WINDOW_SEC, createChurnTracker, emptyBucket, computeVerification,
  runBenchmark, summaryLine, main
}
