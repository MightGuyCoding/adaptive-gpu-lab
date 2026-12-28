'use strict'
// Fine-grained migration + ablation benchmark:
// - 8 binary ablation combinations of cost_aware (F=forced override, V=voluntary
//   veto, P=predictive prefetch), including 000 = frozen hybrid and 111 = full.
// - Fine engine separate: fixed per-decision ownership caps 1/2/4/8/16,
//   uncapped hybrid parity, and a causal economic adaptive size.
// 2000 new 60s traces (5 test patterns x 400 seeds 1500003..1500402), both rigs,
// independent sessions per policy per trace, rigs reused across traces.
const fs = require('node:fs')
const path = require('node:path')
const { liveRig, profiles } = require('./run_live.js')
const hybrid = require('./hybrid.js')
const asyncMigration = require('./async_migration.js')
const telemetry = require('./telemetry.js')
const costAware = require('./cost_aware.js')
const fineMigration = require('./fine_migration.js')
const runTelemetry = require('./run_telemetry.js')
const runCost = require('./run_cost.js')

const GATE_PATH = path.join(__dirname, 'hybrid_gate.json')
const RESULTS_PATH = path.join(__dirname, 'fine_results.json')
const TRACES_PATH = path.join(__dirname, 'fine_traces.csv')
const SECONDS = 60
const PATTERNS = telemetry.TEST_PATTERNS.slice()
const SEEDS = Array.from({ length: 400 }, (_, i) => 1500003 + i)
const PRIOR_SEED_RANGES = [
  { name: 'prior900', first: 900001, count: 400 },
  { name: 'prior1200', first: 1200001, count: 400 },
  { name: 'development', first: 1500001, count: 2 }
]
const CONFIGS = [['default', {}], ['mixed', hybrid.RIG_SETTINGS.mixed]]
const CHURN_WINDOW_SEC = 5

// Bit order in names is F V P (forcedOverride, voluntaryVeto, prefetch).
const ABLATION_DEFS = [
  ['000', false, false, false],
  ['100', true, false, false],
  ['010', false, true, false],
  ['001', false, false, true],
  ['110', true, true, false],
  ['101', true, false, true],
  ['011', false, true, true],
  ['111', true, true, true]
].map(([bits, forcedOverride, voluntaryVeto, prefetch]) => ({
  name: 'abl_' + bits, group: 'ablation', bits,
  ablation: { forcedOverride, voluntaryVeto, prefetch }
}))

const POLICY_DEFS = [
  {
    name: 'hybrid', group: 'baseline', description: 'frozen hybrid.createHybrid({gate}) default baseline'
  },
  ...ABLATION_DEFS.map(d => ({
    ...d,
    description: `cost_aware ablation F=${+d.ablation.forcedOverride} V=${+d.ablation.voluntaryVeto} P=${+d.ablation.prefetch}`
  })),
  ...fineMigration.FINE_CAPS.map(cap => ({
    name: 'fine_cap' + cap, group: 'fine', cap, mode: 'fixed',
    description: `fine engine wrapping frozen hybrid, per-decision ownership cap ${cap}`
  })),
  {
    name: 'fine_uncapped', group: 'fine', cap: null, mode: 'uncapped',
    description: 'fine engine uncapped (current frozen hybrid, parity baseline)'
  },
  {
    name: 'fine_adaptive', group: 'fine', cap: 'adaptive', mode: 'adaptive',
    description: 'fine engine causal economic choice of per-decision move size'
  }
]
const POLICY_NAMES = POLICY_DEFS.map(p => p.name)

function rnd(x, d = 6) {
  if (!Number.isFinite(x)) return 0
  const v = Number(x.toFixed(d))
  return Object.is(v, -0) ? 0 : v
}

function createPolicyDef(def, gate) {
  if (def.group === 'baseline') return hybrid.createHybrid({ gate })
  if (def.group === 'ablation')
    return costAware.createCostAware({ gate, options: { ablation: { ...def.ablation } } })
  if (def.mode === 'fixed') return fineMigration.createCappedFine({ gate, cap: def.cap })
  if (def.mode === 'uncapped') return fineMigration.createUncappedFine({ gate })
  return fineMigration.createAdaptiveFine({ gate })
}

function createRigSet(gate) {
  const rigs = {}
  for (const [configName, settings] of CONFIGS) {
    const holders = {}
    const made = {}
    for (const name of POLICY_NAMES) {
      const holder = { current: null }
      holders[name] = holder
      made[name] = liveRig(profiles, {
        ...settings,
        learned: (ctx, mem) => {
          const act = holder.current.decide(ctx, mem)
          if (holder.onDecide) holder.onDecide(ctx, act)
          return act
        },
        asyncHook: asyncMigration.createAsyncHook()
      })
    }
    rigs[configName] = { holders, made, settings }
  }
  return rigs
}

function computeVerification(seconds = SECONDS) {
  const evalHashes = new Set()
  for (const pattern of PATTERNS)
    for (const seed of SEEDS)
      evalHashes.add(telemetry.traceHash(telemetry.generateTestEpisode(pattern, seed, 3, seconds)))
  const priorSets = {}
  const priorHashes = new Set()
  for (const range of PRIOR_SEED_RANGES) {
    const s = new Set()
    for (const pattern of PATTERNS)
      for (let i = 0; i < range.count; i++)
        s.add(telemetry.traceHash(telemetry.generateTestEpisode(pattern, range.first + i, 3, seconds)))
    priorSets[range.name] = s
    for (const h of s) priorHashes.add(h)
  }
  const trainEpisodes = runTelemetry.buildTrainingEpisodes()
  const trainHashes = runTelemetry.trainingHashesFor(seconds, trainEpisodes)
  const oldTrainHashes = runTelemetry.oldTrainingHashes(seconds)
  let overlapPrior900 = 0, overlapPrior1200 = 0, overlapTraining = 0, overlapOldTraining = 0
  for (const h of evalHashes) {
    if (priorSets.prior900.has(h)) overlapPrior900++
    if (priorSets.prior1200.has(h)) overlapPrior1200++
    if (trainHashes.has(h)) overlapTraining++
    if (oldTrainHashes.has(h)) overlapOldTraining++
  }
  const expected = PATTERNS.length * SEEDS.length
  const overlapWithDevelopment = [...evalHashes].filter(h => priorSets.development.has(h)).length
  const overlapWithPriorTest = overlapPrior900 + overlapPrior1200 + overlapWithDevelopment
  return {
    seconds,
    testPatterns: PATTERNS.slice(),
    seeds: { first: SEEDS[0], last: SEEDS[SEEDS.length - 1], count: SEEDS.length },
    priorSeedRanges: PRIOR_SEED_RANGES.map(r => ({
      name: r.name, first: r.first, last: r.first + r.count - 1, count: r.count,
      uniqueTraceHashes: priorSets[r.name].size
    })),
    traceCount: expected,
    uniqueTraceHashes: evalHashes.size,
    overlapWithPrior900: overlapPrior900,
    overlapWithPrior1200: overlapPrior1200,
    overlapWithPriorTest,
    overlapWithDevelopment,
    trainingTraceCount: trainEpisodes.length,
    uniqueTrainingTraceHashes: trainHashes.size,
    overlapWithTraining: overlapTraining,
    oldTrainingTraceHashes: oldTrainHashes.size,
    overlapWithOldTraining: overlapOldTraining,
    ok: evalHashes.size === expected && expected === 2000 &&
      overlapWithPriorTest === 0 &&
      overlapTraining === 0 && overlapOldTraining === 0 &&
      trainHashes.size === trainEpisodes.length && trainHashes.size >= 1000
  }
}

function emptyBucket() {
  return {
    n: 0, tokens: 0, rates: 0, moves: 0, gb: 0, forced: 0, forcedGb: 0,
    forcedDecisions: 0, overflow: 0, overflowLayers: 0, forcedOverflows: 0,
    proposedMoves: 0, splitMoves: 0, directMoves: 0, noCandidate: 0, capViolations: 0,
    movedLayers: 0, changedLayers: 0, reversalLayers: 0, reversalMoves: 0,
    pressure: 0, staging: 0, short: 0,
    wins: 0, ties: 0, losses: 0, sumPct: 0, sumPctSq: 0, sumDiff: 0, sumDiffSq: 0
  }
}

function addRun(b, rec, hybridTokens) {
  b.n++
  b.tokens += rec.tokens
  b.rates += rec.rate
  b.moves += rec.movesStarted
  b.gb += rec.gb
  b.forced += rec.forced
  b.forcedGb += rec.forcedGb
  b.forcedDecisions += rec.forcedDecisions
  b.overflow += rec.overflow
  b.overflowLayers += rec.overflowLayers
  b.forcedOverflows += rec.forcedOverflows
  b.proposedMoves += rec.proposedMoves
  b.splitMoves += rec.splitMoves
  b.directMoves += rec.directMoves
  b.noCandidate += rec.noCandidate
  b.capViolations += rec.capViolations
  b.movedLayers += rec.movedLayers
  b.changedLayers += rec.changedLayers
  b.reversalLayers += rec.reversalLayers
  b.reversalMoves += rec.reversalMoves
  b.pressure += rec.pressure
  b.staging += rec.staging
  b.short += rec.short
  const diff = rec.tokens - hybridTokens
  const pct = hybridTokens > 0 ? 100 * (rec.tokens / hybridTokens - 1) : 0
  if (diff > 1e-9) b.wins++
  else if (diff < -1e-9) b.losses++
  else b.ties++
  b.sumPct += pct
  b.sumPctSq += pct * pct
  b.sumDiff += diff
  b.sumDiffSq += diff * diff
}

function finalizeBucket(b, def) {
  const n = b.n || 1
  const meanPct = b.sumPct / n
  const meanDiff = b.sumDiff / n
  const varPct = n > 1 ? Math.max(0, (b.sumPctSq - n * meanPct * meanPct) / (n - 1)) : 0
  const varDiff = n > 1 ? Math.max(0, (b.sumDiffSq - n * meanDiff * meanDiff) / (n - 1)) : 0
  const sePct = Math.sqrt(varPct / n)
  const seDiff = Math.sqrt(varDiff / n)
  const hybridTotal = b.tokens - b.sumDiff
  return {
    n: b.n,
    cap: def.cap === undefined ? null : def.cap,
    tokens: { total: rnd(b.tokens, 4), perTrace: rnd(b.tokens / n, 4) },
    rate: { mean: rnd(b.rates / n, 6), tokensOverSeconds: rnd(b.tokens / (b.n * SECONDS), 6) },
    vsHybrid: {
      wins: b.wins, ties: b.ties, losses: b.losses,
      meanPairedTokenDiff: rnd(meanDiff, 4),
      meanPairedTokenDiffStderr: rnd(seDiff, 4),
      meanPairedGainPct: rnd(meanPct, 4),
      meanPairedGainPctStderr: rnd(sePct, 4),
      totalTokenRatio: rnd(hybridTotal > 0 ? b.tokens / hybridTotal : 0, 6),
      totalTokenGainPct: rnd(hybridTotal > 0 ? 100 * (b.tokens / hybridTotal - 1) : 0, 4)
    },
    moves: { total: b.moves, perRun: rnd(b.moves / n, 4) },
    gb: { total: rnd(b.gb, 4), perRun: rnd(b.gb / n, 6) },
    forced: { total: b.forced, perRun: rnd(b.forced / n, 4) },
    forcedGb: { total: rnd(b.forcedGb, 4) },
    forcedDecisions: { total: b.forcedDecisions, perRun: rnd(b.forcedDecisions / n, 4) },
    capAndOverflow: {
      cap: def.cap === undefined ? null : def.cap,
      overflowTotal: b.overflow, overflowPerRun: rnd(b.overflow / n, 4),
      overflowLayersTotal: b.overflowLayers, overflowLayersPerRun: rnd(b.overflowLayers / n, 4),
      forcedOverflowsTotal: b.forcedOverflows, forcedOverflowsPerRun: rnd(b.forcedOverflows / n, 4),
      proposedMovesTotal: b.proposedMoves, splitMovesTotal: b.splitMoves,
      directMovesTotal: b.directMoves, noCandidateTotal: b.noCandidate,
      capViolationsTotal: b.capViolations
    },
    layers: {
      movedTotal: b.movedLayers, movedPerRun: rnd(b.movedLayers / n, 4),
      churnChangedTotal: b.changedLayers, churnChangedPerRun: rnd(b.changedLayers / n, 4),
      reversalLayersTotal: b.reversalLayers, reversalLayersPerRun: rnd(b.reversalLayers / n, 4),
      reversalMovesTotal: b.reversalMoves, reversalMovesPerRun: rnd(b.reversalMoves / n, 4)
    },
    fallbacks: { pressure: b.pressure, staging: b.staging, short: b.short }
  }
}

function computeAblationEffects(rows, defs = ABLATION_DEFS) {
  const comps = [
    { key: 'forcedOverride', bit: 0 },
    { key: 'voluntaryVeto', bit: 1 },
    { key: 'prefetch', bit: 2 }
  ]
  const out = {}
  for (const c of comps) {
    const acc = { pairs: 0, sumOn: 0, sumOff: 0, sumDiff: 0, sumPct: 0, winsOn: 0, ties: 0, lossesOn: 0 }
    for (const row of rows) {
      for (const d of defs) {
        if (d.bits[c.bit] !== '0') continue
        const onDef = defs.find(x => x.bits === d.bits.slice(0, c.bit) + '1' + d.bits.slice(c.bit + 1))
        const offTok = row.tokens[d.name], onTok = row.tokens[onDef.name]
        if (!Number.isFinite(offTok) || !Number.isFinite(onTok)) continue
        const diff = onTok - offTok
        acc.pairs++
        acc.sumOn += onTok; acc.sumOff += offTok; acc.sumDiff += diff
        acc.sumPct += offTok > 0 ? 100 * (onTok / offTok - 1) : 0
        if (diff > 1e-9) acc.winsOn++
        else if (diff < -1e-9) acc.lossesOn++
        else acc.ties++
      }
    }
    out[c.key] = {
      matchedPairs: acc.pairs,
      onMinusOffMeanTokens: rnd(acc.sumDiff / Math.max(1, acc.pairs), 4),
      onMinusOffMeanPct: rnd(acc.sumPct / Math.max(1, acc.pairs), 4),
      totalTokenRatioOnOverOff: rnd(acc.sumOff > 0 ? acc.sumOn / acc.sumOff : 0, 6),
      onWins: acc.winsOn, ties: acc.ties, onLosses: acc.lossesOn
    }
  }
  return out
}

function runBenchmark({
  gate = hybrid.loadGate(GATE_PATH),
  seconds = SECONDS,
  patterns = PATTERNS,
  seeds = SEEDS,
  verify = true,
  writeTraceFile = null,
  partitions = null,
  raw = false
} = {}) {
  if (seconds !== SECONDS) throw Error('Benchmark seconds fixed at 60 for fine run')
  const rigs = createRigSet(gate)
  const initialLayers = rigs.default.made.hybrid.initial.layers.slice()
  const nSlots = rigs.default.made.hybrid.options.cards.length

  const buckets = {}
  const makeBucketSet = () => Object.fromEntries(POLICY_NAMES.map(p => [p, emptyBucket()]))
  const overall = makeBucketSet()
  const byRig = {}, byPattern = {}, byRigPattern = {}
  for (const [name] of CONFIGS) byRig[name] = makeBucketSet()
  for (const pattern of patterns) byPattern[pattern] = makeBucketSet()
  for (const [name] of CONFIGS) for (const pattern of patterns)
    byRigPattern[`${name}:${pattern}`] = makeBucketSet()

  const checks = {
    pairedComparisons: 0, independentSessions: 0,
    forcedTicks: 0, forcedSuppressed: 0, forcedInfeasible: 0,
    churnMovesMismatch: 0, fineCapViolations: 0,
    maxInvariantError: 0, maxTimeAccountingError: 0, maxBaselineParityError: 0,
    maxRateError: 0, maxMovesParityError: 0,
    abl000TokenMismatch: 0, fineUncappedTokenMismatch: 0,
    fineSummaryMismatch: 0, ablSummaryMismatch: 0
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

  const traceRows = []
  const csvLines = []
  if (writeTraceFile) csvLines.push(['pattern', 'seed', 'rig', ...POLICY_NAMES].join(','))

  if (partitions) {
    // Merge unrounded totals. Each worker owns a distinct set of seeds.
    for (const part of partitions) {
      for (const key of Object.keys(checks))
        checks[key] = key.startsWith('max') ? Math.max(checks[key], part.checks[key]) : checks[key] + part.checks[key]
      function merge(dest, source) {
        for (const key of Object.keys(dest)) {
          if (typeof dest[key] === 'number') dest[key] += source[key]
          else merge(dest[key], source[key])
        }
      }
      merge(overall, part.overall)
      merge(byRig, part.byRig)
      merge(byPattern, part.byPattern)
      merge(byRigPattern, part.byRigPattern)
      traceRows.push(...part.traceRows)
      if (writeTraceFile) for (const row of part.traceRows)
        csvLines.push([row.pattern, row.seed, row.rig, ...POLICY_NAMES.map(p => row.tokens[p].toFixed(6))].join(','))
    }
  } else for (const pattern of patterns) {
    for (const seed of seeds) {
      const frames = telemetry.generateTestEpisode(pattern, seed, nSlots, seconds)
      for (const [configName] of CONFIGS) {
        const r = rigs[configName]
        const run = {}
        const tokenMap = {}
        for (const def of POLICY_DEFS) {
          const policy = createPolicyDef(def, gate)
          const holder = r.holders[def.name]
          holder.current = policy
          holder.onDecide = (ctx, act) => {
            if (!ctx.forced) return
            checks.forcedTicks++
            if (!act || !act.plan || act.plan === ctx.current.plan) checks.forcedSuppressed++
            else if (!ctx.available.includes(act.plan)) checks.forcedInfeasible++
          }
          const session = r.made[def.name].session()
          const churn = runCost.createChurnTracker(initialLayers, CHURN_WINDOW_SEC)
          let forcedGb = 0
          let learnedMoves = 0
          for (let t = 0; t < seconds; t++) {
            const res = session.tick(frames[t])
            const l = res.learned
            if (l.reason === 'VRAM') forcedGb += l.gb
            churn.tick(l.layers, t + 1)
          }
          holder.onDecide = null
          const summaries = session.summary()
          const a = summaries.async
          checks.independentSessions++
          checkAsync(a, summaries.learned)
          const ch = churn.summary()
          if (ch.moves !== a.movesStarted) checks.churnMovesMismatch++
          let ps = null
          if (def.group === 'fine') {
            ps = policy.summary()
            if (ps.capViolations !== 0) checks.fineCapViolations++
            if (ps.overflow !== ps.forcedOverflows) checks.fineSummaryMismatch++
          } else if (def.group === 'ablation') {
            ps = policy.summary()
            if (ps.options.ablation.forcedOverride !== def.ablation.forcedOverride ||
                ps.options.ablation.voluntaryVeto !== def.ablation.voluntaryVeto ||
                ps.options.ablation.prefetch !== def.ablation.prefetch) checks.ablSummaryMismatch++
          }
          const rec = {
            tokens: a.tokens, rate: a.rate, movesStarted: a.movesStarted, gb: a.gb,
            forced: a.fallbacks.forced, forcedGb,
            forcedDecisions: ps ? (def.group === 'fine' ? ps.forcedDecisions : ps.forcedTicks) : 0,
            overflow: ps && def.group === 'fine' ? ps.overflow : 0,
            overflowLayers: ps && def.group === 'fine' ? ps.overflowLayers : 0,
            forcedOverflows: ps && def.group === 'fine' ? ps.forcedOverflows : 0,
            proposedMoves: ps && def.group === 'fine' ? ps.proposedMoves : 0,
            splitMoves: ps && def.group === 'fine' ? ps.splitMoves : 0,
            directMoves: ps && def.group === 'fine' ? ps.directMoves : 0,
            noCandidate: ps && def.group === 'fine' ? ps.noCandidate : 0,
            capViolations: ps && def.group === 'fine' ? ps.capViolations : 0,
            movedLayers: a.layersMoved,
            changedLayers: ch.changedLayers,
            reversalLayers: ch.reversalLayers, reversalMoves: ch.reversalMoves,
            pressure: a.fallbacks.pressure, staging: a.fallbacks.staging, short: a.fallbacks.short
          }
          run[def.name] = rec
          tokenMap[def.name] = a.tokens
        }
        const hybridTokens = run.hybrid.tokens
        checks.pairedComparisons++
        if (Math.abs(run.abl_000.tokens - hybridTokens) > 1e-9) checks.abl000TokenMismatch++
        if (Math.abs(run.fine_uncapped.tokens - hybridTokens) > 1e-9) checks.fineUncappedTokenMismatch++
        for (const def of POLICY_DEFS) {
          addRun(overall[def.name], run[def.name], hybridTokens)
          addRun(byRig[configName][def.name], run[def.name], hybridTokens)
          addRun(byPattern[pattern][def.name], run[def.name], hybridTokens)
          addRun(byRigPattern[`${configName}:${pattern}`][def.name], run[def.name], hybridTokens)
        }
        traceRows.push({ pattern, seed, rig: configName, tokens: tokenMap })
        if (writeTraceFile) {
          const cols = POLICY_NAMES.map(p => tokenMap[p].toFixed(6))
          csvLines.push([pattern, seed, configName, ...cols].join(','))
        }
      }
    }
  }
  if (raw) return { checks, overall, byRig, byPattern, byRigPattern, traceRows }
  if (writeTraceFile) fs.writeFileSync(writeTraceFile, csvLines.join('\n') + '\n')

  const finalizeMap = (m) => Object.fromEntries(POLICY_NAMES.map(p => [p, finalizeBucket(m[p], POLICY_DEFS.find(d => d.name === p))]))
  const aggregates = {
    overall: finalizeMap(overall),
    byRig: Object.fromEntries(CONFIGS.map(([name]) => [name, finalizeMap(byRig[name])])),
    byPattern: Object.fromEntries(patterns.map(p => [p, finalizeMap(byPattern[p])])),
    byRigPattern: Object.fromEntries(CONFIGS.flatMap(([name]) =>
      patterns.map(p => [`${name}:${p}`, finalizeMap(byRigPattern[`${name}:${p}`])])))
  }
  const ablationEffects = {
    overall: computeAblationEffects(traceRows),
    byRig: Object.fromEntries(CONFIGS.map(([name]) => [
      name, computeAblationEffects(traceRows.filter(r => r.rig === name))
    ]))
  }
  const finalChecks = {
    ...checks,
    maxInvariantError: rnd(checks.maxInvariantError, 12),
    maxTimeAccountingError: rnd(checks.maxTimeAccountingError, 12),
    maxBaselineParityError: rnd(checks.maxBaselineParityError, 12),
    maxRateError: rnd(checks.maxRateError, 12),
    maxMovesParityError: rnd(checks.maxMovesParityError, 12)
  }
  finalChecks.expectedTraceRigPairs = patterns.length * seeds.length * CONFIGS.length
  finalChecks.expectedSessions = finalChecks.expectedTraceRigPairs * POLICY_NAMES.length
  finalChecks.ok = checks.pairedComparisons === finalChecks.expectedTraceRigPairs &&
    checks.independentSessions === finalChecks.expectedSessions &&
    checks.forcedSuppressed === 0 && checks.forcedInfeasible === 0 &&
    checks.churnMovesMismatch === 0 && checks.fineCapViolations === 0 &&
    checks.abl000TokenMismatch === 0 && checks.fineUncappedTokenMismatch === 0 &&
    checks.fineSummaryMismatch === 0 && checks.ablSummaryMismatch === 0 &&
    checks.maxInvariantError < 1e-6 && checks.maxTimeAccountingError < 1e-7 &&
    checks.maxBaselineParityError < 1e-9 && checks.maxRateError < 1e-9 &&
    checks.maxMovesParityError < 1e-9
  const verification = verify ? computeVerification(seconds) : null
  if (verification && !verification.ok) finalChecks.ok = false

  return {
    meta: {
      mode: 'fine-migration-and-ablation-frozen-benchmark',
      synthetic: true, notRealHardware: true, seconds,
      testPatterns: patterns.slice(),
      seeds: { first: seeds[0], last: seeds[seeds.length - 1], count: seeds.length },
      priorSeedRanges: PRIOR_SEED_RANGES.map(r => ({ ...r })),
      configs: CONFIGS.map(([name]) => name),
      rigs: {
        default: { cards: rigs.default.made.hybrid.options.cards.slice() },
        mixed: { cards: rigs.mixed.made.hybrid.options.cards.slice() }
      },
      policies: Object.fromEntries(POLICY_DEFS.map(d => [d.name, {
        group: d.group,
        description: d.description,
        ...(d.ablation ? { ablation: { ...d.ablation }, bitsFVP: d.bits } : {}),
        ...(d.group === 'fine' ? { cap: d.cap, mode: d.mode } : {})
      }])),
      asyncOptions: { ...asyncMigration.DEFAULT_ASYNC_OPTIONS },
      costOptions: costAware.normalizeOptions(),
      fineAblationSeparate: true,
      noTuningOnFinal: true,
      churnProxy: `layer-ownership rapid reversal within ${CHURN_WINDOW_SEC}s starting from rig.initial.layers`,
      throughputMetric: 'summary.async.tokens and summary.async.rate on independent sessions with identical frames',
      pairedTraceFile: writeTraceFile ? path.basename(writeTraceFile) : null,
      extraComputeCaveat: 'Controller/fine-search CPU time is not charged to simulated GPU decode time or tokens.',
      ablationEffectDefinition: 'paired matched contrasts of one binary toggle on vs off (other two fixed), averaged over 4000 trace-rig cases x 4 matched pairs = 16000 pairs'
    },
    verification,
    checks: finalChecks,
    ablationEffects,
    aggregates
  }
}

function lineFor(name, b) {
  const v = b.vsHybrid
  return `${name} rate=${b.rate.mean.toFixed(4)} tok=${b.tokens.perTrace.toFixed(1)} ` +
    `vsHybrid=${v.meanPairedGainPct >= 0 ? '+' : ''}${v.meanPairedGainPct.toFixed(3)}% ` +
    `(${v.wins}/${v.ties}/${v.losses}) moves=${b.moves.perRun.toFixed(2)} ` +
    `gb=${b.gb.perRun.toFixed(3)} forced=${b.forced.total} ` +
    `ovf=${b.capAndOverflow.overflowTotal} movedLayers=${b.layers.movedPerRun.toFixed(1)} ` +
    `revLayers=${b.layers.reversalLayersTotal}`
}

async function main() {
  const { Worker } = require('node:worker_threads')
  const count = Math.min(5, require('node:os').availableParallelism())
  const partitions = await Promise.all(Array.from({length:count}, (_,i) => new Promise((resolve,reject) => {
    const worker = new Worker(__filename, {workerData: SEEDS.filter((_,j) => j % count === i)})
    worker.once('message', resolve)
    worker.once('error', reject)
    worker.once('exit', code => { if (code) reject(Error('Benchmark worker failed: '+code)) })
  })))
  const results = runBenchmark({ writeTraceFile: TRACES_PATH, partitions })
  fs.writeFileSync(RESULTS_PATH, JSON.stringify(results, null, 2))
  console.log('verification', JSON.stringify(results.verification))
  console.log('checks', JSON.stringify(results.checks))
  console.log('ablationEffects overall', JSON.stringify(results.ablationEffects.overall))
  for (const name of POLICY_NAMES)
    console.log('overall', lineFor(name, results.aggregates.overall[name]))
  for (const [rig, m] of Object.entries(results.aggregates.byRig))
    for (const name of ['hybrid', 'abl_111', 'fine_cap1', 'fine_cap16', 'fine_uncapped', 'fine_adaptive'])
      console.log('rig', rig, lineFor(name, m[name]))
  console.log('wrote', path.basename(RESULTS_PATH), path.basename(TRACES_PATH))
  if (!results.verification || !results.verification.ok) throw Error('Verification failed')
  if (!results.checks.ok) throw Error('Checks failed: ' + JSON.stringify(results.checks))
}

if (require.main === module) {
  const {isMainThread, parentPort, workerData} = require('node:worker_threads')
  if (isMainThread) main().catch(e => { console.error(e); process.exitCode = 1 })
  else parentPort.postMessage(runBenchmark({ seeds:workerData, raw:true, verify:false }))
}

module.exports = {
  GATE_PATH, RESULTS_PATH, TRACES_PATH, SECONDS, PATTERNS, SEEDS, PRIOR_SEED_RANGES,
  CONFIGS, CHURN_WINDOW_SEC, ABLATION_DEFS, POLICY_DEFS, POLICY_NAMES,
  createPolicyDef, createRigSet, computeVerification, emptyBucket, addRun,
  finalizeBucket, computeAblationEffects, runBenchmark, lineFor, main
}
