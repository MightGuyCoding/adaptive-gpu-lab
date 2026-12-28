'use strict'
// Out-of-sample stress validation of the frozen fine-grained adaptive scheduler
// against the frozen hybrid baseline. Everything here is deterministic synthetic
// simulation using the existing local modules; no tuning is performed.
const fs = require('node:fs')
const path = require('node:path')
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads')
const { liveRig, profiles } = require('./run_live.js')
const hybrid = require('./hybrid.js')
const fineMigration = require('./fine_migration.js')
const asyncMigration = require('./async_migration.js')
const telemetry = require('./telemetry.js')

const ROOT = __dirname
const GATE_PATH = path.join(ROOT, 'hybrid_gate.json')
const RESULTS_PATH = path.join(ROOT, 'stress_results.json')

const SECONDS = 60
const N_SLOTS = 3
const PATTERNS = telemetry.TEST_PATTERNS.slice()
const TEST_SEED_FIRST = 2000001
const TEST_SEED_COUNT = 100
const SEEDS = Array.from({ length: TEST_SEED_COUNT }, (_, i) => TEST_SEED_FIRST + i)
const OLD_SEED_RANGE = { first: 1500001, count: 402, last: 1500402 }
const DEFAULT_DECISION_MS = 2
const DEFAULT_LINK = 12
const CONFIG_NAMES = ['default', 'mixed']
const CONFIGS = [
  ['default', {}],
  ['mixed', { cards: hybrid.RIG_SETTINGS.mixed.cards.slice() }]
]
const WORKER_COUNT = 3

function rnd(x, d = 6) {
  if (!Number.isFinite(x)) return 0
  const v = Number(x.toFixed(d))
  return Object.is(v, -0) ? 0 : v
}

function buildSettings() {
  const specs = []
  for (const link of [3, 6, 12, 24]) {
    specs.push({
      name: 'link' + link,
      group: 'link',
      link,
      asyncOptions: {},
      baselineExtraMs: 0,
      challengerExtraMs: 0,
      extraOverheadMs: 0
    })
  }
  for (const contention of [0.50, 0.75]) {
    specs.push({
      name: 'contention' + Math.round(contention * 100),
      group: 'contention',
      link: DEFAULT_LINK,
      asyncOptions: { contention },
      baselineExtraMs: 0,
      challengerExtraMs: 0,
      extraOverheadMs: 0
    })
  }
  for (const extra of [2, 5, 10, 20]) {
    specs.push({
      name: 'overhead' + extra,
      group: 'overhead',
      link: DEFAULT_LINK,
      asyncOptions: {},
      baselineExtraMs: 0,
      challengerExtraMs: extra,
      extraOverheadMs: extra
    })
  }
  return specs
}

const SETTINGS = buildSettings()

function normalizedAsyncOptions(spec) {
  return asyncMigration.normalizeOptions(spec.asyncOptions || {})
}

function effectiveRigSettings(spec, configName, role) {
  const base = Object.fromEntries(CONFIGS)[configName]
  if (!base) throw Error('Unknown rig config ' + configName)
  const extraMs = role === 'challenger' ? spec.challengerExtraMs : spec.baselineExtraMs
  // Only the named factor changes for each sweep setting:
  // link sweeps change link; contention sweeps change asyncHook options only;
  // overhead sweeps change challenger decisionMs only (baseline stays at 2 ms).
  return {
    ...base,
    cards: base.cards ? base.cards.slice() : undefined,
    link: spec.link,
    decisionMs: DEFAULT_DECISION_MS + extraMs
  }
}

function baselineSignature(spec, configName) {
  return JSON.stringify({
    config: configName,
    cards: configName === 'mixed' ? hybrid.RIG_SETTINGS.mixed.cards.slice() : 'default',
    link: spec.link,
    decisionMs: DEFAULT_DECISION_MS + spec.baselineExtraMs,
    async: normalizedAsyncOptions(spec)
  })
}

function rigSignature(spec, configName, role) {
  const s = effectiveRigSettings(spec, configName, role)
  return JSON.stringify({
    config: configName,
    cards: configName === 'mixed' ? s.cards : 'default',
    link: s.link,
    decisionMs: s.decisionMs,
    async: normalizedAsyncOptions(spec)
  })
}

function freshPolicy(role, gate) {
  if (role === 'baseline') return hybrid.createHybrid({ gate })
  if (role === 'challenger') return fineMigration.createAdaptiveFine({ gate })
  throw Error('Unknown policy role ' + role)
}

// Reusable rigs keyed by effective rig settings, plus a policy holder so every
// independent session receives a brand-new policy object.
function createRigPool(gate, settings = SETTINGS, configNames = CONFIG_NAMES) {
  const rigs = new Map()
  function getRig(spec, configName, role) {
    const key = rigSignature(spec, configName, role)
    let entry = rigs.get(key)
    if (entry) return entry
    const holder = { current: null }
    const rigSettings = effectiveRigSettings(spec, configName, role)
    if (rigSettings.cards === undefined) delete rigSettings.cards
    const asyncOpts = normalizedAsyncOptions(spec)
    const learned = (ctx, mem) => holder.current.decide(ctx, mem)
    const rig = liveRig(profiles, {
      ...rigSettings,
      learned,
      asyncHook: asyncMigration.createAsyncHook(asyncOpts)
    })
    if (rig.options.cards.length !== N_SLOTS)
      throw Error('Expected 3 card slots for shared frames, got ' + rig.options.cards.length)
    entry = { rig, holder, key }
    rigs.set(key, entry)
    return entry
  }
  for (const spec of settings)
    for (const configName of configNames) {
      getRig(spec, configName, 'baseline')
      getRig(spec, configName, 'challenger')
    }
  return { getRig, rigs, gate }
}

function checkAsyncSummary(asyncSummary, learnedSummary, seconds) {
  const errors = []
  const push = (label, value, tol) => {
    if (!(Math.abs(value) <= tol)) errors.push({ label, value })
  }
  const s = asyncSummary
  push('tokensIdentity', s.tokens - (s.baselineTokens + s.overlapTokens), 1e-6)
  const timeSum = s.overlapSeconds + s.freeComputeSeconds + s.setupSeconds +
    s.syncSeconds + s.fallbackBlockingSeconds + s.checkSeconds + s.pauseSeconds
  push('timeAccounting', timeSum - s.ticks, 1e-7)
  push('tickCount', s.ticks - seconds, 0)
  push('baselineParity', s.baselineTokens - learnedSummary.tokens, 1e-9)
  push('movesParity', s.movesStarted - learnedSummary.moves, 0)
  push('gbParity', s.gb - learnedSummary.gb, 1e-9)
  if (s.ticks > 0) push('rateIdentity', s.rate - s.tokens / s.ticks, 1e-9)
  return errors
}

function emptyChecks() {
  return {
    sessionsChecked: 0,
    invariantViolations: 0,
    maxInvariantError: 0,
    maxTimeAccountingError: 0,
    maxBaselineParityError: 0,
    maxRateError: 0,
    maxMovesParityError: 0,
    maxGbParityError: 0
  }
}

function recordSessionChecks(checks, asyncSummary, learnedSummary, seconds, result) {
  checks.sessionsChecked++
  checks.maxInvariantError = Math.max(checks.maxInvariantError,
    Math.abs(asyncSummary.tokens - (asyncSummary.baselineTokens + asyncSummary.overlapTokens)))
  const timeSum = asyncSummary.overlapSeconds + asyncSummary.freeComputeSeconds +
    asyncSummary.setupSeconds + asyncSummary.syncSeconds +
    asyncSummary.fallbackBlockingSeconds + asyncSummary.checkSeconds + asyncSummary.pauseSeconds
  checks.maxTimeAccountingError = Math.max(checks.maxTimeAccountingError, Math.abs(timeSum - asyncSummary.ticks))
  checks.maxBaselineParityError = Math.max(checks.maxBaselineParityError,
    Math.abs(asyncSummary.baselineTokens - learnedSummary.tokens))
  checks.maxRateError = Math.max(checks.maxRateError,
    Math.abs(asyncSummary.rate - (asyncSummary.ticks ? asyncSummary.tokens / asyncSummary.ticks : 0)))
  checks.maxMovesParityError = Math.max(checks.maxMovesParityError,
    Math.abs(asyncSummary.movesStarted - learnedSummary.moves))
  checks.maxGbParityError = Math.max(checks.maxGbParityError,
    Math.abs(asyncSummary.gb - learnedSummary.gb))
  const errors = checkAsyncSummary(asyncSummary, learnedSummary, seconds)
  if (errors.length) checks.invariantViolations += errors.length
  return result
}

function runSession(entry, role, gate, frames) {
  // Fresh policy per independent session; reusable rig; fresh session state.
  const policy = freshPolicy(role, gate)
  entry.holder.current = policy
  const session = entry.rig.session()
  let forcedGb = 0
  for (let t = 0; t < frames.length; t++) {
    const out = session.tick(frames[t])
    if (out.learned.reason === 'VRAM') forcedGb += out.learned.gb
  }
  const summary = session.summary()
  const as = summary.async
  const learned = summary.learned
  const metrics = {
    tokens: as.tokens,
    tokensPerSecond: as.rate,
    seconds: as.ticks,
    gb: learned.gb,
    moves: learned.moves,
    forced: as.fallbacks.forced,
    forcedGb
  }
  return { metrics, asyncSummary: as, learnedSummary: learned, policy }
}

function createEvaluator({ gate, settings = SETTINGS, configNames = CONFIG_NAMES, seconds = SECONDS } = {}) {
  const pool = createRigPool(gate, settings, configNames)
  const checks = emptyChecks()

  function evaluateEpisode(pattern, seed, frames) {
    if (!Array.isArray(frames) || frames.length !== seconds)
      throw Error('Expected ' + seconds + ' frames, got ' + (frames && frames.length))
    const hash = telemetry.traceHash(frames)
    const pairs = []
    let sessionsRun = 0
    let baselineCacheHits = 0
    for (const configName of configNames) {
      const cachedBaseline = new Map()
      for (const spec of settings) {
        const baseSig = baselineSignature(spec, configName)
        let baseMetrics = cachedBaseline.get(baseSig)
        if (baseMetrics) {
          baselineCacheHits++
        } else {
          const baseEntry = pool.getRig(spec, configName, 'baseline')
          const baseRun = runSession(baseEntry, 'baseline', gate, frames)
          sessionsRun++
          recordSessionChecks(checks, baseRun.asyncSummary, baseRun.learnedSummary, frames.length, baseRun)
          baseMetrics = baseRun.metrics
          cachedBaseline.set(baseSig, baseMetrics)
        }
        const chalEntry = pool.getRig(spec, configName, 'challenger')
        const chalRun = runSession(chalEntry, 'challenger', gate, frames)
        sessionsRun++
        recordSessionChecks(checks, chalRun.asyncSummary, chalRun.learnedSummary, frames.length, chalRun)
        pairs.push({
          setting: spec.name,
          config: configName,
          baseline: baseMetrics,
          challenger: chalRun.metrics
        })
      }
    }
    return { pattern, seed, hash, pairs, sessionsRun, baselineCacheHits, checks }
  }

  return {
    evaluateEpisode,
    checks,
    rigs: pool.rigs,
    sessionCount: () => checks.sessionsChecked,
    resetChecks: () => {
      Object.assign(checks, emptyChecks())
    }
  }
}

function newBucket() {
  return {
    n: 0,
    baseSeconds: 0, chalSeconds: 0,
    baseTokens: 0, chalTokens: 0,
    baseRateSum: 0, chalRateSum: 0,
    baseGb: 0, chalGb: 0,
    baseMoves: 0, chalMoves: 0,
    baseForced: 0, chalForced: 0,
    baseForcedGb: 0, chalForcedGb: 0,
    wins: 0, ties: 0, losses: 0, sumPairedGainPct: 0
  }
}

function addPair(bucket, base, chal) {
  bucket.n++
  bucket.baseSeconds += base.seconds
  bucket.chalSeconds += chal.seconds
  bucket.baseTokens += base.tokens
  bucket.chalTokens += chal.tokens
  bucket.baseRateSum += base.tokensPerSecond
  bucket.chalRateSum += chal.tokensPerSecond
  bucket.baseGb += base.gb
  bucket.chalGb += chal.gb
  bucket.baseMoves += base.moves
  bucket.chalMoves += chal.moves
  bucket.baseForced += base.forced
  bucket.chalForced += chal.forced
  bucket.baseForcedGb += base.forcedGb
  bucket.chalForcedGb += chal.forcedGb
  const diff = chal.tokens - base.tokens
  if (diff > 1e-9) bucket.wins++
  else if (diff < -1e-9) bucket.losses++
  else bucket.ties++
  bucket.sumPairedGainPct += base.tokens > 0 ? 100 * (chal.tokens / base.tokens - 1) : 0
}

function finalizeBucket(b) {
  const n = b.n || 1
  const baseTps = b.baseSeconds > 0 ? b.baseTokens / b.baseSeconds : 0
  const chalTps = b.chalSeconds > 0 ? b.chalTokens / b.chalSeconds : 0
  const gainPct = b.baseTokens > 0 ? 100 * (b.chalTokens / b.baseTokens - 1) : 0
  const pair = (base, chal, digits) => ({
    baseline: rnd(base, digits),
    challenger: rnd(chal, digits),
    delta: rnd(chal - base, digits)
  })
  return {
    n: b.n,
    simulatedSeconds: pair(b.baseSeconds, b.chalSeconds, 6),
    totalAsyncTokens: pair(b.baseTokens, b.chalTokens, 4),
    asyncTokensPerSecond: {
      baseline: rnd(baseTps, 6),
      challenger: rnd(chalTps, 6),
      delta: rnd(chalTps - baseTps, 6),
      meanPerEpisode: pair(b.baseRateSum / n, b.chalRateSum / n, 6)
    },
    gain: {
      pct: rnd(gainPct, 4),
      ratio: rnd(b.baseTokens > 0 ? b.chalTokens / b.baseTokens : 0, 6),
      meanPairedPct: rnd(b.sumPairedGainPct / n, 4)
    },
    wins: b.wins,
    ties: b.ties,
    losses: b.losses,
    gb: pair(b.baseGb, b.chalGb, 4),
    moves: pair(b.baseMoves, b.chalMoves, 6),
    forced: pair(b.baseForced, b.chalForced, 6),
    forcedGb: pair(b.baseForcedGb, b.chalForcedGb, 4)
  }
}

function createAggregator(settings = SETTINGS, configNames = CONFIG_NAMES) {
  const raw = {}
  for (const spec of settings) {
    raw[spec.name] = {
      overall: newBucket(),
      byRig: Object.fromEntries(configNames.map(c => [c, newBucket()]))
    }
  }
  function addEpisodeResult(ep) {
    for (const p of ep.pairs) {
      const slot = raw[p.setting]
      if (!slot) throw Error('Unknown setting in episode result: ' + p.setting)
      addPair(slot.overall, p.baseline, p.challenger)
      if (!slot.byRig[p.config]) throw Error('Unknown rig in episode result: ' + p.config)
      addPair(slot.byRig[p.config], p.baseline, p.challenger)
    }
  }
  function finalize(settingsMeta) {
    const out = {}
    for (const spec of settingsMeta) {
      const r = raw[spec.name]
      out[spec.name] = {
        overall: finalizeBucket(r.overall),
        byRig: Object.fromEntries(configNames.map(c => [c, finalizeBucket(r.byRig[c])]))
      }
    }
    return out
  }
  return { raw, addEpisodeResult, finalize }
}

function computeBreakEven(points) {
  const sorted = points
    .filter(p => p && Number.isFinite(p.extraMs) && Number.isFinite(p.gainPct))
    .slice()
    .sort((a, b) => a.extraMs - b.extraMs)
  if (sorted.length < 2) {
    return { exists: false, reason: 'insufficientPoints', points: sorted, bracket: null, interpolatedMs: null }
  }
  const zero = sorted.find(p => Math.abs(p.gainPct) <= 1e-12)
  if (zero) {
    return {
      exists: true,
      points: sorted,
      bracket: { low: { ...zero }, high: { ...zero } },
      interpolatedMs: zero.extraMs,
      reason: 'exactZeroAtTestedPoint'
    }
  }
  for (let i = 0; i + 1 < sorted.length; i++) {
    const a = sorted[i], b = sorted[i + 1]
    if ((a.gainPct > 0 && b.gainPct < 0) || (a.gainPct < 0 && b.gainPct > 0)) {
      const t = a.gainPct / (a.gainPct - b.gainPct)
      const ms = a.extraMs + (b.extraMs - a.extraMs) * t
      return {
        exists: true,
        points: sorted,
        bracket: { low: { ...a }, high: { ...b } },
        interpolatedMs: rnd(ms, 6),
        direction: a.gainPct > 0 ? 'positiveToNegative' : 'negativeToPositive',
        reason: 'signChangeBetweenAdjacentTestedPoints'
      }
    }
  }
  const allPositive = sorted.every(p => p.gainPct > 0)
  const allNegative = sorted.every(p => p.gainPct < 0)
  return {
    exists: false,
    points: sorted,
    bracket: null,
    interpolatedMs: null,
    reason: allPositive ? 'allPositiveUpToMaxTestedOverhead'
      : allNegative ? 'allNegativeFromMinTestedOverhead' : 'noSignChange'
  }
}

function buildBreakEven(results) {
  const rs = results.settings || {}
  const hasDefault = !!(rs.link12 && rs.link12.overall)
  const overheadPoints = []
  if (hasDefault)
    overheadPoints.push({ extraMs: 0, setting: 'link12', gainPct: rs.link12.overall.gain.pct })
  for (const spec of SETTINGS.filter(s => s.group === 'overhead'))
    if (rs[spec.name] && rs[spec.name].overall)
      overheadPoints.push({
        extraMs: spec.extraOverheadMs,
        setting: spec.name,
        gainPct: rs[spec.name].overall.gain.pct
      })
  const byRig = {}
  for (const configName of CONFIG_NAMES) {
    const hasRig = !!(hasDefault && rs.link12.byRig && rs.link12.byRig[configName])
    if (!hasRig && !SETTINGS.some(s => s.group === 'overhead' && rs[s.name] && rs[s.name].byRig && rs[s.name].byRig[configName]))
      continue
    const pts = []
    if (hasRig)
      pts.push({ extraMs: 0, setting: 'link12', gainPct: rs.link12.byRig[configName].gain.pct })
    for (const spec of SETTINGS.filter(s => s.group === 'overhead'))
      if (rs[spec.name] && rs[spec.name].byRig && rs[spec.name].byRig[configName])
        pts.push({
          extraMs: spec.extraOverheadMs,
          setting: spec.name,
          gainPct: rs[spec.name].byRig[configName].gain.pct
        })
    byRig[configName] = computeBreakEven(pts)
  }
  return {
    metric: 'extra controller overhead ms added to challenger decisionMs (baseline fixed at 2 ms), link 12 GB/s',
    basis: 'paired total async token gain vs frozen hybrid baseline; linear interpolation between adjacent tested overheads',
    overall: computeBreakEven(overheadPoints),
    byRig
  }
}

function seedRange(first, count) {
  return Array.from({ length: count }, (_, i) => first + i)
}

function verifyHashes({ newHashes, patterns = PATTERNS, seconds = SECONDS,
  oldSeedRange = OLD_SEED_RANGE, nSlots = N_SLOTS } = {}) {
  const newSet = new Set(newHashes)
  const oldSeedList = seedRange(oldSeedRange.first, oldSeedRange.count)
  const oldHashes = new Set()
  for (const pattern of patterns)
    for (const seed of oldSeedList) {
      const frames = telemetry.generateTestEpisode(pattern, seed, nSlots, seconds)
      oldHashes.add(telemetry.traceHash(frames))
    }
  let overlap = 0
  for (const h of newSet) if (oldHashes.has(h)) overlap++
  const oldTraceCount = patterns.length * oldSeedRange.count
  return {
    newTraceCount: newHashes.length,
    uniqueNewTraceHashes: newSet.size,
    newHashesUnique: newSet.size === newHashes.length,
    newHashDuplicates: newHashes.length - newSet.size,
    oldSeeds: {
      first: oldSeedRange.first,
      last: oldSeedRange.first + oldSeedRange.count - 1,
      count: oldSeedRange.count
    },
    oldPatterns: patterns.slice(),
    oldTraceCount,
    uniqueOldTraceHashes: oldHashes.size,
    oldHashesUnique: oldHashes.size === oldTraceCount,
    oldHashesCompared: oldHashes.size,
    overlapWithOldSeeds: overlap,
    disjointFromOldSeeds: overlap === 0,
    ok: newSet.size === newHashes.length && overlap === 0
  }
}

// Worker entrypoint: each worker creates its own reusable rig pool and processes
// its assigned episodes, posting one compact result per episode.
async function workerMain() {
  const { gate, settings, configNames, seconds, episodes } = workerData
  const evaluator = createEvaluator({ gate, settings, configNames, seconds })
  for (const ep of episodes) {
    const frames = telemetry.generateTestEpisode(ep.pattern, ep.seed, N_SLOTS, seconds)
    const result = evaluator.evaluateEpisode(ep.pattern, ep.seed, frames)
    parentPort.postMessage({
      type: 'episode',
      result: {
        pattern: result.pattern,
        seed: result.seed,
        hash: result.hash,
        pairs: result.pairs,
        sessionsRun: result.sessionsRun,
        baselineCacheHits: result.baselineCacheHits
      }
    })
  }
  parentPort.postMessage({ type: 'done', checks: evaluator.checks })
}

if (!isMainThread && workerData && workerData.stressWorker) {
  workerMain().catch(err => {
    parentPort.postMessage({ type: 'fatal', error: (err && err.stack) || String(err) })
  })
} else if (isMainThread && require.main === module) {
  runStress().catch(err => {
    console.error(err && err.stack || err)
    process.exitCode = 1
  })
}

function buildMeta({ settings, configNames, seconds, patterns, seeds, oldSeeds, workerCount }) {
  return {
    mode: 'out-of-sample stress validation (frozen policies, no tuning)',
    synthetic: true,
    notRealHardware: true,
    seconds,
    patterns: patterns.slice(),
    seeds: { first: seeds[0], last: seeds[seeds.length - 1], count: seeds.length },
    configs: configNames.slice(),
    rigs: Object.fromEntries(CONFIGS.filter(([n]) => configNames.includes(n)).map(([name, s]) => [name, {
      cards: s.cards ? s.cards.slice() : ['3090', '3060', '3060']
    }])),
    policies: {
      baseline: 'frozen hybrid.createHybrid({gate}) using hybrid_gate.json',
      challenger: 'fine_migration.createAdaptiveFine({gate}) using frozen default cost model (cost_weights.json), no overrides'
    },
    gateFile: path.basename(GATE_PATH),
    asyncHookDefaults: { ...asyncMigration.DEFAULT_ASYNC_OPTIONS },
    adaptiveCostOptionsDefault: JSON.parse(JSON.stringify(fineMigration.DEFAULT_COST_OPTIONS)),
    adaptiveModelDefaultsUnchangedAcrossAllSettings: true,
    runner: 'existing run_live.liveRig + async_migration.createAsyncHook factory per session',
    freshPolicyPerSession: true,
    rigsReusedAcrossSessions: true,
    framesReusedAcrossRigsAndSettings: true,
    baselineCaching: 'baseline outcomes with identical effective settings cached within each episode and reused across overhead settings',
    metric: 'async_migration tracker summary.tokens and summary.rate (never blocking learned tokens)',
    forcedDefinition: 'async summary.fallbacks.forced (forced moves that had to block); forcedGb also recorded from VRAM ticks',
    settings: settings.map(spec => {
      const asyncEff = normalizedAsyncOptions(spec)
      return {
        name: spec.name,
        group: spec.group,
        link: spec.link,
        asyncHookOptions: asyncEff,
        baselineDecisionMs: DEFAULT_DECISION_MS + spec.baselineExtraMs,
        challengerDecisionMs: DEFAULT_DECISION_MS + spec.challengerExtraMs,
        extraAdaptiveOverheadMs: spec.challengerExtraMs,
        oneChangeAtATime: spec.group === 'link'
          ? 'link=' + spec.link + ' only'
          : spec.group === 'contention'
            ? 'actual asyncHook contention=' + spec.asyncOptions.contention + ' only; adaptive cost model left default'
            : 'challenger decisionMs=' + (DEFAULT_DECISION_MS + spec.challengerExtraMs) +
              ' ms (' + DEFAULT_DECISION_MS + '+' + spec.challengerExtraMs + ') only; baseline stays 2 ms'
      }
    }),
    workerThreads: workerCount,
    seedDisjointnessCheck: 'new hashes vs same test patterns for seeds ' +
      oldSeeds.first + '..' + (oldSeeds.first + oldSeeds.count - 1),
    limits: [
      'Deterministic synthetic telemetry, not real hardware measurements',
      'Frozen gate trained on 90 s episodes; evaluation uses 60 s new episodes',
      'Adaptive cost model defaults are not retuned when actual async contention changes',
      'Controller overhead is modeled as extra decisionMs deducted by live_engine on every active tick for challenger only',
      'Only two 3-slot rigs and the five telemetry TEST_PATTERNS; no real workload traces'
    ]
  }
}

function partialResults({ meta, aggregator, settings, progress, verification, checks, status, sessionsRun, baselineCacheHits }) {
  const out = {
    meta: { ...meta, status, progress },
    verification: verification || null,
    checks: checks || null,
    results: aggregator ? { settings: aggregator.finalize(settings), breakEvenOverhead: null } : null
  }
  if (aggregator) out.breakEvenOverhead = buildBreakEven(out.results)
  return out
}

function writeJsonIncremental(file, obj) {
  if (!file) return
  fs.writeFileSync(file, JSON.stringify(obj, null, 2))
}

async function runStress(options = {}) {
  const settings = (options.settings || SETTINGS).map(s => ({ ...s }))
  const configNames = (options.configNames || CONFIG_NAMES).slice()
  const patterns = (options.patterns || PATTERNS).slice()
  const seeds = (options.seeds || SEEDS).slice()
  const seconds = options.seconds || SECONDS
  const oldSeeds = options.oldSeeds || OLD_SEED_RANGE
  const workerCount = options.workerCount ?? WORKER_COUNT
  const resultsPath = options.resultsPath === undefined ? RESULTS_PATH : options.resultsPath
  const writeIncremental = options.incremental !== false
  const checkpointEvery = options.checkpointEvery || 10
  const gate = options.gate || hybrid.loadGate(GATE_PATH)
  const quiet = options.quiet === true
  const nSlots = options.nSlots || N_SLOTS

  if (nSlots !== N_SLOTS) throw Error('Stress validation expects 3-slot rigs')
  if (!Number.isInteger(workerCount) || workerCount < 1 || workerCount > 3)
    throw Error('workerCount must be 1..3')

  const episodes = []
  for (const pattern of patterns)
    for (const seed of seeds) episodes.push({ pattern, seed })
  const totalEpisodes = episodes.length
  const meta = buildMeta({ settings, configNames, seconds, patterns, seeds, oldSeeds, workerCount })
  meta.expectedPairedComparisons = totalEpisodes * configNames.length * settings.length
  const uniqueBaselineKeys = new Set(settings.map(s => baselineSignature(s, 'default'))).size
  meta.expectedIndependentSessions = totalEpisodes * configNames.length * (uniqueBaselineKeys + settings.length)
  meta.expectedBaselineCacheHits = totalEpisodes * configNames.length * (settings.length - uniqueBaselineKeys)

  const aggregator = createAggregator(settings, configNames)
  let verification = null
  // Compute comparison hashes up front in the main thread; the new hashes come
  // from the actual evaluated traces in the workers.
  if (options.verifyOldHashes !== false) {
    const oldSeedList = seedRange(oldSeeds.first, oldSeeds.count)
    const oldHashes = new Set()
    for (const pattern of patterns)
      for (const seed of oldSeedList) {
        const frames = telemetry.generateTestEpisode(pattern, seed, nSlots, seconds)
        oldHashes.add(telemetry.traceHash(frames))
      }
    verification = {
      oldSeeds: {
        first: oldSeeds.first,
        last: oldSeeds.first + oldSeeds.count - 1,
        count: oldSeeds.count
      },
      oldPatterns: patterns.slice(),
      oldTraceCount: patterns.length * oldSeeds.count,
      uniqueOldTraceHashes: oldHashes.size,
      oldHashesUnique: oldHashes.size === patterns.length * oldSeeds.count,
      oldHashesCompared: oldHashes.size,
      _oldSet: oldHashes
    }
  }

  const checks = emptyChecks()
  const newHashes = []
  let completedEpisodes = 0
  let sessionsRun = 0
  let baselineCacheHits = 0

  const snapshot = (status) => {
    const v = verification ? { ...verification } : null
    if (v) delete v._oldSet
    return partialResults({
      meta, aggregator, settings: settings,
      progress: {
        completedEpisodes,
        totalEpisodes,
        sessionsRun,
        baselineCacheHits,
        lastUpdate: new Date().toISOString()
      },
      verification: v,
      checks: finalizeChecks(checks),
      status,
      sessionsRun,
      baselineCacheHits
    })
  }

  if (writeIncremental && resultsPath) writeJsonIncremental(resultsPath, snapshot('running'))

  function mergeChecks(workerChecks) {
    checks.sessionsChecked += workerChecks.sessionsChecked
    checks.invariantViolations += workerChecks.invariantViolations
    for (const k of ['maxInvariantError', 'maxTimeAccountingError', 'maxBaselineParityError',
      'maxRateError', 'maxMovesParityError', 'maxGbParityError'])
      checks[k] = Math.max(checks[k], workerChecks[k])
  }

  // Assign episodes round-robin so workers see balanced patterns and seeds.
  const workerAssignments = Array.from({ length: workerCount }, () => [])
  episodes.forEach((ep, i) => workerAssignments[i % workerCount].push(ep))

  async function runWorker(assign) {
    return new Promise((resolve, reject) => {
      const worker = new Worker(__filename, {
        workerData: {
          stressWorker: true,
          gate, settings, configNames, seconds, episodes: assign
        }
      })
      let doneChecks = null
      let fatal = null
      worker.on('message', msg => {
        if (msg.type === 'fatal') {
          fatal = Error('Worker failed: ' + msg.error)
          reject(fatal)
        } else if (msg.type === 'episode') {
          const ep = msg.result
          aggregator.addEpisodeResult(ep)
          newHashes.push(ep.hash)
          completedEpisodes++
          sessionsRun += ep.sessionsRun
          baselineCacheHits += ep.baselineCacheHits
          if (writeIncremental && resultsPath && completedEpisodes % checkpointEvery === 0) {
            writeJsonIncremental(resultsPath, snapshot('running'))
          }
        } else if (msg.type === 'done') {
          doneChecks = msg.checks
        }
      })
      worker.on('error', reject)
      worker.on('exit', code => {
        if (fatal) return
        if (code !== 0) reject(Error('Worker exited with code ' + code))
        else if (!doneChecks) reject(Error('Worker finished without done checks'))
        else {
          mergeChecks(doneChecks)
          resolve()
        }
      })
    })
  }

  await Promise.all(workerAssignments.filter(a => a.length > 0).map(runWorker))

  // Hash verification: unique new hashes, disjoint from old seed range.
  const newSet = new Set(newHashes)
  let overlap = 0
  if (verification && verification._oldSet) {
    for (const h of newSet) if (verification._oldSet.has(h)) overlap++
  }
  const expectedNewTraces = patterns.length * seeds.length
  const verificationOut = {
    newSeeds: { first: seeds[0], last: seeds[seeds.length - 1], count: seeds.length },
    newPatterns: patterns.slice(),
    newTraceCount: newHashes.length,
    expectedNewTraceCount: expectedNewTraces,
    uniqueNewTraceHashes: newSet.size,
    newHashesUnique: newSet.size === newHashes.length && newHashes.length === expectedNewTraces,
    newHashDuplicates: newHashes.length - newSet.size,
    oldSeeds: verification ? verification.oldSeeds : null,
    oldPatterns: patterns.slice(),
    oldTraceCount: verification ? verification.oldTraceCount : 0,
    uniqueOldTraceHashes: verification ? verification.uniqueOldTraceHashes : 0,
    oldHashesUnique: verification ? verification.oldHashesUnique : false,
    oldHashesCompared: verification ? verification.oldHashesCompared : 0,
    overlapWithOldSeeds: overlap,
    disjointFromOldSeeds: overlap === 0
  }
  verificationOut.ok = verificationOut.newHashesUnique && overlap === 0 &&
    (verification ? verification.oldHashesCompared > 0 : options.verifyOldHashes === false)

  const checksOut = finalizeChecks(checks)
  checksOut.expectedSessionsChecked = meta.expectedIndependentSessions
  checksOut.ok = checksOut.invariantViolations === 0 &&
    checksOut.sessionsChecked === meta.expectedIndependentSessions &&
    checksOut.maxInvariantError < 1e-6 &&
    checksOut.maxTimeAccountingError < 1e-7 &&
    checksOut.maxBaselineParityError < 1e-9 &&
    checksOut.maxRateError < 1e-9 &&
    checksOut.maxMovesParityError < 1e-9 &&
    checksOut.maxGbParityError < 1e-7

  const countsOut = {
    pairedComparisons: completedEpisodes * configNames.length * settings.length,
    expectedPairedComparisons: meta.expectedPairedComparisons,
    completedEpisodes,
    totalEpisodes,
    independentSessionsExecuted: sessionsRun,
    expectedIndependentSessions: meta.expectedIndependentSessions,
    baselineCacheHits,
    expectedBaselineCacheHits: meta.expectedBaselineCacheHits,
    sessionsMatch: sessionsRun === meta.expectedIndependentSessions &&
      completedEpisodes === totalEpisodes,
    baselineCacheMatch: baselineCacheHits === meta.expectedBaselineCacheHits,
    ok: completedEpisodes === totalEpisodes &&
      sessionsRun === meta.expectedIndependentSessions &&
      baselineCacheHits === meta.expectedBaselineCacheHits
  }

  const finalObj = partialResults({
    meta, aggregator, settings,
    progress: {
      completedEpisodes, totalEpisodes, sessionsRun, baselineCacheHits,
      lastUpdate: new Date().toISOString()
    },
    verification: verificationOut,
    checks: checksOut,
    status: 'complete',
    sessionsRun,
    baselineCacheHits
  })
  finalObj.verification.counts = countsOut
  finalObj.meta.ok = verificationOut.ok && checksOut.ok && countsOut.ok
  finalObj.meta.expectedPairedComparisons = meta.expectedPairedComparisons
  finalObj.meta.expectedIndependentSessions = meta.expectedIndependentSessions
  finalObj.meta.expectedBaselineCacheHits = meta.expectedBaselineCacheHits

  // Final save (incremental saves above already wrote partials).
  writeJsonIncremental(resultsPath, finalObj)
  if (!quiet) {
    console.log('verification', JSON.stringify(verificationOut))
    console.log('checks', JSON.stringify(checksOut))
    console.log('counts', JSON.stringify(countsOut))
    for (const spec of settings) {
      const b = finalObj.results.settings[spec.name].overall
      console.log('setting', spec.name,
        'base=' + b.totalAsyncTokens.baseline,
        'chal=' + b.totalAsyncTokens.challenger,
        'tps=' + b.asyncTokensPerSecond.baseline + '/' + b.asyncTokensPerSecond.challenger,
        'gain=' + b.gain.pct + '%',
        'w/t/l=' + b.wins + '/' + b.ties + '/' + b.losses,
        'gb=' + b.gb.baseline + '/' + b.gb.challenger,
        'moves=' + b.moves.baseline + '/' + b.moves.challenger,
        'forced=' + b.forced.baseline + '/' + b.forced.challenger)
    }
    console.log('breakEvenOverall', JSON.stringify(finalObj.breakEvenOverhead.overall))
    if (resultsPath) console.log('wrote', path.basename(resultsPath))
  }
  return finalObj
}

function finalizeChecks(c) {
  return {
    sessionsChecked: c.sessionsChecked,
    invariantViolations: c.invariantViolations,
    maxInvariantError: rnd(c.maxInvariantError, 12),
    maxTimeAccountingError: rnd(c.maxTimeAccountingError, 12),
    maxBaselineParityError: rnd(c.maxBaselineParityError, 12),
    maxRateError: rnd(c.maxRateError, 12),
    maxMovesParityError: rnd(c.maxMovesParityError, 12),
    maxGbParityError: rnd(c.maxGbParityError, 12)
  }
}

function summaryLines(results) {
  const lines = []
  for (const [name, s] of Object.entries(results.results.settings)) {
    for (const [scope, b] of [['overall', s.overall], ...Object.entries(s.byRig)]) {
      lines.push(`${name} ${scope} n=${b.n} tokens=${b.totalAsyncTokens.baseline}/${b.totalAsyncTokens.challenger} ` +
        `tps=${b.asyncTokensPerSecond.baseline}/${b.asyncTokensPerSecond.challenger} ` +
        `gain=${b.gain.pct}% w/t/l=${b.wins}/${b.ties}/${b.losses} ` +
        `gb=${b.gb.baseline}/${b.gb.challenger} moves=${b.moves.baseline}/${b.moves.challenger} ` +
        `forced=${b.forced.baseline}/${b.forced.challenger}`)
    }
  }
  return lines
}

module.exports = {
  GATE_PATH, RESULTS_PATH, SECONDS, N_SLOTS, PATTERNS, SEEDS, TEST_SEED_FIRST, TEST_SEED_COUNT,
  OLD_SEED_RANGE, DEFAULT_DECISION_MS, DEFAULT_LINK, CONFIG_NAMES, CONFIGS, WORKER_COUNT, SETTINGS,
  rnd, buildSettings, normalizedAsyncOptions, effectiveRigSettings,
  baselineSignature, rigSignature, freshPolicy, createRigPool, checkAsyncSummary,
  emptyChecks, recordSessionChecks, runSession, createEvaluator, newBucket,
  addPair, finalizeBucket, createAggregator, computeBreakEven, buildBreakEven,
  seedRange, verifyHashes, buildMeta, runStress, summaryLines
}
