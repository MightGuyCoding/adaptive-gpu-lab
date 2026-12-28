'use strict'
// Benchmark pipeline: train-only screening + shortlist freeze -> early
// precision_candidates.json -> fresh held-out test evaluation -> JSON report.
// Run: node run_precision.js
const fs = require('node:fs')
const crypto = require('node:crypto')
const {
  MODEL_SPEC, RIGS, PLACEMENT_SCENARIOS, LAYER_TABLE,
  createRigModel, createPlan, planFits, planSpeed, frameView,
  evaluateStaticOnViews, placementVariants, preparePlanPool,
  createStaticPolicy, createDynamicPolicy, createPlacementPolicy, createSession,
  screenTrainingVectors
} = require('./precision.js')
const { profiles, liveRig } = require('./run_live.js')
const { RIG_SETTINGS } = require('./hybrid.js')
const { createAdaptiveFine } = require('./fine_migration.js')
const { createAsyncHook } = require('./async_migration.js')
const {
  TRAIN_PATTERNS, TEST_PATTERNS, generateTrainingEpisode, generateTestEpisode, traceHash
} = require('./telemetry.js')
const gate = require('./hybrid_gate.json')

const SECONDS = 60
const TRAIN_SEEDS = Array.from({ length: 30 }, (_, i) => 1000001 + i)
const SCREEN_SEED_COUNT = 5
const TEST_SEEDS = Array.from({ length: 100 }, (_, i) => 4000001 + i)
const PREVIOUS_CHECK_MEMORY_SEEDS = Array.from({ length: 100 }, (_, i) => 2000001 + i)
const SCREEN_VECTOR_COUNT = 5200
const SCREEN_RNG_SEED = 20261219
const PER_BAND = 4
const BANDS = [
  { name: 'low_under_5.5', lo: 0, hi: 5.5 },
  { name: 'near_5.5_to_6', lo: 5.5, hi: 6.0 },
  { name: 'band_6_to_6.5', lo: 6.0, hi: 6.5 },
  { name: 'band_6.5_to_7', lo: 6.5, hi: 7.0 },
  { name: 'band_7_to_7.5', lo: 7.0, hi: 7.5 },
  { name: 'band_7.5_to_8', lo: 7.5, hi: 8.01 }
]
const TUNE_PARAM_GRID = []
for (const hystFrac of [0.002, 0.005, 0.01, 0.02])
  for (const cooldownTicks of [1, 2, 3])
    TUNE_PARAM_GRID.push({ hystFrac, cooldownTicks, minVoluntaryBits: 6.0 })

function sha256(x) { return crypto.createHash('sha256').update(x).digest('hex') }
function round(x, d = 6) { const m = 10 ** d; return Math.round(x * m) / m }
function allBits(b) { return Array(64).fill(b) }

function summarize(src) {
  return {
    runs: src.runs || 0, seconds: src.seconds || 0, tokens: src.tokens,
    rate: src.tokens / Math.max(1e-9, src.seconds || 1),
    forcedWaitSeconds: src.forcedWaitSeconds || 0,
    forcedWaitPct: src.seconds ? 100 * (src.forcedWaitSeconds || 0) / src.seconds : 0,
    blockedSeconds: src.blockedSeconds || 0,
    blockedPct: src.seconds ? 100 * (src.blockedSeconds || 0) / src.seconds : 0,
    checkSeconds: src.checkSeconds || 0,
    reloadGB: src.reloadGB || 0,
    reloadBytes: (src.reloadGB || 0) * 1e9,
    switches: src.switches || 0,
    forcedSwitches: src.forcedSwitches || 0,
    voluntarySwitches: src.voluntarySwitches || 0,
    precisionLayerChanges: src.precisionLayerChanges || 0,
    layersReloaded: src.layersReloaded || 0,
    layersMovedAcrossSlots: src.layersMovedAcrossSlots || 0,
    overlapSeconds: src.overlapSeconds || 0,
    baselineTokens: src.baselineTokens
  }
}
function blankAgg() {
  return {
    runs: 0, seconds: 0, tokens: 0, forcedWaitSeconds: 0, blockedSeconds: 0,
    checkSeconds: 0, reloadGB: 0, switches: 0, forcedSwitches: 0, voluntarySwitches: 0,
    precisionLayerChanges: 0, layersReloaded: 0, layersMovedAcrossSlots: 0,
    overlapSeconds: 0, baselineTokens: 0, activeBitsTickSum: 0, tokensWeightedBitsSum: 0,
    ticks: 0
  }
}
function addOurs(agg, s) {
  agg.runs += 1
  agg.seconds += s.seconds
  agg.tokens += s.tokens
  agg.forcedWaitSeconds += s.forcedWaitSeconds
  agg.blockedSeconds += s.blockedSeconds
  agg.checkSeconds += s.checkSeconds
  agg.reloadGB += s.reloadGB
  agg.switches += s.switches
  agg.forcedSwitches += s.forcedSwitches
  agg.voluntarySwitches += s.voluntarySwitches
  agg.precisionLayerChanges += s.precisionLayerChanges
  agg.layersReloaded += s.layersReloaded
  agg.layersMovedAcrossSlots += s.layersMovedAcrossSlots
  agg.ticks += s.vectorTicks
  agg.activeBitsTickSum += s.meanActiveBits * s.vectorTicks
  agg.tokensWeightedBitsSum += (s.tokensWeightedBits || 0) * s.tokens
}
function addOriginal(agg, s) {
  agg.runs += 1
  agg.seconds += s.ticks
  agg.tokens += s.tokens
  agg.forcedWaitSeconds += s.pauseSeconds
  agg.blockedSeconds += s.blockingSeconds
  agg.checkSeconds += s.checkSeconds
  agg.reloadGB += s.gb
  agg.switches += s.movesStarted
  agg.layersMovedAcrossSlots += s.layersMoved
  agg.overlapSeconds += s.overlapSeconds
  agg.baselineTokens += s.baselineTokens
  agg.ticks += s.ticks
}
function finalizeOurs(agg, extra = {}) {
  const out = summarize(agg)
  out.runs = agg.runs
  out.seconds = agg.seconds
  out.meanActiveBits = agg.ticks ? agg.activeBitsTickSum / agg.ticks : null
  out.tokensWeightedBits = agg.tokens > 0 ? agg.tokensWeightedBitsSum / agg.tokens : null
  return { ...out, ...extra }
}
function finalizeOriginal(agg) {
  return {
    ...summarize(agg), runs: agg.runs, seconds: agg.seconds,
    baselineTokens: agg.baselineTokens, baselineRate: agg.baselineTokens / agg.seconds
  }
}

function chooseTrainingPlan(model, bits, trainingViews, meta) {
  const variants = placementVariants(model, bits, meta)
  let best = null
  for (const plan of variants) {
    const ev = evaluateStaticOnViews(model, plan, trainingViews)
    if (!best || ev.tokens > best.ev.tokens + 1e-9 ||
        (Math.abs(ev.tokens - best.ev.tokens) <= 1e-9 && plan.key < best.plan.key)) {
      best = { plan, ev }
    }
  }
  if (!best) throw Error('no feasible training placement for ' + (meta.name || ''))
  return best
}

function flattenTrainingViews(model, traces) {
  const out = []
  for (const tr of traces) for (const v of frameView(model, tr.frames)) out.push(v)
  return out
}

function simulateTrace(model, policy, rawFrames) {
  const session = createSession(model, policy)
  for (const frame of rawFrames) session.tick(frame)
  return session.summary()
}

function buildCandidateExport(finalist, evaluatedShortlist) {
  const used = new Set([finalist.name])
  const picked = [{ name: `finalist_${finalist.avgBits.toFixed(2)}b`, bits: finalist.bits.slice(), source: finalist }]
  function addBest(label, pred) {
    const cand = evaluatedShortlist
      .filter(e => !used.has(e.name) && pred(e))
      .sort((a, b) => b.trainingNormScore - a.trainingNormScore ||
        a.name.localeCompare(b.name))[0]
    if (!cand) return
    used.add(cand.name)
    picked.push({ name: `${label}_${cand.avgBits.toFixed(2)}b`, bits: cand.bits.slice(), source: cand })
  }
  addBest('mode_high_bits', e => e.avgBits >= Math.max(7.0, finalist.avgBits + 0.4))
  addBest('mode_mid_bits', e => e.avgBits >= 6.0 && e.avgBits < 7.0)
  addBest('mode_low_bits', e => e.avgBits < 6.0)
  // Fallback: fill up to four unique representative shortlisted vectors.
  for (const e of evaluatedShortlist.slice().sort((a, b) => b.trainingNormScore - a.trainingNormScore)) {
    if (picked.length >= 4) break
    if (used.has(e.name)) continue
    used.add(e.name)
    picked.push({ name: `mode_alt_${e.avgBits.toFixed(2)}b`, bits: e.bits.slice(), source: e })
  }
  return picked.slice(0, 4)
}

function main() {
  const tStart = Date.now()
  const log = (...a) => console.log(...a)
  log('Precision simulator: building models and training traces...')
  const models = {
    default: createRigModel('default', RIG_SETTINGS.default),
    mixed: createRigModel('mixed', RIG_SETTINGS.mixed)
  }
  const rigNames = ['default', 'mixed']
  const layerChecks = {}
  for (const b of [4, 5, 8]) {
    const sumW = Array.from(LAYER_TABLE.weightGB[b]).reduce((a, x) => a + x, 0)
    layerChecks[b] = { weightGB: round(sumW, 9), targetGB: MODEL_SPEC.weightsGB[b] }
  }

  // Generate training traces once (frames are shared 3-slot telemetry views).
  const trainingTraces = []
  const trainingHashes = new Set()
  for (const pattern of TRAIN_PATTERNS) {
    for (const seed of TRAIN_SEEDS) {
      const frames = generateTrainingEpisode(pattern, seed, 3, SECONDS)
      trainingHashes.add(traceHash(frames))
      trainingTraces.push({ pattern, seed, frames })
    }
  }
  const trainingViewsByRig = {}
  for (const rig of rigNames) trainingViewsByRig[rig] = flattenTrainingViews(models[rig], trainingTraces)
  const screenFrames = []
  for (const tr of trainingTraces) if (tr.seed < 1000001 + SCREEN_SEED_COUNT) screenFrames.push(...tr.frames)

  // 1) Fast training-only screening of >4096 unique mixed 64-layer vectors.
  log(`Screening ${SCREEN_VECTOR_COUNT} unique mixed vectors on ${screenFrames.length} training frames/rig...`)
  const screen = screenTrainingVectors(models, screenFrames, {
    count: SCREEN_VECTOR_COUNT, seed: SCREEN_RNG_SEED
  })
  if (screen.uniqueMixed < 4096) throw Error('fewer than 4096 unique mixed vectors screened')
  log(`  screened unique mixed=${screen.uniqueMixed} in ${((Date.now() - tStart) / 1000).toFixed(1)}s`)

  // Pick a diverse shortlist by nominal-bit bands, using training screen only.
  const shortlisted = []
  const usedNames = new Set()
  const bandCounts = {}
  for (const band of BANDS) {
    const rows = screen.results
      .filter(r => r.avgBits >= band.lo && r.avgBits < band.hi)
      .sort((a, b) => b.score - a.score || a.bits.join('').localeCompare(b.bits.join('')))
    let added = 0
    for (const r of rows) {
      if (added >= PER_BAND) break
      const key = r.bits.join('')
      if (usedNames.has(key)) continue
      usedNames.add(key)
      shortlisted.push({
        name: `shortlist_${band.name}_${added + 1}`, tier: band.name,
        bits: r.bits.slice(), avgBits: r.avgBits, screenScore: r.score,
        screenByRig: r.byRig
      })
      added++
    }
    bandCounts[band.name] = added
  }
  if (shortlisted.length < 8) throw Error('shortlist unexpectedly small')

  // 2) Full training evaluation of shortlisted vectors and uniform plans.
  const uniformEntries = [
    { name: 'uniform_Q8', tier: 'uniform', bits: allBits(8), avgBits: 8 },
    { name: 'uniform_Q5', tier: 'uniform', bits: allBits(5), avgBits: 5 },
    { name: 'uniform_Q4', tier: 'uniform', bits: allBits(4), avgBits: 4 }
  ]
  const uniformPlans = {}
  for (const rig of rigNames) {
    uniformPlans[rig] = {}
    for (const e of uniformEntries) {
      const best = chooseTrainingPlan(models[rig], e.bits, trainingViewsByRig[rig], { name: e.name, tier: e.tier })
      uniformPlans[rig][e.name] = best.plan
    }
  }
  const q8TrainingRate = {}
  for (const rig of rigNames)
    q8TrainingRate[rig] = evaluateStaticOnViews(models[rig], uniformPlans[rig].uniform_Q8, trainingViewsByRig[rig]).rate

  const evaluatedShortlist = []
  for (const entry of shortlisted) {
    const byRig = {}
    let normSum = 0
    for (const rig of rigNames) {
      const best = chooseTrainingPlan(models[rig], entry.bits, trainingViewsByRig[rig], { name: entry.name, tier: entry.tier })
      const ev = best.ev
      byRig[rig] = {
        plan: best.plan, rate: ev.rate, forcedWaitSeconds: ev.forcedWait,
        counts: best.plan.counts.slice(), forcedWaitPct: 100 * ev.forcedWait / ev.seconds
      }
      normSum += ev.rate / q8TrainingRate[rig]
    }
    const row = { ...entry, trainingNormScore: normSum / rigNames.length, byRig }
    evaluatedShortlist.push(row)
  }
  // Explicit nominal-bit floor for the static finalist (no quality claim).
  const MIN_FINALIST_BITS = 6.0
  const eligible = evaluatedShortlist.filter(e => e.avgBits >= MIN_FINALIST_BITS - 1e-9)
  if (!eligible.length) throw Error('no shortlist vector meets nominal bit floor')
  const finalist = eligible.slice().sort((a, b) =>
    b.trainingNormScore - a.trainingNormScore || a.name.localeCompare(b.name))[0]
  log(`Static finalist: ${finalist.name} avgBits=${finalist.avgBits.toFixed(3)} ` +
    `trainNorm=${finalist.trainingNormScore.toFixed(3)}`)

  // 3) Build frozen pool per rig, tune hysteresis on training subset only.
  const poolEntries = evaluatedShortlist.map(e => ({ bits: e.bits, name: e.name, tier: e.tier }))
    .concat(uniformEntries.map(e => ({ bits: e.bits, name: e.name, tier: e.tier })))
  const preparedByRig = {}, preparedQ8ByRig = {}, initialPoolPlanByRig = {}, initialQ8PlanByRig = {}, staticPlanByRig = {}
  for (const rig of rigNames) {
    const prepared = preparePlanPool(models[rig], poolEntries)
    preparedByRig[rig] = prepared
    const findPlan = (pool, bits, counts) => {
      const plan = pool.plans.find(p => p.bits.join('') === bits.join('') && p.counts.join('/') === counts.join('/'))
      if (!plan) throw Error('frozen plan missing from prepared pool')
      return plan
    }
    initialPoolPlanByRig[rig] = findPlan(prepared, finalist.bits, finalist.byRig[rig].counts)
    staticPlanByRig[rig] = {
      staticFinalist: initialPoolPlanByRig[rig],
      uniformQ8: findPlan(prepared, uniformPlans[rig].uniform_Q8.bits, uniformPlans[rig].uniform_Q8.counts),
      uniformQ5: findPlan(prepared, uniformPlans[rig].uniform_Q5.bits, uniformPlans[rig].uniform_Q5.counts),
      uniformQ4: findPlan(prepared, uniformPlans[rig].uniform_Q4.bits, uniformPlans[rig].uniform_Q4.counts)
    }
    // Same-engine Q8 baseline: our engine/policy restricted to uniform Q8 bits,
    // so placement adaptation is matched and only precision allocation differs.
    const q8Pool = preparePlanPool(models[rig], [{ bits: allBits(8), name: 'sameEngineQ8', tier: 'uniform_Q8_placement_only' }])
    preparedQ8ByRig[rig] = q8Pool
    initialQ8PlanByRig[rig] = findPlan(q8Pool, uniformPlans[rig].uniform_Q8.bits, uniformPlans[rig].uniform_Q8.counts)
  }
  const tuneTraces = trainingTraces.filter(t => t.seed < 1000001 + 2)
  const q8TuneTokens = {}
  for (const rig of rigNames) {
    let tok = 0
    for (const tr of tuneTraces) tok += evaluateStaticOnViews(models[rig], staticPlanByRig[rig].uniformQ8, frameView(models[rig], tr.frames)).tokens
    q8TuneTokens[rig] = tok
  }
  log(`Tuning hysteresis on ${tuneTraces.length} training traces x 2 rigs (${TUNE_PARAM_GRID.length} combos)...`)
  let bestTune = null
  const tuneLog = []
  for (const params of TUNE_PARAM_GRID) {
    let normSum = 0, switches = 0
    for (const rig of rigNames) {
      let tok = 0
      for (const tr of tuneTraces) {
        const policy = createDynamicPolicy(preparedByRig[rig], params, initialPoolPlanByRig[rig])
        const s = simulateTrace(models[rig], policy, tr.frames)
        tok += s.tokens; switches += s.switches
      }
      normSum += tok / q8TuneTokens[rig]
    }
    const score = normSum / rigNames.length
    tuneLog.push({ params, trainingNormalizedRate: score, switches })
    if (!bestTune || score > bestTune.score + 1e-9 ||
        (Math.abs(score - bestTune.score) <= 1e-9 && switches < bestTune.switches)) {
      bestTune = { params, score, switches }
    }
  }
  const dynamicParams = bestTune.params
  log(`  frozen dynamic params ${JSON.stringify(dynamicParams)} trainNorm=${bestTune.score.toFixed(4)} switches=${bestTune.switches}`)

  // 4) FREEZE shortlist + write precision_candidates.json BEFORE test evaluation.
  const shortlistFile = {
    version: 1,
    stage: 'frozen_after_training_only_before_test_evaluation',
    frozenBeforeTest: true,
    model: { name: MODEL_SPEC.name, layers: MODEL_SPEC.layers, weightsGB: MODEL_SPEC.weightsGB, layerSumsGB: layerChecks },
    training: {
      patterns: TRAIN_PATTERNS, seedsFirst: TRAIN_SEEDS[0], seedsLast: TRAIN_SEEDS.at(-1),
      seedCount: TRAIN_SEEDS.length, traces: trainingTraces.length,
      screenSeedsFirst: TRAIN_SEEDS[0], screenSeedsLast: TRAIN_SEEDS[0] + SCREEN_SEED_COUNT - 1,
      screenFramesPerRig: screenFrames.length, screenRngSeed: SCREEN_RNG_SEED
    },
    screened: {
      requested: screen.requested, uniqueMixed: screen.uniqueMixed,
      screenFramesPerRig: screen.screeningFramesPerRig, bandCounts
    },
    shortlist: evaluatedShortlist.map(e => ({
      name: e.name, tier: e.tier, avgBits: round(e.avgBits, 6),
      bits: e.bits.slice(), trainingNormScore: round(e.trainingNormScore, 6),
      trainingByRig: Object.fromEntries(rigNames.map(r => [r, {
        rate: round(e.byRig[r].rate, 6), forcedWaitPct: round(e.byRig[r].forcedWaitPct, 6),
        counts: e.byRig[r].counts
      }]))
    })),
    finalist: {
      name: finalist.name, tier: finalist.tier, avgBits: round(finalist.avgBits, 6),
      bits: finalist.bits.slice(), trainingNormScore: round(finalist.trainingNormScore, 6),
      countsByRig: Object.fromEntries(rigNames.map(r => [r, finalist.byRig[r].counts]))
    },
    uniformPlans: Object.fromEntries(rigNames.map(r => [r, Object.fromEntries(uniformEntries.map(e => [e.name, {
      bits: e.bits.slice(), counts: uniformPlans[r][e.name].counts.slice()
    }]))])),
    poolEntries: poolEntries.map(e => ({ name: e.name, tier: e.tier, bits: e.bits.slice() })),
    placementScenarios: PLACEMENT_SCENARIOS,
    dynamicParams,
    dynamicTuning: {
      trainingSubsetSeeds: [TRAIN_SEEDS[0], TRAIN_SEEDS[1]],
      tracesPerRig: tuneTraces.length, gridSize: TUNE_PARAM_GRID.length,
      chosenTrainingNormalizedRate: round(bestTune.score, 6), chosenTrainingSwitches: bestTune.switches
    },
    qualityMeasured: false,
    qualityProxy: 'nominal bit allocation only; no measured model quality claim'
  }
  const freezeCore = {
    finalist: shortlistFile.finalist, shortlist: shortlistFile.shortlist,
    uniformPlans: shortlistFile.uniformPlans, poolEntries: shortlistFile.poolEntries,
    placementScenarios: shortlistFile.placementScenarios, dynamicParams
  }
  shortlistFile.frozenHash = sha256(JSON.stringify(freezeCore))
  fs.writeFileSync('precision_shortlist.json', JSON.stringify(shortlistFile, null, 2) + '\n')

  const candidateExport = buildCandidateExport(finalist, evaluatedShortlist)
  const candidatesFile = { candidates: candidateExport.map(c => ({ name: c.name, bits: c.bits })) }
  fs.writeFileSync('precision_candidates.json', JSON.stringify(candidatesFile, null, 2) + '\n')
  log(`Wrote precision_shortlist.json (frozen ${shortlistFile.frozenHash.slice(0, 12)}) and precision_candidates.json (${candidatesFile.candidates.length} vectors) BEFORE test evaluation.`)

  // 5) Fresh held-out test evaluation. No decisions or params change here.
  log(`Evaluating test: ${TEST_PATTERNS.length} patterns x ${TEST_SEEDS.length} seeds x 2 rigs, ${SECONDS}s each...`)
  const testHashes = new Set(), testTraceList = []
  for (const pattern of TEST_PATTERNS)
    for (const seed of TEST_SEEDS) testTraceList.push({ pattern, seed })
  const previousHashes = new Set()
  for (const pattern of TEST_PATTERNS)
    for (const seed of PREVIOUS_CHECK_MEMORY_SEEDS)
      previousHashes.add(traceHash(generateTestEpisode(pattern, seed, 3, SECONDS)))
  // Verify disjointness across training / prior holdout / test trace hashes.
  let testOverlapTraining = 0, testOverlapPrevious = 0
  // Pre-build original adaptive Q8 rigs exactly as check_memory.js does.
  let activeAdaptive = null
  const originalRigs = {}
  for (const rig of rigNames) {
    originalRigs[rig] = liveRig(profiles, {
      ...RIG_SETTINGS[rig], quant: 2, // queue index 2 = Q8 (34.82 GB)
      learned: ctx => activeAdaptive.decide(ctx), asyncHook: createAsyncHook()
    })
  }
  const policies = ['staticFinalist', 'dynamic', 'sameEngineQ8', 'uniformQ8', 'uniformQ5', 'uniformQ4', 'originalAdaptiveQ8']
  const totalAgg = Object.fromEntries(rigNames.map(r => [r, Object.fromEntries(policies.map(p => [p, blankAgg()]))]))
  const patternAgg = Object.fromEntries(rigNames.map(r => [r, Object.fromEntries(TEST_PATTERNS.map(pat =>
    [pat, Object.fromEntries(policies.map(p => [p, blankAgg()]))]))]))
  const dynamicVectorMaps = Object.fromEntries(rigNames.map(r => [r, new Map()]))
  let testRunsPerRig = 0
  for (const { pattern, seed } of testTraceList) {
    const raw = generateTestEpisode(pattern, seed, 3, SECONDS)
    const h = traceHash(raw)
    testHashes.add(h)
    if (trainingHashes.has(h)) testOverlapTraining++
    if (previousHashes.has(h)) testOverlapPrevious++
    for (const rig of rigNames) {
      const model = models[rig]
      testRunsPerRig++
      for (const pname of ['staticFinalist', 'uniformQ8', 'uniformQ5', 'uniformQ4']) {
        const s = simulateTrace(model, createStaticPolicy(staticPlanByRig[rig][pname]), raw)
        addOurs(totalAgg[rig][pname], s); addOurs(patternAgg[rig][pattern][pname], s)
      }
      const dynPolicy = createDynamicPolicy(preparedByRig[rig], dynamicParams, initialPoolPlanByRig[rig])
      const ds = simulateTrace(model, dynPolicy, raw)
      addOurs(totalAgg[rig].dynamic, ds); addOurs(patternAgg[rig][pattern].dynamic, ds)
      const q8Policy = createPlacementPolicy(model, allBits(8), dynamicParams, initialQ8PlanByRig[rig])
      const q8s = simulateTrace(model, q8Policy, raw)
      addOurs(totalAgg[rig].sameEngineQ8, q8s); addOurs(patternAgg[rig][pattern].sameEngineQ8, q8s)
      for (const hrow of ds.vectorHistogram) {
        const key = hrow.bits.join('')
        let m = dynamicVectorMaps[rig].get(key)
        if (!m) { m = { bits: hrow.bits.slice(), ticks: 0, tokens: 0 }; dynamicVectorMaps[rig].set(key, m) }
        m.ticks += hrow.ticks; m.tokens += hrow.tokens
      }
      activeAdaptive = createAdaptiveFine({ gate })
      if (originalRigs[rig].w.weights !== MODEL_SPEC.weightsGB[8]) throw Error('Expected Q8 reference')
      const liveSession = originalRigs[rig].session()
      for (const frame of raw) liveSession.tick(frame)
      const orig = liveSession.summary().async
      addOriginal(totalAgg[rig].originalAdaptiveQ8, orig)
      addOriginal(patternAgg[rig][pattern].originalAdaptiveQ8, orig)
    }
  }
  testRunsPerRig /= rigNames.length
  log(`  test trace generation+eval done in ${((Date.now() - tStart) / 1000).toFixed(1)}s ` +
    `(unique test hashes=${testHashes.size}, overlap training=${testOverlapTraining}, previous=${testOverlapPrevious})`)

  const seedRangesDisjoint = TRAIN_SEEDS.at(-1) < PREVIOUS_CHECK_MEMORY_SEEDS[0] &&
    PREVIOUS_CHECK_MEMORY_SEEDS.at(-1) < TEST_SEEDS[0]
  const disjoint = {
    verified: seedRangesDisjoint && testOverlapTraining === 0 && testOverlapPrevious === 0 &&
      testHashes.size === TEST_PATTERNS.length * TEST_SEEDS.length &&
      trainingHashes.size === TRAIN_PATTERNS.length * TRAIN_SEEDS.length,
    trainingSeeds: [TRAIN_SEEDS[0], TRAIN_SEEDS.at(-1)],
    testSeeds: [TEST_SEEDS[0], TEST_SEEDS.at(-1)],
    previousCheckMemorySeeds: [PREVIOUS_CHECK_MEMORY_SEEDS[0], PREVIOUS_CHECK_MEMORY_SEEDS.at(-1)],
    seedRangesDisjoint,
    trainingUniqueHashCount: trainingHashes.size,
    testUniqueHashCount: testHashes.size,
    previousHoldoutUniqueHashCount: previousHashes.size,
    testOverlapTrainingHashes: testOverlapTraining,
    testOverlapPreviousHoldoutHashes: testOverlapPrevious,
    testFramesets: TEST_PATTERNS.length * TEST_SEEDS.length,
    testRunsPerRig,
    totalRigRunsAcrossPolicies: testRunsPerRig * rigNames.length,
    note: 'Training and test seeds/trace hashes are disjoint; each fresh 60s test frameset is run on both rigs. No test trace is used for screening, finalist choice, pool building or hysteresis tuning.'
  }

  const byRig = {}
  for (const rig of rigNames) {
    const policiesOut = {}
    for (const pname of policies) {
      const final = pname === 'originalAdaptiveQ8'
        ? finalizeOriginal(totalAgg[rig][pname])
        : finalizeOurs(totalAgg[rig][pname])
      const byPattern = {}
      for (const pat of TEST_PATTERNS) {
        byPattern[pat] = pname === 'originalAdaptiveQ8'
          ? finalizeOriginal(patternAgg[rig][pat][pname])
          : finalizeOurs(patternAgg[rig][pat][pname])
      }
      policiesOut[pname] = { ...final, byPattern }
    }
    // Dynamic common vectors, exact aggregate over all test runs on this rig.
    const totalTicks = [...dynamicVectorMaps[rig].values()].reduce((a, v) => a + v.ticks, 0)
    const commonVectors = [...dynamicVectorMaps[rig].values()]
      .sort((a, b) => b.ticks - a.ticks || b.tokens - a.tokens || a.bits.join('').localeCompare(b.bits.join('')))
      .slice(0, 8).map(v => ({
        bits: v.bits.slice(), avgBits: round(v.bits.reduce((a, b) => a + b, 0) / 64, 6),
        ticks: v.ticks, ticksShare: round(v.ticks / Math.max(1, totalTicks), 6),
        tokens: round(v.tokens, 6)
      }))
    const q8Rate = policiesOut.sameEngineQ8.rate
    const staticQ8Rate = policiesOut.uniformQ8.rate
    const origRate = policiesOut.originalAdaptiveQ8.rate
    const gains = {}
    for (const pname of policies) {
      gains[pname] = {
        vsSameEngineQ8Pct: round(100 * (policiesOut[pname].rate / q8Rate - 1), 4),
        vsOriginalAdaptiveQ8Pct: round(100 * (policiesOut[pname].rate / origRate - 1), 4),
        vsStaticUniformQ8Pct: round(100 * (policiesOut[pname].rate / staticQ8Rate - 1), 4)
      }
    }
    // Attach gain figures inside each policy object as well.
    for (const pname of policies) Object.assign(policiesOut[pname], gains[pname])
    byRig[rig] = {
      cards: models[rig].cards,
      stats: policiesOut,
      gains,
      dynamicCommonVectors: commonVectors,
      frozenPlans: {
        finalistBits: finalist.bits.slice(),
        finalistCounts: staticPlanByRig[rig].staticFinalist.counts.slice(),
        poolSize: preparedByRig[rig].plans.length,
        q8PoolSize: preparedQ8ByRig[rig].plans.length,
        initialPoolPlanKey: initialPoolPlanByRig[rig].key,
        sameEngineQ8InitialCounts: initialQ8PlanByRig[rig].counts.slice()
      }
    }
  }

  const results = {
    simulation: 'deterministic synthetic decode simulation (not hardware telemetry)',
    model: MODEL_SPEC.name,
    layers: MODEL_SPEC.layers,
    secondsPerTrace: SECONDS,
    qualityMeasured: false,
    qualityProxy: 'nominal bit allocation only (average / byte-weighted bits); does NOT measure intelligence, accuracy or real model quality',
    sameSimulationPolicies: ['staticFinalist', 'dynamic', 'sameEngineQ8', 'uniformQ8', 'uniformQ5', 'uniformQ4'],
    policyDefinitions: {
      staticFinalist: 'frozen mixed finalist bits + frozen per-rig placement; fixed plan, pauses if VRAM is insufficient',
      dynamic: 'causal runtime policy over the frozen plan pool; changes precision/placement with hysteresis, pays real reload bytes/time, blocking copies; voluntary switches respect nominal avg-bit floor',
      sameEngineQ8: 'same precision simulator restricted to uniform Q8 bits: optimal contiguous placement adaptation each tick using the same blocking copies, causal payback and hysteresis parameters, but no precision changes; used as the same-engine Q8 gain baseline',
      uniformQ8: 'static frozen uniform Q8 plan in the same simulator',
      uniformQ5: 'static frozen uniform Q5 plan in the same simulator',
      uniformQ4: 'static frozen uniform Q4 plan in the same simulator',
      originalAdaptiveQ8: 'original unchanged liveRig adaptive Q8 via createAdaptiveFine({gate}) + createAsyncHook() defaults; summary().async'
    },
    referencePolicy: 'originalAdaptiveQ8 = existing unchanged run_live liveRig quant:2 (Q8) + createAdaptiveFine({gate}) + createAsyncHook() defaults, summary().async',
    gainBaselines: {
      sameEngineQ8: 'sameEngineQ8 policy in precision.js (uniform Q8 with matched placement adaptation)',
      originalAdaptiveQ8: 'existing unchanged liveRig adaptive Q8 reference',
      staticUniformQ8: 'static uniformQ8 plan in the same simulator'
    },
    perLayerArchitecture: {
      note: 'Qwen2.5 32B nominal transformer-block parameters plus embedding on layer 0 and untied output head on layer 63; normalized per precision to published 64-layer weight totals.',
      weightsGBByPrecision: MODEL_SPEC.weightsGB, layerSumsGB: layerChecks,
      layerParams: LAYER_TABLE.layerParams,
      bytesAssumption: 'decimal GB; weights and KV are decimal GB; VRAM labels converted with GIB=1.073741824; reserve 1.25 GB per card'
    },
    screened: {
      requested: screen.requested, uniqueMixed: screen.uniqueMixed,
      screeningFramesPerRig: screen.screeningFramesPerRig,
      trainingOnly: true, bandCounts
    },
    shortlistFrozen: {
      file: 'precision_shortlist.json', frozenBeforeTest: true,
      frozenHash: shortlistFile.frozenHash,
      selectedFinalist: shortlistFile.finalist,
      shortlist: shortlistFile.shortlist,
      dynamicParams, dynamicTuning: shortlistFile.dynamicTuning,
      placementScenarios: PLACEMENT_SCENARIOS
    },
    candidatesExport: {
      file: 'precision_candidates.json', writtenBeforeTestEvaluation: true,
      count: candidatesFile.candidates.length,
      candidates: candidatesFile.candidates.map((c, i) => ({
        name: c.name, bits: c.bits.slice(), sourceShortlist: candidateExport[i].source.name
      }))
    },
    verification: disjoint,
    test: {
      patterns: TEST_PATTERNS, seedsFirst: TEST_SEEDS[0], seedsLast: TEST_SEEDS.at(-1),
      seedCount: TEST_SEEDS.length, seconds: SECONDS,
      framesets: TEST_PATTERNS.length * TEST_SEEDS.length,
      runsPerRig: testRunsPerRig, rigs: rigNames
    },
    byRig,
    wallClockSeconds: round((Date.now() - tStart) / 1000, 2)
  }
  fs.writeFileSync('precision_results.json', JSON.stringify(results, null, 2) + '\n')

  // Concise console report.
  for (const rig of rigNames) {
    log(`\nRig ${rig} (${models[rig].cards.join('+')}) - ${testRunsPerRig} runs x ${SECONDS}s`)
    for (const pname of policies) {
      const s = byRig[rig].stats[pname]
      log(`  ${pname.padEnd(19)} tok=${s.tokens.toFixed(1).padStart(9)} rate=${s.rate.toFixed(3).padStart(7)} ` +
        `wait=${s.forcedWaitSeconds.toFixed(3).padStart(6)} GB=${s.reloadGB.toFixed(2).padStart(7)} ` +
        `sw=${String(s.switches).padStart(5)} vsSameQ8=${s.vsSameEngineQ8Pct.toFixed(2).padStart(7)}% ` +
        `vsOrigQ8=${s.vsOriginalAdaptiveQ8Pct.toFixed(2).padStart(7)}%` +
        (pname === 'dynamic' ? ` bits=${s.meanActiveBits.toFixed(3)}` : ''))
    }
  }
  log(`\nWrote precision_results.json in ${results.wallClockSeconds}s`)
}

if (require.main === module) main()
module.exports = { summarize, blankAgg, addOurs, addOriginal, finalizeOurs, finalizeOriginal, simulateTrace }
