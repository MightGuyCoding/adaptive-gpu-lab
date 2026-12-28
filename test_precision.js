'use strict'
// Run: node --test test_precision.js
const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const crypto = require('node:crypto')
const prec = require('./precision.js')
const {
  TRAIN_PATTERNS, TEST_PATTERNS, generateTrainingEpisode, generateTestEpisode, traceHash
} = require('./telemetry.js')
const shortlist = require('./precision_shortlist.json')
const candidatesFile = require('./precision_candidates.json')
const results = require('./precision_results.json')

const SECONDS = 60

test('fast policy pays for both fallback and recovery after five stable readings', () => {
  const model = prec.createRigModel('default')
  const pool = prec.preparePlanPool(model, [
    {bits:Array(64).fill(5)}, candidatesFile.candidates.find(c=>c.bits.filter(b=>b===4).length===63)
  ])
  const initial = pool.plans.find(p=>p.avgBits===5 && p.counts[0]===64)
  const session = prec.createSession(model,prec.createFastPolicy(pool,{},initial))
  const step = occupied => session.tick([[0,occupied],[0,0],[0,0]])
  const down = step(3)
  assert.equal(down.precisionChanged,63)
  assert.ok(down.blocked>0)
  for (let i=0;i<4;i++) assert.equal(step(0).precisionChanged,0)
  const up = step(0)
  assert.equal(up.precisionChanged,63)
  assert.ok(up.blocked>0)
  assert.equal(session.summary().switches,2)
})

test('independent adaptive baselines and replay totals agree', () => {
  const controls = require('./precision_control.json')
  const ablation = require('./precision_ablation.json')
  assert.equal(controls.firstSeed,results.verification.testSeeds[0])
  assert.equal(ablation.firstSeed,controls.firstSeed)
  for (const rig of ['default','mixed']) {
    const s = ablation.rigs[rig]
    const ref = controls.rigs[rig].Q8_0
    assert.equal(ref.weightsGB,34.82)
    assert.equal(results.byRig[rig].stats.originalAdaptiveQ8.rate,ref.overall.rate)
    assert.equal(s.dynamic.rate,results.byRig[rig].stats.dynamic.rate)
    for (const row of [s.dynamic,s.fast]) {
      assert.ok(row.changes>0 && row.blocked>0)
      assert.ok(Math.abs(row.vsOriginalQ8-row.rate/ref.overall.rate)<1e-9)
      assert.ok(row.doubled+row.slower<=ablation.traces)
      assert.ok(Math.abs(row.share.reduce((sum,x)=>sum+x.fraction,0)-1)<1e-9)
    }
  }
})
const sha256 = x => crypto.createHash('sha256').update(x).digest('hex')
const unique = a => new Set(a).size
const bitsValid = b => Array.isArray(b) && b.length === 64 &&
  b.every(x => typeof x === 'number' && (x === 4 || x === 5 || x === 8))

test('per-layer sizes sum to published Qwen2.5 32B Q4/Q5/Q8 totals', () => {
  for (const [b, target] of [[4, 19.85], [5, 23.26], [8, 34.82]]) {
    const arr = [...prec.LAYER_TABLE.weightGB[b]]
    assert.equal(arr.length, 64)
    assert.ok(arr.every(x => x > 0))
    assert.ok(Math.abs(arr.reduce((x, y) => x + y, 0) - target) < 1e-9)
  }
  assert.ok(prec.LAYER_TABLE.weightGB[8][0] > prec.LAYER_TABLE.weightGB[8][1] * 2)
  assert.ok(prec.LAYER_TABLE.weightGB[8][63] > prec.LAYER_TABLE.weightGB[8][62] * 2)
})

test('simulator plans, speed, feasibility and transition costs are consistent', () => {
  for (const rig of ['default', 'mixed']) {
    const model = prec.createRigModel(rig, rig === 'mixed' ? { cards: ['3090', 'RX6800', 'A770'] } : {})
    const bits8 = Array(64).fill(8)
    const plan = prec.createPlan(model, bits8, [45, 19, 0])
    assert.equal(plan.avgBits, 8)
    assert.ok(prec.planFits(plan, model.slotBudgetGB))
    // Independent direct speed calculation (no prefix sums).
    const loads = [25, 0, 10]
    let ms = plan.overheadMs
    let start = 0
    for (let c = 0; c < 3; c++) {
      const end = start + plan.counts[c]
      for (let i = start; i < end; i++) ms += model.residentGB[8][i] * 1000 /
        (model.ds[c].memory_gbps * model.ds[c].cal_r) * 100 / (100 - loads[c])
      start = end
    }
    if (plan.counts[0] && plan.counts[1]) ms += model.linkMs[0][1]
    assert.ok(Math.abs(prec.planMs(plan, loads) - ms) < 1e-6)
    assert.ok(Math.abs(prec.planSpeed(plan, loads) - 1000 / ms) < 1e-9)
    // Shrinking available memory below slot demand makes plan infeasible.
    assert.equal(prec.planFits(plan, [1, 100, 100]), false)
    // Same plan = zero cost.
    assert.equal(prec.transitionCost(model, plan, plan).seconds, 0)
    // Precision swap on same cards reloads all 64 new resident layers, no free reformat.
    const q4 = prec.createPlan(model, Array(64).fill(4), [45, 19, 0])
    const c = prec.transitionCost(model, plan, q4)
    assert.equal(c.precisionChanges, 64)
    assert.equal(c.movedLayers, 0)
    const newBytes = [...model.residentGB[4]].reduce((a, b) => a + b, 0)
    assert.ok(Math.abs(c.gb - newBytes) < 1e-9)
    assert.ok(Math.abs(c.seconds - (model.options.setupMs / 1000 + c.gb / model.options.link)) < 1e-12)
    assert.ok(c.seconds > 1 && c.gb > 19)
    // Relocation across cards: all-Q8 moved layer bytes use the new resident bytes.
    const moved = prec.createPlan(model, bits8, [45, 10, 9])
    const c2 = prec.transitionCost(model, plan, moved)
    assert.ok(c2.layers > 0 && c2.precisionChanges === 0 && c2.gb > 0 && c2.seconds > 0)
  }
  const mixed = prec.createRigModel('mixed', { cards: ['3090', 'RX6800', 'A770'] })
  assert.deepEqual(mixed.hops, [[1, 2, 2], [2, 1, 2], [2, 2, 1]])
  const def = prec.createRigModel('default', {})
  assert.deepEqual(def.hops, [[1, 1, 1], [1, 1, 1], [1, 1, 1]])
})

test('screening pool has >=4096 unique valid mixed vectors; results record screening on training only', () => {
  assert.ok(results.screened.uniqueMixed >= 4096)
  assert.equal(results.screened.trainingOnly, true)
  const pool = prec.generateMixedCandidates(4200, 20261219)
  assert.ok(pool.length >= 4200)
  assert.equal(unique(pool.map(b => b.join(''))), pool.length)
  for (const b of pool) {
    assert.ok(bitsValid(b))
    assert.ok(new Set(b).size >= 2, 'every screened vector must be mixed')
  }
})

test('freeze integrity: shortlist hash, finalist and early precision_candidates.json', () => {
  assert.equal(shortlist.frozenBeforeTest, true)
  assert.equal(shortlist.stage, 'frozen_after_training_only_before_test_evaluation')
  const core = {
    finalist: shortlist.finalist, shortlist: shortlist.shortlist,
    uniformPlans: shortlist.uniformPlans, poolEntries: shortlist.poolEntries,
    placementScenarios: shortlist.placementScenarios, dynamicParams: shortlist.dynamicParams
  }
  assert.equal(sha256(JSON.stringify(core)), shortlist.frozenHash)
  assert.equal(results.shortlistFrozen.frozenHash, shortlist.frozenHash)
  assert.ok(bitsValid(shortlist.finalist.bits))
  assert.ok(new Set(shortlist.finalist.bits).size >= 2)
  assert.ok(shortlist.finalist.avgBits >= 6.0 - 1e-9)
  assert.equal(shortlist.shortlist.length >= 8, true)
  for (const e of shortlist.shortlist) {
    assert.ok(bitsValid(e.bits))
    assert.ok(new Set(e.bits).size >= 2)
    for (const rig of ['default', 'mixed']) {
      assert.equal(e.trainingByRig[rig].counts.length, 3)
      assert.equal(e.trainingByRig[rig].counts.reduce((a, b) => a + b, 0), 64)
    }
  }
  assert.ok(candidatesFile.candidates.length >= 1 && candidatesFile.candidates.length <= 4)
  const keys = new Set()
  for (const c of candidatesFile.candidates) {
    assert.equal(typeof c.name, 'string')
    assert.ok(bitsValid(c.bits))
    assert.ok(new Set(c.bits).size >= 2, 'candidate must be a mixed vector')
    keys.add(c.bits.join(','))
  }
  assert.equal(keys.size, candidatesFile.candidates.length, 'candidate vectors must be unique')
  assert.ok(candidatesFile.candidates.some(c => c.bits.join(',') === shortlist.finalist.bits.join(',')),
    'precision_candidates.json must include the selected finalist')
  assert.equal(results.candidatesExport.writtenBeforeTestEvaluation, true)
  assert.deepEqual(candidatesFile.candidates.map(c => c.bits), results.candidatesExport.candidates.map(c => c.bits))
  assert.equal(results.qualityMeasured, false)
  assert.ok(/nominal bit/i.test(results.qualityProxy))
})

test('held-out test set is fresh and disjoint from training and prior holdout', () => {
  const v = results.verification
  assert.equal(v.verified, true)
  assert.equal(v.seedRangesDisjoint, true)
  assert.deepEqual(v.trainingSeeds, [1000001, 1000030])
  assert.deepEqual(v.testSeeds, [4000001, 4000100])
  assert.deepEqual(v.previousCheckMemorySeeds, [2000001, 2000100])
  assert.ok(v.testFramesets >= 500)
  assert.ok(v.testRunsPerRig >= 500)
  assert.equal(v.testOverlapTrainingHashes, 0)
  assert.equal(v.testOverlapPreviousHoldoutHashes, 0)
  // Recompute hashes for the declared ranges and verify disjointness directly.
  const train = new Set(), testSet = new Set(), prev = new Set()
  for (const p of TRAIN_PATTERNS) for (let s = 1000001; s <= 1000030; s++)
    train.add(traceHash(generateTrainingEpisode(p, s, 3, SECONDS)))
  for (const p of TEST_PATTERNS) for (let s = 4000001; s <= 4000100; s++)
    testSet.add(traceHash(generateTestEpisode(p, s, 3, SECONDS)))
  for (const p of TEST_PATTERNS) for (let s = 2000001; s <= 2000100; s++)
    prev.add(traceHash(generateTestEpisode(p, s, 3, SECONDS)))
  assert.equal(train.size, v.trainingUniqueHashCount)
  assert.equal(testSet.size, v.testUniqueHashCount)
  assert.equal(prev.size, v.previousHoldoutUniqueHashCount)
  for (const h of testSet) {
    assert.equal(train.has(h), false)
    assert.equal(prev.has(h), false)
  }
  assert.equal(results.test.seedsFirst, 4000001)
  assert.equal(results.test.seedsLast, 4000100)
  assert.equal(results.test.framesets, 500)
  assert.equal(results.test.runsPerRig, 500)
  assert.equal(results.test.seconds, 60)
})

const REQUIRED_POLICIES = ['staticFinalist', 'dynamic', 'sameEngineQ8', 'uniformQ8', 'uniformQ5', 'uniformQ4', 'originalAdaptiveQ8']

test('results report tokens, forced waits, bytes, switches and gains by rig', () => {
  for (const rig of ['default', 'mixed']) {
    const r = results.byRig[rig]
    assert.ok(r)
    for (const p of REQUIRED_POLICIES) assert.ok(r.stats[p], `${rig} missing ${p}`)
    for (const p of REQUIRED_POLICIES) {
      const s = r.stats[p]
      assert.ok(s.runs >= 500)
      assert.ok(s.seconds >= 30000)
      assert.ok(Number.isFinite(s.tokens) && s.tokens > 0)
      assert.ok(Math.abs(s.rate - s.tokens / s.seconds) < 1e-9)
      assert.ok(s.forcedWaitSeconds >= 0 && s.blockedSeconds >= 0)
      assert.ok(s.reloadGB >= 0 && Math.abs(s.reloadBytes - s.reloadGB * 1e9) < 1e-3)
      assert.ok(s.switches >= 0 && s.precisionLayerChanges >= 0)
      assert.equal(Object.keys(s.byPattern).length, 5)
      for (const pat of TEST_PATTERNS) {
        assert.ok(s.byPattern[pat].runs === 100)
        assert.ok(s.byPattern[pat].tokens >= 0)
      }
    }
    // Static policies never switch or transfer; dynamic actually changes precision.
    for (const p of ['staticFinalist', 'uniformQ8', 'uniformQ5', 'uniformQ4']) {
      assert.equal(r.stats[p].switches, 0)
      assert.equal(r.stats[p].reloadGB, 0)
    }
    const d = r.stats.dynamic
    assert.ok(d.switches > 0)
    assert.ok(d.reloadGB > 0)
    assert.ok(d.precisionLayerChanges > 0)
    assert.ok(d.forcedWaitSeconds === 0)
    assert.ok(d.tokensWeightedBits !== null && d.meanActiveBits !== null)
    assert.ok(d.meanActiveBits >= 4 && d.meanActiveBits <= 8)
    // sameEngineQ8 uses uniform Q8 only: no precision layer changes.
    assert.equal(r.stats.sameEngineQ8.precisionLayerChanges, 0)
    assert.equal(r.stats.sameEngineQ8.meanActiveBits, 8)
    // Original adaptive Q8 is the unchanged liveRig/async reference.
    const o = r.stats.originalAdaptiveQ8
    assert.ok(o.switches > 0 && o.reloadGB > 0)
    // Gain math is consistent with declared baselines.
    const same = r.stats.sameEngineQ8.rate
    const orig = r.stats.originalAdaptiveQ8.rate
    const staticQ8 = r.stats.uniformQ8.rate
    for (const p of REQUIRED_POLICIES) {
      const s = r.stats[p]
      assert.ok(Math.abs(s.vsSameEngineQ8Pct - 100 * (s.rate / same - 1)) < 0.01)
      assert.ok(Math.abs(s.vsOriginalAdaptiveQ8Pct - 100 * (s.rate / orig - 1)) < 0.01)
      assert.ok(Math.abs(s.vsStaticUniformQ8Pct - 100 * (s.rate / staticQ8 - 1)) < 0.01)
      assert.ok(Math.abs(r.gains[p].vsSameEngineQ8Pct - s.vsSameEngineQ8Pct) < 1e-9)
      assert.ok(Math.abs(r.gains[p].vsOriginalAdaptiveQ8Pct - s.vsOriginalAdaptiveQ8Pct) < 1e-9)
    }
    // Common dynamic 64-element bit vectors are saved for downstream CPU tests.
    assert.ok(r.dynamicCommonVectors.length > 0)
    for (const v of r.dynamicCommonVectors) {
      assert.ok(bitsValid(v.bits))
      assert.ok(v.ticks > 0 && v.ticksShare > 0 && v.tokens > 0)
    }
    assert.ok(bitsValid(r.frozenPlans.finalistBits))
    assert.deepEqual(r.frozenPlans.finalistBits, shortlist.finalist.bits)
  }
})

test('dynamic policy changes precision under VRAM pressure, pays reload time, and is causal', () => {
  const model = prec.createRigModel('default', {})
  const prepared = prec.preparePlanPool(model, [
    { bits: Array(64).fill(8), name: 'hi_q8', tier: 'test' },
    { bits: Array(64).fill(4), name: 'lo_q4', tier: 'test' }
  ])
  const hi = prepared.plans.filter(p => p.bits[0] === 8)
    .sort((a, b) => prec.planMs(a, [0, 0, 0]) - prec.planMs(b, [0, 0, 0]))[0]
  const params = { hystFrac: 0.002, cooldownTicks: 1, minVoluntaryBits: 6.0 }
  const seq = [
    [[2, 0], [2, 0], [2, 0]],
    [[2, 0], [2, 0], [2, 0]],
    [[2, 9.8], [2, 4.4], [2, 4.4]], // default Q8 cannot fit worst occupancy
    [[2, 9.8], [2, 4.4], [2, 4.4]],
    [[2, 0], [2, 0], [2, 0]]
  ]
  function run(frames) {
    const policy = prec.createDynamicPolicy(prepared, params, hi)
    const s = prec.createSession(model, policy)
    const trace = frames.map(f => s.tick(f))
    return { summary: s.summary(), trace }
  }
  const a = run(seq)
  assert.ok(a.summary.switches >= 1, 'dynamic must react to VRAM pressure')
  assert.ok(a.summary.forcedSwitches >= 1)
  assert.ok(a.summary.precisionLayerChanges > 0, 'pressure change must alter layer bits')
  assert.ok(a.summary.reloadGB > 0 && a.summary.blockedSeconds > 0)
  assert.ok(a.summary.forcedWaitSeconds === 0, 'Q4 fallback placement in pool should stay feasible')
  // Static high plan pauses and records forced wait instead of free adaptation.
  const staticHi = prec.createStaticPolicy(hi)
  const ss = prec.createSession(model, staticHi)
  for (const f of seq) ss.tick(f)
  const st = ss.summary()
  assert.equal(st.switches, 0)
  assert.ok(st.forcedWaitSeconds >= 1)
  assert.ok(st.tokens < a.summary.tokens)
  // Causal check: same prefix, different future must give identical prefix results.
  const k = 3
  const alt = seq.slice(0, k).concat([
    [[90, 0], [70, 0], [70, 0]], [[1, 0], [1, 0], [1, 0]], [[1, 0], [1, 0], [1, 0]]
  ])
  const b = run(alt)
  assert.deepEqual(a.trace.slice(0, k), b.trace.slice(0, k))
  // Payback/hysteresis on a frozen mixed pool from the shortlist (training trace).
  const entries = shortlist.poolEntries
  const prep = prec.preparePlanPool(model, entries)
  const initial = prep.plans.find(p => p.bits.join('') === shortlist.finalist.bits.join('') &&
    p.counts.join('/') === shortlist.finalist.countsByRig.default.join('/'))
  assert.ok(initial)
  const frames = generateTrainingEpisode(TRAIN_PATTERNS[0], 1000001, 3, 60)
  const dpol = prec.createDynamicPolicy(prep, shortlist.dynamicParams, initial)
  const dses = prec.createSession(model, dpol)
  for (const f of frames) dses.tick(f)
  const dsum = dses.summary()
  assert.ok(dsum.switches >= 0)
  assert.equal(dsum.seconds, 60)
  // A forced idle/no-load scenario has no future dependence: scheduling decisions
  // on the identical prefix stay equal regardless of suffix (tested above).
})

test('uniform Q8 engine and original adaptive Q8 have defined references', () => {
  const r = results.byRig
  for (const rig of ['default', 'mixed']) {
    assert.ok(r[rig].stats.uniformQ8.tokens > 0)
    assert.ok(r[rig].stats.uniformQ5.tokens > 0)
    assert.ok(r[rig].stats.uniformQ4.tokens > 0)
    assert.ok(r[rig].stats.originalAdaptiveQ8.tokens > 0)
    assert.equal(r[rig].stats.dynamic.vsSameEngineQ8Pct > 0, true)
    assert.equal(r[rig].stats.staticFinalist.vsSameEngineQ8Pct > 0, true)
    assert.ok(Array.isArray(r[rig].cards) && r[rig].cards.length === 3)
  }
  assert.ok(results.byRig.default.cards.includes('3060'))
  assert.deepEqual(results.byRig.mixed.cards, ['3090', 'RX6800', 'A770'])
  assert.ok(results.screened.uniqueMixed >= 4096)
})

