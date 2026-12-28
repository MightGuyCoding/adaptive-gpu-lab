'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const hybrid = require('./hybrid.js')
const run = require('./run_hybrid.js')
const learning = require('./learning.js')
const { liveRig, profiles } = require('./run_live.js')
const learnedWeights = require('./learned_weights.json')

test('frozen gate JSON is valid and schema matches features', () => {
  assert.ok(fs.existsSync(run.GATE_PATH), 'hybrid_gate.json must be frozen before tests')
  const gate = hybrid.loadGate(run.GATE_PATH)
  assert.equal(gate.features.length, hybrid.GATE_FEATURES.length)
  assert.equal(gate.weights.length, gate.features.length)
  assert.ok(gate.weights.every(Number.isFinite))
  assert.ok(Number.isFinite(gate.bias) && Number.isFinite(gate.threshold))
  assert.ok(gate.training && gate.training.episodes >= 300)
})

test('gate features are finite causal vectors of fixed length', () => {
  const frame = [[80, 0], [0, 4], [20, 0]]
  const caps = [8, 6, 10]
  const baseCaps = [12, 12, 12]
  const mk = (load = frame[0][0]) => ({
    frame: [[load, 0], [0, 4], [20, 0]], caps, baseCaps,
    history: [
      { frame: [[load, 0], [0, 4], [20, 0]], caps },
      { frame: [[load, 0], [0, 4], [20, 0]], caps }
    ],
    horizon: 6, forced: false, stable: 4
  })
  const a = hybrid.gateFeatures(mk())
  const b = hybrid.gateFeatures(mk(80))
  assert.equal(a.length, hybrid.GATE_FEATURES.length)
  assert.ok(a.every(Number.isFinite))
  assert.deepEqual(a, b)
})

test('live replica matches built-in live moves and migration cost', () => {
  const gateLive = {
    features: hybrid.GATE_FEATURES,
    weights: new Array(hybrid.GATE_FEATURES.length).fill(0),
    bias: -1, threshold: 0
  }
  const policy = hybrid.createHybrid({ gate: gateLive })
  const rig = liveRig(profiles, { learned: (ctx) => policy.decide(ctx) })
  const frames = learning.generateEpisode('variable', 101, rig.options.cards.length, learning.evalFrame, 60)
  const session = rig.session()
  for (const f of frames) session.tick(f)
  const s = session.summary()
  assert.equal(s.learned.moves, s.live.moves)
  assert.ok(Math.abs(s.learned.gb - s.live.gb) < 1e-9)
})

test('always-learned gate reproduces frozen learned policy on same context', () => {
  const gateLearn = {
    features: hybrid.GATE_FEATURES,
    weights: new Array(hybrid.GATE_FEATURES.length).fill(0),
    bias: 1, threshold: 0
  }
  const frames = learning.generateEpisode('migration', 50001, 3, learning.evalFrame, 60)
  const base = liveRig(profiles, { learned: learning.createPolicy(learnedWeights) })
  const policy = hybrid.createHybrid({ gate: gateLearn, learned: learning.createPolicy(learnedWeights) })
  const hyb = liveRig(profiles, { learned: (ctx) => policy.decide(ctx) })
  const s1 = base.session(), s2 = hyb.session()
  for (const f of frames) { s1.tick(f); s2.tick(f) }
  const a = s1.summary().learned, b = s2.summary().learned
  assert.equal(b.moves, a.moves)
  assert.ok(Math.abs(b.tokens - a.tokens) < 1e-6)
})

test('evaluation pairs hybrid with unchanged live and learned and verifies hashes', () => {
  const gate = hybrid.loadGate(run.GATE_PATH)
  const res = run.evaluateHybrid(gate, {
    patterns: ['migration', 'cascade', 'random', 'variable'],
    seeds: [50001], seconds: 60
  })
  assert.equal(res.overall.n, 8)
  assert.equal(res.meta.verification.traceCount, 4)
  assert.equal(res.meta.verification.uniqueTraceHashes, 4)
  assert.equal(res.meta.verification.overlapWithTraining, 0)
  assert.ok(res.meta.verification.trainingHashesCompared > 0)
  assert.equal(res.meta.verification.liveReferenceMismatch, 0)
  assert.ok(res.meta.verification.ok)
  assert.equal(typeof res.overall.winsAgainstBoth, 'number')
  assert.ok(res.overall.winsAgainstBoth >= 0 && res.overall.winsAgainstBoth <= res.overall.n)
  assert.equal(res.meta.assumedDecisionOverheadMs, 2)
  assert.ok(res.byRig.default && res.byRig.mixed)
  for (const p of ['migration', 'cascade', 'random', 'variable']) assert.ok(res.byPattern[p])
  assert.equal(res.byPattern.migration.n, 2)
  assert.equal(res.byRig.default.n, 4)
  assert.equal(res.overall.gate.ticks > 0, true)
})

test('eval-only CLI flag is parsed', () => {
  const args = run.parseArgs(['--eval-only'])
  assert.equal(args.evalOnly, true)
  assert.equal(run.parseArgs([]).evalOnly, false)
})
