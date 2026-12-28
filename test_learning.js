const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const L = require('./learning.js')
const { profiles, liveRig, liveFrame, trial } = require('./run_live.js')

const model = JSON.parse(fs.readFileSync('learned_weights.json', 'utf8'))
const results = JSON.parse(fs.readFileSync('learning_results.json', 'utf8'))
const mixedSettings = { cards: ['3090', 'RX6800', 'A770'] }

test('frozen weights and training metadata are finite and use training seeds only', () => {
  for (const vec of [model.pressure.weights, model.move.weights, model.forced.weights])
    assert.ok(vec.length > 0 && vec.every(Number.isFinite))
  assert.ok(Number.isFinite(model.pressure.bias) && Number.isFinite(model.move.bias) && Number.isFinite(model.forced.bias))
  assert.equal(model.pressure.features.length, model.pressure.weights.length)
  assert.equal(model.move.features.length, model.move.weights.length)
  assert.equal(model.forced.features.length, model.forced.weights.length)
  assert.ok(model.training.episodes >= 2000)
  assert.ok(model.training.seedFirst >= 1 && model.training.seedLast <= 200)
  assert.ok(model.training.pressureSamples > 0 && model.training.moveSamples > 0)
})

test('optional learned wiring leaves original live policy output unchanged', () => {
  for (const [name, extra] of [['combined', {}], ['bursts', {}], ['sustained', mixedSettings]]) {
    const base = liveRig(profiles, extra).session()
    const withLearn = liveRig(profiles, { ...extra, learned: L.createPolicy(model) }).session()
    for (let t = 0; t < 90; t++) {
      const f = liveFrame(name, t, extra.cards ? extra.cards.length : 3, 1)
      const a = base.tick(f), b = withLearn.tick(f)
      assert.deepEqual(a.live, b.live)
      assert.ok(b.learned && Number.isFinite(b.learned.tokens))
    }
  }
  assert.equal(liveRig(profiles).options.learned, undefined)
  assert.ok(trial(liveRig(profiles), 'combined').stats.live.rate > 0)
})

test('inference is deterministic and only observes the causal prefix', () => {
  const policy = L.createPolicy(model)
  const a = liveRig(profiles, { learned: policy }).session()
  const b = liveRig(profiles, { learned: policy }).session()
  const frames = L.generateEpisode('combined', 1, 3, L.evalFrame, 90)
  const prefix = []
  for (let t = 0; t < 90; t++) {
    const x = a.tick(frames[t])
    assert.deepEqual(x, b.tick(frames[t]))
    if (t < 40) prefix.push(x)
  }
  assert.deepEqual(a.summary(), b.summary())
  const short = liveRig(profiles, { learned: policy }).session()
  for (let t = 0; t < 40; t++) assert.deepEqual(short.tick(frames[t]), prefix[t])
})

test('learned policy obeys feasibility, timing and transfer cost accounting', () => {
  for (const extra of [{}, mixedSettings]) {
    const rig = liveRig(profiles, { ...extra, learned: L.createPolicy(model) })
    for (const pattern of ['combined', 'random', 'variable', 'migration']) {
      const s = rig.session()
      for (let t = 0; t < 90; t++) {
        const f = L.evalFrame(pattern, t, rig.options.cards.length, 7)
        const tick = s.tick(f)
        assert.ok(tick.learned.blocked + tick.learned.wait + tick.learned.check <= 1 + 1e-9)
        if (tick.learned.tokens > 0) assert.ok(tick.learned.layers.every((n, i) => n <= tick.caps[i]))
        assert.equal(tick.learned.layers.reduce((x, y) => x + y, 0), 64)
      }
      const sum = s.summary()
      for (const k of ['live', 'learned']) {
        assert.ok(Math.abs(sum[k].pause + sum[k].pending - (sum[k].gb / 12 + 0.04 * sum[k].moves)) < 1e-7)
        assert.ok(sum[k].rate > 0)
      }
    }
  }
})

test('pressure forecast is causal, bounded, and trained on training patterns only', () => {
  const rig = liveRig(profiles)
  const frames = L.generateEpisode('combined', 1, 3, L.evalFrame, 90)
  const caps = frames.map(f => L.capsForFrame(rig, f))
  const history = []
  let prevLoads = null, prevCaps = null, stable = 0
  for (let t = 0; t < 24; t++) {
    const same = prevLoads && frames[t].every((x, i) => x[0] === prevLoads[i]) &&
      caps[t].every((x, i) => x === prevCaps[i])
    stable = same ? stable + 1 : 1
    history.push({ second: t + 1, frame: frames[t].map(x => x.slice()), caps: caps[t].slice(), stable })
    if (history.length > 48) history.shift()
    prevLoads = frames[t].map(x => x[0]); prevCaps = caps[t]
    const p = L.pressurePredictFromHistory(history, rig.caps, model.pressure)
    for (let i = 0; i < rig.caps.length; i++) {
      assert.ok(p.pred[i] >= 0 && p.pred[i] <= rig.caps[i])
      assert.ok(p.projLoss[i] >= rig.caps[i] - caps[t][i] - 1e-9)
    }
  }
  assert.ok(model.training.patterns.every(p => ['sustained', 'bursts', 'pressure', 'random', 'variable'].includes(p)))
})

test('held-out evaluation uses disjoint unseen seeds and reports honest aggregates', () => {
  assert.equal(results.meta.test.episodes, 2880)
  assert.equal(results.overall.n, 2880)
  assert.equal(results.overall.wins + results.overall.losses + results.overall.ties, results.overall.n)
  assert.ok(Number.isFinite(results.overall.gainPct))
  assert.ok(results.testSeeds.every(s => s >= 1001 && s > model.training.seedLast))
  assert.ok(results.overall.pressure.n > 0 && Number.isFinite(results.overall.pressure.modelMAE))
  assert.ok(Number.isFinite(results.overall.pressure.modelRMSE))
  for (const pat of ['combined', 'steady', 'migration', 'cascade', 'random', 'variable'])
    assert.ok(results.byPattern[pat] && results.byPattern[pat].n === 480)
  for (const cfg of ['default', 'mixed'])
    assert.ok(results.byConfig[cfg] && results.byConfig[cfg].n === 1440)
})
