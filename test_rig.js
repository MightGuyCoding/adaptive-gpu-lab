'use strict'
// Run: node --test test_rig.js
const test = require('node:test')
const assert = require('node:assert/strict')
const rig = require('./rig.js')
const tp = require('./tensor.js')

test('two identical cards: tensor -ts shares equal and replicas total = 2 x per-user rate', () => {
  const plan = rig.rigPlan({ cards: ['3090', '3090'], model: '32', quant: 0 })
  assert.ok(plan.tensor.fit)
  assert.deepEqual(plan.tensor.tsList, [50, 50])
  assert.equal(plan.tensor.ts, '50,50')
  assert.ok(plan.replicas.fitting.length === 2)
  assert.equal(plan.replicas.perUserRates.length, 2)
  assert.ok(Math.abs(plan.replicas.perUserRates[0] - plan.replicas.perUserRates[1]) < 1e-12)
  assert.ok(Math.abs(plan.replicas.totalThroughput - 2 * plan.replicas.perUserRates[0]) < 1e-9)
  assert.match(plan.tensor.command, /-sm tensor -ts 50,50/)
  assert.match(plan.layer.command, /-sm layer/)
  const text = rig.formatRig(plan)
  assert.match(text, /one user gets no speed-up/i)
  assert.match(text, /-sm row/)
  assert.match(text, /Leviathan et al\. 2023 Table 3/)
})

test('speculative formula: a=0.65, g=4 gives E = 2.5256 (+-0.001)', () => {
  const E = rig.expectedTokens(0.65, 4)
  assert.ok(Math.abs(E - 2.5256) < 0.001, 'E = ' + E)
  // Also check the value stored in a real rig plan when g=4 is evaluated.
  const plan = rig.rigPlan({ cards: ['3090', '3060', '3060'], model: '32', quant: 0 })
  if (!plan.draft.skipped) {
    const c4 = plan.draft.candidates.find(c => c.g === 4)
    assert.ok(c4)
    assert.ok(Math.abs(c4.E - 2.5256) < 0.001)
    assert.ok(Math.abs(c4.stepMs - (4 * plan.draft.draftMs + plan.draft.target.targetMs)) < 1e-9)
    assert.ok(Math.abs(c4.rate - c4.E * 1000 / c4.stepMs) < 1e-9)
  }
})

test('3090,3060,3060 model 32 quant 0: layer -ts sums to GPU layers; commands and draft weak card', () => {
  const plan = rig.rigPlan({ cards: ['3090', '3060', '3060'], model: '32', quant: 0 })
  assert.ok(plan.layer.fit)
  assert.ok(plan.layer.tsList.every(Number.isInteger))
  const sum = plan.layer.tsList.reduce((a, b) => a + b, 0)
  assert.equal(sum, plan.layer.gpuLayers)
  assert.equal(plan.model.layers, 64)
  assert.match(plan.layer.command, /-sm layer/)
  assert.match(plan.tensor.command, /-sm tensor/)
  assert.match(plan.tensor.command, /-ts \d+,\d+,\d+/)
  assert.deepEqual(plan.tensor.shares.reduce((a, b) => a + b, 0), 100)
  assert.equal(plan.tensor.retentionMode, 'overhead')
  // Weak card is a 3060 (slowest), or the section gives an explicit skip reason.
  const text = rig.formatRig(plan)
  if (!plan.draft.skipped) {
    assert.equal(plan.draft.weakCard, '3060')
    assert.match(plan.draft.command, /-md DRAFT\.gguf/)
    assert.match(plan.draft.command, /--device-draft CUDA1/)
    assert.match(plan.draft.command, /--draft-max \d+/)
  } else {
    assert.match(plan.draft.reason, /\S/)
    assert.match(text, /Skipped:/)
  }
  for (const heading of ['1. Per-card speed', '2. Layer split (-sm layer)', '3. Tensor split (-sm tensor)',
    '4. Weak card runs the draft model', '5. One copy per card (replicas)',
    '6. Prompt/write split (info only)', '7. Self-tune recipe']) {
    assert.ok(text.includes(heading), 'missing heading ' + heading)
  }
  assert.match(text, /llama-server --list-devices/)
  assert.match(text, /llama-bench --help/)
  assert.match(text, /uses `\/` inside one split/)
})

test('--measured recomputes layer split time from per-card rates and tensor shares', () => {
  const cards = ['3090', '3060', '3060']
  const measured = { 3090: 31.5, 3060: 19 }
  const plan = rig.rigPlan({ cards, model: '32', quant: 0, measured })
  assert.equal(plan.measured.given, true)
  assert.equal(plan.solo.cards[0].usedRate, 31.5)
  assert.equal(plan.solo.cards[1].usedRate, 19)
  assert.equal(plan.layer.recomputedFromMeasured, true)
  const expectedTime = plan.layer.layers.reduce((s, n, i) =>
    s + n * 1000 / (plan.solo.cards[i].usedRate * plan.model.layers), 0)
  assert.ok(Math.abs(plan.layer.rate - 1000 / expectedTime) < 1e-9)
  assert.deepEqual(plan.tensor.shares, [45, 28, 27])
  assert.equal(plan.tensor.shares.reduce((a, b) => a + b, 0), 100)
})

test('CLI parsing and skip reasons for unsupported draft model and single card', () => {
  const opts = rig.parseArgs(['--cards', '3090,3060', '--model', '32', '--quant', '0',
    '--measured', '3090=31.5,3060=19', '--acceptance', '0.7', '--draft-max', '5'])
  assert.deepEqual(opts.cards, ['3090', '3060'])
  assert.deepEqual(opts.measured, { 3090: 31.5, 3060: 19 })
  assert.equal(opts.acceptance, 0.7)
  assert.equal(opts.draftMax, 5)
  const fixed = rig.rigPlan({ cards: ['3090', '3060'], model: '32', quant: 0, draftMax: 5 })
  if (!fixed.draft.skipped) assert.equal(fixed.draft.g, 5)
  const noDraft = rig.rigPlan({ cards: ['3090', '3060', '3060'], model: '27', quant: 0 })
  assert.equal(noDraft.draft.skipped, true)
  assert.match(noDraft.draft.reason, /no draft model configured/)
  const one = rig.rigPlan({ cards: ['3090'], model: '32', quant: 0 })
  assert.equal(one.draft.skipped, true)
  assert.match(one.draft.reason, /only one card/)
})

test('mixed backends warn and device names follow backend mapping', () => {
  const plan = rig.rigPlan({ cards: ['3090', 'RX7900XTX'], model: '32', quant: 0 })
  assert.equal(plan.mixedBackends.mixed, true)
  assert.match(plan.mixedBackends.warning, /mixed backends/i)
  assert.equal(plan.devices[0].device, 'CUDA0')
  assert.equal(plan.devices[1].device, 'ROCm1')
  assert.equal(tp.DEFAULT_RETENTION_MODE, 'overhead')
})

test('solo speed estimate flags cards that cannot hold a full copy', () => {
  const plan = rig.rigPlan({ cards: ['3090', '3060'], model: '32', quant: 0 })
  const text = rig.formatRig(plan)
  assert.match(text, /3060: .*full GPU copy does not fit/)
  assert.doesNotMatch(text, /3090: .*full GPU copy does not fit/)
})
