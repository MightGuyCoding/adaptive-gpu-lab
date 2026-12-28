'use strict'
// Run: node --test test_tensor.js
const test = require('node:test')
const assert = require('node:assert/strict')
const tp = require('./tensor.js')
const results = require('./tensor_results.json')

const BASE = { model: '70', quant: 0, context: 4096 }

test('planner defaults unchanged and T4 is spec-only, non-buyable', () => {
  const t4 = tp.profiles.T4
  assert.ok(t4)
  assert.equal(t4.usd, 0)
  assert.equal(t4.vram_gb, 16)
  assert.equal(t4.memory_gbps, 320)
  assert.equal(t4.tflops, 8.1)
  assert.equal(t4.architecture, 'Turing')
  assert.equal(t4.backend, 'CUDA')
  assert.equal(t4.cal_class, 'uncalibrated')
  const lab = tp.planner.workstation(tp.defaults, tp.profiles, tp.prices)
  const r = lab.search()
  assert.deepEqual(r.leaders[0].cards, ['V100-32', 'V100-32'])
  assert.equal(r.leaders[0].cost, 2190)
  assert.ok(Math.abs(r.leaders[0].rate - 14.804) < 0.01)
  assert.deepEqual(lab.curve(4000).targetHit.cards, ['P100', 'P100', 'P100'])
  assert.ok(Math.abs(lab.evaluate(['V100-32', 'V100-32']).rate - 14.804) < 0.01)
})

test('one card TP equals layer split within 0.1%', () => {
  for (const [card, model] of [['V100-32', '14'], ['3090', '32'], ['T4', '14']]) {
    const options = { ...BASE, model, quant: 0 }
    const m = tp.createModel(options, [card])
    const split = tp.evaluateLayerSplit(m)
    const even = tp.evenAssignment(m)
    const uneven = tp.unevenAssignment(m)
    assert.ok(split.fit)
    assert.ok(even.fit && uneven.fit)
    const l = tp.getLinkPreset('pcie3x16')
    const e = tp.evaluateTp(m, even.assignment, l, { strategy: 'even' })
    const u = tp.evaluateTp(m, uneven.assignment, l, { strategy: 'uneven' })
    assert.ok(e.fit && u.fit)
    assert.equal(e.allReducePerLayerMs, 0)
    assert.equal(u.allReducePerLayerMs, 0)
    assert.ok(Math.abs(e.rate / split.rate - 1) < 0.001, `${card} even vs split`)
    assert.ok(Math.abs(u.rate / split.rate - 1) < 0.001, `${card} uneven vs split`)
    assert.ok(Math.abs(e.timeMs / split.timeMs - 1) < 0.001)
    assert.deepEqual(u.assignment.heads, [m.kvHeads])
    assert.deepEqual(u.assignment.mlpColumns, [m.mlpColumns])
  }
})

test('identical cards with infinite link approach n speed-up and even == uneven', () => {
  const m = tp.createModel({ ...BASE, shardEfficiency: 1 }, ['V100-32', 'V100-32'])
  const split = tp.evaluateLayerSplit(m)
  const infinite = { id: 'infinite', name: 'infinite', bandwidth_GBps: 1e12, latency_us: 0 }
  const even = tp.evenAssignment(m)
  const uneven = tp.unevenAssignment(m)
  assert.ok(even.fit && uneven.fit)
  const e = tp.evaluateTp(m, even.assignment, infinite, { strategy: 'even' })
  const u = tp.evaluateTp(m, uneven.assignment, infinite, { strategy: 'uneven' })
  const speedup = u.rate / split.rate
  assert.ok(speedup > 1.9 && speedup <= 2.0001, 'speed-up ' + speedup)
  assert.ok(Math.abs(e.rate - u.rate) < 1e-3)
  assert.ok(Math.abs(even.assignment.layerTimeMs - uneven.assignment.layerTimeMs) < 1e-9)
  assert.deepEqual(even.assignment.heads, [4, 4])
  assert.deepEqual(even.assignment.units.map(u => u * tp.MLP_STEP), [14336, 14336])
})

test('uneven is never slower than even; it beats even on mismatched rigs', () => {
  for (const scenario of results.scenarios) {
    for (const link of tp.LINK_PRESETS) {
      const e = scenario.strategies.even[link.id]
      const u = scenario.strategies.uneven[link.id]
      if (e.fit && u.fit) {
        assert.ok(u.rate >= e.rate - 1e-9, `${scenario.id} ${link.id} uneven < even`)
      }
    }
  }
  const mismatched = tp.createModel({ ...BASE, model: '32' }, ['3090', '3060', '3060'])
  const even = tp.evenAssignment(mismatched)
  const uneven = tp.unevenAssignment(mismatched)
  const l = tp.getLinkPreset('pcie3x16')
  const e = tp.evaluateTp(mismatched, even.assignment, l, { strategy: 'even' })
  const u = tp.evaluateTp(mismatched, uneven.assignment, l, { strategy: 'uneven' })
  assert.ok(u.rate > e.rate * 1.15)
  const byId = Object.fromEntries(results.scenarios.map(s => [s.id, s]))
  assert.ok(byId['3090_2x3060_32b_q4'].strategies.uneven.pcie3x16.rate >
            byId['3090_2x3060_32b_q4'].strategies.even.pcie3x16.rate)
  assert.ok(byId['cross_vendor_3090_RX6800_A770_32b_q4'].strategies.uneven.pcie3x16.rate >
            byId['cross_vendor_3090_RX6800_A770_32b_q4'].strategies.even.pcie3x16.rate * 1.5)
})

test('memory limits are respected and configs that do not fit are rejected', () => {
  for (const scenario of results.scenarios) {
    for (const link of tp.LINK_PRESETS) {
      for (const kind of ['even', 'uneven']) {
        const r = scenario.strategies[kind][link.id]
        if (!r.fit) continue
        for (let i = 0; i < r.assignment.memoryGB.length; i++) {
          assert.ok(r.assignment.memoryGB[i] <= r.assignment.capacityGB[i] + 1e-3,
            `${scenario.id} ${kind} ${link.id} card ${i}`)
        }
      }
      const h = scenario.strategies.hybrid[link.id]
      if (h.fit) {
        let layers = 0
        for (const g of h.groups) {
          layers += g.layers
          for (let i = 0; i < g.assignment.memoryGB.length; i++) {
            assert.ok(g.assignment.memoryGB[i] <= g.assignment.capacityGB[i] + 1e-3)
          }
        }
        assert.equal(layers, scenario.modelSummary.layers)
      }
    }
  }
  const byId = Object.fromEntries(results.scenarios.map(s => [s.id, s]))
  for (const id of ['2xP100_70b_q4', '2xP100_70b_q8', '3xP100_70b_q8', '4xP100_70b_q8']) {
    const s = byId[id]
    assert.equal(s.strategies.even.pcie3x16.fit, false, id + ' even should reject')
    assert.equal(s.strategies.uneven.pcie3x16.fit, false, id + ' uneven should reject')
    assert.equal(s.strategies.hybrid.pcie3x16.fit, false, id + ' hybrid should reject')
  }
  assert.equal(byId['6xP100_70b_q8'].strategies.uneven.pcie3x16.fit, true)
  assert.equal(byId['6xP100_70b_q8'].layerSplit.fit, true)
  // A deliberately tiny card fails every strategy.
  const tightProfiles = JSON.parse(JSON.stringify(tp.profiles))
  tightProfiles.T4.vram_gb = 2
  const tight = tp.createModel({ ...BASE, model: '14', offload: false }, ['T4', 'T4'], 'pcie3x16',
    { profiles: tightProfiles })
  assert.equal(tp.evaluateLayerSplit(tight).fit, false)
  assert.equal(tp.evenAssignment(tight).fit, false)
  assert.equal(tp.unevenAssignment(tight).fit, false)
})

test('all-reduce matches ring formula and grows with smaller links', () => {
  const msg = 8192 * 2, n = 2
  const byId = Object.fromEntries(tp.LINK_PRESETS.map(l => [l.id, l]))
  const order = ['pcie4x16', 'pcie3x16', 'pcie3x4', 'pciex1']
  for (let i = 1; i < order.length; i++) {
    assert.ok(tp.allReduceMs(msg, n, byId[order[i]]) >
              tp.allReduceMs(msg, n, byId[order[i - 1]]))
  }
  const expected = 2 * (n - 1) / n * msg / (12e9) * 1000 + 2 * (n - 1) * 10 / 1000
  assert.ok(Math.abs(tp.allReduceMs(msg, n, byId.pcie3x16) - expected) < 1e-12)
  assert.equal(tp.allReduceMs(msg, 1, byId.pcie3x16), 0)
  const m = tp.createModel({ ...BASE, model: '32' }, ['3090', '3060', '3060'])
  const assn = tp.unevenAssignment(m).assignment
  const fast = tp.evaluateTp(m, assn, byId.pcie4x16, { strategy: 'uneven' })
  const slow = tp.evaluateTp(m, assn, byId.pciex1, { strategy: 'uneven' })
  assert.ok(fast.allReducePerLayerMs < slow.allReducePerLayerMs)
  assert.ok(fast.rate > slow.rate)
  assert.ok(Math.abs(slow.allReducePerLayerMs -
    2 * tp.allReduceMs(m.msgBytes, m.n, byId.pciex1)) < 1e-5)
})

test('granularity reports whole KV heads and 64-column MLP units', () => {
  assert.deepEqual(tp.MODEL_CONFIGS['32'], { name: 'Qwen2.5 32B', queryHeads: 40, kvHeads: 8,
    headDim: 128, intermediate: 27648 })
  const m = tp.createModel({ ...BASE, model: '32' }, ['3090', '3060', '3060'])
  assert.equal(m.kvHeads, 8)
  assert.equal(m.mlpUnits, 27648 / 64)
  const even = tp.evenAssignment(m)
  assert.deepEqual(even.assignment.heads, [3, 3, 2])
  assert.equal(even.assignment.units.reduce((a, b) => a + b, 0), m.mlpUnits)
  assert.ok(even.assignment.units.every(Number.isInteger))
  const g = tp.granularityInfo(m, even.assignment)
  assert.equal(g.clean, false)
  assert.match(g.note, /KV heads/)
  assert.ok(even.assignment.units.every(u => (u * 64) % 64 === 0))
  const uneven = tp.unevenAssignment(m)
  assert.equal(uneven.assignment.heads.reduce((a, b) => a + b, 0), 8)
  assert.ok(uneven.assignment.heads.every(h => Number.isInteger(h) && h >= 1))
  assert.ok(uneven.assignment.units.reduce((a, b) => a + b, 0) === m.mlpUnits)
  const clean = tp.createModel(BASE, ['V100-32', 'V100-32'])
  assert.equal(tp.granularityInfo(clean, tp.evenAssignment(clean).assignment).clean, true)
})

test('hybrid splits 6 cards into 2 groups of 3 and sums layer counts', () => {
  const s = results.scenarios.find(x => x.id === '6xP100_70b_q8')
  const h = s.strategies.hybrid.pcie3x16
  assert.ok(h.fit)
  assert.equal(h.groups.length, 2)
  assert.deepEqual(h.groups.map(g => g.cards.length), [3, 3])
  assert.equal(h.groups[0].layers + h.groups[1].layers, 80)
  assert.ok(h.rate > s.layerSplit.rate)
  const mismatched = results.scenarios.find(x => x.id === '3090_2x3060_32b_q4')
  assert.ok(mismatched.strategies.hybrid.pcie3x16.fit)
})

test('cross-vendor TP is simulated but labelled no runtime supports this', () => {
  assert.equal(tp.runtimeSupport(['3090', 'RX6800', 'A770']), 'no runtime supports this')
  assert.equal(tp.runtimeSupport(['V100-32', 'V100-32']), null)
  const s = results.scenarios.find(x => x.id === 'cross_vendor_3090_RX6800_A770_32b_q4')
  assert.ok(s)
  assert.equal(s.crossVendor, true)
  assert.equal(s.runtimeLabel, 'no runtime supports this')
  assert.ok(s.strategies.uneven.pcie3x16.fit)
  assert.equal(s.strategies.uneven.pcie3x16.runtimeLabel, 'no runtime supports this')
  for (const x of results.scenarios.filter(x => !x.crossVendor)) {
    assert.equal(x.runtimeLabel, null)
  }
})

test('results cover every required scenario and link preset; T4 case is present', () => {
  assert.equal(results.measured, false)
  assert.equal(results.assumptions.linkPresets.length, 7)
  const ids = new Set(results.scenarios.map(s => s.id))
  for (const card of [2, 3, 4, 6]) {
    for (const quant of ['q4', 'q8']) assert.ok(ids.has(`${card}xP100_70b_${quant}`))
  }
  for (const id of ['3090_2x3060_32b_q4', '2xV100-32_70b_q4', '2x3060_14b_q4', '2xT4_14b_q4']) {
    assert.ok(ids.has(id), id)
  }
  for (const s of results.scenarios) {
    for (const kind of ['even', 'uneven', 'hybrid']) {
      assert.deepEqual(Object.keys(s.strategies[kind]), tp.LINK_PRESETS.map(l => l.id))
    }
  }
  const t4 = results.scenarios.find(s => s.id === '2xT4_14b_q4')
  assert.ok(t4.layerSplit.fit && t4.strategies.uneven.pcie3x16.fit)
  assert.ok(Math.abs(t4.modelSummary.effBandwidthGBps[0] - 320 * 0.55) < 1e-6)
})

test('blind issue #28863 scenarios run on pcie4x8 and return finite numbers', () => {
  const link = tp.getLinkPreset('pcie4x8')
  assert.equal(link.bandwidth_GBps, 12)
  assert.equal(link.latency_us, 8)
  const pred = require('./benchmarks/tp_validation/prediction_28863.json')
  assert.equal(pred.scenarios.length, 5)
  for (const s of pred.scenarios) {
    const m = tp.createModel({ ...tp.defaults, model: s.model_key, quant: s.quant,
      context: s.context_tokens, shardEfficiency: 1 },
      ['RX7900XTX', 'RX7900XTX'], 'pcie4x8')
    let r
    if (s.split_mode === 'tensor') {
      const even = tp.evenAssignment(m)
      assert.ok(even.fit, s.id + ' even TP fits')
      r = tp.evaluateTp(m, even.assignment, link, { strategy: 'even' })
    } else {
      r = tp.evaluateLayerSplit(m)
    }
    assert.ok(r.fit, s.id + ' fits')
    assert.ok(Number.isFinite(r.rate) && r.rate > 0, s.id + ' finite rate')
    assert.equal(r.rate, s.predicted_tg512)
    assert.ok(Number.isFinite(s.predicted_tg512) && s.predicted_tg512 > 0)
  }
})

test('anchored retention with measured single-card control equals 47.06 within 1%', () => {
  assert.ok(Math.abs(tp.SHARD_EFFICIENCY - 47.06 / (2 * 36.05)) < 1e-12)
  assert.ok(Math.abs(tp.ANCHORED_RETENTION - 0.6527045769764217) < 1e-12)
  const anchoredWithMeasuredControl = tp.SHARD_EFFICIENCY * 2 * 36.05
  assert.ok(Math.abs(anchoredWithMeasuredControl - 47.06) / 47.06 < 0.01,
    `anchored rate with measured control ${anchoredWithMeasuredControl} vs measured 47.06`)
  const m = tp.createModel({ ...tp.defaults, model: '27', quant: 0, context: 256,
    retentionMode: 'anchored' }, ['RX7900XTX', 'RX7900XTX'], 'pcie4x8')
  assert.equal(m.retentionMode, 'anchored')
  assert.equal(m.shardEfficiency, tp.SHARD_EFFICIENCY)
  const even = tp.evenAssignment(m)
  assert.ok(even.fit)
  const r = tp.evaluateTp(m, even.assignment, tp.getLinkPreset('pcie4x8'), { strategy: 'even' })
  // With the planner's own solo rate (39.90 vs measured 36.05) scenario 1 now carries that
  // solo error: 52.08 tok/s, +10.7% vs measured, expected rather than refitted.
  assert.ok(Math.abs(r.anchoredRate - tp.SHARD_EFFICIENCY * 2 * 39.899) < 0.01)
  assert.ok(Math.abs(r.rate - 52.0845) < 0.001, `scenario 1 anchored rate ${r.rate}`)
  // Options still reproduce ideal (shardEfficiency: 1) and adeb0fd (bandwidth mode).
  const legacy = tp.createModel({ ...tp.defaults, model: '27', quant: 0, context: 256,
    retentionMode: 'bandwidth', shardEfficiency: tp.LEGACY_SHARD_EFFICIENCY },
    ['RX7900XTX', 'RX7900XTX'], 'pcie4x8')
  const legacyEven = tp.evenAssignment(legacy)
  assert.ok(legacyEven.fit)
  const legacyRate = tp.evaluateTp(legacy, legacyEven.assignment, tp.getLinkPreset('pcie4x8'),
    { strategy: 'even' }).rate
  assert.ok(Math.abs(legacyRate - 47.06) / 47.06 < 0.01, `adeb0fd rate ${legacyRate}`)
})

test('overhead retention: scenario 1 47.06 by construction and planner-solo prediction', () => {
  const F27 = 1000 / 47.06 - 1000 / (2 * 36.05)
  assert.ok(Math.abs(tp.TP_FIXED_COST_27B_MS - F27) < 1e-12)
  assert.ok(Math.abs(tp.TP_FIXED_COST_PER_LAYER_MS - F27 / tp.models['27'].layers) < 1e-12)
  assert.equal(tp.models['27'].layers, 64)
  assert.ok(tp.RETENTION_MODES.includes('overhead'))
  // Same single measured data point as anchored: solo rates 36.05 x 2 give 47.06 tok/s.
  const withMeasuredControl = 1000 / (1000 / (2 * 36.05) +
    tp.TP_FIXED_COST_PER_LAYER_MS * tp.models['27'].layers)
  assert.ok(Math.abs(withMeasuredControl - 47.06) / 47.06 < 1e-9,
    `overhead rate with measured control ${withMeasuredControl} vs measured 47.06`)
  const m = tp.createModel({ ...tp.defaults, model: '27', quant: 0, context: 256,
    retentionMode: 'overhead' }, ['RX7900XTX', 'RX7900XTX'], 'pcie4x8')
  assert.equal(m.retentionMode, 'overhead')
  const even = tp.evenAssignment(m)
  assert.ok(even.fit)
  const r = tp.evaluateTp(m, even.assignment, tp.getLinkPreset('pcie4x8'), { strategy: 'even' })
  assert.equal(r.retentionMode, 'overhead')
  assert.ok(Math.abs(r.fixedCostPerLayerMs - tp.TP_FIXED_COST_PER_LAYER_MS) < 1e-12)
  assert.deepEqual(r.soloRates, [39.899, 39.899])
  assert.ok(Math.abs(r.rate - 50.2223) < 0.001, `scenario 1 overhead rate ${r.rate}`)
})

test('overhead retention falls as n grows for identical cards while anchored stays flat', () => {
  const ratios = { anchored: [], overhead: [] }
  for (const n of [2, 3, 6]) {
    const cards = new Array(n).fill('P100')
    for (const mode of ['anchored', 'overhead']) {
      const m = tp.createModel({ ...tp.defaults, model: '70', quant: 0,
        retentionMode: mode }, cards, 'pcie3x16')
      const ar = tp.anchoredRates(m)
      ratios[mode].push(ar.anchoredRate / ar.sumSoloRates)
    }
  }
  for (const x of ratios.anchored) {
    assert.ok(Math.abs(x - tp.ANCHORED_RETENTION) < 1e-12)
  }
  assert.ok(ratios.overhead[0] > ratios.overhead[1] &&
    ratios.overhead[1] > ratios.overhead[2],
    `overhead retention should fall with n: ${ratios.overhead.join(', ')}`)
  // Hybrid path uses the same mode rule and reports f next to shardEfficiency.
  const mOver = tp.createModel({ ...tp.defaults, model: '70', quant: 0,
    retentionMode: 'overhead' }, new Array(6).fill('P100'), 'pcie3x16')
  const mAnch = tp.createModel({ ...tp.defaults, model: '70', quant: 0,
    retentionMode: 'anchored' }, new Array(6).fill('P100'), 'pcie3x16')
  const link = tp.getLinkPreset('pcie3x16')
  const hOver = tp.evaluateHybrid(mOver, tp.prepareHybridPlan(mOver), link)
  const hAnch = tp.evaluateHybrid(mAnch, tp.prepareHybridPlan(mAnch), link)
  assert.ok(hOver.fit && hAnch.fit)
  assert.equal(hOver.retentionMode, 'overhead')
  assert.ok(Math.abs(hOver.fixedCostPerLayerMs - tp.TP_FIXED_COST_PER_LAYER_MS) < 1e-12)
  assert.ok(hOver.rate >= hAnch.rate - 1e-9)
})

test('overhead retention leaves n = 1 unchanged', () => {
  const link = tp.getLinkPreset('pcie4x8')
  const rates = {}
  for (const mode of ['anchored', 'overhead']) {
    const m = tp.createModel({ ...tp.defaults, model: '27', quant: 0, context: 256,
      retentionMode: mode }, ['RX7900XTX'], 'pcie4x8')
    const even = tp.evenAssignment(m)
    assert.ok(even.fit)
    const r = tp.evaluateTp(m, even.assignment, link, { strategy: 'even' })
    rates[mode] = r.rate
    assert.ok(Math.abs(tp.anchoredRates(m).anchoredRate - tp.soloRate(m, 0)) < 1e-12)
  }
  assert.equal(rates.overhead, rates.anchored)
})

test('anchored held-out scenario 3 error is -8.64% (+-1pp)', () => {
  const m = tp.createModel({ ...tp.defaults, model: '7', quant: 2, context: 256,
    retentionMode: 'anchored' }, ['RX7900XTX', 'RX7900XTX'], 'pcie4x8')
  assert.equal(m.retentionMode, 'anchored')
  const even = tp.evenAssignment(m)
  assert.ok(even.fit)
  const r = tp.evaluateTp(m, even.assignment, tp.getLinkPreset('pcie4x8'), { strategy: 'even' })
  const errPct = (r.rate - 122.63) / 122.63 * 100
  assert.ok(Math.abs(errPct - (-8.6414)) <= 1,
    `scenario 3 signed error ${errPct.toFixed(2)}% vs pinned -8.64%`)
})

test('overhead is the default mode and scores #28863 scenarios 2-3 better than anchored', () => {
  assert.equal(tp.DEFAULT_RETENTION_MODE, 'overhead')
  const pred = require('./benchmarks/tp_validation/prediction_28863.json')
  const scenarios = pred.scenarios
  const link = tp.getLinkPreset('pcie4x8')
  const rateFor = (mode, s) => {
    const m = tp.createModel({ ...tp.defaults, model: s.model_key, quant: s.quant,
      context: s.context_tokens, retentionMode: mode }, ['RX7900XTX', 'RX7900XTX'], 'pcie4x8')
    assert.equal(m.retentionMode, mode)
    if (s.split_mode !== 'tensor') return tp.evaluateLayerSplit(m).rate
    const even = tp.evenAssignment(m)
    assert.ok(even.fit)
    return tp.evaluateTp(m, even.assignment, link, { strategy: 'even' }).rate
  }
  const measured = [47.06, 36.26, 122.63]
  const err = (rate, i) => (rate - measured[i]) / measured[i] * 100
  const defaultModel = tp.createModel({ ...tp.defaults, model: '27', quant: 0, context: 256 },
    ['RX7900XTX', 'RX7900XTX'], 'pcie4x8')
  assert.equal(defaultModel.retentionMode, 'overhead')
  const over = scenarios.slice(0, 3).map((s, i) => err(rateFor('overhead', s), i))
  const anch = scenarios.slice(0, 3).map((s, i) => err(rateFor('anchored', s), i))
  assert.ok(Math.abs(over[0] - 6.7197) < 0.01, `scenario 1 overhead error ${over[0]}`)
  assert.ok(Math.abs(over[1] - (-1.7383)) < 0.01, `scenario 2 overhead error ${over[1]}`)
  assert.ok(Math.abs(over[2] - (-9.9404)) < 0.01, `scenario 3 overhead error ${over[2]}`)
  const meanAbs = (xs) => (Math.abs(xs[1]) + Math.abs(xs[2])) / 2
  assert.ok(meanAbs(over) < meanAbs(anch))
  assert.ok(over[0] <= anch[0] + 0.01)
})
