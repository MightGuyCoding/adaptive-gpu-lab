'use strict'
// Run: node run_tensor.js
// Writes tensor_results.json: layer split vs even TP vs uneven TP vs hybrid TP for every
// scenario and link preset. Simulation only; no hardware measurement is performed.
const fs = require('node:fs')
const path = require('node:path')
const tp = require('./tensor.js')

const QUANT_NAMES = ['Q4', 'Q5', 'Q8']

const SCENARIOS = [
  { id: '3090_2x3060_32b_q4', cards: ['3090', '3060', '3060'], model: '32', quant: 0 },
  { id: '2xP100_70b_q4', cards: ['P100', 'P100'], model: '70', quant: 0 },
  { id: '2xP100_70b_q8', cards: ['P100', 'P100'], model: '70', quant: 2 },
  { id: '3xP100_70b_q4', cards: ['P100', 'P100', 'P100'], model: '70', quant: 0 },
  { id: '3xP100_70b_q8', cards: ['P100', 'P100', 'P100'], model: '70', quant: 2 },
  { id: '4xP100_70b_q4', cards: ['P100', 'P100', 'P100', 'P100'], model: '70', quant: 0 },
  { id: '4xP100_70b_q8', cards: ['P100', 'P100', 'P100', 'P100'], model: '70', quant: 2 },
  { id: '6xP100_70b_q4', cards: ['P100', 'P100', 'P100', 'P100', 'P100', 'P100'], model: '70', quant: 0 },
  { id: '6xP100_70b_q8', cards: ['P100', 'P100', 'P100', 'P100', 'P100', 'P100'], model: '70', quant: 2 },
  { id: '2xV100-32_70b_q4', cards: ['V100-32', 'V100-32'], model: '70', quant: 0 },
  { id: '2x3060_14b_q4', cards: ['3060', '3060'], model: '14', quant: 0 },
  { id: '2xT4_14b_q4', cards: ['T4', 'T4'], model: '14', quant: 0 },
  { id: 'cross_vendor_3090_RX6800_A770_32b_q4', cards: ['3090', 'RX6800', 'A770'], model: '32', quant: 0,
    supplemental: true,
    note: 'Supplemental cross-vendor case; current runtimes do not support cross-vendor tensor parallel.' }
]

function buildScenario(spec) {
  const o = { ...tp.defaults, model: spec.model, quant: spec.quant,
    context: spec.context ?? tp.defaults.context }
  const model = tp.createModel(o, spec.cards, tp.LINK_PRESETS[0].id)
  const layerSplit = tp.evaluateLayerSplit(model)
  const even = tp.evenAssignment(model)
  const uneven = tp.unevenAssignment(model)
  const hybridPlan = tp.prepareHybridPlan(model)
  const strategies = { even: {}, uneven: {}, hybrid: {} }
  for (const link of tp.LINK_PRESETS) {
    strategies.even[link.id] = tp.evaluateTp(model, even.fit ? even.assignment : null, link,
      { strategy: 'even', reason: even.reason })
    strategies.uneven[link.id] = tp.evaluateTp(model, uneven.fit ? uneven.assignment : null, link,
      { strategy: 'uneven', reason: uneven.reason })
    strategies.hybrid[link.id] = tp.evaluateHybrid(model, hybridPlan, link)
  }
  return {
    id: spec.id,
    cards: spec.cards,
    model: spec.model,
    modelName: model.cfg.name,
    quant: spec.quant,
    quantName: QUANT_NAMES[spec.quant] ?? String(spec.quant),
    context: o.context,
    supplemental: Boolean(spec.supplemental),
    note: spec.note ?? null,
    crossVendor: model.crossVendor,
    runtimeLabel: model.runtimeLabel,
    modelSummary: tp.describeModel(model),
    layerSplit,
    strategies
  }
}

function main() {
  const results = {
    experiment: 'uneven tensor parallel (TP) simulation',
    measured: false,
    measurementNote: 'Every number is a calibrated-planner simulation plus assumed link costs; nothing here is measured. No public tensor-parallel rows are imported in benchmarks/.',
    defaultOptions: {
      model: tp.defaults.model, quant: tp.defaults.quant, context: tp.defaults.context,
      reserveGB: tp.defaults.reserve, effPercentFallback: tp.defaults.eff,
      retentionMode: tp.DEFAULT_RETENTION_MODE, shardEfficiency: tp.SHARD_EFFICIENCY
    },
    assumptions: {
      shardEfficiency: `Overhead retention (default, retentionMode 'overhead'): for n > 1 TP rate = 1000 / (1000 / SUM(card solo rates) + f * layers), capped by the ideal link-limited TP rate (min), with f = (1000 / 47.06 - 1000 / (2 * 36.05)) / 64 = ${tp.TP_FIXED_COST_PER_LAYER_MS} ms/layer fitted from issue #28863 scenario 1 measured rates only (L27 = 64). Anchored retention (opt-in, retentionMode 'anchored'): TP rate = ${tp.ANCHORED_RETENTION} * SUM(card single-card decode rate), capped by the ideal link-limited TP rate (min). Each card's solo rate is tensor.js's one-card max(memory, compute) prediction for the same model (the same per-card formula even when the model does not fit one card). Set shardEfficiency: 1 for the old ideal-TP path; { retentionMode: 'bandwidth', shardEfficiency: ${tp.LEGACY_SHARD_EFFICIENCY} } reproduces adeb0fd. See benchmarks/tp_validation/SCORE_28863.md.`,
      allReduce: '2 ring all-reduces per layer (after attention and after MLP); message = hidden_size * 2 bytes (fp16); cost = 2*(n-1)/n * msg / link_GBps + 2*(n-1) * hop_latency.',
      linkPresets: tp.LINK_PRESETS,
      granularity: {
        attention: 'whole KV heads; attention share is a multiple of 1/KV heads (and query heads follow the same grouping)',
        mlp: `columns in multiples of ${tp.MLP_STEP} (intermediate / ${tp.MLP_STEP} units)`,
        configs: tp.MODEL_CONFIGS
      },
      timing: 'Per card per layer: max(weight share + KV head share bytes read at calibrated effective bandwidth, weight-share FLOPs at nominal tflops). Layer time = max over cards + 2 all-reduces. Per-token fixed overhead = max calibrated overhead over the TP cards. In anchored mode the rate is retention * sum(card solo rates); in overhead mode 1000 / (1000 / sum(card solo rates) + f * layers); both are capped by this ideal link-limited rate, and the assignment is searched on unretained card times.',
      memory: 'Each card holds its weight shares + KV for its heads + planner reserve; assignments that exceed binary-GiB capacity (converted to decimal GB) are rejected.',
      hybrid: 'Two contiguous pipeline groups (ceil(n/2) cards and the rest), each running searched uneven TP; layer allocation searched exhaustively; activation boundary transfer uses the link preset.',
      runtime: 'Cross-vendor tensor parallel is simulated but labelled "no runtime supports this". Single-vendor NVIDIA cases assume a hypothetical portable TP runtime; no runtime behavior is verified here.'
    },
    scenarios: SCENARIOS.map(buildScenario)
  }
  const out = path.join(__dirname, 'tensor_results.json')
  fs.writeFileSync(out, JSON.stringify(results, null, 2) + '\n')
  console.log(`wrote ${out} (${results.scenarios.length} scenarios x ${tp.LINK_PRESETS.length} link presets)`)
}

if (require.main === module) main()
module.exports = { SCENARIOS, buildScenario }
