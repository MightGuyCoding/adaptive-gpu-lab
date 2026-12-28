'use strict'
// Run: node run_tp_validation.js
// Blind prediction for llama.cpp issue #28863 (2 x RX 7900 XTX, -sm tensor / -sm layer).
// Uses tensor.js as-is (calibrated planner inputs + assumed link presets) and writes
// benchmarks/tp_validation/prediction_28863.json. No two-card measurement is read or imported.
const fs = require('node:fs')
const path = require('node:path')
const tp = require('./tensor.js')

const CONTEXT = 256 // average decode length for llama-bench -n 512 -d 0, as in calibrate.py issue rows
const LINK_ID = 'pcie4x8'
const CARDS = ['RX7900XTX', 'RX7900XTX']

const SCENARIOS = [
  { id: 'qwen3.8_27b_ud_q4_k_xl_tensor', model: '27', quant: 0, weights_gb: 17.545,
    splitMode: 'tensor', singleCardControl: 36.05,
    note: 'Qwen3.8 27B UD-Q4_K_XL, -sm tensor (default even split)' },
  { id: 'qwen3.8_27b_q8_0_tensor', model: '27', quant: 2, weights_gb: 29.034,
    splitMode: 'tensor', singleCardControl: null,
    note: 'Qwen3.8 27B Q8_0, -sm tensor (default even split); no single-card control (29.034 GB does not fit one 24 GiB card)' },
  { id: 'qwen2.5_7b_q8_0_tensor', model: '7', quant: 2, weights_gb: 8.096,
    splitMode: 'tensor', singleCardControl: 95.90,
    note: 'Qwen2.5 7B Q8_0, -sm tensor (default even split)' },
  { id: 'qwen3.8_27b_ud_q4_k_xl_layer', model: '27', quant: 0, weights_gb: 17.545,
    splitMode: 'layer', singleCardControl: 36.05,
    note: 'Qwen3.8 27B UD-Q4_K_XL, -sm layer (default split)' },
  { id: 'qwen3.8_27b_q8_0_layer', model: '27', quant: 2, weights_gb: 29.034,
    splitMode: 'layer', singleCardControl: null,
    note: 'Qwen3.8 27B Q8_0, -sm layer (default split); no single-card control (29.034 GB does not fit one 24 GiB card)' }
]

const QUANT_NAMES = ['Q4', 'Q5', 'Q8']

// Tensor.js's own per-card timing formula with one card's full share: max(memory, compute)
// per layer times layers, plus the calibrated fixed overhead. Used only where no measured
// single-card control exists (Q8 29.034 GB does not fit one card).
function derivedOneCard(model) {
  const layerMemMs = (model.layerWeightGB + model.layerKvGB) * 1000 / model.effBw[0]
  const layerComputeMs = model.layerFlops / model.tflops[0]
  const timeMs = model.layers * Math.max(layerMemMs, layerComputeMs) + model.overheads[0]
  return { timeMs: +timeMs.toFixed(6), rate: +(1000 / timeMs).toFixed(4) }
}

function buildScenario(spec, index) {
  // The recorded blind prediction used the ideal-TP path (full per-card bandwidth per shard).
  const options = { ...tp.defaults, model: spec.model, quant: spec.quant, context: CONTEXT, shardEfficiency: 1 }
  const model = tp.createModel(options, CARDS, LINK_ID)
  const link = tp.getLinkPreset(LINK_ID)
  const ref = derivedOneCard(model)
  let result, modeLabel, unevenRate = null
  if (spec.splitMode === 'tensor') {
    const even = tp.evenAssignment(model)
    if (!even.fit) throw Error(`${spec.id}: even TP does not fit (${even.reason})`)
    modeLabel = 'ideal even TP (tensor.js evaluateTp with evenAssignment, 2 ring all-reduces per layer)'
    result = tp.evaluateTp(model, even.assignment, link, { strategy: 'even' })
    const uneven = tp.unevenAssignment(model)
    if (uneven.fit) {
      unevenRate = tp.evaluateTp(model, uneven.assignment, link, { strategy: 'uneven' }).rate
    }
  } else {
    modeLabel = 'planner adaptive layer split (tensor.js evaluateLayerSplit / planner.js evaluate adaptive)'
    result = tp.evaluateLayerSplit(model)
  }
  if (!result || !result.fit || !Number.isFinite(result.rate)) {
    throw Error(`${spec.id}: prediction failed (${result && result.reason})`)
  }
  const predicted = result.rate
  const ratioControl = spec.singleCardControl
    ? +(predicted / spec.singleCardControl).toFixed(4) : null
  const ratioDerived = +(predicted / ref.rate).toFixed(4)
  const ratioVsOneCard = ratioControl !== null ? ratioControl : ratioDerived
  const basis = spec.singleCardControl
    ? 'measured single-card control tg512 from benchmarks/llamacpp_issue_solo_rows.csv (training row)'
    : 'derived tensor.js one-card reference (no measured single-card control; model does not fit one card)'
  return {
    scenario: index + 1,
    id: spec.id,
    note: spec.note,
    model_key: spec.model,
    model_name: model.cfg.name,
    quant: spec.quant,
    quant_name: QUANT_NAMES[spec.quant] ?? String(spec.quant),
    weights_gb_input: spec.weights_gb,
    weights_gb_planner: +model.weightsTotal.toFixed(4),
    kv_cache_gb_planner: +model.cacheTotal.toFixed(6),
    layers: model.layers,
    hidden: model.w.hidden,
    split_mode: spec.splitMode,
    tensor_js_mode: modeLabel,
    link_preset: link.id,
    context_tokens: CONTEXT,
    predicted_tg512: predicted,
    predicted_time_ms_per_token: result.timeMs,
    single_card_control_tps: spec.singleCardControl,
    ratio_vs_single_card_control: ratioControl,
    derived_one_card_tps: ref.rate,
    derived_one_card_time_ms_per_token: ref.timeMs,
    ratio_vs_derived_one_card: ratioDerived,
    ratio_vs_one_card: ratioVsOneCard,
    ratio_vs_one_card_basis: basis,
    tensor_js_uneven_tp_rate: unevenRate,
    tensor_js_result: result,
    assumptions: [
      '2 x RX 7900 XTX (profile RX7900XTX: 24 GiB, 960 GB/s nominal, calibrated efficiency cal_r = 0.7337647278 and fixed overhead 0.1322384 ms from GPU Lab.html calibration)',
      'single-vendor AMD HIP/ROCm; tensor.js runtimeSupport returns null (hypothetical same-vendor runtime; RCCL direct P2P assumed to use the PCIe4 x8 link)',
      `link preset ${link.id}: ${link.bandwidth_GBps} GB/s, ${link.latency_us} us (assumption: ${link.assumption})`,
      'batch 1, context 256 tokens (average decode length of -n 512 -d 0; same convention as calibrate.py issue #28863 rows)',
      'model weights/KV data added to TP_MODELS; Qwen2.5 7B uses the planner 7B checkpoint definition (planner Q8 weight 8.1 GB vs input 8.096 GB)',
      spec.splitMode === 'tensor'
        ? 'ideal even TP: whole KV heads and 64-column MLP units split evenly across the two identical cards; 2 ring all-reduces per layer; communication not overlapped'
        : 'layer split: planner adaptive evaluate(cards, adaptive) on two identical cards; link cost is planner activation transfer',
      spec.singleCardControl === null
        ? 'no measured single-card control for Q8 29.034 GB; derived one-card reference uses tensor.js per-card max(memory, compute) frequency with full weights + KV and ignores card capacity'
        : 'ratio uses the measured single-card tg512 control from the issue solo rows (training/calibration row), not a simulated one-card number'
    ]
  }
}

function buildPrediction() {
  const link = tp.getLinkPreset(LINK_ID)
  const scenarios = SCENARIOS.map(buildScenario)
  return {
    experiment: 'blind tensor-parallel prediction for llama.cpp issue #28863',
    recorded: '2026-12-19',
    blind: true,
    measured: false,
    note: 'Recorded before seeing the two-card -sm tensor / -sm layer measurements. Only the single-card controls in benchmarks/llamacpp_issue_solo_rows.csv and the calibrated planner inputs were used; no link constant or model constant was tuned to the target.',
    build: 'llama.cpp f9f09f02c, ROCm/HIP backend, RCCL with direct P2P, 2 x RX 7900 XTX 24 GB',
    flags: '-p 2048 -n 512 -d 0 -b 4096 -ub 512 -fa 1 -r 5, batch 1 decode, default even split (no -ts)',
    context_tokens: CONTEXT,
    link_preset: link,
    tensor_js_modes: {
      tensor: 'ideal even TP: evaluateTp(evenAssignment), 2 ring all-reduces per layer, message = hidden * 2 bytes fp16',
      layer: 'planner adaptive layer split: evaluateLayerSplit -> planner.js evaluate(cards, adaptive)',
      llama_cpp_style_estimate: null,
      llama_cpp_style_note: 'tensor.js has no separate llama.cpp-style -sm tensor mode. The only similar quantitative note is TENSOR.md ~8 host-staged syncs/layer heuristic for -sm row on 2 x T4 (~1.25x); it is prose, not a tensor.js mode, and was not used or tuned here.'
    },
    assumptions: [
      'All link presets are assumptions, not measurements; pcie4x8 added as 12 GB/s, 8 us (from PCIe gen4 x8 ~15.75 GB/s signalling).',
      'Qwen3.8 27B model data added as TP_MODELS: 64 layers, hidden 5120, 4 KV heads, 27.78B params, kvMb 0.065536 from the public config in benchmarks/configs/Qwen__Qwen3.8-27B.json (24 query heads, head dim 256, intermediate 17408), GGUF weights 17.545 GB Q4 and 29.034 GB Q8.',
      'Qwen2.5 7B uses the existing planner model 7 (28 layers, hidden 3584, 4 KV heads, MODEL_CONFIGS 28 query heads / head dim 128 / intermediate 18944, planner Q8 weights 8.1 GB vs the reported 8.096 GB).',
      'Per-layer timing, all-reduce ring formula, memory capacity/reserve and granularity are tensor.js defaults unchanged; no constants tuned.',
      'Derived one-card references for the Q8 scenarios use the same tensor.js per-card formula with full weights and ignore memory capacity.',
      'Prefill is not predicted.'
    ],
    scenarios
  }
}

// Score a retention mode on the five #28863 scenarios (does not touch prediction_28863.json).
// retentionMode 'ideal' uses shardEfficiency: 1; 'anchored'/'overhead'/'bandwidth' use tensor.js defaults.
function buildRetentionScenario(spec, index, retentionMode) {
  const options = retentionMode === 'ideal'
    ? { ...tp.defaults, model: spec.model, quant: spec.quant, context: CONTEXT, shardEfficiency: 1 }
    : { ...tp.defaults, model: spec.model, quant: spec.quant, context: CONTEXT, retentionMode }
  const model = tp.createModel(options, CARDS, LINK_ID)
  const link = tp.getLinkPreset(LINK_ID)
  let result
  if (spec.splitMode === 'tensor') {
    const even = tp.evenAssignment(model)
    if (!even.fit) throw Error(`${spec.id}: even TP does not fit (${even.reason})`)
    result = tp.evaluateTp(model, even.assignment, link, { strategy: 'even' })
  } else {
    result = tp.evaluateLayerSplit(model)
  }
  return { scenario: index + 1, id: spec.id, split_mode: spec.splitMode,
    predicted_tg512: result.rate, result }
}

function readMeasured28863() {
  const file = path.join(__dirname, 'benchmarks', 'tp_validation', 'measured_28863.csv')
  const lines = fs.readFileSync(file, 'utf8').trim().split(/\r?\n/).slice(1)
  return lines.map(line => {
    const f = line.split(',')
    return { split: f[5], tg512: +f[6] }
  })
}

function scoreRetention(mode) {
  if (mode !== 'ideal' && !tp.RETENTION_MODES.includes(mode)) {
    throw Error('retention mode must be one of: ideal, ' + tp.RETENTION_MODES.join(', '))
  }
  const measured = readMeasured28863()
  const scenarios = SCENARIOS.map((spec, i) => buildRetentionScenario(spec, i, mode))
  console.log('scenario | split | mode | predicted tg512 | measured tg512 | signed error %')
  let heldOutAbs = 0
  for (const s of scenarios) {
    const meas = measured[s.scenario - 1]
    if (!meas || meas.split !== s.split_mode) throw Error(`measured row mismatch for ${s.id}`)
    const errPct = (s.predicted_tg512 - meas.tg512) / meas.tg512 * 100
    if (s.scenario === 2 || s.scenario === 3) heldOutAbs += Math.abs(errPct)
    console.log(`${s.scenario}. ${s.id} | ${s.split_mode} | ${mode} | ${s.predicted_tg512.toFixed(2)} | ${meas.tg512.toFixed(2)} | ${errPct >= 0 ? '+' : ''}${errPct.toFixed(2)}%`)
  }
  console.log(`held-out scenarios 2-3 mean absolute signed error: ${(heldOutAbs / 2).toFixed(2)}%`)
}

function main() {
  const args = process.argv.slice(2)
  const rIdx = args.indexOf('--retention')
  if (rIdx >= 0) {
    if (!args[rIdx + 1]) throw Error('--retention needs a mode (ideal, anchored, bandwidth, overhead)')
    scoreRetention(args[rIdx + 1])
    return
  }
  const prediction = buildPrediction()
  const out = path.join(__dirname, 'benchmarks', 'tp_validation', 'prediction_28863.json')
  fs.mkdirSync(path.dirname(out), { recursive: true })
  fs.writeFileSync(out, JSON.stringify(prediction, null, 2) + '\n')
  console.log('scenario | mode | predicted tg512 | ratio vs one card | basis')
  for (const s of prediction.scenarios) {
    const basis = s.single_card_control_tps !== null ? `measured control ${s.single_card_control_tps}` : `derived one-card ${s.derived_one_card_tps}`
    console.log(`${s.scenario}. ${s.id} | ${s.split_mode} | ${s.predicted_tg512.toFixed(2)} | ${s.ratio_vs_one_card.toFixed(3)}x | ${basis}`)
  }
  console.log(`wrote ${out}`)
}

if (require.main === module) main()
module.exports = { SCENARIOS, buildPrediction, derivedOneCard, CONTEXT, LINK_ID,
  buildRetentionScenario, scoreRetention }
