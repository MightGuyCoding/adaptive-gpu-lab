'use strict'
// Run: node run_tp_community.js
// Blind prediction for a community 2 x RTX 2080 Ti 22 GB (modded) tensor-split decode
// result (Turing, CUDA, plain PCIe). Uses tensor.js as-is with the existing calibrated
// 2080Ti profile copied and changed only in vram_gb (11 -> 22). Writes
// benchmarks/tp_validation/prediction_2080ti.json. No two-card measurement is read or imported.
const fs = require('node:fs')
const path = require('node:path')
const tp = require('./tensor.js')

const CONTEXT = 256 // average decode context, same convention as run_tp_validation.js for #28863
const MODEL = '27' // Qwen3.8 27B
const QUANT = 0 // planner Q4 slot (17.545 GB; the #28863 anchor quant was UD-Q4_K_XL)
const CARD = '2080Ti'
const VRAM_GB = 22 // modded RTX 2080 Ti 22 GB
const CARDS = [CARD, CARD]
const LINKS = ['pcie3x16', 'pcie4x16']
const MODES = ['ideal', 'anchored', 'overhead']

const baseProfile = tp.profiles[CARD]
if (!baseProfile) throw Error('missing profile: ' + CARD)
// Copy the profile object, change only vram_gb.
const modded2080Ti = { ...baseProfile, vram_gb: VRAM_GB }
const overrides = { profiles: { ...tp.profiles, [CARD]: modded2080Ti } }

function buildModel(linkId, mode) {
  const options = { ...tp.defaults, model: MODEL, quant: QUANT, context: CONTEXT }
  if (mode === 'ideal') {
    options.shardEfficiency = 1
  } else {
    options.retentionMode = mode
  }
  return tp.createModel(options, CARDS, linkId, overrides)
}

function predictTp(linkId, mode) {
  const model = buildModel(linkId, mode)
  const even = tp.evenAssignment(model)
  if (!even.fit) throw Error(`${linkId}/${mode}: even TP does not fit (${even.reason})`)
  const result = tp.evaluateTp(model, even.assignment, tp.getLinkPreset(linkId), { strategy: 'even' })
  if (!result || !result.fit || !Number.isFinite(result.rate)) {
    throw Error(`${linkId}/${mode}: prediction failed`)
  }
  return { model, result }
}

function main() {
  const link = tp.getLinkPreset(LINKS[0])
  const baseModel = buildModel(LINKS[0], 'overhead')
  const soloRate = tp.soloRate(baseModel, 0)
  const layerModel = tp.createModel(
    { ...tp.defaults, model: MODEL, quant: QUANT, context: CONTEXT },
    CARDS, LINKS[0], overrides)
  const layerSplit = tp.evaluateLayerSplit(layerModel)

  const predictions = {}
  for (const linkId of LINKS) {
    predictions[linkId] = {}
    for (const mode of MODES) {
      const { model, result } = predictTp(linkId, mode)
      predictions[linkId][mode] = {
        predicted_tg: result.rate,
        predicted_time_ms_per_token: result.timeMs,
        rate_capped_by: result.rateCappedBy,
        link_limited_rate: result.linkLimitedRate,
        anchored_rate: result.anchoredRate,
        all_reduce_per_layer_ms: result.allReducePerLayerMs,
        overhead_ms: result.overheadMs,
        base_layer_time_ms: result.baseLayerTimeMs,
        solo_rates: result.soloRates,
        assignment: result.assignment,
        granularity: result.granularity,
        tensor_js_result: result,
        _model: model
      }
    }
  }
  for (const linkId of LINKS) {
    for (const mode of MODES) delete predictions[linkId][mode]._model
  }

  const out = {
    experiment: 'blind tensor-parallel prediction for a community 2 x modded RTX 2080 Ti 22 GB result',
    recorded: '2026-12-19',
    blind: true,
    measured: false,
    note: 'Recorded before the measured two-card decode rate was written into the repository. Only tensor.js calibrated planner inputs and assumed link presets were used; no constant was tuned.',
    setup: {
      cards: CARDS,
      vram_gb_per_card: VRAM_GB,
      profile: modded2080Ti,
      profile_note: 'Copy of the calibrated 2080Ti profile with only vram_gb changed from 11 to 22; cal_r, cal_overhead_ms, cal_tflops and all other fields unchanged. The 2080Ti profile rests on one calibration row (cal_rows = 1).',
      model_key: MODEL,
      model_name: baseModel.cfg.name,
      quant: QUANT,
      quant_note: 'Planner quant index 0 (Q4), planner weights 17.545 GB. The #28863 anchor row was UD-Q4_K_XL; the measured community model is plain Q4_K, which is smaller than UD-Q4_K_XL, so this prediction uses the planner Q4 size unchanged.',
      weights_gb_planner: +baseModel.weightsTotal.toFixed(4),
      kv_cache_gb_planner: +baseModel.cacheTotal.toFixed(6),
      layers: baseModel.layers,
      hidden: baseModel.w.hidden,
      context_tokens: CONTEXT,
      backend: 'CUDA (llama.cpp, plain PCIe, NCCL not used: host-pinned internal all-reduce)',
      link_presets: LINKS,
      retention_modes: MODES
    },
    solo_rate_2080ti_tg: +soloRate.toFixed(4),
    solo_rate_note: 'tensor.js soloRate(model, 0): one 2080Ti 22GB with the full model, max(memory, compute) per layer plus calibrated overhead.',
    layer_split: {
      rate: layerSplit.rate,
      time_ms: layerSplit.timeMs,
      layers: layerSplit.layers,
      cpu_layers: layerSplit.cpuLayers,
      link_ms: layerSplit.linkMs,
      overhead_ms: layerSplit.overheadMs,
      note: layerSplit.note
    },
    predictions,
    assumptions: [
      '2 x RTX 2080 Ti modded to 22 GB each (Turing), profile 2080Ti copied with only vram_gb changed to 22; calibrated cal_r = 0.6839715777568831, cal_overhead_ms = 0 (one calibration row).',
      'Model Qwen3.8 27B, planner quant index 0 (Q4, 17.545 GB); #28863 anchor was UD-Q4_K_XL, the community row is plain Q4_K (smaller, not separately modelled).',
      `Link presets ${LINKS.join(' and ')} are assumptions (pcie3x16: ${tp.getLinkPreset('pcie3x16').bandwidth_GBps} GB/s, ${tp.getLinkPreset('pcie3x16').latency_us} us; pcie4x16: ${tp.getLinkPreset('pcie4x16').bandwidth_GBps} GB/s, ${tp.getLinkPreset('pcie4x16').latency_us} us); the community box did not state PCIe generation or lanes.`,
      'Decode context 256 tokens, same convention as run_tp_validation.js for #28863; batch 1; prefill not predicted.',
      'ideal = shardEfficiency 1 (per-card shard read at full solo calibrated bandwidth + 2 ring all-reduces per layer); anchored = retentionMode anchored; overhead = retentionMode overhead (current default). All constants unchanged from tensor.js.',
      'NCCL is not used in the measured setup (internal all-reduce through pinned host memory), unlike RCCL direct P2P in #28863; tensor.js only models a ring all-reduce over the chosen link preset.',
      'Modded 22 GB VRAM only affects memory fit/capacity, not calibrated bandwidth.'
    ]
  }
  const outPath = path.join(__dirname, 'benchmarks', 'tp_validation', 'prediction_2080ti.json')
  fs.mkdirSync(path.dirname(outPath), { recursive: true })
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n')
  console.log(`solo 2080Ti tg: ${out.solo_rate_2080ti_tg}`)
  console.log(`layer-split tg: ${layerSplit.rate}`)
  console.log('mode | link | predicted tg | capped by')
  for (const linkId of LINKS) {
    for (const mode of MODES) {
      const p = predictions[linkId][mode]
      console.log(`${mode} | ${linkId} | ${p.predicted_tg.toFixed(2)} | ${p.rate_capped_by}`)
    }
  }
  console.log(`wrote ${outPath}`)
}

if (require.main === module) main()
module.exports = { main, predictTp, overrides, LINKS, MODES, CONTEXT, MODEL, QUANT }
