'use strict'
// MoE decode validation: blind prediction (--predict) and scoring (--score) against
// benchmarks/local_llm_advisor_{single,multigpu}.csv.
// The planner is loaded from the bundled GPU Lab.html (calibrated profiles only; no fitting here).
const fs = require('node:fs')
const path = require('node:path')

const root = __dirname
const GIB = 1.073741824
const CPU_BW = 35  // ASSUMPTION: system RAM bandwidth for expert weights moved by --n-cpu-moe (GB/s)
const CPU_BW_ALT = 50

function loadPlanner() {
  const html = fs.readFileSync(path.join(root, 'GPU Lab.html'), 'utf8')
  const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1])
  const planner = new Function(scripts[0] + scripts[2] + ';return {workstation,defaults,models,workload}')()
  const { profiles } = JSON.parse(scripts[1].match(/const data=(.*), \$=/)[1])
  const prices = Object.fromEntries(Object.entries(profiles).map(([k, d]) => [k, d.usd]))
  return { ...planner, profiles, prices }
}

const MOE_MODELS = ['Qwen3-Coder 30B-A3B', 'Qwen3.6 35B-A3B', 'Gemma 4 26B-A4B', 'gpt-oss 20B']
const SOURCES = ['benchmarks/local_llm_advisor_single.csv', 'benchmarks/local_llm_advisor_multigpu.csv']
// HW_MAP entries copied from calibrate.py; unmapped/NULL ids are skipped, 2x-rtx-3090 is a layer split.
const HW_MAP = {
  'rtx-3060-12': ['3060'], 'rtx-3090': ['3090'], 'rtx-4060': ['4060'], 'rtx-4060ti-16': ['4060Ti'],
  'rtx-4070': ['4070'], 'rtx-4090': ['4090'], 'rtx-5060ti-16': ['5060Ti'], 'rtx-5070': ['5070'],
  'rtx-5070ti': ['5070Ti'], 'rtx-5080': ['5080'], 'rtx-5090': ['5090'],
  'rtx-pro-6000': null, 'rtx-3060': null, '2x-rtx-3090': ['3090', '3090']
}

function parseCSV(text) {
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1)
  const rows = []
  let row = [], field = '', inQuotes = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (inQuotes) {
      if (c === '"') {
        if (text[i + 1] === '"') { field += '"'; i++ } else inQuotes = false
      } else field += c
    } else if (c === '"') inQuotes = true
    else if (c === ',') { row.push(field); field = '' }
    else if (c === '\n') {
      row.push(field)
      if (row.length > 1 || row[0] !== '') rows.push(row)
      row = []; field = ''
    } else if (c === '\r') { /* skip CRLF */ }
    else field += c
  }
  if (field.length || row.length) {
    row.push(field)
    if (row.length > 1 || row[0] !== '') rows.push(row)
  }
  return rows
}

function loadMoeMeta() {
  const json = JSON.parse(fs.readFileSync(path.join(root, 'benchmarks', 'moe_models.json'), 'utf8'))
  const byModel = {}
  for (const [repo, entry] of Object.entries(json)) {
    if (repo === '_note') continue
    byModel[entry.model] = { ...entry, repo }
  }
  return byModel
}

function parseN(notes) {
  const m = /--n-cpu-moe\s+(\d+)/.exec(String(notes || ''))
  return m ? Number(m[1]) : 0
}

// --predict must not read tg_tps or pp_tps: select only identity/input columns by name.
function collectInputRows() {
  const out = []
  const wanted = ['hw_id', 'model', 'quant', 'params_b', 'size_gib', 'depth', 'ngl', 'notes']
  for (const file of SOURCES) {
    const text = fs.readFileSync(path.join(root, file), 'utf8')
    const matrix = parseCSV(text)
    const header = matrix[0]
    const col = Object.fromEntries(wanted.map(name => [name, header.indexOf(name)]))
    for (const name of wanted) if (col[name] < 0) throw Error(`${file}: missing column ${name}`)
    for (let r = 1; r < matrix.length; r++) {
      const cells = matrix[r]
      const row = {}
      for (const name of wanted) row[name] = cells[col[name]]
      if (!MOE_MODELS.includes(row.model)) continue
      if (String(row.depth) !== '0' || String(row.ngl) !== '99') continue
      const cards = HW_MAP[row.hw_id]
      if (!cards) continue
      const sizeGiB = Number(row.size_gib)
      if (!Number.isFinite(sizeGiB) || sizeGiB <= 0) continue
      out.push({
        source: file, row_index: r - 1,
        hw_id: row.hw_id, model: row.model, quant: row.quant,
        N: parseN(row.notes), depth: Number(row.depth), cards: cards.join('+'),
        cardsList: cards, size_gib: sizeGiB, params_b: Number(row.params_b)
      })
    }
  }
  return out
}

function predictRow(planner, meta, row, cpuBW) {
  const key = '__moe_row__'
  const base = planner.models[meta.planner_key]
  if (!base) throw Error('planner model missing for ' + meta.model + ': ' + meta.planner_key)
  const weights = row.size_gib * GIB
  planner.models[key] = { ...base, gb: [weights, weights, weights] }
  const o = {
    ...planner.defaults, model: key, quant: 0, context: 128 + row.depth,
    batch: 1, cpuMoe: row.N, cpuBW
  }
  const lab = planner.workstation(o, planner.profiles, planner.prices)
  const result = lab.evaluate(row.cardsList, 'adaptive')
  delete planner.models[key]
  return result ? result.rate : null
}

function median(values) {
  const xs = [...values].sort((a, b) => a - b)
  if (!xs.length) return null
  const mid = Math.floor(xs.length / 2)
  return xs.length % 2 ? xs[mid] : (xs[mid - 1] + xs[mid]) / 2
}

function writeCSV(file, columns, rows) {
  const esc = v => {
    const s = v === null || v === undefined ? '' : String(v)
    return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s
  }
  const lines = [columns.join(',')]
  for (const row of rows) lines.push(columns.map(c => esc(row[c])).join(','))
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, lines.join('\n') + '\n', 'utf8')
}

function predict() {
  const planner = loadPlanner()
  const meta = loadMoeMeta()
  const rows = collectInputRows()
  const counts = {}
  const out = []
  for (const row of rows) {
    const m = meta[row.model]
    if (!m) throw Error('no config entry for model ' + row.model)
    const pred35 = predictRow(planner, m, row, CPU_BW)
    const pred50 = predictRow(planner, m, row, CPU_BW_ALT)
    if (pred35 === null) throw Error(`planner did not fit row ${row.source}:${row.row_index} ${row.hw_id} ${row.model} N=${row.N}`)
    counts[row.model] = (counts[row.model] || 0) + 1
    out.push({
      source: row.source, row_index: row.row_index,
      hw_id: row.hw_id, model: row.model, quant: row.quant,
      N: row.N, depth: row.depth, cards: row.cards,
      size_gib: row.size_gib, params_b: row.params_b,
      pred_tps: pred35.toFixed(6), pred_tps_cpu50: pred50.toFixed(6)
    })
  }
  const columns = ['source', 'row_index', 'hw_id', 'model', 'quant', 'N', 'depth', 'cards',
    'size_gib', 'params_b', 'pred_tps', 'pred_tps_cpu50']
  const outFile = path.join(root, 'benchmarks', 'moe_validation', 'predicted_moe.csv')
  writeCSV(outFile, columns, out)
  console.log(`Predicted ${out.length} MoE rows -> ${path.relative(root, outFile)}`)
  console.log('Rows by model:', JSON.stringify(counts))
  console.log(`Assumptions: weights = size_gib * ${GIB} GB; context = 128 + depth; batch 1; ` +
    `cpuBW = ${CPU_BW} GB/s (primary, ASSUMPTION) and ${CPU_BW_ALT} GB/s (sensitivity column); ` +
    `activeFrac/expertFrac from benchmarks/moe_models.json; no parameter fitted on these rows.`)
  console.log('gpt-oss 20B: local CSVs have rows with size_gib, so they are included.')
}

function loadPredicted() {
  const file = path.join(root, 'benchmarks', 'moe_validation', 'predicted_moe.csv')
  const matrix = parseCSV(fs.readFileSync(file, 'utf8'))
  const header = matrix[0]
  return matrix.slice(1).map(cells => {
    const row = {}
    header.forEach((name, i) => { row[name] = cells[i] })
    return row
  })
}

// Only --score reads measured tg_tps. Identity is joined by source file + data row index.
function loadMeasured() {
  const measured = {}
  for (const file of SOURCES) {
    const text = fs.readFileSync(path.join(root, file), 'utf8')
    const matrix = parseCSV(text)
    const header = matrix[0]
    const cols = {
      hw_id: header.indexOf('hw_id'), model: header.indexOf('model'), quant: header.indexOf('quant'),
      params_b: header.indexOf('params_b'), size_gib: header.indexOf('size_gib'),
      depth: header.indexOf('depth'), ngl: header.indexOf('ngl'), notes: header.indexOf('notes'),
      tg_tps: header.indexOf('tg_tps')
    }
    for (const [name, i] of Object.entries(cols)) if (i < 0) throw Error(`${file}: missing column ${name}`)
    for (let r = 1; r < matrix.length; r++) {
      const cells = matrix[r]
      const row = {}
      for (const [name, i] of Object.entries(cols)) row[name] = cells[i]
      if (!MOE_MODELS.includes(row.model)) continue
      if (String(row.depth) !== '0' || String(row.ngl) !== '99') continue
      if (!HW_MAP[row.hw_id]) continue
      const sizeGiB = Number(row.size_gib)
      if (!Number.isFinite(sizeGiB) || sizeGiB <= 0) continue
      measured[`${file}:${r - 1}`] = Number(row.tg_tps)
    }
  }
  return measured
}

function summarize(scored, filter, field) {
  const errs = scored.filter(filter).map(r => r[field]).filter(Number.isFinite)
  if (!errs.length) return { n: 0, mdape: null, bias: null }
  return {
    n: errs.length,
    mdape: median(errs.map(Math.abs)),
    bias: median(errs)
  }
}

function score() {
  const predicted = loadPredicted()
  const measured = loadMeasured()
  const scored = predicted.map(row => {
    const key = `${row.source}:${row.row_index}`
    if (!Object.hasOwn(measured, key)) throw Error('no measured row for ' + key)
    const meas = measured[key]
    if (!Number.isFinite(meas) || meas <= 0) throw Error('bad measured tg_tps for ' + key)
    const pred = Number(row.pred_tps)
    const pred50 = Number(row.pred_tps_cpu50)
    const N = Number(row.N)
    return {
      source: row.source, row_index: row.row_index,
      hw_id: row.hw_id, model: row.model, quant: row.quant,
      N, depth: row.depth, cards: row.cards,
      size_gib: row.size_gib, params_b: row.params_b,
      pred_tps: pred, pred_tps_cpu50: pred50,
      measured_tg_tps: meas,
      signed_error_pct: (pred - meas) / meas * 100,
      signed_error_cpu50_pct: (pred50 - meas) / meas * 100
    }
  })
  const outFile = path.join(root, 'benchmarks', 'moe_validation', 'scored_moe.csv')
  const columns = ['source', 'row_index', 'hw_id', 'model', 'quant', 'N', 'depth', 'cards',
    'size_gib', 'params_b', 'pred_tps', 'pred_tps_cpu50', 'measured_tg_tps',
    'signed_error_pct', 'signed_error_cpu50_pct']
  writeCSV(outFile, columns, scored.map(r => ({
    ...r,
    signed_error_pct: r.signed_error_pct.toFixed(4),
    signed_error_cpu50_pct: r.signed_error_cpu50_pct.toFixed(4)
  })))
  const groups = [
    ['full-GPU rows (N=0)', r => Number(r.N) === 0],
    ['CPU-expert rows (N>0)', r => Number(r.N) > 0],
    ['2 x 3090 rows (layer split)', r => r.hw_id === '2x-rtx-3090']
  ]
  const fmt = x => x === null ? '   n/a' : x.toFixed(1).padStart(6)
  console.log(`Scored ${scored.length} rows -> ${path.relative(root, outFile)}`)
  console.log('Signed error % = (pred - meas) / meas * 100')
  console.log('group                            n  MdAPE35%  MdAPE50%  bias35%  bias50%')
  for (const [name, filter] of groups) {
    const a = summarize(scored, filter, 'signed_error_pct')
    const b = summarize(scored, filter, 'signed_error_cpu50_pct')
    console.log(name.padEnd(30) + String(a.n).padStart(3) + '   ' + fmt(a.mdape) +
      '    ' + fmt(b.mdape) + '  ' + fmt(a.bias) + '  ' + fmt(b.bias))
  }
  return scored
}

const args = new Set(process.argv.slice(2))
if (args.has('--predict')) predict()
else if (args.has('--score')) score()
else {
  console.error('Usage: node run_moe.js --predict | --score')
  process.exitCode = 1
}
