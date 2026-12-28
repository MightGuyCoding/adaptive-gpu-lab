'use strict'
// Run: node --test test_moe.js
const fs = require('node:fs')
const path = require('node:path')
const test = require('node:test')
const assert = require('node:assert/strict')

const root = __dirname
const html = fs.readFileSync(path.join(root, 'GPU Lab.html'), 'utf8')
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1])
const planner = new Function(scripts[0] + scripts[2] + ';return {workstation,defaults,models,workload}')()
const { profiles } = JSON.parse(scripts[1].match(/const data=(.*), \$=/)[1])
const prices = Object.fromEntries(Object.entries(profiles).map(([k, d]) => [k, d.usd]))
const { defaults, workstation, models, workload } = planner

// Printed from the unchanged planner (HEAD before MoE support): model '14', quant 0, context 4096,
// defaults, ['3090'], adaptive -> 73.47001881449103 tok/s.
const DENSE_RATE_REFERENCE = 73.47001881449103

test('dense model rate is identical to the pre-MoE planner', () => {
  const o = { ...defaults, model: '14', quant: 0, context: 4096 }
  const r = workstation(o, profiles, prices).evaluate(['3090'], 'adaptive')
  assert.equal(r.rate, DENSE_RATE_REFERENCE)
})

test('Qwen3-Coder active parameters from config are ~3.3B', () => {
  const json = JSON.parse(fs.readFileSync(path.join(root, 'benchmarks', 'moe_models.json'), 'utf8'))
  const entry = Object.values(json).find(v => v && v.model === 'Qwen3-Coder 30B-A3B')
  assert.ok(entry, 'Qwen3-Coder entry missing from benchmarks/moe_models.json')
  const active = entry.total_params_b * entry.activeFrac
  assert.ok(active > 3.2 && active < 3.4, 'active params B = ' + active)
  const m = models['qwen3-coder-30b-a3b']
  assert.ok(m && m.moe)
  const active2 = m.params * m.moe.activeFrac
  assert.ok(active2 > 3.2 && active2 < 3.4, 'planner active params B = ' + active2)
})

test('cpuMoe N>0 lowers GPU memory and adds CPU expert time', () => {
  const base = { ...defaults, model: 'qwen3-coder-30b-a3b', quant: 0, context: 128 }
  const w0 = workload({ ...base, cpuMoe: 0 })
  const w8 = workload({ ...base, cpuMoe: 8 })
  assert.equal(w0.cpuMoeMs, 0)
  assert.ok(w8.total < w0.total, 'GPU memory should drop with --n-cpu-moe')
  assert.ok(w8.read < w0.read, 'GPU bytes read per token should drop with --n-cpu-moe')
  assert.ok(w8.cpuMoeMs > 0, 'CPU expert time should be positive')
  const lab0 = workstation({ ...base, cpuMoe: 0 }, profiles, prices)
  const lab8 = workstation({ ...base, cpuMoe: 8 }, profiles, prices)
  const r0 = lab0.evaluate(['3090'], 'adaptive')
  const r8 = lab8.evaluate(['3090'], 'adaptive')
  assert.ok(r0 && r8)
  assert.ok(r8.time > r0.time, 'serial CPU expert time should raise token time')
  assert.ok(Math.abs(r8.cpuMoeMs - w8.cpuMoeMs) < 1e-12)
})

test('tensor split rejects MoE models and rig prints the reason', () => {
  const tp = require('./tensor.js')
  assert.throws(
    () => tp.createModel({ model: 'qwen3-coder-30b-a3b', quant: 0, context: 4096 }, ['3090']),
    /tensor split for MoE models is not modelled/
  )
  const rig = require('./rig.js')
  const plan = rig.rigPlan({ cards: ['3060'], model: 'qwen3-coder-30b-a3b', quant: 0, context: 4096 })
  const text = rig.formatRig(plan)
  assert.match(text, /predicted .*planner MoE solo rate/)
  assert.doesNotMatch(text, /soloRate from tensor.js/)
  assert.match(text, /tensor split for MoE models is not modelled/)
  assert.match(text, /--n-cpu-moe \d+/)
})
