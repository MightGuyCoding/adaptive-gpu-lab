'use strict'
// Independent paired check of DeepSeek's benchmark from the token ledger.
// Keep both rigs and all five workload families together within each seed.
const fs = require('node:fs')
const assert = require('node:assert/strict')
const { POLICY_NAMES, PATTERNS, CONFIGS, SEEDS } = require('./run_fine')
const results = require('./fine_results.json')
assert.ok(results.checks.ok && results.verification.ok)
const [header, ...lines] = fs.readFileSync('fine_traces.csv', 'utf8').trim().split(/\r?\n/)
assert.deepEqual(header.split(','), ['pattern', 'seed', 'rig', ...POLICY_NAMES])
const groups = new Map(SEEDS.map(seed => [seed, new Float64Array(POLICY_NAMES.length)]))
const expected = new Set(SEEDS.flatMap(seed => PATTERNS.flatMap(p =>
  CONFIGS.map(([rig]) => [p, seed, rig].join(',')))))
for (const line of lines) {
  const [pattern, seed, rig, ...tokens] = line.split(',')
  assert.ok(expected.delete([pattern, seed, rig].join(',')), 'Unexpected or repeated row')
  assert.equal(tokens.length, POLICY_NAMES.length)
  tokens.forEach((value, i) => {
    assert.ok(value !== '' && Number.isFinite(+value) && +value >= 0)
    groups.get(+seed)[i] += +value
  })
}
assert.equal(expected.size, 0)
const pairs = [...groups.values()]
const sum = fn => pairs.reduce((s, row) => s + fn(row), 0)
const ref = POLICY_NAMES.indexOf('hybrid')
const denominator = sum(row => row[ref])
for (const [i, name] of POLICY_NAMES.entries()) {
  const total = sum(row => row[i])
  const measured = results.aggregates.overall[name]
  assert.ok(Math.abs(measured.tokens.total - total) < 0.003, name)
  assert.equal(measured.layers.movedTotal, measured.layers.churnChangedTotal, name)
  if (!/^fine_(cap|adaptive)/.test(name)) continue
  const ratio = total / denominator
  const n = pairs.length
  // Delta-method ratio SE. Approximate simultaneous 95% bounds for six
  // two-sided comparisons (Bonferroni, t critical rounded up for 399 df).
  const se = Math.sqrt(n / (n - 1) * sum(row => (row[i] - ratio * row[ref]) ** 2)) / denominator
  const gain = 100 * (ratio - 1), margin = 100 * 2.66 * se
  console.log(name, gain.toFixed(4), (gain - margin).toFixed(4), (gain + margin).toFixed(4))
}
