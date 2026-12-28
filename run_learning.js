// Offline training + held-out evaluation for the learned GPU scheduler policy.
// Usage:
//   node run_learning.js                 train on 2000 episodes, freeze, evaluate
//   node run_learning.js --eval-only     reuse learned_weights.json
//   node run_learning.js --train-only    only fit and save weights
const fs = require('node:fs')
const path = require('node:path')
const L = require('./learning.js')
const { profiles } = require('./run_live.js')

const WEIGHTS_FILE = path.join(__dirname, 'learned_weights.json')
const RESULTS_FILE = path.join(__dirname, 'learning_results.json')
const TRAIN_SEED_COUNT = 200 // 5 patterns x 2 configs x 200 = 2000 episodes
const TEST_SEEDS = Array.from({ length: 240 }, (_, i) => i + 1001) // disjoint unseen seeds

function pct(x) { return (x >= 0 ? '+' : '') + x.toFixed(2) + '%' }
function fmt(x, d = 3) { return Number(x).toFixed(d) }

function printGroup(label, g) {
  const p = g.pressure
  console.log(
    label.padEnd(18),
    `n=${String(g.n).padStart(4)}`,
    `W/L/T=${g.wins}/${g.losses}/${g.ties}`,
    `live=${fmt(g.liveRate)} tok/s`,
    `learned=${fmt(g.learnedRate)} tok/s`,
    `gain=${pct(g.gainPct)}`,
    `moves live/learned=${fmt(g.liveMoves, 2)}/${fmt(g.learnedMoves, 2)}`,
    `pressure MAE learned/naive=${fmt(p.modelMAE, 4)}/${fmt(p.naiveMAE, 4)} layers (${pct(p.maeImprovementPct)})`
  )
}

function train() {
  const t0 = Date.now()
  const seeds = Array.from({ length: TRAIN_SEED_COUNT }, (_, i) => i + 1)
  const { model, stats } = L.trainModel({
    profilesObj: profiles,
    configs: ['default', 'mixed'],
    patterns: L.trainingPatterns(),
    seeds,
    seconds: 90
  })
  // Freeze: model weights are plain numbers from here on.
  const frozen = JSON.parse(JSON.stringify(model))
  const record = {
    ...frozen,
    training: {
      ...frozen.training,
      episodes: stats.episodes,
      pressureSamples: stats.pressureSamples,
      moveSamples: stats.moveSamples,
      records: stats.records,
      teacherMoves: stats.teacherMoves,
      seedFirst: stats.seedFirst,
      seedLast: stats.seedLast,
      configs: stats.configs,
      patterns: stats.patterns,
      episodesPerConfigPattern: TRAIN_SEED_COUNT
    }
  }
  fs.writeFileSync(WEIGHTS_FILE, JSON.stringify(record, null, 2) + '\n')
  const ms = Date.now() - t0
  console.log(`trained on ${stats.episodes} deterministic episodes (${stats.patterns.join(', ')} x default/mixed), ` +
    `${stats.pressureSamples} pressure samples, ${stats.moveSamples} move samples in ${ms} ms`)
  return record
}

function evaluate(model) {
  const t0 = Date.now()
  const results = L.evaluateModel(model, {
    configs: ['default', 'mixed'],
    patterns: L.testPatterns(),
    seeds: TEST_SEEDS,
    seconds: 90
  })
  const ms = Date.now() - t0
  console.log(`\nevaluated on ${results.overall.n} episodes (${TEST_SEEDS.length} unseen seeds x default/mixed x held-out/in-distribution patterns) in ${ms} ms`)
  console.log('\nGroup              episodes    wins/loss/ties   live tok/s   learned tok/s   gain      moves L/learned    pressure forecast vs naive')
  printGroup('OVERALL', results.overall)
  console.log('-- by configuration --')
  for (const [k, g] of Object.entries(results.byConfig)) printGroup(k, g)
  console.log('-- by workload pattern --')
  for (const [k, g] of Object.entries(results.byPattern)) printGroup(k, g)
  console.log('-- largest losses (learned - live tokens) --')
  for (const w of results.worstLosses.slice(0, 5)) {
    if (w.diff < 0) console.log(`  loss ${w.config}/${w.pattern} seed ${w.seed}: ${fmt(w.learnedRate)} vs live ${fmt(w.liveRate)} tok/s, moves ${w.learnedMoves}/${w.liveMoves}`)
  }
  const out = {
    meta: {
      description: 'Learned linear pressure forecaster + committed-move value scheduler, trained only on training traces and frozen before test.',
      train: {
        episodes: model.training.episodes, patterns: model.training.patterns,
        configs: model.training.configs, seeds: model.training.seeds,
        seedRange: [model.training.seedFirst, model.training.seedLast],
        pressureSamples: model.training.pressureSamples,
        moveSamples: model.training.moveSamples
      },
      test: {
        episodes: results.overall.n, distinctSeeds: TEST_SEEDS.length,
        seedRange: [TEST_SEEDS[0], TEST_SEEDS[TEST_SEEDS.length - 1]],
        patterns: L.testPatterns(), heldOutPatterns: L.heldOutPatterns(),
        configs: ['default', 'mixed']
      },
      pressureHorizonSeconds: L.PRESSURE_H,
      moveValueWindowSeconds: L.MOVE_W,
      weightsFile: path.basename(WEIGHTS_FILE),
      traditionalLiveBaseline: 'unchanged live policy in live_engine.js'
    },
    testSeeds: TEST_SEEDS,
    evaluationMs: ms,
    ...results
  }
  fs.writeFileSync(RESULTS_FILE, JSON.stringify(out, null, 2) + '\n')
  return out
}

function main() {
  const args = new Set(process.argv.slice(2))
  let model
  if (args.has('--eval-only')) {
    model = JSON.parse(fs.readFileSync(WEIGHTS_FILE, 'utf8'))
    console.log(`loaded frozen weights from ${path.basename(WEIGHTS_FILE)}`)
  } else {
    model = train()
    if (args.has('--train-only')) return
  }
  evaluate(model)
}

if (require.main === module) main()
module.exports = { train, evaluate, WEIGHTS_FILE, RESULTS_FILE, TEST_SEEDS, TRAIN_SEED_COUNT }
