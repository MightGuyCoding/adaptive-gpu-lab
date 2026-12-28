'use strict'
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const { liveRig, profiles } = require('./run_live.js')
const learning = require('./learning.js')
const learnedWeights = require('./learned_weights.json')
const hybrid = require('./hybrid.js')

const GATE_PATH = path.join(__dirname, 'hybrid_gate.json')
const RESULTS_PATH = path.join(__dirname, 'hybrid_results.json')
const DEFAULT_SECONDS = 60
const DEFAULT_PATTERNS = ['migration', 'cascade', 'random', 'variable']
const DEFAULT_SEEDS = Array.from({ length: 500 }, (_, i) => i + 50001)

function traceHash(frames) {
  const h = crypto.createHash('sha256')
  for (const f of frames) h.update(f.map(x => `${x[0]},${x[1]}`).join(';') + '|')
  return h.digest('hex')
}

function emptyBucket() {
  return {
    n: 0, winsAgainstBoth: 0, liveTokens: 0, hybridTokens: 0, learnedTokens: 0,
    liveRate: 0, hybridRate: 0, learnedRate: 0,
    vsLive: { wins: 0, losses: 0, ties: 0, sumPairedPct: 0 },
    vsLearned: { wins: 0, losses: 0, ties: 0, sumPairedPct: 0 },
    moves: { live: 0, hybrid: 0, learned: 0 },
    gb: { live: 0, hybrid: 0, learned: 0 },
    gate: { ticks: 0, contested: 0, choseLive: 0, choseLearned: 0 }
  }
}

function classify(bucket, hTok, refTok) {
  const diff = hTok - refTok
  if (diff > 1e-9) bucket.wins++
  else if (diff < -1e-9) bucket.losses++
  else bucket.ties++
  bucket.sumPairedPct += refTok > 0 ? 100 * (hTok / refTok - 1) : 0
}

function addRecord(bucket, rec) {
  const { live, hybrid: hy, learned, gate } = rec
  bucket.n++
  if (hy.tokens - Math.max(live.tokens, learned.tokens) > 1e-9) bucket.winsAgainstBoth++
  bucket.liveTokens += live.tokens; bucket.hybridTokens += hy.tokens; bucket.learnedTokens += learned.tokens
  bucket.liveRate += live.rate; bucket.hybridRate += hy.rate; bucket.learnedRate += learned.rate
  classify(bucket.vsLive, hy.tokens, live.tokens)
  classify(bucket.vsLearned, hy.tokens, learned.tokens)
  bucket.moves.live += live.moves; bucket.moves.hybrid += hy.moves; bucket.moves.learned += learned.moves
  bucket.gb.live += live.gb; bucket.gb.hybrid += hy.gb; bucket.gb.learned += learned.gb
  bucket.gate.ticks += gate.ticks; bucket.gate.contested += gate.contested
  bucket.gate.choseLive += gate.choseLive; bucket.gate.choseLearned += gate.choseLearned
}

function finalizeBucket(b) {
  const n = b.n || 1
  return {
    n: b.n,
    winsAgainstBoth: b.winsAgainstBoth,
    liveRate: b.liveRate / n, hybridRate: b.hybridRate / n, learnedRate: b.learnedRate / n,
    gainVsLivePct: b.liveTokens > 0 ? 100 * (b.hybridTokens / b.liveTokens - 1) : 0,
    gainVsLearnedPct: b.learnedTokens > 0 ? 100 * (b.hybridTokens / b.learnedTokens - 1) : 0,
    vsLive: {
      wins: b.vsLive.wins, losses: b.vsLive.losses, ties: b.vsLive.ties,
      meanPairedGainPct: b.vsLive.sumPairedPct / n
    },
    vsLearned: {
      wins: b.vsLearned.wins, losses: b.vsLearned.losses, ties: b.vsLearned.ties,
      meanPairedGainPct: b.vsLearned.sumPairedPct / n
    },
    moves: { live: b.moves.live / n, hybrid: b.moves.hybrid / n, learned: b.moves.learned / n },
    gb: { live: b.gb.live / n, hybrid: b.gb.hybrid / n, learned: b.gb.learned / n },
    gate: {
      ticks: b.gate.ticks, contested: b.gate.contested,
      choseLive: b.gate.choseLive, choseLearned: b.gate.choseLearned,
      usedPct: b.gate.ticks ? 100 * b.gate.contested / b.gate.ticks : 0
    }
  }
}

function trainingTraceHashes(training, evalSeconds, nCardsByConfig) {
  const hashes = new Set()
  function addSet(patterns, seeds, rigs, seconds) {
    if (!patterns || !seeds || !seeds.length || !rigs) return
    const prefixSeconds = Math.min(seconds || 90, evalSeconds)
    for (const info of Object.values(rigs)) {
      const n = info.cards ? info.cards.length : 3
      for (const pattern of patterns)
        for (const seed of seeds) {
          const frames = learning.generateEpisode(pattern, seed, n, learning.trainingFrame, prefixSeconds)
          hashes.add(traceHash(frames))
        }
    }
  }
  if (training && training.patterns && training.seeds) {
    const rigs = training.rigs ||
      Object.fromEntries(Object.keys(nCardsByConfig).map(c => [c, { cards: new Array(nCardsByConfig[c]).fill('card') }]))
    addSet(training.patterns, training.seeds, rigs, training.seconds || 90)
  }
  const lw = learnedWeights.training
  if (lw && lw.patterns) {
    const first = lw.seedFirst ?? 1
    const last = lw.seedLast ?? (Array.isArray(lw.seeds) ? lw.seeds[lw.seeds.length - 1] : lw.seeds ?? 200)
    const seeds = Array.isArray(lw.seeds) ? lw.seeds : Array.from({ length: Math.max(0, last - first + 1) }, (_, i) => first + i)
    const lwConfigs = lw.configs || Object.keys(nCardsByConfig)
    const rigs = Object.fromEntries(lwConfigs.map(c => [c, { cards: new Array(nCardsByConfig[c] || 3).fill('card') }]))
    addSet(lw.patterns, seeds, rigs, lw.seconds || 90)
  }
  return hashes
}

function evaluateHybrid(gate, {
  seconds = DEFAULT_SECONDS,
  patterns = DEFAULT_PATTERNS,
  seeds = DEFAULT_SEEDS,
  configs = ['default', 'mixed']
} = {}) {
  const learnedDecide = learning.createPolicy(learnedWeights)
  const baseLearnedRig = {}
  const hybridRigs = {}
  const decisionMsByRig = {}
  for (const config of configs) {
    const settings = hybrid.RIG_SETTINGS[config]
    baseLearnedRig[config] = liveRig(profiles, {
      ...settings, learned: (ctx) => learnedDecide(ctx)
    })
    const holder = { current: null }
    const rig = liveRig(profiles, {
      ...settings, learned: (ctx, mem) => holder.current.decide(ctx, mem)
    })
    hybridRigs[config] = { rig, holder }
    decisionMsByRig[config] = rig.options.decisionMs
  }

  const nCardsByConfig = Object.fromEntries(configs.map(c => [c, hybridRigs[c].rig.options.cards.length]))
  const nSlots = nCardsByConfig[configs[0]]
  const trainingHashes = trainingTraceHashes(gate.training, seconds, nCardsByConfig)
  const evalHashes = new Set()
  let liveMismatch = 0
  const overall = emptyBucket(), byRig = {}, byPattern = {}, byRigPattern = {}
  const records = []

  for (const pattern of patterns) {
    byPattern[pattern] ||= emptyBucket()
    for (const seed of seeds) {
      const frames = learning.generateEpisode(pattern, seed, nSlots, learning.evalFrame, seconds)
      evalHashes.add(traceHash(frames))
      for (const config of configs) {
        const { rig, holder } = hybridRigs[config]
        const policy = hybrid.createHybrid({ gate, learned: learnedDecide })
        holder.current = policy
        const hSession = rig.session()
        const lSession = baseLearnedRig[config].session()
        for (let t = 0; t < seconds; t++) {
          const frame = frames[t]
          hSession.tick(frame)
          lSession.tick(frame)
        }
        const hs = hSession.summary(), ls = lSession.summary()
        if (Math.abs(hs.live.tokens - ls.live.tokens) > 1e-6) liveMismatch++
        const rec = {
          config, pattern, seed,
          live: hs.live, hybrid: hs.learned, learned: ls.learned,
          gate: { ...policy.stats }
        }
        byRig[config] ||= emptyBucket()
        byRigPattern[`${config}:${pattern}`] ||= emptyBucket()
        addRecord(overall, rec)
        addRecord(byRig[config], rec)
        addRecord(byPattern[pattern], rec)
        addRecord(byRigPattern[`${config}:${pattern}`], rec)
        records.push({
          rig: config, pattern, seed,
          vsLivePct: rec.live.tokens > 0 ? 100 * (rec.hybrid.tokens / rec.live.tokens - 1) : 0,
          vsLearnedPct: rec.learned.tokens > 0 ? 100 * (rec.hybrid.tokens / rec.learned.tokens - 1) : 0
        })
      }
    }
  }

  let overlapWithTraining = 0
  for (const h of evalHashes) if (trainingHashes.has(h)) overlapWithTraining++
  const expectedTraces = patterns.length * seeds.length
  const verification = {
    traceCount: expectedTraces,
    uniqueTraceHashes: evalHashes.size,
    overlapWithTraining,
    trainingHashesCompared: trainingHashes.size,
    overlapPrefixSeconds: seconds,
    liveReferenceMismatch: liveMismatch,
    ok: evalHashes.size === expectedTraces && expectedTraces > 0 &&
      overlapWithTraining === 0 && liveMismatch === 0
  }

  const finalizeAll = (obj) => Object.fromEntries(
    Object.entries(obj).map(([k, v]) => [k, finalizeBucket(v)]))
  const worst = (key) => records.slice().sort((a, b) => a[key] - b[key]).slice(0, 5)

  return {
    meta: {
      seconds, patterns: patterns.slice(),
      seeds: { first: seeds[0], last: seeds[seeds.length - 1], count: seeds.length },
      configs: configs.slice(),
      assumedDecisionOverheadMs: Math.max(...Object.values(decisionMsByRig)),
      decisionMsByRig,
      assumedGateOverheadMs: 0,
      decisionOverheadNote: 'liveRig charges decisionMs to hybrid and learned decision ticks; live rule charged when it decides; gate dot product assumed within that budget',
      verification,
      gateTraining: gate.training
    },
    overall: finalizeBucket(overall),
    byRig: finalizeAll(byRig),
    byPattern: finalizeAll(byPattern),
    byRigPattern: finalizeAll(byRigPattern),
    worst: {
      vsLive: worst('vsLivePct'),
      vsLearned: worst('vsLearnedPct')
    }
  }
}

function parseArgs(argv = []) {
  const out = { evalOnly: false, gate: GATE_PATH, out: RESULTS_PATH }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--eval-only') out.evalOnly = true
    else if (a === '--gate') out.gate = argv[++i]
    else if (a === '--out') out.out = argv[++i]
    else throw Error('Unknown argument ' + a)
  }
  return out
}

function main() {
  const args = parseArgs(process.argv.slice(2))
  let gate
  if (!args.evalOnly) {
    const trained = hybrid.trainGate()
    gate = trained.gate
    fs.writeFileSync(args.gate, JSON.stringify(gate, null, 2))
    console.log('trained gate', JSON.stringify(trained.stats))
  } else {
    gate = hybrid.loadGate(args.gate)
  }
  const results = evaluateHybrid(gate)
  results.meta.mode = args.evalOnly ? 'eval-only' : 'train+eval'
  results.meta.gateFile = path.basename(args.gate)
  fs.writeFileSync(args.out, JSON.stringify(results, null, 2))
  if (!results.meta.verification.ok)
    throw Error('Evaluation verification failed: ' + JSON.stringify(results.meta.verification))
  const o = results.overall
  console.log('overall',
    'vsLive', o.gainVsLivePct.toFixed(2) + '%', `${o.vsLive.wins}/${o.vsLive.losses}/${o.vsLive.ties}`,
    'vsLearned', o.gainVsLearnedPct.toFixed(2) + '%', `${o.vsLearned.wins}/${o.vsLearned.losses}/${o.vsLearned.ties}`,
    'gate', `${o.gate.choseLive}/${o.gate.choseLearned}`)
  for (const [k, v] of Object.entries(results.byRig))
    console.log('rig', k, 'vsLive', v.gainVsLivePct.toFixed(2) + '%',
      'vsLearned', v.gainVsLearnedPct.toFixed(2) + '%')
  console.log('wrote', path.basename(args.out))
}

if (require.main === module) main()

module.exports = {
  GATE_PATH, RESULTS_PATH, DEFAULT_PATTERNS, DEFAULT_SEEDS, DEFAULT_SECONDS,
  traceHash, evaluateHybrid, parseArgs, main
}
