'use strict'
// Portable replay of the fine migration / cost-aware simulator for 60 seconds.
// No Node builtins, DOM, or external state: every call builds fresh rigs and
// returns a plain JSON-compatible object.

const { liveRig, profiles } = require('./run_live.js')
const fineMigration = require('./fine_migration.js')
const asyncMigration = require('./async_migration.js')
const hybrid = require('./hybrid.js')
const gate = require('./hybrid_gate.json')
const telemetry = require('./telemetry.js')
const costAware = require('./cost_aware.js')

const SECONDS = 60
const BASE_DECISION_MS = 2
const SIMPLE_MODES = new Set(['adaptive', 'cap1', 'cap2', 'cap4', 'cap8', 'cap16', 'uncapped'])

if (!gate || typeof gate !== 'object' ||
    !Array.isArray(gate.features) || !Array.isArray(gate.weights) ||
    gate.features.length !== hybrid.GATE_FEATURES.length ||
    gate.weights.length !== gate.features.length ||
    gate.features.some((f, i) => f !== hybrid.GATE_FEATURES[i]) ||
    gate.weights.some(w => typeof w !== 'number' || !Number.isFinite(w)))
  throw new Error('Invalid frozen hybrid gate')

function validateOptions(options) {
  if (options === null || typeof options !== 'object' || Array.isArray(options))
    throw new TypeError('replayFine options must be an object')

  const {
    cards = ['3090', '3060', '3060'],
    pattern = 'telemetry_mix',
    seed = 1500003,
    quant = 2,
    link = 12,
    contention = 0.25,
    mode = 'adaptive',
    extraMs = 0
  } = options

  if (!Array.isArray(cards) || cards.length === 0)
    throw new Error('cards must be a nonempty array')
  for (const card of cards) {
    if (typeof card !== 'string' || !Object.prototype.hasOwnProperty.call(profiles, card) ||
        !profiles[card] || typeof profiles[card] !== 'object')
      throw new Error(`Unknown GPU card profile: ${String(card)}`)
  }
  if (typeof pattern !== 'string' || !telemetry.TEST_PATTERNS.includes(pattern))
    throw new Error(`Unknown test pattern: ${String(pattern)}`)
  if (!Number.isSafeInteger(seed) || seed < 0)
    throw new Error('seed must be a nonnegative safe integer')
  if (![0,1,2].includes(quant)) throw new Error('Invalid weight format')
  if (typeof link !== 'number' || !Number.isFinite(link) || link <= 0)
    throw new Error('link must be a finite positive number')
  if (typeof contention !== 'number' || !Number.isFinite(contention) ||
      contention < 0 || contention > 1)
    throw new Error('contention must be a finite fraction in [0, 1]')
  if (typeof mode !== 'string' ||
      !(SIMPLE_MODES.has(mode) || /^abl_[01]{3}$/.test(mode)))
    throw new Error(`Unknown mode: ${String(mode)}`)
  if (typeof extraMs !== 'number' || !Number.isFinite(extraMs) || extraMs < 0)
    throw new Error('extraMs must be a finite nonnegative number')
  if (BASE_DECISION_MS + extraMs >= 1000)
    throw new Error('extraMs must keep decisionMs below 1000')

  return { cards: cards.slice(), pattern, seed, link, contention, mode, extraMs, quant }
}

function createCandidatePolicy(mode) {
  if (mode === 'adaptive')
    return fineMigration.createAdaptiveFine({
      gate, costOptions: fineMigration.DEFAULT_COST_OPTIONS
    })
  if (mode === 'uncapped')
    return fineMigration.createUncappedFine({ gate })

  const capMatch = /^cap(1|2|4|8|16)$/.exec(mode)
  if (capMatch)
    return fineMigration.createCappedFine({
      gate,
      cap: Number(capMatch[1]),
      costOptions: fineMigration.DEFAULT_COST_OPTIONS
    })

  const ablMatch = /^abl_([01])([01])([01])$/.exec(mode)
  if (ablMatch)
    return costAware.createCostAware({
      gate,
      options: {
        ablation: {
          forcedOverride: ablMatch[1] === '1',
          voluntaryVeto: ablMatch[2] === '1',
          prefetch: ablMatch[3] === '1'
        }
      }
    })

  throw new Error(`Unknown mode: ${String(mode)}`)
}

function frameRecord(policyTick, asyncTick, total) {
  if (!asyncTick) throw new Error('Async tracker did not produce a tick')
  const pending = asyncTick.pending
  return {
    layers: asyncTick.committed.slice(),
    target: pending ? pending.target.slice() : null,
    remaining: pending ? pending.remaining : 0,
    reason: policyTick.reason,
    moved: policyTick.moved,
    gb: policyTick.gb,
    tokens: asyncTick.tokens,
    total,
    overlap: asyncTick.overlap,
    forced: policyTick.moved > 0 && policyTick.reason === 'VRAM',
    fallbacks: asyncTick.fallback.slice()
  }
}

function replayFine(options = {}) {
  const settings = validateOptions(options)
  const { cards, pattern, seed, link, contention, mode, extraMs, quant } = settings
  const frames = telemetry.generateTestEpisode(pattern, seed, cards.length, SECONDS)

  // Independent frozen-hybrid baseline: the unmodified hybrid rule at 2ms.
  const baselinePolicy = hybrid.createHybrid({ gate })
  const baselineRig = liveRig(profiles, {
    quant,
    cards: cards.slice(),
    link,
    decisionMs: BASE_DECISION_MS,
    learned: baselinePolicy.decide,
    asyncHook: asyncMigration.createAsyncHook({ contention })
  })

  // Candidate: fine / cost-aware policy, with any extra decision delay only here.
  const candidatePolicy = createCandidatePolicy(mode)
  const candidateRig = liveRig(profiles, {
    quant,
    cards: cards.slice(),
    link,
    decisionMs: BASE_DECISION_MS + extraMs,
    learned: candidatePolicy.decide,
    asyncHook: asyncMigration.createAsyncHook({ contention })
  })

  const baselineSession = baselineRig.session()
  const candidateSession = candidateRig.session()
  const outFrames = []
  let baselineTotal = 0
  let candidateTotal = 0

  for (let t = 0; t < frames.length; t++) {
    const baseTick = baselineSession.tick(frames[t])
    const candidateTick = candidateSession.tick(frames[t])
    baselineTotal += baseTick.async.tokens
    candidateTotal += candidateTick.async.tokens
    outFrames.push({
      second: baseTick.second,
      frame: baseTick.frame.map(x => [x[0], x[1]]),
      caps: baseTick.caps.slice(),
      base: frameRecord(baseTick.learned, baseTick.async, baselineTotal),
      candidate: frameRecord(candidateTick.learned, candidateTick.async, candidateTotal)
    })
  }

  const result = {
    initial: baselineRig.initial.layers.slice(),
    frames: outFrames,
    base: baselineSession.summary().async,
    candidate: candidateSession.summary().async
  }
  // Guarantee a plain JSON object detached from all rig internals.
  return JSON.parse(JSON.stringify(result))
}

module.exports = { replayFine }
