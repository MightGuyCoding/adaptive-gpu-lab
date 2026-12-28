'use strict'
// Synthetic GPU-workload generator, causal per-slot telemetry and retrained
// 6-second future peak lost-layer pressure predictor.
//
// Everything here is a deterministic simulation. It is NOT real hardware
// telemetry. Units:
//   - time: simulated seconds (one frame per second)
//   - frame slot: [busyLoadPct, externalOccupiedGB]
//       busyLoadPct: external GPU utilisation in [0, 100)
//       externalOccupiedGB: decimal GB occupied by competing apps (including
//         their KV caches); live_engine converts this to lost layers using the
//         rig's card VRAM, reserve and per-layer weight size.
//   - capacity loss: integer layers lost from a slot's idle layer capacity.
//   - predictor target: maximum lost layers in the next 6 seconds (future is
//     used only to build labels, never as a feature).
const crypto = require('node:crypto')
const learning = require('./learning.js')

const PRESSURE_H = learning.PRESSURE_H // 6 s
const COMPAT_FEATURES = learning.PRESSURE_FEATURES.slice()
const MAX_OCC_GB = [10.0, 4.5, 4.5]

const TRAIN_PATTERNS = ['alloc', 'kv', 'competing', 'noisy', 'burst', 'mixed']
const HELD_OUT_PATTERNS = ['kv_reset', 'app_churn', 'cycle_burst', 'telemetry_mix']
const TEST_PATTERNS = ['random'].concat(HELD_OUT_PATTERNS) // random = old workload control

// ---------------------------------------------------------------------------
// deterministic PRNG helpers
// ---------------------------------------------------------------------------
function hashString(str) {
  let h = 2166136261
  for (let i = 0; i < str.length; i++) h = Math.imul(h ^ str.charCodeAt(i), 16777619)
  return h >>> 0
}
function seedFor(pattern, seed, salt = 0) {
  let h = hashString(String(pattern)) ^ Math.imul(salt | 0, 2246822519)
  h = (h ^ Math.imul(seed | 0, 2654435761) ^ Math.imul(Math.floor(seed / 4294967296) | 0, 1597334677)) >>> 0
  return h || 1
}
function makeRng(seed) {
  let state = (seed >>> 0) || 1
  function next() {
    state = (state + 0x6D2B79F5) | 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  return {
    next,
    range(a, b) { return a + (b - a) * next() },
    int(a, b) { return a + Math.floor((b - a + 1) * next()) },
    chance(p) { return next() < p }
  }
}
function clamp(x, lo, hi) { return x < lo ? lo : x > hi ? hi : x }
function round1(x) { return Math.round(x * 10) / 10 }
function round3(x) { return Math.round(x * 1000) / 1000 }
function maxOcc(slot) { return MAX_OCC_GB[slot] ?? MAX_OCC_GB[MAX_OCC_GB.length - 1] }

// ---------------------------------------------------------------------------
// training workload generator: piecewise analytic apps + KV + bursts + noise
// ---------------------------------------------------------------------------
const TRAIN_BASE = {
  apps: [1, 2], ramp: [7, 22], hold: [4, 18], release: [4, 16], abrupt: 0.2,
  appLoad: [10, 32], appScale: 1,
  kvChance: 0.35, kvRate: [0.05, 0.14], kvPeriod: [8, 18], kvLoad: [14, 36],
  loadBase: [8, 26], loadAmp: [5, 18], loadPeriod: [3, 10], noise: 8,
  burstRate: 0.005, burstLoadChance: 0.85, burstMemChance: 0.5
}
const TRAIN_CFG = {
  alloc: { ...TRAIN_BASE, kvChance: 0, apps: [1, 2], noise: 6, burstRate: 0.002 },
  kv: { ...TRAIN_BASE, apps: [0, 1], appScale: 0.6, kvChance: 1,
    kvRate: [0.06, 0.16], kvPeriod: [7, 15], noise: 7, burstRate: 0.003 },
  competing: { ...TRAIN_BASE, apps: [2, 3], ramp: [5, 18], hold: [3, 14], release: [3, 12],
    abrupt: 0.3, kvChance: 0.35, noise: 9, burstRate: 0.005 },
  noisy: { ...TRAIN_BASE, apps: [1, 1], ramp: [10, 25], hold: [5, 16], release: [8, 18],
    kvChance: 0.15, loadBase: [15, 40], loadAmp: [12, 28], noise: 14, burstRate: 0.012 },
  burst: { ...TRAIN_BASE, apps: [0, 1], kvChance: 0.15, noise: 7,
    burstRate: 0.035, burstMemChance: 0.65 },
  mixed: { ...TRAIN_BASE, apps: [1, 2], kvChance: 0.5, noise: 10, burstRate: 0.012 }
}

function appArea(app, t) {
  if (t < app.start || t >= app.end) return 0
  if (t < app.rampEnd) {
    const u = (t - app.start) / (app.rampEnd - app.start)
    return app.target * clamp(u, 0, 1)
  }
  if (t < app.releaseStart) return app.target
  const u = (t - app.releaseStart) / (app.end - app.releaseStart)
  return app.target * (1 - clamp(u, 0, 1))
}
function appLoadAt(app, t) {
  if (t < app.start || t >= app.end) return 0
  if (t < app.rampEnd) {
    const u = clamp((t - app.start) / (app.rampEnd - app.start), 0, 1)
    return app.load * 0.3 * u
  }
  if (t < app.releaseStart) return app.load
  const u = clamp((t - app.releaseStart) / (app.end - app.releaseStart), 0, 1)
  return app.load * 0.15 * (1 - u)
}
function kvGBAt(kv, t) {
  if (!kv || t < kv.start) return 0
  const period = kv.period
  const phase = ((t - kv.start) % period + period) % period
  const span = Math.max(0.1, kv.peak - kv.residual)
  return Math.max(0, kv.residual + Math.min(span, kv.rate * phase))
}
function burstMemAt(b, t) {
  if (!b.mem) return 0
  if (t >= b.start && t < b.start + b.dur) return b.mem
  if (t >= b.start + b.dur && t < b.start + b.dur + b.releaseDur) {
    return b.mem * (1 - (t - b.start - b.dur) / b.releaseDur)
  }
  return 0
}
function burstLoadAt(b, t) {
  if (!b.load || t < b.start || t >= b.start + b.dur) return 0
  const u = (t - b.start) / Math.max(0.1, b.dur)
  return b.load * (1 - 0.5 * clamp(u, 0, 1))
}

function generateTrainingTrace(pattern, seed, nSlots, seconds = 60) {
  const cfg = TRAIN_CFG[pattern]
  if (!cfg) throw Error('Unknown training pattern ' + pattern)
  const rng = makeRng(seedFor('train:' + pattern, seed, 11))
  const slots = []
  let anyKv = false
  for (let i = 0; i < nSlots; i++) {
    const scale = i === 0 ? 1 : 0.55
    const apps = []
    const appCount = rng.int(cfg.apps[0], cfg.apps[1])
    for (let k = 0; k < appCount; k++) {
      const rampDur = rng.range(cfg.ramp[0], cfg.ramp[1])
      const start = rng.range(-6, k === 0 ? Math.min(18, seconds * 0.35) : Math.min(44, seconds * 0.75))
      const targetBase = i === 0 ? rng.range(2.2, 8.0) : rng.range(1.2, 4.4)
      const target = targetBase * cfg.appScale
      const holdDur = rng.range(cfg.hold[0], cfg.hold[1])
      const releaseDur = rng.chance(cfg.abrupt) ? rng.range(0.05, 0.5) : rng.range(cfg.release[0], cfg.release[1])
      const rampEnd = start + rampDur
      const releaseStart = rampEnd + holdDur
      apps.push({
        start, rampEnd, releaseStart, end: releaseStart + releaseDur,
        target, load: rng.range(cfg.appLoad[0], cfg.appLoad[1])
      })
    }
    let kv = null
    if (pattern === 'kv' || rng.chance(cfg.kvChance)) {
      const period = rng.range(cfg.kvPeriod[0], cfg.kvPeriod[1])
      const peakBase = i === 0 ? rng.range(2.6, 7.4) : rng.range(1.2, 4.1)
      const peak = peakBase * Math.min(1, cfg.appScale + 0.25)
      kv = {
        start: rng.range(-period * 0.8, 5), period,
        rate: rng.range(cfg.kvRate[0], cfg.kvRate[1]),
        peak: Math.max(0.8, peak), residual: rng.range(0, 0.25),
        load: rng.range(cfg.kvLoad[0], cfg.kvLoad[1])
      }
      anyKv = true
    }
    const bursts = []
    for (let t = 0; t < seconds; t++) {
      if (!rng.chance(cfg.burstRate)) continue
      const dur = rng.range(1, 4.5)
      bursts.push({
        start: t, dur,
        load: rng.chance(cfg.burstLoadChance) ? rng.range(25, 55) : 0,
        mem: rng.chance(cfg.burstMemChance) ? rng.range(0.8, 3.8) * (i === 0 ? 1.25 : 0.8) : 0,
        releaseDur: rng.range(0.5, 3)
      })
    }
    slots.push({
      apps, kv, bursts, maxGB: maxOcc(i),
      bgBase: rng.range(0.15, 0.75), bgAmp: rng.range(0.02, 0.16),
      bgPeriod: rng.range(9, 24), bgPhase: rng.range(0, Math.PI * 2),
      loadBase: rng.range(cfg.loadBase[0], cfg.loadBase[1]),
      loadAmp: rng.range(cfg.loadAmp[0], cfg.loadAmp[1]),
      loadPeriod: rng.range(cfg.loadPeriod[0], cfg.loadPeriod[1]),
      loadPhase: rng.range(0, Math.PI * 2), noise: cfg.noise
    })
  }
  if (pattern === 'kv' && !anyKv) throw Error('kv generator produced no KV slot')
  const frames = []
  for (let t = 0; t < seconds; t++) {
    const frame = []
    for (let i = 0; i < nSlots; i++) {
      const s = slots[i]
      let occ = s.bgBase + s.bgAmp * Math.sin((Math.PI * 2 * t) / s.bgPeriod + s.bgPhase)
      let load = s.loadBase + s.loadAmp * Math.sin((Math.PI * 2 * t) / s.loadPeriod + s.loadPhase)
      for (const a of s.apps) {
        occ += appArea(a, t)
        load += appLoadAt(a, t)
      }
      if (s.kv) {
        const g = kvGBAt(s.kv, t)
        occ += g
        if (g > 0.02) load += s.kv.load * Math.min(1, g / Math.max(0.6, s.kv.peak * 0.7))
      }
      for (const b of s.bursts) {
        occ += burstMemAt(b, t)
        load += burstLoadAt(b, t)
      }
      occ = clamp(occ, 0, s.maxGB)
      load = clamp(load + s.noise * (rng.next() * 2 - 1), 0.5, 97)
      frame.push([round1(load), round3(occ)])
    }
    frames.push(frame)
  }
  return frames
}

// ---------------------------------------------------------------------------
// completely held-out test generators (separate stateful simulations)
// ---------------------------------------------------------------------------
function updateLifecycleApp(app, t, rng) {
  let load = 0
  if (app.state === 'idle') {
    if (t >= app.nextStart) {
      app.state = 'loading'
      app.gb = 0
      app.target = app.rollTarget()
      app.rampRate = app.rollRamp()
      app.loadVal = app.rollLoad()
    }
  }
  if (app.state === 'loading') {
    app.gb += app.rampRate * (0.75 + 0.5 * rng.next())
    load += app.loadVal * 0.45
    if (app.gb >= app.target) {
      app.gb = app.target
      app.state = 'hold'
      app.holdLeft = rng.int(3, 13)
    }
  } else if (app.state === 'hold') {
    app.holdLeft--
    load += app.loadVal
    if (app.holdLeft <= 0) app.state = 'release'
  } else if (app.state === 'release') {
    app.gb -= app.releaseRate * (0.75 + 0.5 * rng.next())
    load += app.loadVal * 0.15
    if (app.gb <= 0) {
      app.gb = 0
      app.state = 'idle'
      app.nextStart = t + rng.range(1, 18)
    }
  }
  return load
}
function makeLifecycleApp(slot, rng, opts = {}) {
  const maxTarget = slot === 0 ? 5.2 : 2.8
  return {
    state: 'idle', gb: 0, holdLeft: 0, loadVal: 0, rampRate: 0.2, releaseRate: 0.2,
    nextStart: opts.start ?? rng.range(-8, 24),
    rollTarget: () => rng.range(opts.minTarget ?? 0.8, maxTarget),
    rollRamp: () => rng.range(0.12, 0.5),
    rollLoad: () => rng.range(10, 34),
    releaseRate: rng.range(0.1, 0.45)
  }
}

function generateHeldOutTrace(name, seed, nSlots, seconds = 60) {
  const rng = makeRng(seedFor('heldout:' + name, seed, 97))
  const states = []
  for (let i = 0; i < nSlots; i++) {
    const maxGB = maxOcc(i)
    const loadBase = rng.range(5, 22)
    const loadAmp = rng.range(5, 20)
    const loadPeriod = rng.range(2.5, 8)
    const loadPhase = rng.range(0, Math.PI * 2)
    const noise = rng.range(5, 13)
    states.push({
      maxGB, loadBase, loadAmp, loadPeriod, loadPhase, noise,
      bgBase: rng.range(0.12, 0.6), bgAmp: rng.range(0.02, 0.12),
      bgPeriod: rng.range(8, 23), bgPhase: rng.range(0, Math.PI * 2),
      kvActive: false, kvGB: 0, kvRate: 0, kvPeak: 0, kvResetAt: 1e9,
      kvLoadBase: 0, kvLoadAmp: 0,
      apps: [], pulse: 0, pulseAmp: 0,
      burstLeft: 0, burstLoad: 0, burstMem: 0, burstRelease: 0,
      cycle: null
    })
  }
  if (name === 'kv_reset') {
    for (let i = 0; i < nSlots; i++) {
      const s = states[i]
      s.kvActive = i === 0 || rng.chance(0.65)
      if (s.kvActive) {
        s.kvPeak = rng.range(i === 0 ? 2.6 : 1.2, i === 0 ? 7.0 : 3.8)
        s.kvRate = rng.range(0.04, 0.11)
        s.kvGB = rng.range(0.05, s.kvPeak * 0.3)
        s.kvResetAt = Math.max(1.2, s.kvPeak * rng.range(0.55, 0.92))
        s.kvLoadBase = rng.range(8, 20)
        s.kvLoadAmp = rng.range(8, 22)
      }
      if (rng.chance(0.45)) {
        const app = makeLifecycleApp(i, rng, { start: rng.range(4, 35), minTarget: 0.6 })
        app.state = 'loading'; app.target = rng.range(0.8, i === 0 ? 3.2 : 2.0)
        app.rampRate = rng.range(0.18, 0.45)
        app.gb = rng.range(0, app.target * 0.4)
        s.apps.push(app)
      }
    }
  } else if (name === 'app_churn') {
    for (let i = 0; i < nSlots; i++) {
      const s = states[i]
      const count = rng.int(2, 4)
      for (let k = 0; k < count; k++) {
        const app = makeLifecycleApp(i, rng, { start: rng.range(-12, k === 0 ? 6 : 34) })
        if (k === 0) {
          app.state = 'loading'; app.target = app.rollTarget(); app.rampRate = app.rollRamp()
          app.loadVal = app.rollLoad(); app.gb = app.target * rng.range(0.1, 0.5)
        }
        s.apps.push(app)
      }
    }
  } else if (name === 'cycle_burst') {
    for (let i = 0; i < nSlots; i++) {
      const s = states[i]
      const period = rng.range(11, 20)
      s.cycle = {
        period, phase: rng.range(0, period),
        peak: rng.range(i === 0 ? 3.2 : 1.6, i === 0 ? 8.0 : 3.9),
        rampFrac: rng.range(0.28, 0.5), holdFrac: rng.range(0.15, 0.3),
        relFrac: rng.range(0.12, 0.25)
      }
    }
  } else if (name === 'telemetry_mix') {
    let anyKv = false
    for (let i = 0; i < nSlots; i++) {
      const s = states[i]
      s.kvActive = i === 0 || rng.chance(0.5)
      if (s.kvActive) {
        anyKv = true
        s.kvPeak = rng.range(i === 0 ? 2.0 : 1.0, i === 0 ? 5.8 : 3.2)
        s.kvRate = rng.range(0.035, 0.09)
        s.kvGB = rng.range(0, s.kvPeak * 0.35)
        s.kvResetAt = Math.max(1.0, s.kvPeak * rng.range(0.55, 0.9))
        s.kvLoadBase = rng.range(7, 16)
        s.kvLoadAmp = rng.range(7, 17)
      }
      const appCount = rng.int(1, 2)
      for (let k = 0; k < appCount; k++) {
        const app = makeLifecycleApp(i, rng, {
          start: rng.range(k === 0 ? -5 : 8, k === 0 ? 16 : 38),
          minTarget: 0.6
        })
        s.apps.push(app)
      }
    }
    if (!anyKv) {
      states[0].kvActive = true; states[0].kvPeak = rng.range(2, 4)
      states[0].kvRate = rng.range(0.04, 0.08); states[0].kvResetAt = 2.2
      states[0].kvLoadBase = 10; states[0].kvLoadAmp = 10
    }
  } else {
    throw Error('Unknown held-out pattern ' + name)
  }

  function maybeBurst(s, t, rate, memChance) {
    if (s.burstRelease > 0) {
      s.burstRelease--
      if (s.burstRelease === 0) s.burstMem = 0
    }
    if (s.burstLeft > 0) {
      s.burstLeft--
      if (s.burstLeft === 0) {
        if (s.burstMem > 0) s.burstRelease = rng.int(1, 2)
        s.burstLoad = 0
      }
      return
    }
    if (!rng.chance(rate)) return
    s.burstLeft = rng.int(1, 4)
    s.burstLoad = rng.range(24, 54)
    s.burstMem = rng.chance(memChance) ? rng.range(0.7, 3.6) * (s.maxGB > 6 ? 1.15 : 0.75) : 0
  }

  const frames = []
  for (let t = 0; t < seconds; t++) {
    if (name === 'telemetry_mix' && t % rng.int(7, 12) === 0) {
      const target = rng.int(0, nSlots - 1)
      for (let i = 0; i < nSlots; i++) {
        states[i].pulse = i === target ? rng.int(2, 4) : 0
        states[i].pulseAmp = i === target ? rng.range(15, 30) : 0
      }
    }
    const frame = []
    for (let i = 0; i < nSlots; i++) {
      const s = states[i]
      let occ = s.bgBase + s.bgAmp * Math.sin((Math.PI * 2 * t) / s.bgPeriod + s.bgPhase)
      let load = s.loadBase + s.loadAmp * Math.sin((Math.PI * 2 * t) / s.loadPeriod + s.loadPhase)

      if (name === 'kv_reset') {
        if (s.kvActive) {
          const speed = 0.75 + 0.35 * Math.sin(t * 0.9 + s.loadPhase)
          s.kvGB += s.kvRate * speed
          load += s.kvLoadBase + s.kvLoadAmp * speed
          if (s.kvGB >= s.kvResetAt) {
            s.kvGB = rng.range(0, 0.18)
            s.kvPeak = rng.range(i === 0 ? 2.6 : 1.2, i === 0 ? 7.0 : 3.8)
            s.kvRate = rng.range(0.04, 0.11)
            s.kvResetAt = Math.max(1.2, s.kvPeak * rng.range(0.55, 0.92))
          }
        }
        for (const app of s.apps) load += updateLifecycleApp(app, t, rng)
        // No burst in this generator: it is a clean KV growth/reset held-out case.
      } else if (name === 'app_churn') {
        for (const app of s.apps) load += updateLifecycleApp(app, t, rng)
        maybeBurst(s, t, 0.008, 0.35)
      } else if (name === 'cycle_burst') {
        const c = s.cycle
        c.phase += 1
        if (c.phase >= c.period) {
          c.phase -= c.period
          c.peak = rng.range(i === 0 ? 3.2 : 1.6, i === 0 ? 8.0 : 3.9)
          c.rampFrac = rng.range(0.28, 0.5); c.holdFrac = rng.range(0.15, 0.3)
          c.relFrac = rng.range(0.12, 0.25)
        }
        const rampT = c.period * c.rampFrac
        const holdT = c.period * c.holdFrac
        const relT = c.period * c.relFrac
        if (c.phase < rampT) {
          occ += c.peak * (c.phase / Math.max(0.1, rampT))
          load += 24 * (c.phase / Math.max(0.1, rampT))
        } else if (c.phase < rampT + holdT) {
          occ += c.peak; load += 24
        } else if (c.phase < rampT + holdT + relT) {
          const u = (c.phase - rampT - holdT) / Math.max(0.1, relT)
          occ += c.peak * (1 - u); load += 16 * (1 - u)
        }
        maybeBurst(s, t, 0.018, 0.55)
      } else if (name === 'telemetry_mix') {
        if (s.kvActive) {
          const speed = 0.8 + 0.3 * Math.sin(t * 0.7 + s.loadPhase)
          s.kvGB += s.kvRate * speed
          load += s.kvLoadBase + s.kvLoadAmp * speed
          if (s.kvGB >= s.kvResetAt) {
            s.kvGB = rng.range(0, 0.15)
            s.kvPeak = rng.range(i === 0 ? 2.0 : 1.0, i === 0 ? 5.8 : 3.2)
            s.kvRate = rng.range(0.035, 0.09)
            s.kvResetAt = Math.max(1.0, s.kvPeak * rng.range(0.55, 0.9))
          }
        }
        for (const app of s.apps) load += updateLifecycleApp(app, t, rng)
        if (s.pulse > 0) { load += s.pulseAmp; s.pulse-- }
        maybeBurst(s, t, 0.012, 0.5)
      }

      if (s.kvActive) occ += s.kvGB
      for (const app of s.apps) occ += app.gb
      if (s.burstLeft > 0) { load += s.burstLoad; occ += s.burstMem }
      else if (s.burstRelease > 0) occ += s.burstMem * 0.5
      occ = clamp(occ, 0, s.maxGB)
      load = clamp(load + s.noise * (rng.next() * 2 - 1), 0.5, 97)
      frame.push([round1(load), round3(occ)])
    }
    frames.push(frame)
  }
  return frames
}

function generateTrainingEpisode(pattern, seed, nSlots, seconds = 60) {
  return generateTrainingTrace(pattern, seed, nSlots, seconds)
}
function generateTestEpisode(pattern, seed, nSlots, seconds = 60) {
  if (pattern === 'random') {
    const frames = []
    for (let t = 0; t < seconds; t++) frames.push(learning.evalFrame('random', t, nSlots, seed))
    return frames
  }
  if (HELD_OUT_PATTERNS.includes(pattern)) return generateHeldOutTrace(pattern, seed, nSlots, seconds)
  throw Error('Unknown test pattern ' + pattern)
}

function traceHash(frames) {
  const h = crypto.createHash('sha256')
  for (const f of frames) h.update(f.map(x => `${x[0]},${x[1]}`).join(';') + '|')
  return h.digest('hex')
}

// ---------------------------------------------------------------------------
// causal per-slot telemetry
// ---------------------------------------------------------------------------
function stableStep(prevLoads, prevCaps, frame, caps, stable) {
  if (!prevLoads || !prevCaps) return 1
  for (let i = 0; i < frame.length; i++)
    if (frame[i][0] !== prevLoads[i] || caps[i] !== prevCaps[i]) return 1
  return stable + 1
}
function historyEntry(frame, caps, t, stable) {
  return { second: t + 1, frame: frame.map(x => x.slice()), caps: caps.slice(), stable }
}

// Causal feature boundary compatible with learned_weights.json and
// prefetch.createPrefetch({gate, weights}).
function telemetryPressureFeatures(history, baseCaps) {
  return learning.pressureFeatureMatrix(history, baseCaps)
}

// Causal per-slot telemetry from history[0..now]. No generator, seed, event
// time or future frame is passed or read.
function causalTelemetry(history, baseCaps) {
  const len = history.length
  if (!len) return []
  const compat = learning.pressureFeatureMatrix(history, baseCaps)
  const cur = history[len - 1]
  const prev = len > 1 ? history[len - 2] : cur
  const n = baseCaps.length
  const out = []
  for (let i = 0; i < n; i++) {
    const cap = Math.max(1, baseCaps[i])
    const loss = Math.max(0, baseCaps[i] - cur.caps[i])
    const prevLoss = Math.max(0, baseCaps[i] - prev.caps[i])
    const lossDelta = loss - prevLoss
    const occGB = cur.frame[i][1], prevOccGB = prev.frame[i][1]
    const occDelta = occGB - prevOccGB
    const allocGB = Math.max(0, occDelta), releaseGB = Math.max(0, -occDelta)
    const load = cur.frame[i][0], prevLoad = prev.frame[i][0]

    let allocEMA = 0, releaseEMA = 0, alloc6 = 0, release6 = 0
    for (let k = 1; k < len; k++) {
      const d = history[k].frame[i][1] - history[k - 1].frame[i][1]
      const a = d > 0 ? d : 0, r = d < 0 ? -d : 0
      allocEMA = 0.65 * allocEMA + 0.35 * a
      releaseEMA = 0.65 * releaseEMA + 0.35 * r
      if (k >= len - 6) { alloc6 += a; release6 += r }
    }

    const recentN = Math.min(12, len)
    const loadVals = [], occDeltas = []
    for (let k = len - recentN; k < len; k++) {
      loadVals.push(history[k].frame[i][0])
      if (k > len - recentN) occDeltas.push(history[k].frame[i][1] - history[k - 1].frame[i][1])
    }
    const meanLoad = loadVals.reduce((a, b) => a + b, 0) / loadVals.length
    let loadVar = 0
    for (const v of loadVals) loadVar += (v - meanLoad) ** 2
    const loadVol12 = Math.sqrt(loadVar / loadVals.length)
    let jitterSq = 0, jitterN = 0
    for (let k = 1; k < len; k++) {
      if (k < len - 12) continue
      const d = history[k].frame[i][0] - history[k - 1].frame[i][0]
      jitterSq += d * d; jitterN++
    }
    const loadJitter12 = jitterN ? Math.sqrt(jitterSq / jitterN) : 0
    const meanOccDelta = occDeltas.length ? occDeltas.reduce((a, b) => a + b, 0) / occDeltas.length : 0
    let occDeltaVar = 0
    for (const d of occDeltas) occDeltaVar += (d - meanOccDelta) ** 2
    const occVol12 = occDeltas.length ? Math.sqrt(occDeltaVar / occDeltas.length) : 0

    let loadTrend8 = 0
    const tn = Math.min(8, len)
    if (tn >= 2) {
      const xs = [], ys = []
      for (let k = len - tn; k < len; k++) { xs.push(k - (len - tn)); ys.push(history[k].frame[i][0]) }
      const mx = xs.reduce((a, b) => a + b, 0) / tn, my = ys.reduce((a, b) => a + b, 0) / tn
      let num = 0, den = 0
      for (let k = 0; k < tn; k++) { num += (xs[k] - mx) * (ys[k] - my); den += (xs[k] - mx) ** 2 }
      loadTrend8 = den > 0 ? num / den : 0
    }
    let lossTrend6 = 0
    const ln = Math.min(6, len)
    if (ln >= 2) {
      const xs = [], ys = []
      for (let k = len - ln; k < len; k++) {
        xs.push(k - (len - ln)); ys.push(Math.max(0, baseCaps[i] - history[k].caps[i]))
      }
      const mx = xs.reduce((a, b) => a + b, 0) / ln, my = ys.reduce((a, b) => a + b, 0) / ln
      let num = 0, den = 0
      for (let k = 0; k < ln; k++) { num += (xs[k] - mx) * (ys[k] - my); den += (xs[k] - mx) ** 2 }
      lossTrend6 = den > 0 ? num / den : 0
    }

    let kvGrowthStreak = 0
    for (let k = len - 1; k >= 1 && kvGrowthStreak < 24; k--) {
      if (history[k].frame[i][1] - history[k - 1].frame[i][1] > 0.005) kvGrowthStreak++
      else break
    }
    let agePos = 0, ageSame = 0
    for (let k = len - 1; k >= 0 && agePos < 24; k--) {
      if ((baseCaps[i] - history[k].caps[i] > 0) === (loss > 0)) agePos++; else break
    }
    for (let k = len - 1; k >= 0 && ageSame < 24; k--) {
      if (Math.max(0, baseCaps[i] - history[k].caps[i]) === loss) ageSame++; else break
    }
    const stableNorm = Math.min(cur.stable ?? 1, 24) / 24
    const resetFlag = occDelta <= -0.5
    const releaseFlag = occDelta < -0.01
    const allocFlag = occDelta > 0.01
    const loadBurst = load - prevLoad >= 15
    const capBurst = lossDelta >= 2
    const forecastLoss6 = clamp(loss + Math.max(0, lossTrend6) * PRESSURE_H, 0, baseCaps[i])
    out.push({
      slot: i,
      occGB, prevOccGB, occDelta, allocGB, releaseGB,
      allocEMA, releaseEMA, alloc6GB: alloc6, release6GB: release6,
      occVol12GB: occVol12, kvGrowthStreak, kvGrowth6GB: alloc6,
      resetFlag, releaseFlag, allocFlag,
      loss, prevLoss, lossDelta, lossFrac: loss / cap,
      lossTrend6, forecastLoss6,
      load, prevLoad, loadDelta: load - prevLoad, loadTrend8, loadMean12: meanLoad,
      loadVol12, loadJitter12, loadBurst, capBurst, burstFlag: loadBurst || capBurst,
      agePos, agePosNorm: Math.min(agePos, 24) / 24,
      ageSame, ageSameNorm: Math.min(ageSame, 24) / 24,
      stableNorm,
      compat: compat[i].slice()
    })
  }
  return out
}

// ---------------------------------------------------------------------------
// predicate forecast helpers (compatible with learning.pressurePredictFromHistory)
// ---------------------------------------------------------------------------
function forecastFromFeatures(feats, baseCaps, history, pressureModel) {
  const cur = history[history.length - 1]
  const loss = baseCaps.map((b, i) => Math.max(0, b - cur.caps[i]))
  const pred = [], projLoss = [], projCaps = []
  for (let i = 0; i < baseCaps.length; i++) {
    const p = Math.max(0, Math.min(baseCaps[i], learning.dotModel(pressureModel, feats[i])))
    pred.push(p)
    const pl = Math.max(loss[i], p >= 1 ? Math.min(baseCaps[i], Math.round(p)) : 0)
    projLoss.push(pl); projCaps.push(baseCaps[i] - pl)
  }
  return { loss, pred, projLoss, projCaps }
}
function forecastFromHistory(history, baseCaps, pressureModel) {
  return forecastFromFeatures(learning.pressureFeatureMatrix(history, baseCaps), baseCaps, history, pressureModel)
}

// ---------------------------------------------------------------------------
// retrain pressure predictor from scratch on synthetic telemetry traces
// ---------------------------------------------------------------------------
function trainTelemetryPressure({ episodes, rigs, seconds = 60, ridge = 1e-3, returnHashes = false }) {
  const acc = learning.makeRegression(COMPAT_FEATURES.length)
  const hashes = returnHashes ? new Set() : null
  let samples = 0, episodesDone = 0
  for (const ep of episodes) {
    const rig = rigs[ep.config]
    if (!rig) throw Error('Missing training rig ' + ep.config)
    const n = rig.options.cards.length
    const frames = generateTrainingEpisode(ep.pattern, ep.seed, n, seconds)
    if (hashes) hashes.add(traceHash(frames))
    const caps = frames.map(f => learning.capsForFrame(rig, f))
    const baseCaps = rig.caps
    const history = []
    let prevLoads = null, prevCaps = null, stable = 0
    for (let t = 0; t < seconds; t++) {
      stable = stableStep(prevLoads, prevCaps, frames[t], caps[t], stable)
      history.push(historyEntry(frames[t], caps[t], t, stable))
      if (history.length > 48) history.shift()
      prevLoads = frames[t].map(x => x[0])
      prevCaps = caps[t]
      if (t + PRESSURE_H < seconds) {
        const feats = learning.pressureFeatureMatrix(history, baseCaps)
        for (let i = 0; i < baseCaps.length; i++) {
          let target = 0
          for (let k = 1; k <= PRESSURE_H; k++) {
            const l = baseCaps[i] - caps[t + k][i]
            if (l > target) target = l
          }
          learning.addSample(acc, feats[i], target)
          samples++
        }
      }
    }
    episodesDone++
  }
  const fit = learning.fitRegression(acc, ridge)
  const pressureModel = {
    features: COMPAT_FEATURES.slice(),
    weights: Array.from(fit.weights),
    bias: fit.bias,
    horizon: PRESSURE_H
  }
  return {
    pressure: pressureModel,
    training: {
      episodes: episodesDone,
      samples,
      uniqueTraceHashes: hashes ? hashes.size : undefined,
      ridge,
      seconds,
      horizonSec: PRESSURE_H,
      patterns: Array.from(new Set(episodes.map(e => e.pattern))),
      configs: Array.from(new Set(episodes.map(e => e.config)))
    },
    traceHashes: hashes
  }
}

module.exports = {
  PRESSURE_H, COMPAT_FEATURES, MAX_OCC_GB,
  TRAIN_PATTERNS, HELD_OUT_PATTERNS, TEST_PATTERNS,
  hashString, seedFor, makeRng,
  generateTrainingTrace, generateHeldOutTrace,
  generateTrainingEpisode, generateTestEpisode, traceHash,
  telemetryPressureFeatures, causalTelemetry,
  forecastFromFeatures, forecastFromHistory,
  trainTelemetryPressure, stableStep, historyEntry
}
