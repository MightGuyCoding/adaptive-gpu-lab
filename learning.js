// Small, self-contained statistical scheduler learned from simulated traces.
// No dependencies: causal features, ridge regressions, a pressure forecast and a
// committed-move advantage model. Training uses only training-seed traces; evaluation
// uses disjoint unseen seeds and held-out workload generators.
const { profiles, liveFrame } = require('./run_live.js')

const GIB = 1073741824 / 1e9
const PRESSURE_H = 6
const MOVE_W = 12

const PRESSURE_FEATURES = [
  'loss', 'lossFrac', 'prevLoss', 'prevLossFrac', 'deltaLoss', 'deltaLossFrac',
  'occGB', 'agePos', 'ageSame', 'agePosXLossFrac', 'ageSameXLossFrac',
  'ongoingXLoss', 'ongoing', 'maxLoss6', 'maxLoss6MinusLoss', 'minLoss6MinusLoss',
  'meanLoss6MinusLoss', 'lossAgo6', 'lossMinusAgo6', 'stable', 'changes8',
  'changes24', 'anyChange8', 'otherLoss', 'otherOcc', 'otherPositiveSlots',
  'otherOccupiedSlots', 'ongoingXOtherLoss', 'ongoingXOtherSlots', 'occXchanges8'
]

const MOVE_FEATURES = [
  'netNowPersist', 'netMinPersist', 'netNowTransient', 'netMinTransient',
  'netNowBurst', 'netMinBurst', 'dRisk', 'dHeadroom'
]
const FORCED_FEATURES = [
  'speedNow', 'speedPrev', 'speedMin', 'costFrac', 'gainNow', 'gainPrev',
  'riskP', 'headroomP', 'expoProj', 'layer0', 'layer1', 'layer2', 'conc',
  'stable', 'horizon', 'pressureSum'
]

const SHORTLIST = { now: 4, prev: 3, min: 4, safe: 3 }

function hash32(a, b = 0, c = 0) {
  return (Math.imul(a | 0, 2654435761) ^ Math.imul(b | 0, 1597334677) ^
    Math.imul(c | 0, 2246822519)) >>> 0
}
function rand01(a, b = 0, c = 0) {
  let x = hash32(a, b, c)
  x ^= x >>> 16; x = Math.imul(x, 0x7feb352d) >>> 0
  x ^= x >>> 15; x = Math.imul(x, 0x846ca68b) >>> 0
  x ^= x >>> 16
  return (x >>> 0) / 4294967296
}

function trainingPatterns() {
  return ['sustained', 'bursts', 'pressure', 'random', 'variable']
}
function testPatterns() {
  return ['combined', 'steady', 'migration', 'cascade', 'random', 'variable']
}
function heldOutPatterns() {
  return ['combined', 'steady', 'migration', 'cascade']
}

// Deterministic training-only workloads. Start, duration, slot and magnitude vary
// with the seed, so the 2000 training episodes are genuinely distinct traces.
function trainingFrame(name, t, n, seed) {
  const f = Array.from({ length: n }, () => [0, 0])
  const pick = (k) => hash32(seed, k, 17) % n
  if (name === 'random' || name === 'variable') return liveFrame(name, t, n, seed)
  if (name === 'sustained') {
    const slot = pick(1), load = 65 + hash32(seed, 2, 17) % 26
    const start = 4 + hash32(seed, 3, 17) % 17, dur = 15 + hash32(seed, 4, 17) % 46
    if (t >= start && t < start + dur) f[slot][0] = load
  } else if (name === 'bursts') {
    const period = 4 + hash32(seed, 5, 17) % 4, offset = hash32(seed, 6, 17) % period
    if (t >= offset && (t - offset) % period === 0) {
      const k = Math.floor((t - offset) / period)
      const slot = hash32(seed, 10 + k, 29) % n, load = 60 + hash32(seed, 100 + k, 29) % 35
      f[slot][0] = load
    }
  } else if (name === 'pressure') {
    const slot = pick(7), gb = 2 + hash32(seed, 8, 17) % 7
    const start = 4 + hash32(seed, 9, 17) % 19, dur = 12 + hash32(seed, 10, 17) % 45
    if (t >= start && t < start + dur) f[slot][1] = gb
    if (hash32(seed, 11, 17) % 4 === 0) {
      const s2 = (slot + 1 + hash32(seed, 12, 17) % (n - 1)) % n
      const st2 = start + Math.floor(dur * 0.4) + hash32(seed, 13, 17) % 8
      const du2 = 8 + hash32(seed, 14, 17) % 22, g2 = 1 + hash32(seed, 15, 17) % 4
      if (t >= st2 && t < st2 + du2) f[s2][1] = g2
    }
  } else throw Error('Unknown training pattern ' + name)
  return f
}

// Evaluation workloads. "combined" and "steady" come from the original harness;
// migration and cascade are seeded patterns never used for training.
function evalFrame(name, t, n, seed = 1) {
  if (name === 'combined' || name === 'steady' || name === 'sustained' ||
      name === 'bursts' || name === 'pressure' || name === 'random' || name === 'variable')
    return liveFrame(name, t, n, seed)
  const f = Array.from({ length: n }, () => [0, 0])
  if (name === 'migration') {
    const plen = 10 + hash32(seed, 31, 5) % 11, phase = Math.floor(t / plen), local = t % plen
    const slot = hash32(seed, 100 + phase, 5) % n, load = 64 + hash32(seed, 200 + phase, 5) % 29
    if (local < Math.max(4, Math.floor(plen * 0.68))) f[slot][0] = load
    const mlen = 14 + hash32(seed, 41, 5) % 16, mphase = Math.floor(t / mlen), mlocal = t % mlen
    if (hash32(seed, 300 + mphase, 5) % 4 !== 0 && mlocal < Math.max(5, Math.floor(mlen * 0.7))) {
      const ms = hash32(seed, 400 + mphase, 5) % n, mg = 2 + hash32(seed, 500 + mphase, 5) % 6
      f[ms][1] = mg
    }
  } else if (name === 'cascade') {
    const blen = 5 + hash32(seed, 51, 5) % 4, block = Math.floor(t / blen), local = t % blen
    const active = 1 + hash32(seed, 600 + block, 5) % 3
    const off = hash32(seed, 700 + block, 5) % Math.max(1, blen - active + 1)
    if (local >= off && local < off + active) {
      const slot = hash32(seed, 800 + block, 5) % n, load = 60 + hash32(seed, 900 + block, 5) % 35
      f[slot][0] = load
    }
    const mlen = 6 + hash32(seed, 61, 5) % 9, mphase = Math.floor(t / mlen), mlocal = t % mlen
    if (hash32(seed, 1000 + mphase, 5) % 3 !== 0 && mlocal < Math.max(4, mlen - 1)) {
      const ms = hash32(seed, 1100 + mphase, 5) % n, mg = 2 + hash32(seed, 1200 + mphase, 5) % 6
      f[ms][1] = mg
    }
  } else throw Error('Unknown evaluation pattern ' + name)
  return f
}

function generateEpisode(pattern, seed, n, frameFn, seconds = 90) {
  const frames = []
  for (let t = 0; t < seconds; t++) frames.push(frameFn(pattern, t, n, seed))
  return frames
}

function capsForFrame(rig, frame) {
  const cards = rig.options.cards, w = rig.w
  return cards.map((card, i) => Math.max(0,
    Math.floor((profiles[card].vram_gb * GIB - w.reserve - frame[i][1]) / w.per)))
}

function planSpeed(plan, extra) {
  let ms = plan.ms
  for (let i = 0; i < extra.length; i++) ms += plan.layers[i] * extra[i]
  return 1000 / ms
}

// ---------- small linear model machinery (from scratch) ----------
function makeRegression(dim) {
  return {
    dim, n: 0, sumY: 0, sumX: new Float64Array(dim), sumXY: new Float64Array(dim),
    sumXX: new Float64Array(dim * dim)
  }
}
function addSample(acc, x, y) {
  const d = acc.dim, xx = acc.sumXX, sx = acc.sumX, sxy = acc.sumXY
  acc.n++; acc.sumY += y
  for (let i = 0; i < d; i++) {
    const xi = x[i]; sx[i] += xi; sxy[i] += xi * y
    const base = i * d
    for (let j = 0; j <= i; j++) xx[base + j] += xi * x[j]
  }
}
function solveLinear(A, b, d) {
  for (let c = 0; c < d; c++) {
    let p = c
    for (let r = c + 1; r < d; r++) if (Math.abs(A[r * d + c]) > Math.abs(A[p * d + c])) p = r
    if (p !== c) {
      for (let k = c; k < d; k++) { const t = A[c * d + k]; A[c * d + k] = A[p * d + k]; A[p * d + k] = t }
      const t = b[c]; b[c] = b[p]; b[p] = t
    }
    const piv = A[c * d + c] || 1e-12
    for (let r = c + 1; r < d; r++) {
      const fac = A[r * d + c] / piv
      if (!fac) continue
      for (let k = c; k < d; k++) A[r * d + k] -= fac * A[c * d + k]
      b[r] -= fac * b[c]
    }
  }
  const x = new Float64Array(d)
  for (let i = d - 1; i >= 0; i--) {
    let s = b[i]
    for (let j = i + 1; j < d; j++) s -= A[i * d + j] * x[j]
    x[i] = s / (A[i * d + i] || 1e-12)
  }
  return x
}
function fitRegression(acc, ridge = 1e-3) {
  const d = acc.dim, n = acc.n
  if (!n) throw Error('No training samples')
  const mean = [], std = []
  const meanY = acc.sumY / n
  for (let i = 0; i < d; i++) {
    const m = acc.sumX[i] / n
    const v = Math.max(0, acc.sumXX[i * d + i] / n - m * m)
    const s = Math.sqrt(v)
    mean.push(m); std.push(s < 1e-10 ? 1 : s)
  }
  const A = new Float64Array(d * d), b = new Float64Array(d)
  for (let i = 0; i < d; i++) {
    for (let j = 0; j <= i; j++) {
      const cov = (acc.sumXX[i * d + j] - n * mean[i] * mean[j]) / (std[i] * std[j])
      const val = i === j ? cov + ridge * n : cov
      A[i * d + j] = A[j * d + i] = val
    }
    b[i] = (acc.sumXY[i] - n * mean[i] * meanY) / std[i]
  }
  const ws = solveLinear(A, b, d)
  const weights = []
  let bias = meanY
  for (let i = 0; i < d; i++) {
    const raw = ws[i] / std[i]
    weights.push(raw); bias -= raw * mean[i]
  }
  return { weights, bias, n, meanY }
}
function dotModel(model, x) {
  let s = model.bias
  for (let i = 0; i < x.length; i++) s += model.weights[i] * x[i]
  return s
}

// ---------- pressure forecast: max capacity loss over next PRESSURE_H seconds ----------
function pressureFeatureMatrix(history, baseCaps) {
  const n = baseCaps.length, len = history.length
  const cur = history[len - 1], prev = len > 1 ? history[len - 2] : cur
  let changes8 = 0, changes24 = 0
  for (let k = 1; k < len; k++) {
    let ch = false
    for (let i = 0; i < n; i++) if (history[k].caps[i] !== history[k - 1].caps[i]) { ch = true; break }
    if (ch) { if (k >= len - 8) changes8++; if (k >= len - 24) changes24++ }
  }
  const stableN = Math.min(cur.stable ?? 1, 24) / 24
  const h6 = history.slice(Math.max(0, len - 6))
  const old = history[Math.max(0, len - 7)]
  const out = []
  for (let i = 0; i < n; i++) {
    const cap = Math.max(1, baseCaps[i])
    const loss = baseCaps[i] - cur.caps[i], prevLoss = baseCaps[i] - prev.caps[i]
    const delta = loss - prevLoss, ongoing = loss > 0 ? 1 : 0
    const occ = cur.frame[i][1]
    let agePos = 0, ageSame = 0
    for (let k = len - 1; k >= 0 && agePos < 24; k--) {
      const l = baseCaps[i] - history[k].caps[i]
      if ((l > 0) === (loss > 0)) agePos++; else break
    }
    for (let k = len - 1; k >= 0 && ageSame < 24; k--) {
      if (baseCaps[i] - history[k].caps[i] === loss) ageSame++; else break
    }
    agePos = Math.min(agePos, 24) / 24; ageSame = Math.min(ageSame, 24) / 24
    let oL = 0, oO = 0, oP = 0, oOcc = 0
    for (let j = 0; j < n; j++) if (j !== i) {
      const lj = baseCaps[j] - cur.caps[j], oj = cur.frame[j][1]
      oL += lj; oO += oj
      if (lj > 0) oP++
      if (oj > 0) oOcc++
    }
    let mx = 0, mn = Infinity, sum = 0
    for (const h of h6) {
      const lk = baseCaps[i] - h.caps[i]
      if (lk > mx) mx = lk
      if (lk < mn) mn = lk
      sum += lk
    }
    const lossAgo6 = baseCaps[i] - old.caps[i]
    const lf = loss / cap
    out.push([
      loss, lf, prevLoss, prevLoss / cap, delta, delta / cap, occ,
      agePos, ageSame, agePos * lf, ageSame * lf,
      ongoing * loss, ongoing, mx, mx - loss, mn - loss,
      sum / h6.length - loss, lossAgo6, loss - lossAgo6, stableN,
      changes8 / 8, changes24 / 24, changes8 > 0 ? 1 : 0,
      oL, oO, oP, oOcc, ongoing * oL, ongoing * oP, occ * changes8 / 8
    ])
  }
  return out
}
function pressurePredictFromFeatures(feats, baseCaps, history, model) {
  const cur = history[history.length - 1]
  const loss = baseCaps.map((b, i) => b - cur.caps[i])
  const pred = [], projLoss = [], projCaps = []
  for (let i = 0; i < baseCaps.length; i++) {
    const p = Math.max(0, Math.min(baseCaps[i], dotModel(model, feats[i])))
    pred.push(p)
    // For safety projection, ignore small background hazard estimates and round
    // expected future pressure to whole layers only when it is at least one layer.
    const pl = Math.max(loss[i], p >= 1 ? Math.min(baseCaps[i], Math.round(p)) : 0)
    projLoss.push(pl); projCaps.push(baseCaps[i] - pl)
  }
  return { loss, pred, projLoss, projCaps }
}
function pressurePredictFromHistory(history, baseCaps, model) {
  return pressurePredictFromFeatures(pressureFeatureMatrix(history, baseCaps), baseCaps, history, model)
}

function historyEntry(frame, caps, t, stable) {
  return { second: t + 1, frame: frame.map(x => x.slice()), caps: caps.slice(), stable }
}
function stableStep(prevLoads, prevCaps, frame, caps, stable) {
  if (!prevLoads || !prevCaps) return 1
  for (let i = 0; i < frame.length; i++)
    if (frame[i][0] !== prevLoads[i] || caps[i] !== prevCaps[i]) return 1
  return stable + 1
}

function trainPressure(episodes, rigs, seconds = 90) {
  const acc = makeRegression(PRESSURE_FEATURES.length)
  for (const { pattern, seed, config = 'default' } of episodes) {
    const rig = rigs[config]
    const frames = generateEpisode(pattern, seed, rig.options.cards.length, trainingFrame, seconds)
    const caps = frames.map(f => capsForFrame(rig, f))
    const baseCaps = rig.caps
    const history = []
    let prevLoads = null, prevCaps = null, stable = 0
    for (let t = 0; t < seconds; t++) {
      stable = stableStep(prevLoads, prevCaps, frames[t], caps[t], stable)
      history.push(historyEntry(frames[t], caps[t], t, stable))
      if (history.length > 48) history.shift()
      prevLoads = frames[t].map(x => x[0]); prevCaps = caps[t]
      if (t + PRESSURE_H < seconds) {
        const feats = pressureFeatureMatrix(history, baseCaps)
        for (let i = 0; i < baseCaps.length; i++) {
          let target = 0
          for (let k = 1; k <= PRESSURE_H; k++) {
            const l = baseCaps[i] - caps[t + k][i]
            if (l > target) target = l
          }
          addSample(acc, feats[i], target)
        }
      }
    }
  }
  return fitRegression(acc, 1e-3)
}
function pressureMetricsEpisode(model, rig, frames, caps, seconds = 90) {
  const baseCaps = rig.caps, history = []
  let prevLoads = null, prevCaps = null, stable = 0
  let absModel = 0, sqModel = 0, absNaive = 0, sqNaive = 0, count = 0
  for (let t = 0; t < seconds; t++) {
    stable = stableStep(prevLoads, prevCaps, frames[t], caps[t], stable)
    history.push(historyEntry(frames[t], caps[t], t, stable))
    if (history.length > 48) history.shift()
    prevLoads = frames[t].map(x => x[0]); prevCaps = caps[t]
    if (t + PRESSURE_H >= seconds) continue
    const feats = pressureFeatureMatrix(history, baseCaps)
    const cur = history[history.length - 1]
    for (let i = 0; i < baseCaps.length; i++) {
      const pred = Math.max(0, Math.min(baseCaps[i], dotModel(model.pressure, feats[i])))
      const naive = Math.max(0, baseCaps[i] - cur.caps[i])
      let actual = 0
      for (let k = 1; k <= PRESSURE_H; k++) {
        const l = baseCaps[i] - caps[t + k][i]
        if (l > actual) actual = l
      }
      absModel += Math.abs(pred - actual); sqModel += (pred - actual) ** 2
      absNaive += Math.abs(naive - actual); sqNaive += (naive - actual) ** 2
      count++
    }
  }
  return { absModel, sqModel, absNaive, sqNaive, count }
}

// ---------- candidate shortlist ----------
function keepTop(top, plan, score, K) {
  if (top.length < K) {
    top.push({ plan, score })
    let i = top.length - 1
    while (i > 0 && top[i].score > top[i - 1].score) {
      const tmp = top[i]; top[i] = top[i - 1]; top[i - 1] = tmp; i--
    }
  } else if (score > top[K - 1].score) {
    top[K - 1] = { plan, score }
    let i = K - 1
    while (i > 0 && top[i].score > top[i - 1].score) {
      const tmp = top[i]; top[i] = top[i - 1]; top[i - 1] = tmp; i--
    }
  }
}
function shortlist(ctx, projCaps, cfg = SHORTLIST) {
  const cur = ctx.current.plan, extra = ctx.extra, prev = ctx.previous || extra
  const n = extra.length, W = MOVE_W
  const curNow = ctx.current.speed, curPrev = ctx.current.speedPrev ?? curNow
  const topNow = [], topPrev = [], topMin = [], topSafe = []
  const prevDiffers = prev.some((v, i) => v !== extra[i])
  for (const p of ctx.available) {
    const layers = p.layers
    const cost = ctx.moveCost(p).seconds
    const sNow = planSpeed(p, extra)
    const netNow = (sNow * (W - cost) - curNow * W) / 100
    let netPrev = netNow
    if (prevDiffers) {
      const sPrev = planSpeed(p, prev)
      netPrev = (sPrev * (W - cost) - curPrev * W) / 100
    }
    const netMin = Math.min(netNow, netPrev)
    keepTop(topNow, p, netNow, cfg.now)
    if (prevDiffers) keepTop(topPrev, p, netPrev, cfg.prev)
    keepTop(topMin, p, netMin, cfg.min)
    let safe = true
    for (let i = 0; i < n; i++) if (layers[i] > projCaps[i] + 1e-9) { safe = false; break }
    if (safe) keepTop(topSafe, p, netMin, cfg.safe)
  }
  const chosen = [], seen = new Set()
  function add(p) {
    if (seen.has(p)) return
    seen.add(p)
    chosen.push({
      plan: p, speedNow: planSpeed(p, extra),
      speedPrev: planSpeed(p, prev), move: ctx.moveCost(p)
    })
  }
  if (!ctx.forced) add(cur)
  for (const t of topNow) add(t.plan)
  for (const t of topMin) add(t.plan)
  if (prevDiffers) for (const t of topPrev) add(t.plan)
  for (const t of topSafe) add(t.plan)
  return chosen
}

// ---------- realized committed outcome for a pick-and-hold counterfactual ----------
function committedTokens(layers, ms, costSec, freeSeconds, start, caps, extras, W = MOVE_W) {
  let pending = costSec, tokens = 0
  for (let s = 0; s < W; s++) {
    const idx = start + s, cap = caps[idx]
    let fits = true
    for (let i = 0; i < layers.length; i++) if (layers[i] > cap[i]) { fits = false; break }
    if (!fits) break
    let dur = s === 0 ? freeSeconds : 1
    if (pending > 0) {
      const d = Math.min(dur, pending)
      dur -= d; pending -= d
    }
    if (dur > 0) {
      let m = ms; const ex = extras[idx]
      for (let i = 0; i < layers.length; i++) m += layers[i] * ex[i]
      tokens += dur * 1000 / m
    }
  }
  return tokens
}
function extrasForFrames(frames, rig) {
  return frames.map(f => f.map(([load], i) => rig.work[i] * load / (100 - load)))
}

function regimeStats(history) {
  const len = history.length
  const out = { vol12: 0, vol24: 0, prevLen: len / 24 }
  if (len < 2) return out
  const changes = []
  for (let k = 1; k < len; k++) {
    const a = history[k - 1], b = history[k]
    let ch = false
    for (let i = 0; i < b.caps.length; i++)
      if (b.caps[i] !== a.caps[i] || b.frame[i][0] !== a.frame[i][0]) { ch = true; break }
    if (ch) changes.push(k)
  }
  let c12 = 0, c24 = 0
  for (const k of changes) {
    if (k >= len - 12) c12++
    if (k >= len - 24) c24++
  }
  out.vol12 = c12 / 12; out.vol24 = c24 / 24
  if (changes.length) {
    const last = changes[changes.length - 1]
    const prevStart = changes.length > 1 ? changes[changes.length - 2] : 0
    out.prevLen = Math.min(last - prevStart, 24) / 24
  } else out.prevLen = Math.min(len, 24) / 24
  return out
}
function recentVolatility(history) { return regimeStats(history).vol12 }

function moveNetNowGain(ctx, plan, costSec) {
  const W = MOVE_W, sNow = planSpeed(plan, ctx.extra)
  return (sNow * (W - costSec) - ctx.current.speed * W) / 100
}

// Advantage features: every entry is zero for staying on the current plan, so the
// model predicts (candidate committed tokens - hold committed tokens). netMin is the
// net token gain over MOVE_W if the slower of the current and previous load regimes
// persisted through the transfer. It is split into persistent, transient and bursty
// components by causal regime history; risk terms project predicted capacity pressure.
function moveFeatureVector(ctx, plan, costSec, pressure) {
  const cur = ctx.current.plan, extra = ctx.extra, prev = ctx.previous || extra
  const n = extra.length, layers = plan.layers, cl = cur.layers
  const sNow = planSpeed(plan, extra), sPrev = planSpeed(plan, prev)
  const sNowC = ctx.current.speed, sPrevC = ctx.current.speedPrev ?? sNowC
  const c = costSec, W = MOVE_W
  const stableN = Math.min(ctx.stable, 24) / 24
  const rs = regimeStats(ctx.history)
  const netNow = (sNow * (W - c) - sNowC * W) / 100
  const netPrev = (sPrev * (W - c) - sPrevC * W) / 100
  const netMin = Math.min(netNow, netPrev)
  // Causal persistence weight: a stable current regime and low recent churn are
  // more likely to persist across the move window. Bursty churn weights extrapolated
  // gains toward zero and guards against one-tick load spikes.
  const calm = Math.max(0, Math.min(1, 1 - rs.vol12 / 0.3))
  const persist = stableN * calm
  const burst = Math.max(0, Math.min(1, (rs.vol12 - 0.25) / 0.08))
  const transient = (1 - persist) * (1 - burst)
  let riskP = 0, riskC = 0, headP = Infinity, headC = Infinity
  for (let i = 0; i < n; i++) {
    const rp = layers[i] - pressure.projCaps[i], rc = cl[i] - pressure.projCaps[i]
    if (rp > 0) riskP += rp
    if (rc > 0) riskC += rc
    headP = Math.min(headP, ctx.caps[i] - layers[i]); headC = Math.min(headC, ctx.caps[i] - cl[i])
  }
  const dRisk = (riskP - riskC) / 16
  const dHeadroom = ((headP === Infinity ? 0 : headP) - (headC === Infinity ? 0 : headC)) / 16
  return [
    netNow * persist, netMin * persist, netNow * transient, netMin * transient,
    netNow * burst, netMin * burst, dRisk, dHeadroom
  ]
}

// Features for forced VRAM moves: rank feasible plans by committed tokens over the
// next MOVE_W seconds (here the current plan is infeasible, so no hold baseline).
function forcedFeatureVector(ctx, plan, costSec, pressure) {
  const extra = ctx.extra, prev = ctx.previous || extra, n = extra.length
  const layers = plan.layers, W = MOVE_W, c = costSec
  const sNow = planSpeed(plan, extra), sPrev = planSpeed(plan, prev), sMin = Math.min(sNow, sPrev)
  let riskP = 0, headP = Infinity, expoProj = 0, conc = 0, psum = 0
  for (let i = 0; i < n; i++) {
    const rp = layers[i] - pressure.projCaps[i]
    if (rp > 0) riskP += rp
    headP = Math.min(headP, ctx.caps[i] - layers[i])
    expoProj += layers[i] * pressure.projLoss[i] / (64 * 12)
    const q = layers[i] / 64; conc += q * q
    psum += pressure.loss[i]
  }
  return [
    sNow / 10, sPrev / 10, sMin / 10, c / W,
    sNow * (W - c) / 100, sPrev * (W - c) / 100,
    riskP / 16, (headP === Infinity ? 0 : headP) / 16, expoProj,
    (layers[0] || 0) / 64, (layers[1] || 0) / 64, (layers[2] || 0) / 64, conc,
    Math.min(ctx.stable, 24) / 24, Math.min(ctx.horizon, 24) / 24, psum / 24
  ]
}

// ---------- teacher behavior used only to collect diverse training states ----------
function chooseTeacher(ctx, list, mode, seed) {
  const cur = ctx.current.plan
  const curNow = ctx.current.speed, curPrev = ctx.current.speedPrev ?? curNow
  if (ctx.forced) {
    let best = list[0], bestGain = -Infinity
    for (const it of list) {
      let gain
      if (mode === 1) gain = it.speedNow
      else {
        const cost = it.move.seconds
        gain = Math.min(it.speedNow * (ctx.horizon - cost) - curNow * ctx.horizon,
          it.speedPrev * (ctx.horizon - cost) - curPrev * ctx.horizon)
      }
      if (gain > bestGain) { bestGain = gain; best = it }
    }
    return best.plan !== cur ? best.plan : null
  }
  if (mode === 2 && rand01(seed, ctx.second, 777) < 0.3) return null
  let best = cur, bestGain = 0
  for (const it of list) {
    if (it.plan === cur) continue
    if (mode === 1) {
      if (it.speedNow > curNow + 1e-9 && it.speedNow > (best === cur ? -Infinity : planSpeed(best, ctx.extra)) + 1e-9) best = it.plan
    } else {
      const cost = it.move.seconds
      const gain = Math.min(it.speedNow * (ctx.horizon - cost) - curNow * ctx.horizon,
        it.speedPrev * (ctx.horizon - cost) - curPrev * ctx.horizon)
      if (gain > bestGain + 1e-8) { bestGain = gain; best = it.plan }
    }
  }
  return best !== cur ? best : null
}

// Train the advantage and forced-plan value models by running the real engine on
// training episodes with a logging teacher. Future frames are used only to compute
// labels, never features; forced states train the separate committed-value model.
function trainMove({ pressure, episodes, rigs, seconds = 90 }) {
  const acc = makeRegression(MOVE_FEATURES.length)
  const accForced = makeRegression(FORCED_FEATURES.length)
  let records = 0, samples = 0, forcedRecords = 0, forcedSamples = 0, moves = 0
  const activeLog = {}, logRigs = {}
  for (const c of Object.keys(rigs)) {
    const base = rigs[c].options
    logRigs[c] = require('./run_live.js').liveRig(profiles, {
      ...base, learned: (ctx, mem) => activeLog[c].decide(ctx, mem)
    })
  }
  for (const { pattern, seed, config } of episodes) {
    const rig = rigs[config]
    const n = rig.options.cards.length
    const frames = generateEpisode(pattern, seed, n, trainingFrame, seconds)
    const caps = frames.map(f => capsForFrame(rig, f))
    const extras = extrasForFrames(frames, rig)
    const recs = []
    const learnedLog = {
      decide(ctx) {
        const pressurePred = pressurePredictFromHistory(ctx.history, ctx.baseCaps, pressure)
        const list = shortlist(ctx, pressurePred.projCaps)
        const mode = (seed + (config === 'mixed' ? 1 : 0)) % 3
        const t = ctx.second - 1
        if (t + MOVE_W <= seconds) {
          const cur = ctx.current.plan
          const cands = []
          if (ctx.forced) {
            for (const it of list) {
              if (it.plan === cur) continue
              cands.push({
                layers: it.plan.layers, ms: it.plan.ms, costSec: it.move.seconds,
                x: forcedFeatureVector(ctx, it.plan, it.move.seconds, pressurePred)
              })
            }
            recs.push({ t, freeSeconds: ctx.freeSeconds, forced: true, cands })
          } else {
            const holdTok = committedTokens(cur.layers, cur.ms, 0, ctx.freeSeconds, t, caps, extras)
            for (const it of list) {
              if (it.plan === cur) continue
              if (moveNetNowGain(ctx, it.plan, it.move.seconds) <= 0) continue // only positive-net candidates can justify a move
              const x = moveFeatureVector(ctx, it.plan, it.move.seconds, pressurePred)
              cands.push({
                layers: it.plan.layers, ms: it.plan.ms, costSec: it.move.seconds, x
              })
            }
            recs.push({ t, freeSeconds: ctx.freeSeconds, forced: false, holdTok, cands })
          }
        }
        return chooseTeacher(ctx, list, mode, seed)
      }
    }
    activeLog[config] = learnedLog
    const session = logRigs[config].session()
    for (let t = 0; t < seconds; t++) session.tick(frames[t])
    const learnedMoves = session.summary().learned
    if (learnedMoves) moves += learnedMoves.moves
    for (const rec of recs) {
      const t = rec.t
      if (rec.forced) forcedRecords++; else records++
      for (const cand of rec.cands) {
        const tok = committedTokens(cand.layers, cand.ms, cand.costSec, rec.freeSeconds, t, caps, extras)
        if (rec.forced) {
          addSample(accForced, cand.x, tok / 100)
          forcedSamples++
        } else {
          addSample(acc, cand.x, (tok - rec.holdTok) / 100)
          samples++
        }
      }
    }
  }
  return {
    moveModel: fitRegression(acc, 0.01), forcedModel: fitRegression(accForced, 0.01),
    records, samples, forcedRecords, forcedSamples, teacherMoves: moves
  }
}

// ---------- inference policy ----------
function createPolicy(model) {
  return function decide(ctx) {
    const pressure = pressurePredictFromHistory(ctx.history, ctx.baseCaps, model.pressure)
    const list = shortlist(ctx, pressure.projCaps, model.shortlist || SHORTLIST)
    if (!list.length) return null
    const cur = ctx.current.plan
    if (ctx.forced) {
      const w = model.forced.weights
      let best = null, bestV = -Infinity
      for (const it of list) {
        if (it.plan === cur) continue
        const x = forcedFeatureVector(ctx, it.plan, it.move.seconds, pressure)
        let v = model.forced.bias || 0
        for (let i = 0; i < w.length; i++) v += w[i] * x[i]
        if (v > bestV) { bestV = v; best = it }
      }
      return best ? { plan: best.plan, reason: 'learned' } : null
    }
    const w = model.move.weights
    let best = null, bestV = -Infinity
    for (const it of list) {
      if (it.plan === cur) continue
      if (moveNetNowGain(ctx, it.plan, it.move.seconds) <= 0) continue
      const x = moveFeatureVector(ctx, it.plan, it.move.seconds, pressure)
      let v = model.move.bias || 0
      for (let i = 0; i < w.length; i++) v += w[i] * x[i]
      if (v > bestV) { bestV = v; best = it }
    }
    if (!best) return null
    const threshold = model.move.threshold || 0
    if (bestV > threshold) return { plan: best.plan, reason: 'learned' }
    return null
  }
}

function trainModel({ profilesObj, configs = ['default', 'mixed'], patterns = trainingPatterns(), seeds = Array.from({ length: 200 }, (_, i) => i + 1), seconds = 90 } = {}) {
  const rigSettings = { default: {}, mixed: { cards: ['3090', 'RX6800', 'A770'] } }
  const rigs = {}
  for (const c of ['default', 'mixed']) rigs[c] = require('./run_live.js').liveRig(profiles, rigSettings[c])
  const pressureEpisodes = [], moveEpisodes = []
  for (const config of configs) {
    for (const pattern of patterns) {
      for (const seed of seeds) {
        pressureEpisodes.push({ config, pattern, seed })
        moveEpisodes.push({ config, pattern, seed })
      }
    }
  }
  const pressure = trainPressure(pressureEpisodes, rigs, seconds)
  const pm = { features: PRESSURE_FEATURES.slice(), weights: pressure.weights, bias: pressure.bias, horizon: PRESSURE_H }
  const moveOut = trainMove({ pressure: pm, episodes: moveEpisodes, rigs, seconds })
  const model = {
    version: 3, pressureH: PRESSURE_H, moveW: MOVE_W,
    pressure: pm,
    move: {
      features: MOVE_FEATURES.slice(), weights: moveOut.moveModel.weights,
      bias: moveOut.moveModel.bias, threshold: 0
    },
    forced: {
      features: FORCED_FEATURES.slice(), weights: moveOut.forcedModel.weights,
      bias: moveOut.forcedModel.bias
    },
    shortlist: { ...SHORTLIST },
    training: {
      episodes: moveEpisodes.length, pressureEpisodes: pressureEpisodes.length,
      pressureSamples: pressure.n, moveSamples: moveOut.samples,
      forcedSamples: moveOut.forcedSamples,
      patterns: patterns.slice(), configs: configs.slice(),
      seedFirst: Math.min(...seeds), seedLast: Math.max(...seeds), seeds: seeds.length
    }
  }
  return {
    model, stats: {
      ...model.training, records: moveOut.records, forcedRecords: moveOut.forcedRecords,
      teacherMoves: moveOut.teacherMoves
    }
  }
}

// Evaluate model vs original live on identical traces. Compact aggregates only.
function evaluateModel(model, { configs = ['default', 'mixed'], patterns = testPatterns(), seeds = Array.from({ length: 240 }, (_, i) => i + 1001), seconds = 90, frameFn = evalFrame } = {}) {
  const rigSettings = { default: {}, mixed: { cards: ['3090', 'RX6800', 'A770'] } }
  const groups = {}, configGroups = {}
  const emptyGroup = () => ({
    n: 0, wins: 0, losses: 0, ties: 0, liveRate: 0, learnedRate: 0, liveTokens: 0, learnedTokens: 0,
    liveMoves: 0, learnedMoves: 0, liveGb: 0, learnedGb: 0,
    pressure: { count: 0, modelAbs: 0, modelSq: 0, naiveAbs: 0, naiveSq: 0 }
  })
  const overall = emptyGroup(), all = []
  function add(bucket, stats, pm, diff) {
    const L = stats.live, M = stats.learned
    bucket.n++
    if (diff > 1e-9) bucket.wins++; else if (diff < -1e-9) bucket.losses++; else bucket.ties++
    bucket.liveRate += L.rate; bucket.learnedRate += M.rate
    bucket.liveTokens += L.tokens; bucket.learnedTokens += M.tokens
    bucket.liveMoves += L.moves; bucket.learnedMoves += M.moves
    bucket.liveGb += L.gb; bucket.learnedGb += M.gb
    bucket.pressure.count += pm.count; bucket.pressure.modelAbs += pm.absModel
    bucket.pressure.modelSq += pm.sqModel; bucket.pressure.naiveAbs += pm.absNaive
    bucket.pressure.naiveSq += pm.sqNaive
  }
  for (const config of configs) {
    const baseRig = require('./run_live.js').liveRig(profiles, rigSettings[config])
    const learnedRig = require('./run_live.js').liveRig(profiles, { ...rigSettings[config], learned: createPolicy(model) })
    for (const pattern of patterns) {
      const g = groups[pattern] ??= emptyGroup()
      const cg = configGroups[config] ??= emptyGroup()
      for (const seed of seeds) {
        const frames = generateEpisode(pattern, seed, baseRig.options.cards.length, frameFn, seconds)
        const caps = frames.map(f => capsForFrame(baseRig, f))
        const session = learnedRig.session()
        for (let t = 0; t < seconds; t++) session.tick(frames[t])
        const stats = session.summary()
        const pm = pressureMetricsEpisode(model, baseRig, frames, caps, seconds)
        const diff = stats.learned.tokens - stats.live.tokens
        add(g, stats, pm, diff); add(cg, stats, pm, diff); add(overall, stats, pm, diff)
        all.push({
          config, pattern, seed, liveRate: stats.live.rate, learnedRate: stats.learned.rate,
          diff, liveMoves: stats.live.moves, learnedMoves: stats.learned.moves
        })
      }
    }
  }
  function finalize(g) {
    const n = g.n, pc = g.pressure.count
    const imp = (m, base) => base > 0 ? 100 * (1 - m / base) : (m === 0 ? 0 : -100)
    const rM = Math.sqrt(g.pressure.modelSq / pc), rN = Math.sqrt(g.pressure.naiveSq / pc)
    return {
      n, wins: g.wins, losses: g.losses, ties: g.ties,
      liveRate: g.liveRate / n, learnedRate: g.learnedRate / n,
      gainPct: 100 * (g.learnedRate / g.liveRate - 1),
      liveTokens: g.liveTokens / n, learnedTokens: g.learnedTokens / n,
      liveMoves: g.liveMoves / n, learnedMoves: g.learnedMoves / n,
      liveGb: g.liveGb / n, learnedGb: g.learnedGb / n,
      pressure: {
        n: pc,
        modelMAE: g.pressure.modelAbs / pc, naiveMAE: g.pressure.naiveAbs / pc,
        modelRMSE: rM, naiveRMSE: rN,
        maeImprovementPct: imp(g.pressure.modelAbs / pc, g.pressure.naiveAbs / pc),
        rmseImprovementPct: imp(rM, rN)
      }
    }
  }
  const outGroups = {}
  for (const k of Object.keys(groups)) outGroups[k] = finalize(groups[k])
  const outConfigs = {}
  for (const k of Object.keys(configGroups)) outConfigs[k] = finalize(configGroups[k])
  all.sort((a, b) => a.diff - b.diff)
  return {
    overall: finalize(overall), byPattern: outGroups, byConfig: outConfigs,
    worstLosses: all.slice(0, 8), bestWins: all.slice(-5).reverse()
  }
}

module.exports = {
  PRESSURE_H, MOVE_W, PRESSURE_FEATURES, MOVE_FEATURES, FORCED_FEATURES, SHORTLIST, GIB,
  trainingPatterns, testPatterns, heldOutPatterns, trainingFrame, evalFrame,
  generateEpisode, capsForFrame, planSpeed, makeRegression, addSample, fitRegression,
  dotModel, pressureFeatureMatrix, pressurePredictFromHistory, pressurePredictFromFeatures,
  trainPressure, pressureMetricsEpisode, shortlist, moveFeatureVector, forcedFeatureVector,
  committedTokens, extrasForFrames, chooseTeacher, regimeStats, recentVolatility, moveNetNowGain, trainMove, createPolicy, trainModel,
  evaluateModel, rand01
}
