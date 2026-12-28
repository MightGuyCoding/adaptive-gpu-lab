'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')

const { replayFine } = require('./replay_fine.js')
const { liveRig, profiles } = require('./run_live.js')
const fineMigration = require('./fine_migration.js')
const asyncMigration = require('./async_migration.js')
const hybrid = require('./hybrid.js')
const telemetry = require('./telemetry.js')
const costAware = require('./cost_aware.js')
const gate = require('./hybrid_gate.json')

const plain = x => JSON.parse(JSON.stringify(x))

function expectedRecord(tick, total) {
  const a = tick.async
  const pending = a.pending
  return {
    layers: a.committed.slice(),
    target: pending ? pending.target.slice() : null,
    remaining: pending ? pending.remaining : 0,
    reason: tick.learned.reason,
    moved: tick.learned.moved,
    gb: tick.learned.gb,
    tokens: a.tokens,
    total,
    overlap: a.overlap,
    forced: tick.learned.moved > 0 && tick.learned.reason === 'VRAM',
    fallbacks: a.fallback.slice()
  }
}

function directReplay({ cards, pattern, seed, link, contention, mode, extraMs }) {
  const frames = telemetry.generateTestEpisode(pattern, seed, cards.length, 60)
  const baselineRig = liveRig(profiles, {
    cards: cards.slice(),
    link,
    decisionMs: 2,
    learned: hybrid.createHybrid({ gate }).decide,
    asyncHook: asyncMigration.createAsyncHook({ contention })
  })
  const candidatePolicy = mode === 'adaptive'
    ? fineMigration.createAdaptiveFine({ gate, costOptions: fineMigration.DEFAULT_COST_OPTIONS })
    : /^cap/.test(mode)
      ? fineMigration.createCappedFine({
          gate,
          cap: Number(mode.slice(3)),
          costOptions: fineMigration.DEFAULT_COST_OPTIONS
        })
      : costAware.createCostAware({
          gate,
          options: {
            ablation: {
              forcedOverride: mode[4] === '1',
              voluntaryVeto: mode[5] === '1',
              prefetch: mode[6] === '1'
            }
          }
        })
  const candidateRig = liveRig(profiles, {
    cards: cards.slice(),
    link,
    decisionMs: 2 + extraMs,
    learned: candidatePolicy.decide,
    asyncHook: asyncMigration.createAsyncHook({ contention })
  })
  const bs = baselineRig.session(), cs = candidateRig.session()
  let bt = 0, ct = 0
  const out = []
  for (const frame of frames) {
    const b = bs.tick(frame), c = cs.tick(frame)
    bt += b.async.tokens
    ct += c.async.tokens
    out.push({
      second: b.second,
      frame: b.frame.map(x => x.slice()),
      caps: b.caps.slice(),
      base: expectedRecord(b, bt),
      candidate: expectedRecord(c, ct)
    })
  }
  return {
    initial: baselineRig.initial.layers.slice(),
    frames: out,
    base: bs.summary().async,
    candidate: cs.summary().async
  }
}

test('replay matches direct original liveRig runs for adaptive and capped modes', () => {
  const cases = [
    { cards: ['3090', '3060', '3060'], pattern: 'telemetry_mix', seed: 1500003, link: 12, contention: 0.25, mode: 'adaptive', extraMs: 0 },
    { cards: ['3090', '3060', '3060'], pattern: 'cycle_burst', seed: 77, link: 6, contention: 0.4, mode: 'cap2', extraMs: 0.5 }
  ]
  for (const opts of cases) {
    const actual = replayFine(opts)
    const expected = plain(directReplay(opts))
    assert.equal(actual.frames.length, 60)
    assert.deepEqual(actual, expected)
    assert.deepEqual(Object.keys(actual), ['initial', 'frames', 'base', 'candidate'])
    assert.deepEqual(Object.keys(actual.frames[0].base), [
      'layers', 'target', 'remaining', 'reason', 'moved', 'gb',
      'tokens', 'total', 'overlap', 'forced', 'fallbacks'
    ])
  }
})

test('pending copies report committed placement separately from pending target', () => {
  const opts = { cards: ['3090', '3060', '3060'], pattern: 'random', seed: 1500003, link: 12, contention: 0.25, mode: 'adaptive', extraMs: 0 }
  const replay = replayFine(opts)
  const direct = directReplay(opts)
  const pending = replay.frames.filter(f => f.candidate.target !== null)
  assert.ok(pending.length > 0, 'expected at least one pending candidate copy')
  let sawDivergence = false
  for (let i = 0; i < replay.frames.length; i++) {
    const f = replay.frames[i].candidate
    const d = direct.frames[i].candidate
    if (f.target === null) {
      assert.equal(f.remaining, 0)
    } else {
      assert.ok(f.remaining > 0)
      assert.deepEqual(f.target, d.target)
      if (JSON.stringify(f.layers) !== JSON.stringify(f.target)) sawDivergence = true
    }
    assert.deepEqual(f.layers, d.layers)
  }
  assert.ok(sawDivergence, 'expected committed layers to differ from target while pending')
  assert.ok(replay.candidate.pendingSeconds >= 0)
})

test('pending target equals rig destination while committed equals async tracker', () => {
  const opts = { cards: ['3090', '3060', '3060'], pattern: 'random', seed: 1500003, link: 12, contention: 0.25, mode: 'adaptive', extraMs: 0 }
  const replay = replayFine(opts)
  const frames = telemetry.generateTestEpisode(opts.pattern, opts.seed, opts.cards.length, 60)
  const policy = fineMigration.createAdaptiveFine({ gate, costOptions: fineMigration.DEFAULT_COST_OPTIONS })
  const rig = liveRig(profiles, {
    cards: opts.cards,
    link: opts.link,
    decisionMs: 2,
    learned: policy.decide,
    asyncHook: asyncMigration.createAsyncHook({ contention: opts.contention })
  })
  const session = rig.session()
  let sawPending = false
  for (let t = 0; t < 60; t++) {
    const tick = session.tick(frames[t])
    const rec = replay.frames[t].candidate
    assert.deepEqual(rec.layers, tick.async.committed)
    if (tick.async.pending) {
      sawPending = true
      assert.deepEqual(rec.target, tick.async.pending.target)
      assert.deepEqual(rec.target, tick.learned.layers)
      assert.equal(rec.remaining, tick.async.pending.remaining)
      // liveRig's plan is already the destination; it must not be used as committed.
      const diff = tick.async.committed.some((n, i) => n !== tick.learned.layers[i])
      if (diff) assert.notDeepEqual(rec.layers, tick.learned.layers)
    } else {
      assert.equal(rec.target, null)
      assert.equal(rec.remaining, 0)
    }
  }
  assert.ok(sawPending)
})

test('weight format changes capacity for both policies and preserves Q8 defaults', () => {
  const common={mode:'uncapped',pattern:'app_churn',seed:2000001}
  const runs=[0,1,2].map(quant=>replayFine({...common,quant}))
  assert.deepEqual(runs[2],replayFine(common))
  for(const run of runs)assert.equal(run.candidate.tokens,run.base.tokens)
  assert.ok(runs[0].frames[0].caps[0]>runs[1].frames[0].caps[0])
  assert.ok(runs[1].frames[0].caps[0]>runs[2].frames[0].caps[0])
  assert.throws(()=>replayFine({quant:3}),/weight format/)
})

test('offline migration lab runs Q8, Q5, the mixed rig and playback controls', () => {
  const html=require('node:fs').readFileSync('Migration Lab.html','utf8')
  const scripts=[...html.matchAll(/<script>([^]*?)<\/script>/g)].map(m=>m[1])
  assert.equal(scripts.length,2)
  const nodes={}
  const document={getElementById:k=>nodes[k]??={value:'',innerHTML:'',setAttribute(){},
    checkValidity:()=>true,selectedOptions:[{textContent:'Adaptive sizing'}]}}
  for(const [key,value] of Object.entries({scope:'overall',mode:'adaptive',seed:'1500003',
    pattern:'telemetry_mix',link:'12',contention:'0.25',extraMs:'0',quant:'2'}))
    document.getElementById(key).value=value
  require('node:vm').runInNewContext(scripts.join('\n'),{document,clearInterval})
  assert.equal(nodes.error.hidden,true,nodes.error.textContent)
  const initial=nodes.metrics.innerHTML
  nodes.step.onclick()
  assert.equal(nodes.second.textContent,'1 / 60 s')
  nodes.quant.value='1'
  nodes.quant.oninput()
  nodes.run.onclick()
  assert.equal(nodes.error.hidden,true,nodes.error.textContent)
  assert.notEqual(nodes.metrics.innerHTML,initial)
  assert.ok(nodes.metrics.innerHTML.includes(replayFine({quant:1}).candidate.rate.toFixed(3)))
  nodes.mixedRig.onclick()
  assert.equal(nodes.error.hidden,true,nodes.error.textContent)
  assert.match(nodes.slots.innerHTML,/A770/)
})

test('validates settings and accepts every documented mode', () => {
  const modes = ['adaptive', 'cap1', 'cap2', 'cap4', 'cap8', 'cap16', 'uncapped']
  for (let i = 0; i < 8; i++) modes.push('abl_' + i.toString(2).padStart(3, '0'))
  for (const mode of modes) {
    const r = replayFine({ mode })
    assert.equal(r.frames.length, 60)
    assert.equal(r.frames[0].second, 1)
    assert.equal(r.frames[59].second, 60)
    assert.equal(typeof r.base.tokens, 'number')
    assert.equal(typeof r.candidate.tokens, 'number')
  }

  const bad = [
    null,
    [],
    { cards: [] },
    { cards: '3090' },
    { cards: ['3090', 'NOPE'] },
    { pattern: 'not_a_pattern' },
    { seed: 1.5 },
    { seed: -1 },
    { seed: NaN },
    { link: 0 },
    { link: -2 },
    { link: Infinity },
    { contention: -0.01 },
    { contention: 1.01 },
    { contention: NaN },
    { mode: 'cap3' },
    { mode: 'abl_1000' },
    { mode: 'abl_12' },
    { mode: 'fixed' },
    { extraMs: -1 },
    { extraMs: NaN },
    { extraMs: 998 },
    { extraMs: Infinity }
  ]
  for (const opts of bad) assert.throws(() => replayFine(opts))

  // abl_000 turns all cost-aware components off, so it matches frozen hybrid.
  const off = replayFine({ mode: 'abl_000' })
  assert.deepEqual(off.frames.map(f => f.candidate), off.frames.map(f => f.base))
  assert.equal(off.candidate.tokens, off.base.tokens)

  // extraMs changes only the candidate's decision time, not the baseline.
  const r0 = replayFine({ mode: 'cap2', extraMs: 0 })
  const r1 = replayFine({ mode: 'cap2', extraMs: 0.5 })
  assert.deepEqual(r1.frames.map(f => f.base), r0.frames.map(f => f.base))
  assert.deepEqual(r1.base, r0.base)
  assert.notDeepEqual(r1.candidate, r0.candidate)
})

test('is deterministic, plain JSON, and free of shared external state', () => {
  const opts = { cards: ['3090', 'RX6800', 'A770'], pattern: 'app_churn', seed: 42, link: 24, contention: 0.35, mode: 'cap4', extraMs: 0.25 }
  const a = replayFine(opts)
  const b = replayFine(opts)
  assert.deepEqual(a, b)
  assert.deepEqual(a, plain(a))
  assert.equal(Object.getPrototypeOf(a), Object.prototype)
  assert.equal(Object.getPrototypeOf(a.base), Object.prototype)
  assert.equal(Object.getPrototypeOf(a.candidate), Object.prototype)
  assert.equal(Object.getPrototypeOf(a.frames[0].candidate), Object.prototype)
  assert.equal(typeof a.candidate.tokens, 'number')
  assert.equal(typeof a.candidate.rate, 'number')
  assert.equal(typeof a.candidate.movesStarted, 'number')
  assert.ok(a.frames.every((f, i) => f.base.total >= 0 && f.candidate.total >= 0 && f.second === i + 1))

  // Mutating a returned value must not affect later calls.
  a.frames[0].candidate.layers[0] += 99
  a.frames[0].candidate.fallbacks.push('mutated')
  a.candidate.tokens = -1
  a.frames.length = 0
  assert.deepEqual(replayFine(opts), b)
})
