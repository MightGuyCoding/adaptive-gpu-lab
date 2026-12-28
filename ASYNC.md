# Asynchronous GPU layer migration (offline simulator)

Node-only extension of the causal decode simulator. It adds a second, double-buffered
migration model that runs alongside the frozen blocking schedule in the **same**
`liveRig` session, so scheduling decisions and copy durations are identical to the
baseline. No packages, network, retraining, or changes to `hybrid.js` / `learning.js`.

## Files

- `live_engine.js` — minimal optional hook only: `options.asyncHook` factory is called per
  session, receives a per-tick snapshot after the `learned` baseline result, and its
  `summary()` is exposed as `summary.async`. Default behavior without the hook is unchanged.
- `async_migration.js` — double-buffer state machine, per-slot layer-identity union check,
  copy phase split, fallbacks, tracking/statistics.
- `run_async.js` — single-pass benchmark on new unseen workloads, hash verification, compact
  `async_results.json`.
- `test_async.js` — unit/integration tests (`node --test test_async.js`).
- `async_results.json` — benchmark output produced by `node run_async.js`.

## Model

Baseline copy cost is unchanged: `C = setupMs/1000 + traffic * per / link`, where `traffic`
uses the engine's existing `moveCost` / `moves(from, to)` (including `policy:'experimental'`
mixed-rig cross-vendor/backend hops = 2). The async model splits that same duration `C`:

1. **Head setup**: `min(C, setupMs/1000)` seconds, blocking (no compute).
2. **Transfer window**: `C - setup - sync`, overlapped with decode on the **OLD committed
   placement** at current frame load, with throughput `oldSpeed * (1 - contention)`.
   `contention` is the fraction of compute throughput lost during overlap (`0..1`).
3. **Sync tail**: `min(remaining, syncMs/1000)` seconds, blocking, reserved for atomic
   synchronization at completion. Default `syncMs = 10`, `contention = 0.25`.

Total copy wall time is exactly `C` (setup + transfer + sync = `C`). If setup+sync consume
the whole copy (`transfer <= 0`), the move uses a blocking transfer (`fallback.short`, 0
occurrences in the benchmark). Decode switches atomically to the new placement only when the
entire copy (including sync tail) completes. Setup/sync, decision-check overhead, and paused
ticks never compute.

### Tick-by-tick state

- `committed` placement stays on the old plan across ticks while a job is pending; the
  pending job tracks its own phase (`setup` / `transfer` / `sync` / `blocking`) and remaining
  time. `pendingSeconds > 0` and `pending.target` expose pending state until completion.
- The baseline's `state.plan` switches immediately, but its blocking `pending` and the async
  job start at the same wall-clock point and have the same duration `C`, so both finish at
  the same time. Only the safe middle transfer window adds decode; outside copy windows the
  async model computes on the same plan as baseline.
- Time categories per tick (`overlapSeconds`, `freeComputeSeconds`, `setupSeconds`,
  `syncSeconds`, `fallbackBlockingSeconds`, `checkSeconds`, `pauseSeconds`) sum to one tick.
  No interval is counted twice.
- Identity checked in tests/benchmark: `asyncTokens == baselineTokens + overlapTokens`
  (maximum error 0 in the 4000-run pass), and the zero-overlap control matches blocking
  hybrid tokens exactly.

### Memory safety and fallbacks

Per-slot VRAM feasibility uses the **union of old and incoming contiguous layer intervals**
per slot, not `max(old, new)` and not a simple sum:

- layers are contiguous across slots; for slot `i`, old range `[a,b)` and incoming new range
  `[c,d)` give union length `old_i + new_i - overlap_i`.
- Example: old `[10,10,0]` and new `[8,8,4]` have union `[10,12,4]`: slot 1 needs 12 layers,
  while `max` would claim only 10. The extra layers are genuine partial-overlap residents.
- If the union exceeds current `caps` on any slot, async double buffering is unsafe and the
  move falls back to the existing blocking transfer.

Fallback reasons (per migration event, when overlap is enabled):

- `forced`: baseline move is forced by VRAM (old plan no longer fits current caps) — existing
  blocking transfer used.
- `staging`: per-slot union of old + incoming layers does not fit current `caps` — blocking.
- `pressure`: during an active async copy, a later frame makes the old placement or the
  old+incoming staging union infeasible; the remaining copy is converted to blocking and no
  further overlap compute occurs on an infeasible split.
- `short`: setup + sync leave no transfer window; blocking. (Not needed at default settings.)

Existing pauses (`!fastest`, no placement fits current caps) are respected: no async compute
and wait time is accounted. Mixed link costs are taken directly from the engine's `moves`
function, so hop costs are not reimplemented.

### KV update simplification (important)

This simulator intentionally charges only **weight/layer copy traffic** via `moveCost`.
KV cache update/transfer for relocated layers is simplified away: it is assumed to be
lazy/rebuilt/free at the atomic switch, with no extra bytes, no extra latency, and no
bandwidth contention beyond the scalar `contention` penalty on decode. A real implementation
would need to migrate or invalidate KV pages for moved layers, which adds copy traffic,
reduces the safe overlap window, and can lower the benefit; results here are an upper-bound
style model, not a hardware guarantee. The sync tail is a fixed configurable reservation
(`syncMs`) carved out of the unchanged copy duration, representing the blocking
synchronization/memory-visibility tail before switching.

## Benchmark

Command: `node run_async.js` (one pass, no tuning, frozen `hybrid.createHybrid({gate})`
via the `liveRig` learned callback; gate from `hybrid_gate.json`; no retraining).

- 2000 new workloads: 4 patterns (`migration`, `cascade`, `random`, `variable`) x 500 seeds
  (`80001..80500`), 60 s each, generated with `learning.evalFrame`.
- Hash verification: 2000/2000 unique hashes; overlap with training = 0
  (996 unique training prefix hashes compared at 60 s); overlap with previous
  `50001..50500` tests = 0 (2000 hashes).
- Two rigs: default `3090 / 3060 / 3060`, mixed `3090 / RX6800 / A770`.
- 4000 paired comparisons vs blocking hybrid for the primary variant; 20,000 variant
  comparisons total across sensitivity variants, all in the same sessions.
- Primary variant: `overlap: true`, `contention: 0.25`, `syncMs: 10`.

### Primary results (`contention = 0.25`, `syncMs = 10`)

| Scope | Throughput ratio | Wins / Ties / Losses | Overlap (s/run) | Fallbacks forced / staging / pressure / short |
|---|---:|---:|---:|---|
| Overall (4000) | 1.022291 (+2.23%) | 3633 / 367 / 0 | 2.712709 | 9270 / 1771 / 129 / 0 |
| default rig | 1.018555 (+1.86%) | 1935 / 65 / 0 | 2.094639 | 5362 / 1135 / 37 / 0 |
| mixed rig | 1.026055 (+2.61%) | 1698 / 302 / 0 | 3.330779 | 3908 / 636 / 92 / 0 |
| migration | 1.024317 (+2.43%) | 911 / 89 / 0 | 2.923920 | 1442 / 306 / 31 / 0 |
| cascade | 1.032760 (+3.28%) | 968 / 32 / 0 | 3.930143 | 2428 / 518 / 69 / 0 |
| random | 1.018090 (+1.81%) | 925 / 75 / 0 | 2.321456 | 3308 / 603 / 10 / 0 |
| variable | 1.013750 (+1.38%) | 829 / 171 / 0 | 1.675316 | 2092 / 344 / 19 / 0 |

Moves per run overall: 5.705 started, 2.945 async, 2.760 blocking. Full rig x pattern
breakdown is in `async_results.json` (`primary.byRigPattern`).

### Sensitivity to contention and zero-overlap control

| Variant | Overall ratio | default rig | mixed rig | Wins / Ties / Losses | Overlap (s/run) |
|---|---:|---:|---:|---:|---:|
| contention 0.00 | 1.029721 | 1.024739 | 1.034740 | 3633 / 367 / 0 | 2.712709 |
| contention 0.25 (primary) | 1.022291 | 1.018555 | 1.026055 | 3633 / 367 / 0 | 2.712709 |
| contention 0.50 | 1.014861 | 1.012370 | 1.017370 | 3633 / 367 / 0 | 2.712709 |
| contention 0.75 | 1.007430 | 1.006185 | 1.008685 | 3633 / 367 / 0 | 2.712709 |
| zero overlap control | 1.000000 | 1.000000 | 1.000000 | 0 / 4000 / 0 | 0.000000 |

Zero-overlap control has no async moves, zero overlap time, and exactly matches blocking
hybrid tokens. Under contention the overlap window and fallbacks are identical; only the
added overlap tokens scale linearly with `1 - contention`. Ties occur when a run has no
safe overlap at all; losses are zero because the model only adds nonnegative decode during
copy time and never stretches copy durations.

### Checks

- `maxInvariantError = 0`, `maxBaselineParityError = 0`, `maxTimeAccountingError = 0`,
  `moveCountMismatch = 0`, `zeroOverlapMaxTokenDiff = 0`.
- `pendingAtEndPrimary = 78` runs still had an async copy pending at t = 60 s; committed and
  pending state are tracked across ticks, so this is expected and not a failure.
- Tests: `node --test test_async.js` covers layer-identity union vs max, setup/sync tail
  split, multi-second copy across ticks, atomic committed/pending switch, no double
  counting, contention monotonicity, staging/forced/pressure fallbacks, mixed hop costs,
  pauses, and parity with the original frozen hybrid + zero-overlap control.

## Honest interpretation

Gain is modest (+2.23% overall at 25% contention, range +1.38% to +3.28% by pattern) because
many migrations are forced VRAM moves or lack enough per-slot union staging space, and copy
jobs are often short. The mixed rig gains more because cross-vendor/backend hops double copy
traffic, creating more overlap time, and its larger caps admit more double-buffering.
The result is intentionally a simulator model, with the KV simplification above; real
throughput would depend on KV migration strategy and hardware contention far beyond this
scalar contention knob.
