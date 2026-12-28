# Predictive asynchronous prefetching

## What was added

- `prefetch.js` — causal proactive wrapper around the frozen `hybrid.createHybrid({gate})` policy.
- `run_prefetch.js` — paired benchmark against the unchanged async hybrid on identical unseen frames.
- `test_prefetch.js` — prefix-causality, safe-prefetch, and disabled-parity tests.
- `prefetch_results.json` — compact result of the single frozen final pass.

No existing file was modified. The frozen gate is `hybrid_gate.json`; the frozen pressure model is
`learned_weights.json`. No retraining or tuning used the final seeds.

## Policy

`createPrefetch({ gate, options })` calls the frozen hybrid decision every tick. It only adds a move
when the hybrid holds (`decide` returns null), the current placement is not forced, and a cooldown has
elapsed since the last move. All inference inputs come from the live `ctx` (current and trailing
`history` observations of frame loads/VRAM, capacities, current plan, previous load vector). No frame
future, seed, pattern name, or generator state is read.

1. **Causal pressure forecast.** Uses the frozen pressure regression
   `learning.pressurePredictFromHistory(ctx.history, ctx.baseCaps, learned_weights.pressure)` which
   predicts maximum capacity loss over the next 6 seconds from causal history features.
2. **Risk detection and false-positive guards.** A prefetch is considered only when the projected
   capacity loss would exceed the current placement's layers (`cur[i] > projCaps[i]`). It additionally
   requires the continuous forecast `pred[i] >= 2.0` and an incremental predicted loss beyond current
   loss plus current headroom of at least `1.0` layers. A random memory jump with no causal precursor
   cannot be reliably anticipated; these strict guards trade recall for avoiding speculative churn.
3. **Safe per-slot union.** Every candidate must fit current capacities and satisfy
   `asyncMigration.unionFits(current.layers, target.layers, caps)` (the true per-slot union of the old
   and incoming contiguous layer intervals). The target must also fit the projected capacities.
   Attempts violating the union are never issued (and are counted defensively).
4. **Slow-split / benefit guard.** The candidate must be no slower than `0.92` of the current speed
   under the current load, and its estimated net tokens over a 12-second horizon (setup/transfer/sync
   split with 0.25 old-placement contention, matching the async hook defaults) must stay within a
   small `0.1` copy-cost loss allowance under both current and previous load vectors. Among candidates
   the score prefers speed net of copy cost. This prevents moving to an unnecessarily slow split when
   pressure is merely forecast.
5. **Churn guards.** Cooldown of 6 seconds after any move/hybrid action, one prefetch decision per
   tick, no prefetch when hybrid already acts, no same-target repeat inside twice the cooldown.
6. **Normal cost charging.** The wrapper returns an ordinary non-forced `{ plan, reason: 'prefetch' }`.
   `live_engine` and the existing `async_migration.createAsyncHook()` defaults charge the copy cost:
   setup/sync tails block; only the transfer overlaps old-placement compute with 0.25 contention;
   forced/staging/pressure/short fallback classification remains the async hook's own logic. The
   wrapper computes its estimated benefit only for the guard and never bypasses these costs.

## Final paired benchmark

`node run_prefetch.js` evaluates two independent sessions (baseline frozen hybrid vs prefetch wrapper)
on identical frames for 2000 distinct 60-second traces from
`learning.evalFrame` over patterns `migration`, `cascade`, `random`, `variable` and 500 new seeds
`110001..110500` on both `default` and `mixed` (3090/RX6800/A770) rigs, i.e. 4000 paired runs.
Both sessions use `liveRig(profiles, ...)` and `async_migration.createAsyncHook()` defaults.

Verification checks unique trace hashes, disjointness against training traces (gate seeds 1..40 and
learned-policy seeds 1..200 from `trainingFrame`) and previous seeds `1001..1240`, `50001..50500`,
`80001..80500`, plus per-run async invariants, safe-union checks of every attempt, and policy/engine
prefetch-count agreement.

Metric definitions:

- **Net reduction in `fallback.forced`** — baseline minus prefetch count of forced fallback moves, with
  percentage of baseline. This is a paired net outcome, not proof that each avoided event was prevented.
- **Forced GB** — sum of learned move `gb` on ticks with reason `VRAM` for each side, and its net change.
- **Prefetch attempts / extra moves / GB** — wrapper attempts and totals; extra moves/GB are prefetch
  total moves/GB minus baseline total moves/GB over the same paired runs.
- **Mid-copy pressure** — `fallbacks.pressure` count from the async hook (frame changed mid-copy so
  old/union placement no longer fits); baseline vs prefetch.
- **Rates** — corrected async rates from `summary.async.rate` (baseline and prefetch), i.e. async
  tokens divided by 60 seconds. Invariant checks verify absolute rate equals async tokens / seconds
  (`maxRateError`) and that the independent original async baseline matches `12.769658` tok/s.
- **Throughput gain** — from total tokens: `100 * (prefetchTokens / baselineTokens - 1)`.
- **Wins/ties/losses** — paired runs by prefetch token total >, =, < baseline total.
- **Paired forced-tick differences** (stored under `confirmedAvoidance` in the JSON for compatibility)
  — tick-level paired difference where the baseline had a `VRAM` forced-move tick and the prefetch
  run did not after a prefetch move. These count timing/schedule differences between two diverging
  trajectories, **not confirmed causal avoidance**; they are reported separately from net reduction.

## Tests

`node --test test_prefetch.js` covers:

- **Prefix causality** — a prefix run of the policy (including a prefetch attempt) matches the full
  run tick-for-tick in learned/async outputs and attempts; altering frames only after the prefix
  does not change prefix decisions or attempts.
- **Safe prefetch** — every attempt has a safe per-slot union, fits current and projected caps, obeys
  the slow-split guard, is executed as a normal non-forced prefetch move with no staging/forced
  fallback at start, and the existing async hook charges setup/sync/overlapped contention with exact
  token accounting.
- **Disabled parity** — `createPrefetch({ gate, options: { enabled: false } })` produces tick-for-tick
  identical learned and async outputs and summaries to plain frozen `hybrid.createHybrid({ gate })`.

## Final results (single frozen pass)

Verification passed: 2000/2000 unique trace hashes, 0 overlap with training hashes (996 compared) and
0 overlap with previous test seeds (4962 hashes compared across the three ranges), 4000 paired runs.
Checks passed: all 445 prefetch attempts had safe unions and fit current/projected caps, 0 union
violations, prefetch reason ticks matched attempts exactly, async invariants and time accounting
matched, baseline parity error 0, absolute async rate equals async tokens / seconds (`maxRateError`
0), and the independent original async baseline rate matches `12.769658` tok/s
(`baselineAsyncRateError` 3.71e-7).

Corrected async rates are shown per group below (baseline -> prefetch, tok/s); all rig x pattern
rates are likewise corrected in `prefetch_results.json`. Overall net outcome was effectively neutral
to slightly negative (honest negative result):

| Group | Async rate base -> prefetch (tok/s) | Token gain | W/T/L | `fallback.forced` baseline -> prefetch (net, %) | Forced GB baseline -> prefetch | Attempts | Extra moves / GB | Mid-copy pressure | Paired forced-tick differences (timing) |
|---|---:|---:|---:|---|---|---:|---|---:|---:|
| overall | 12.769658 -> 12.765561 | -0.032% | 123/3611/266 | 9338 -> 9337 (+1, +0.01%) | 71776.8 -> 71871.5 (+94.7 worse) | 445 | +492 / +2350.39 | 145 -> 142 | 26 |
| default rig | 12.780451 -> 12.776273 | -0.033% | 49/1786/165 | 5439 -> 5436 (+3, +0.06%) | 35976.6 -> 36009.3 | 245 | +287 / +962.37 | 45 -> 44 | 18 |
| mixed rig | 12.758866 -> 12.754849 | -0.032% | 74/1825/101 | 3899 -> 3901 (-2, -0.05%) | 35800.2 -> 35862.3 | 200 | +205 / +1388.03 | 100 -> 98 | 8 |
| migration | 12.035577 -> 12.035202 | -0.003% | 2/993/5 | 1431 -> 1430 (+1, +0.07%) | 12381.8 -> 12379.6 | 7 | +8 / +76.21 | 21 -> 21 | 1 |
| cascade | 13.367659 -> 13.361450 | -0.046% | 43/858/99 | 2428 -> 2426 (+2, +0.08%) | 18060.7 -> 18058.5 | 164 | +197 / +836.08 | 104 -> 103 | 7 |
| random | 12.461598 -> 12.456181 | -0.043% | 65/822/113 | 3435 -> 3438 (-3, -0.09%) | 25822.8 -> 25899.5 | 207 | +210 / +972.16 | 6 -> 5 | 15 |
| variable | 13.213798 -> 13.209410 | -0.033% | 13/938/49 | 2044 -> 2043 (+1, +0.05%) | 15511.6 -> 15533.9 | 67 | +77 / +465.94 | 14 -> 13 | 3 |

Interpretation: the strict causal guards reduced speculative churn to 445 attempts across 4000 runs
and produced 26 paired tick-level forced-move differences, but these 26 are timing/schedule changes
between diverging trajectories rather than confirmed causal avoidance. They did not translate into a
meaningful net reduction in `fallback.forced` (1 count overall), and forced GB was slightly higher.
Extra moves/GB and a small throughput loss (-0.032%) outweigh the few paired differences. The
pressure model does not reliably anticipate new random memory-epoch jumps; a looser guard tested
during small dev validation caused many false positives and worse throughput/forced counts, so it was
rejected. The test's disabled-parity and safe-prefetch invariants still hold; see
`prefetch_results.json` for the complete compact breakdown including all rig x pattern cells.
