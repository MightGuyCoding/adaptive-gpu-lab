# Fine-grained GPU migration and ablation study

**Adaptive sizing increased simulated throughput by 1.09% over the frozen asynchronous hybrid.** The best fixed limit was eight layers. Adaptive sizing improved throughput on both rigs and in all five workload families. Keep the current scheduler as the default until the extra cost of searching for smaller placements has been measured on hardware.

## Transfer size

The comparison uses 2,000 distinct 60-second traces across two rigs. Each rate is the total token count divided by 240,000 simulated seconds. Gains use ratios of total tokens, with each run given the same duration. A reversal counts a layer returning to its previous GPU within five seconds. Some reversals are necessary.

| Limit per decision | Tokens/s | Gain | Moves | GB transferred | Forced moves | Reversed layers | Forced exceptions to limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current hybrid | 8.8566 | — | 83,684 | 274,219 | 65,993 | 91,504 | — |
| 1 layer | 8.7828 | −0.833% | 107,009 | 142,854 | 56,687 | 22,002 | 28,937 |
| 2 layers | 8.8562 | −0.004% | 99,990 | 177,807 | 59,816 | 36,389 | 14,351 |
| 4 layers | 8.8878 | +0.353% | 93,233 | 218,120 | 62,533 | 55,532 | 5,979 |
| 8 layers | 8.9043 | +0.539% | 88,307 | 248,467 | 64,799 | 73,648 | 1,750 |
| 16 layers | 8.8843 | +0.313% | 85,483 | 265,886 | 65,794 | 86,804 | 349 |
| Adaptive | 8.9533 | +1.092% | 85,606 | 252,512 | 68,612 | 71,536 | — |

Adaptive sizing split 14,242 proposals. It won 2,874 comparisons, tied 796 and lost 330. It moved 7.92% fewer GB and reversed 21.82% fewer layers, despite starting 2.30% more transfers and making 3.97% more forced moves. The smallest fixed limit moved the least data but paid setup costs more often. A layer is the minimum migration unit. Limits govern layer ownership changes per decision, not PCIe packet sizes.

| Test group | Adaptive vs hybrid |
|---|---:|
| RTX 3090 and two RTX 3060s | +0.951% |
| RTX 3090, RX 6800 and Arc A770 | +1.230% |
| Random load | +0.434% |
| KV cache resets | +0.810% |
| Application turnover | +1.228% |
| Cycles and bursts | +1.750% |
| Mixed telemetry | +1.674% |

## What caused the cost-aware slowdown?

All eight combinations of the three switches were tested separately from transfer sizing. For each component we paired runs with the other two switches held fixed, pooling token totals across four pairs per workload and rig.

| Component enabled | Effect across matched pairs | Effect when enabled alone |
|---|---:|---:|
| Override the destination under forced memory pressure | −4.609% | −4.866% |
| Veto voluntary moves | −0.094% | −0.405% |
| Predictive prefetch | +0.092% | +0.017% |

The destination override alone increased traffic from 274,219 to 375,897 GB. The full cost-aware engine lost 4.592%. Effects interact and should not be added. The migration wrapper uses the frozen hybrid proposal as its target. Combining adaptive sizing with every ablation was outside this experiment.

## Reproduce and verify

Run these commands from the project root with Node.js.

```powershell
node --test test_cost.js test_fine.js
node run_fine.js
node verify_fine.js
```

DeepSeek implemented the scheduler and factorial benchmark in OpenCode. Development probes used seeds 1500001 and 1500002. The final replay excludes both, using 1500003 through 1500402. Five synthetic families and two rigs give 4,000 paired cases. The 16 policies include two parity controls. All 64,000 sessions passed the accounting checks, including zero suppressed mandatory moves and zero unexplained cap violations. Independent worker threads process disjoint seeds and combine unrounded totals.

The paired verification groups all ten observations for each seed together. The approximate simultaneous 95% interval for the adaptive gain is +1.03% to +1.15% using a ratio standard error and a Bonferroni correction over six sizing comparisons. This measures variation within the simulated workloads only. It does not cover hardware-model error or different workload mixes.

The simulator assumes 25% compute contention while copying and a 10 ms synchronization tail. It simplifies KV-cache synchronization and uses the existing decision charge. Extra CPU search time is unpriced. The results do not establish a hardware speedup.

## Files

- `cost_aware.js` — added independent ablation toggles under
  `options.ablation = { forcedOverride, voluntaryVeto, prefetch }`; defaults are
  all `true`, so default behaviour is unchanged. `forcedOverride=false` returns the
  frozen hybrid decision on mandatory ticks but still records the actual forced move
  in churn/veto history. `voluntaryVeto=false` accepts all voluntary hybrid moves.
  `prefetch=false` skips predictive prefetch. All three false reproduces the frozen
  hybrid baseline tick for tick.
- `fine_migration.js` — separate fine-grained migration wrapper around frozen
  `hybrid.createHybrid({ gate })`:
  - On each tick (no stored schedule, no future information) it asks the frozen
    hybrid for its proposal.
  - For a proposal moving `D` layer owners with `D > cap` in fixed-cap mode, it
    searches `ctx.available` for feasible placements whose layer ownership is
    monotone toward the proposed target (`pathInfo`: every changed layer goes
    straight to its target slot, no layer that already matches target moves, and
    every move strictly reduces ownership distance to target). Fixed-cap choice
    takes the largest progress `<= cap`, tie-breaking by current speed, lower copy
    seconds, lower GB, then deterministic plan key. `D <= cap` returns the hybrid
    proposal directly without scanning candidates.
  - Uncapped mode returns the frozen hybrid proposal unchanged (parity check).
  - Adaptive mode receives `cap=Infinity` from its factory but still evaluates
    all feasible on-path intermediate placements plus the full target. It scores
    each with the frozen cost model's `moveTokens` over the current causal
    `ctx.horizon` using actual `ctx.moveCost(p).seconds` (setup + link traffic GB),
    split setup/sync/contention, and chooses the highest predicted token net over
    holding current. No generator, seed or future frame is read.
  - Copy cost, bytes, setup/sync, contention and overlap all remain charged by the
    unmodified `liveRig` engine and `async_migration` tracker.
  - Mandatory pressure (`ctx.forced`) is never suppressed. If no on-path split
    fits the cap, the engine chooses the minimum actually feasible ownership
    transfer among `ctx.available` and records `overflow` and
    `overflowLayers` (and `forcedOverflows`).
- `run_fine.js` — full benchmark runner. 2000 new 60s traces:
  `telemetry.generateTestEpisode` over all 5 `TEST_PATTERNS` x 400 seeds
  `1500003..1500402`, on both default (`3090,3060,3060`) and mixed
  (`3090,RX6800,A770`) rigs. 16 policies with independent state per policy per
  trace and reused rigs (one `liveRig` per policy per rig; new policy + session +
  churn tracker per trace). Saves `fine_results.json` and per-trace paired token
  totals `fine_traces.csv`.
- `test_fine.js` — unit tests (`node --test test_fine.js`) covering toggles/default
  parity, forced-move history recording, cap feasibility and forced overflow,
  adaptive splitting with `cap=Infinity`, async accounting/time/token/move
  invariants, and prefix causality for every policy.
- `fine_results.json` — full benchmark results by policy, rig, pattern, rig x
  pattern and overall, plus verification and ablation factorial paired contrasts.

## Policies benchmarked

- `hybrid`: frozen `hybrid.createHybrid({ gate })` default baseline.
- `abl_000` .. `abl_111`: all 8 binary combinations of cost-aware components
  (bit order F V P: forced destination override, voluntary veto, predictive
  prefetch). `abl_000` should equal `hybrid`; `abl_111` is full default cost-aware.
- `fine_cap1`, `fine_cap2`, `fine_cap4`, `fine_cap8`, `fine_cap16`: fixed
  per-decision ownership-change caps.
- `fine_uncapped`: uncapped fine wrapper (same as frozen hybrid).
- `fine_adaptive`: causal economic size choice.

## Metrics

- Throughput: `summary.async.tokens` and `summary.async.rate` per independent
  session; paired wins/ties/losses and mean paired token/pct differences vs
  `hybrid`, with per-trace standard errors.
- Moves (`summary.async.movesStarted`), GB (`summary.async.gb`), forced
  fallback count (`summary.async.fallbacks.forced`), forced decisions.
- Caps/overflow: configured cap, total/per-run overflow decisions, overflow layer
  excess, forced overflows, split/direct moves, proposed moves, cap violations (0).
- Actual moved layers: engine accounting `summary.async.layersMoved` and churn
  tracker `changedLayers`; layer-ownership reversal layers/moves within 5s starting
  from `rig.initial.layers` via `run_cost.createChurnTracker(initial, 5)`.
- Verification: 2000 eval trace hashes unique and disjoint from training traces,
  old training traces, prior test seeds `900001..900400` and
  `1200001..1200400`.

## Unit tests

`node --test test_fine.js`: 5 tests, all passing, covering:

1. ablation toggle defaults unchanged, default == explicit all-true, `abl_000` ==
   frozen hybrid tick for tick, all 8 combinations run with exact options;
2. `forcedOverride=false` still records forced moves for churn/veto history;
3. fixed-cap feasibility/on-path selection, forced minimum-transfer overflow,
   adaptive selection with `cap=Infinity` actually splitting on synthetic and
   real traces, integration cap/overflow/moved-layer accounting;
4. async token/time/rate/move accounting and churn move parity across policy
   families on both rigs;
5. prefix causality (identical past prefix, divergent future) for all 16 policies
   on both rigs.


