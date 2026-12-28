# Synthetic Telemetry and Retrained Pressure Predictor

## Scope and units (synthetic, NOT real hardware)

Everything in `telemetry.js` is a deterministic simulation. It does **not** use
or represent measurements from real GPUs. All values are in synthetic units:

- **Time:** simulated seconds; one frame per second. Training and final traces are 60 s.
- **Frame slot:** `[busyLoadPct, externalOccupiedGB]`
  - `busyLoadPct`: external GPU utilisation, finite in `[0, 100)`.
  - `externalOccupiedGB`: decimal GB held by competing external apps plus their
    KV caches. `live_engine.js` turns it into layer capacity with
    `floor((vram_gb * 1.073741824 - reserve - externalOccupiedGB) / perLayerGB)`.
- **Capacity loss:** integer layers lost relative to the rig's idle slot capacity.
- **Predictor horizon:** `PRESSURE_H = 6` s. Target = maximum future lost layers
  in the next 6 seconds. Future frames are used only for labels and scoring.
- **Throughput:** tokens/s from `async_migration` `summary.rate` (and totals from
  `summary.tokens`), never blocking `learned.tokens`. Copy traffic is decimal GB.
- **Rig assumptions:** existing `run_live.js` profiles; default `3090/3060/3060`,
  mixed `3090/RX6800/A770`, model `32`/quant `2`/context `64`, link 12 GB/s,
  setup 40 ms, decision 2 ms, async defaults `{overlap:true, contention:0.25, syncMs:10}`.

## Workload model

`telemetry.js` seeds a deterministic PRNG from generator name + trace seed and
builds concurrent external workloads per slot:

- gradual VRAM allocation/release jobs with ramps, holds, gradual or abrupt unloads;
- growing KV cache driven by per-second token/context growth, resetting to a small
  residual at seeded context thresholds (repeated cycles);
- multiple overlapping competing apps per slot;
- repeated cycles and drifting background occupancy;
- noisy load (sinusoidal activity + per-tick bounded noise);
- abrupt unpredictable bursts (seeded hazard; sudden load spike and/or memory grab).

Training generators: `alloc`, `kv`, `competing`, `noisy`, `burst`, `mixed`
(6 patterns × 100 seeds × 2 rigs = **1200 training traces**, seeds 300001..300100
default and 400001..400100 mixed, 194,400 labelled slot samples).

Final test generators are **completely separate stateful implementations**:
`kv_reset`, `app_churn`, `cycle_burst`, `telemetry_mix`, plus the old workload
control `random` from `learning.evalFrame`. No test trace comes from the new
training generator. Seeds 900001..900400 give **2000 distinct 60 s traces**
× both rigs = **4000 paired comparisons**; hash verification confirms 2000 unique
hashes and zero overlap with the 1200 new training traces and old `learned_weights`
training traces (996 unique old hashes compared).

## Causal per-slot telemetry

`telemetry.causalTelemetry(history, baseCaps)` observes only current/past frames
and capacities (no generator name, seed, event time, future frame or hidden state).
Per slot it exposes: occupancy GB, allocation/release GB and EMAs, 6 s allocated/
released totals, occupancy volatility, load EMA/trend/volatility/jitter, burst flags,
capacity loss/trend, ages, stability, KV growth streak, reset/release flags, and the
30-feature compatibility vector from `learning.pressureFeatureMatrix`:
`loss, lossFrac, prevLoss, prevLossFrac, deltaLoss, deltaLossFrac, occGB, agePos,
ageSame, agePosXLossFrac, ageSameXLossFrac, ongoingXLoss, ongoing, maxLoss6,
maxLoss6MinusLoss, minLoss6MinusLoss, meanLoss6MinusLoss, lossAgo6,
lossMinusAgo6, stable, changes8, changes24, anyChange8, otherLoss, otherOcc,
otherPositiveSlots, otherOccupiedSlots, ongoingXOtherLoss, ongoingXOtherSlots,
occXchanges8`.

## Retrained predictor and compatibility

`telemetry.trainTelemetryPressure` uses existing `learning.makeRegression`,
`learning.addSample`, `learning.fitRegression`, `learning.pressureFeatureMatrix`,
`learning.dotModel` and `learning.capsForFrame` from scratch on the 1200 synthetic
traces (ridge `1e-3`, deterministic, no tuning on test). Frozen weights are in
`telemetry_weights.json` with the exact `learned_weights.json` pressure schema
(same 30 feature names, finite weights/bias, horizon 6). `move`, `forced` and
`shortlist` are copied unchanged only for structural compatibility; the hybrid
policy remains frozen. `prefetch.createPrefetch({gate, weights})` accepts the
retrained weights unchanged, with the same prefetch guards and async defaults.
No existing file was modified.

## Commands

- `node run_telemetry.js --freeze-only` — retrain from scratch and write `telemetry_weights.json`.
- `node run_telemetry.js` — freeze, then run the full benchmark.
- `node run_telemetry.js --eval-only` — load frozen weights and run the full benchmark only.
- `node test_telemetry.js` — tests (requires frozen weights).

## Final benchmark (one run, `--eval-only`, frozen weights)

Three independent sessions per trace/rig on identical frames via `liveRig` and
`async_migration.createAsyncHook()`: baseline frozen hybrid with no prefetch, old
prefetch (`learned_weights.json`), retrained prefetch (`telemetry_weights.json`).
Full results: `telemetry_results.json`. Verification/checks: all ok; 4000 paired
comparisons / 12,000 sessions, 0 unsafe attempts, 0 union violations, 6836 prefetch
attempts checked, max invariant/time/parity/rate errors ≤ 1e-12.

### Overall

- Throughput rates (tokens/s): baseline `8.878747`, old `8.882416`, retrained `8.880915`.
- Retrained vs baseline: `+0.024%`, W/T/L `1531/1311/1158`; vs old: `-0.017%`,
  W/T/L `1622/952/1426`. (Old vs baseline: `+0.041%`.)
- Forced moves: baseline `66222`, old `65328`, retrained `64315`; net forced
  reduction retrained vs baseline `1907`, retrained vs old `1013`.
- Total moves: `84178 / 86167 / 86948` (baseline/old/retrained); total GB:
  `272425.2 / 279970.1 / 283557.8`.
- Prefetch attempts: old `2469`, retrained `4367`.
- Forecast MAE/RMSE (lost layers): retrained `1.9593 / 2.8880`, old `2.0247 / 2.6826`,
  persistence `1.5200 / 2.7196`. Retrained improves MAE vs old by `3.23%` but is
  worse on RMSE than old (`-7.66%` RMSE) and worse than persistence MAE (`-28.89%`).

### By rig

| Rig | Rates baseline/old/retrained | Ret vs base | Ret vs old | Net forced vs base / vs old | Moves base/old/ret | GB base/old/ret | Attempts old/ret | Forecast MAE ret/old/persist | RMSE ret/old/persist |
|---|---|---|---|---|---|---|---|---|---|
| default | 8.763009 / 8.757922 / 8.756988 | -0.069% (604/731/665) | -0.011% (774/547/679) | 911 / 404 | 42904/43886/44212 | 109380.4/112419.4/113792.7 | 1235/1970 | 1.9252/2.0118/1.5070 | 2.8518/2.6657/2.7041 |
| mixed | 8.994485 / 9.006910 / 9.004843 | +0.115% (927/580/493) | -0.023% (848/405/747) | 996 / 609 | 41274/42281/42736 | 163044.8/167550.7/169765.1 | 1234/2397 | 1.9933/2.0376/1.5331 | 2.9237/2.6994/2.7350 |

### By test pattern

| Pattern | Rates base/old/ret | Ret vs base W/T/L | Ret vs old W/T/L | Net forced vs base / vs old | Moves base/old/ret | GB base/old/ret | Attempts old/ret | Forecast MAE ret/old/persist | RMSE ret/old/persist |
|---|---|---|---|---|---|---|---|---|---|
| random (old control) | 12.466301/12.457134/12.429272 | 208/230/362 (-0.297%) | 236/201/363 (-0.224%) | -5 / -0 | 5331/5554/6319 | 49841.1/51224.8/55422.0 | 202/938 | 4.1936/1.9882/1.4736 | 4.8322/3.0665/3.3959 |
| kv_reset (held-out) | 9.473358/9.464687/9.471851 | 236/387/177 (-0.016%) | 329/240/231 (+0.076%) | 381 / 156 | 10187/10813/10469 | 23005.9/25089.0/24217.5 | 746/614 | 0.7804/1.3655/0.6889 | 1.0639/1.6783/1.1556 |
| app_churn (held-out) | 6.627964/6.635332/6.636105 | 297/366/137 (+0.123%) | 315/263/222 (+0.012%) | 375 / 299 | 19737/20069/19980 | 48369.8/49236.3/48916.8 | 340/583 | 1.1567/1.9617/1.3228 | 1.6397/2.4023/2.1308 |
| cycle_burst (held-out) | 8.731706/8.760987/8.762725 | 406/134/260 (+0.355%) | 347/108/345 (+0.020%) | 503 / 204 | 31006/31387/31863 | 98726.3/99822.6/101218.3 | 580/1237 | 2.5748/2.8859/2.8291 | 3.5008/3.5442/3.9689 |
| telemetry_mix (held-out) | 7.094405/7.093940/7.104625 | 384/194/222 (+0.144%) | 395/140/265 (+0.151%) | 653 / 354 | 17917/18344/18317 | 52482.1/54597.4/53783.1 | 601/995 | 1.0909/1.9220/1.2858 | 1.5083/2.3299/1.9546 |

Overall the retrained predictor strongly beats the old predictor on the four new
held-out generators (MAE 0.78–2.57 vs 1.37–2.89; app_churn/kv_reset/telemetry_mix
also beat persistence MAE), but over-predicts on the old `random` control
(MAE 4.19 vs 1.99), which dominates the negative overall forecast and RMSE result.
Throughput differences are very small; forced-move reductions are consistent
overall and on every held-out pattern except old random, at the cost of more
prefetch attempts/moves/GB.

## Tests (`test_telemetry.js`)

8 passing tests: generator determinism/validity/distinct seeds; gradual allocation/
release, noisy load and abrupt bursts; KV growth and reset release detection with
layer recovery; causal telemetry schema and feature parity; prefix causality
(mutating future frames cannot change past telemetry/predictions/decisions);
trained frozen weights schema and prefetch/policy compatibility; deterministic
reproducibility (generator, trainer, independent sessions, saved weights); async
defaults, baseline/hybrid parity, old-prefetch default/explicit parity and prefetch
union guards.
