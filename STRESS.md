# Frozen Fine-Grained Scheduling: Out-of-Sample Stress Validation

This folder contains the stress validation described here:

- `run_stress.js` — full paired benchmark runner and result writer.
- `test_stress.js` — unit and tiny end-to-end tests.
- `stress_results.json` — complete machine-readable results.
- `STRESS.md` — this report.

No existing files were changed. No packages, network, external files, git operations, or tuning loops were used. The benchmark ran locally with Node and 3 worker threads; `stress_results.json` was checkpointed incrementally while episodes completed and marked `status: "complete"` at the end.

## What was compared

- **Baseline:** frozen `hybrid.createHybrid({ gate })` using `hybrid_gate.json`.
- **Challenger:** frozen `fine_migration.createAdaptiveFine({ gate })` with its default cost model (`cost_weights.json`), no overrides.
- **Engine:** existing `run_live.liveRig` with `async_migration.createAsyncHook` defaults per session.
- **Frames:** `telemetry.generateTestEpisode` for all five `telemetry.TEST_PATTERNS` (`random`, `kv_reset`, `app_churn`, `cycle_burst`, `telemetry_mix`), 100 seeds `2000001..2000100`, 60 simulated seconds each.
- **Rigs:** `default` (`3090, 3060, 3060`) and `mixed` (`3090, RX6800, A770`). Both have 3 slots, so the same generated frames were reused across both rigs and all settings.
- **Pairing:** each baseline/challenger pair saw identical frames; rigs were reused, while every independent session received a fresh policy object and fresh session state. Baseline outcomes with identical effective settings were cached within an episode/config and reused (4,000 cache hits; link 12 baseline is shared by the overhead settings).

### One-change-at-a-time settings

| Setting | Change from default rig/hook | Async hook | Baseline decisionMs | Challenger decisionMs |
|---|---|---|---:|---:|
| `link3` | link = 3 GB/s | defaults | 2 | 2 |
| `link6` | link = 6 GB/s | defaults | 2 | 2 |
| `link12` | default link = 12 GB/s | defaults | 2 | 2 |
| `link24` | link = 24 GB/s | defaults | 2 | 2 |
| `contention50` | actual async hook contention = 0.50 only; adaptive cost model left default | `0.50` | 2 | 2 |
| `contention75` | actual async hook contention = 0.75 only; adaptive cost model left default | `0.75` | 2 | 2 |
| `overhead2` | extra 2 ms on adaptive only (`2 + 2 = 4 ms`) | defaults | 2 | 4 |
| `overhead5` | extra 5 ms on adaptive only (`2 + 5 = 7 ms`) | defaults | 2 | 7 |
| `overhead10` | extra 10 ms on adaptive only (`2 + 10 = 12 ms`) | defaults | 2 | 12 |
| `overhead20` | extra 20 ms on adaptive only (`2 + 20 = 22 ms`) | defaults | 2 | 22 |

Default async hook options are `overlap: true`, `contention: 0.25`, `syncMs: 10`. The adaptive cost model was not changed for any setting; in particular it stayed at its default `contention: 0.25` during the `0.50` and `0.75` hook-contention runs.

## Verification

- **New trace hashes:** 500 traces (5 patterns × 100 seeds), 500 unique hashes, no duplicates.
- **Old-seed comparison set:** same five patterns × seeds `1500001..1500402` (402 seeds) = 2,010 traces; 2,010 unique hashes. Overlap with the new hashes: **0** (`disjointFromOldSeeds: true`).
- **Pairing/counts:** 10,000 paired comparisons (10 settings × 2 rigs × 500 episodes), 16,000 independent sessions executed (baseline cached 4,000 times), all counts matched expectations.
- **Async accounting checks:** 16,000 sessions checked; 0 invariant violations. Max errors: token identity `1e-12`, time accounting `0`, baseline parity `0`, rate identity `0`, moves parity `0`, GB parity `0`.
- **Tests:** `node --test test_stress.js` — 6 tests passed. Covers setting one-factor sweeps, default adaptive cost model, break-even bracketing, hash uniqueness/disjointness, async invariant errors, fresh-policy/caching/determinism, and a tiny end-to-end worker run.

## Results

Notation: `base / chal` = frozen hybrid baseline / adaptive fine challenger. Tokens are **total async tracker tokens** (`summary.async.tokens`, never blocking learned totals). `tok/s` is total async tokens / total simulated seconds. Overall each setting has 1,000 episodes = 60,000 simulated seconds per policy; each rig has 500 episodes = 30,000 simulated seconds per policy. `W/T/L` counts paired episode wins/ties/losses on async tokens (challenger vs baseline). `GB` and `moves` come from the session summary; `forced` is `async.fallbacks.forced` (forced moves that had to block). `forcedGb` is also included in `stress_results.json`.

### Overall (both rigs)

| Setting | n | Async tokens (base / chal) | tok/s (base / chal) | Gain | W/T/L | GB (base / chal) | Moves (base / chal) | Forced (base / chal) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `link3` | 1000 | 461591.1472 / 465263.3697 | 7.693186 / 7.754389 | +0.7956% | 345 / 533 / 122 | 28430.0762 / 26962.5769 | 13091 / 13374 | 12351 / 12518 |
| `link6` | 1000 | 493946.9258 / 501738.3667 | 8.232449 / 8.362306 | +1.5774% | 615 / 267 / 118 | 47281.6716 / 42743.6370 | 17066 / 17656 | 14911 / 15207 |
| `link12` | 1000 | 528039.0421 / 533786.2852 | 8.800651 / 8.896438 | +1.0884% | 705 / 205 / 90 | 67068.4167 / 61957.7526 | 20551 / 21096 | 16343 / 16999 |
| `link24` | 1000 | 550116.2944 / 553612.5058 | 9.168605 / 9.226875 | +0.6355% | 706 / 211 / 83 | 87359.2064 / 79882.3631 | 22740 / 22965 | 16585 / 17333 |
| `contention50` | 1000 | 526059.5561 / 531066.9109 | 8.767659 / 8.851115 | +0.9519% | 696 / 205 / 99 | 67068.4167 / 61957.7526 | 20551 / 21096 | 16343 / 16999 |
| `contention75` | 1000 | 524080.0701 / 528347.5367 | 8.734668 / 8.805792 | +0.8143% | 670 / 205 / 125 | 67068.4167 / 61957.7526 | 20551 / 21096 | 16343 / 16999 |
| `overhead2` | 1000 | 528039.0421 / 532615.4787 | 8.800651 / 8.876925 | +0.8667% | 624 / 0 / 376 | 67068.4167 / 61957.7526 | 20551 / 21096 | 16343 / 16999 |
| `overhead5` | 1000 | 528039.0421 / 530859.2870 | 8.800651 / 8.847655 | +0.5341% | 524 / 0 / 476 | 67068.4167 / 61957.7526 | 20551 / 21096 | 16343 / 16999 |
| `overhead10` | 1000 | 528039.0421 / 527935.8241 | 8.800651 / 8.798930 | -0.0195% | 380 / 0 / 620 | 67068.4167 / 61955.5753 | 20551 / 21095 | 16343 / 16999 |
| `overhead20` | 1000 | 528039.0421 / 522082.7896 | 8.800651 / 8.701380 | -1.1280% | 187 / 0 / 813 | 67068.4167 / 61955.5753 | 20551 / 21095 | 16343 / 16999 |

### By rig

| Setting | Rig | n | Async tokens (base / chal) | tok/s (base / chal) | Gain | W/T/L | GB (base / chal) | Moves (base / chal) | Forced (base / chal) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `link3` | default | 500 | 230644.1235 / 232326.4078 | 7.688137 / 7.744214 | +0.7294% | 246 / 150 / 104 | 12478.0981 / 11964.2557 | 6921 / 7141 | 6483 / 6657 |
| `link3` | mixed | 500 | 230947.0238 / 232936.9619 | 7.698234 / 7.764565 | +0.8616% | 99 / 383 / 18 | 15951.9780 / 14998.3212 | 6170 / 6233 | 5868 / 5861 |
| `link6` | default | 500 | 246714.6268 / 249603.4980 | 8.223821 / 8.320117 | +1.1709% | 329 / 95 / 76 | 18575.0785 / 17233.3182 | 8565 / 8859 | 7503 / 7829 |
| `link6` | mixed | 500 | 247232.2990 / 252134.8687 | 8.241077 / 8.404496 | +1.9830% | 286 / 172 / 42 | 28706.5931 / 25510.3188 | 8501 / 8797 | 7408 / 7378 |
| `link12` | default | 500 | 258917.4705 / 261334.3875 | 8.630582 / 8.711146 | +0.9335% | 354 / 93 / 53 | 27044.2256 / 24884.8897 | 10349 / 10603 | 8265 / 8620 |
| `link12` | mixed | 500 | 269121.5716 / 272451.8976 | 8.970719 / 9.081730 | +1.2375% | 351 / 112 / 37 | 40024.1911 / 37072.8629 | 10202 / 10493 | 8078 / 8379 |
| `link24` | default | 500 | 267930.7794 / 269492.5989 | 8.931026 / 8.983087 | +0.5829% | 365 / 93 / 42 | 34149.2952 / 31445.0904 | 11413 / 11491 | 8513 / 8823 |
| `link24` | mixed | 500 | 282185.5150 / 284119.9068 | 9.406184 / 9.470664 | +0.6855% | 341 / 118 / 41 | 53209.9112 / 48437.2728 | 11327 / 11474 | 8072 / 8510 |
| `contention50` | default | 500 | 257840.3914 / 260072.9616 | 8.594680 / 8.669099 | +0.8659% | 351 / 93 / 56 | 27044.2256 / 24884.8897 | 10349 / 10603 | 8265 / 8620 |
| `contention50` | mixed | 500 | 268219.1647 / 270993.9493 | 8.940639 / 9.033132 | +1.0345% | 345 / 112 / 43 | 40024.1911 / 37072.8629 | 10202 / 10493 | 8078 / 8379 |
| `contention75` | default | 500 | 256763.3123 / 258811.5357 | 8.558777 / 8.627051 | +0.7977% | 344 / 93 / 63 | 27044.2256 / 24884.8897 | 10349 / 10603 | 8265 / 8620 |
| `contention75` | mixed | 500 | 267316.7578 / 269536.0010 | 8.910559 / 8.984533 | +0.8302% | 326 / 112 / 62 | 40024.1911 / 37072.8629 | 10202 / 10493 | 8078 / 8379 |
| `overhead2` | default | 500 | 258917.4705 / 260765.1559 | 8.630582 / 8.692172 | +0.7136% | 284 / 0 / 216 | 27044.2256 / 24884.8897 | 10349 / 10603 | 8265 / 8620 |
| `overhead2` | mixed | 500 | 269121.5716 / 271850.3227 | 8.970719 / 9.061677 | +1.0139% | 340 / 0 / 160 | 40024.1911 / 37072.8629 | 10202 / 10493 | 8078 / 8379 |
| `overhead5` | default | 500 | 258917.4705 / 259911.3085 | 8.630582 / 8.663710 | +0.3838% | 231 / 0 / 269 | 27044.2256 / 24884.8897 | 10349 / 10603 | 8265 / 8620 |
| `overhead5` | mixed | 500 | 269121.5716 / 270947.9785 | 8.970719 / 9.031599 | +0.6787% | 293 / 0 / 207 | 40024.1911 / 37072.8629 | 10202 / 10493 | 8078 / 8379 |
| `overhead10` | default | 500 | 258917.4705 / 258488.3115 | 8.630582 / 8.616277 | -0.1658% | 154 / 0 / 346 | 27044.2256 / 24884.8897 | 10349 / 10603 | 8265 / 8620 |
| `overhead10` | mixed | 500 | 269121.5716 / 269447.5127 | 8.970719 / 9.081584 | +0.1211% | 226 / 0 / 274 | 40024.1911 / 37070.6856 | 10202 / 10492 | 8078 / 8379 |
| `overhead20` | default | 500 | 258917.4705 / 255642.3328 | 8.630582 / 8.521411 | -1.2649% | 81 / 0 / 419 | 27044.2256 / 24884.8897 | 10349 / 10603 | 8265 / 8620 |
| `overhead20` | mixed | 500 | 269121.5716 / 266440.4568 | 8.970719 / 8.881349 | -0.9962% | 106 / 0 / 394 | 40024.1911 / 37070.6856 | 10202 / 10492 | 8078 / 8379 |

## Expected controller-overhead break-even bracket

Measured on the extra-overhead sweep at link 12, using total async token gain vs baseline and linear interpolation between adjacent tested overhead points (0 ms is the default `link12` setting; extra ms is added to the default 2 ms `decisionMs` for the challenger only):

- **Overall:** bracket **[5 ms, 10 ms] extra overhead** — gain is `+0.5341%` at 5 ms extra and `-0.0195%` at 10 ms extra; interpolated break-even **9.82388 ms extra** (approximately 11.82 ms total challenger `decisionMs`, since baseline remains at 2 ms).
- **Default rig:** bracket **[5 ms, 10 ms] extra** (`+0.3838%` → `-0.1658%`), interpolated **8.49163 ms extra**.
- **Mixed rig:** bracket **[10 ms, 20 ms] extra** (`+0.1211%` → `-0.9962%`), interpolated **11.083863 ms extra**.

The bracket is an interpolation from the tested overhead points, not a directly measured threshold; it is specific to these synthetic traces, rigs, frozen policies, and settings.

## Limits

- **Synthetic simulation only:** every frame comes from the deterministic `telemetry.generateTestEpisode` synthetic generators, and `liveRig` is a deterministic decode simulation. These are not real GPU/hardware measurements and should not be presented as such.
- **Frozen policies, no tuning:** `hybrid_gate.json`, `learned_weights.json`, and `cost_weights.json` were not retrained or tuned. The frozen gate was trained on 90 s training episodes (patterns `sustained`, `bursts`, `pressure`, `random`, `variable`, seeds `1..40` per rig), while this evaluation uses 60 s held-out `telemetry.TEST_PATTERNS` with new seeds `2000001..2000100`.
- **Limited scope:** only two 3-slot rigs (`default`, `mixed`), five synthetic test patterns, 60 s episodes, and these ten sweep settings were tested. Results do not cover other GPU combinations, slot counts, longer horizons, real workloads, or other policies (for example prefetch/cost-aware variants).
- **Contention sweep:** only the actual async hook contention was changed (to 0.50 or 0.75); the challenger's adaptive cost model remained at its frozen default `contention = 0.25` (and default setup/sync parameters). Thus the challenger's internal predictions are intentionally mismatched to the actual contention during these two settings; it was not adapted or retuned.
- **Overhead modeling:** extra controller overhead is modeled by increasing the challenger's `liveRig` `decisionMs` from 2 ms to `2 + extra` ms. `live_engine` deducts that check time from each active tick before calling the policy, so this charges a per-active-tick decision cost; baseline stays at 2 ms. Real controller overhead could differ in where/how it is charged, and no runtime measurement of the adaptive policy's compute cost is included.
- **Break-even scope:** the break-even bracket is defined only by the tested overhead points (0, 2, 5, 10, 20 ms extra), interpolated linearly from overall/rig paired token gain. It can shift with different traces, rigs, seeds, or policy settings.
- **Hash verification scope:** new hashes cover 500 evaluated traces (the two rigs share the same 3-slot frame stream for each pattern/seed); they were verified unique and disjoint from the 2,010 traces generated for seeds `1500001..1500402` under the same patterns/60 s length. This checks trace collision/disjointness for those seeds, not statistical independence in a broader sense.
- **Baseline caching:** cached baseline outcomes reuse identical effective baseline settings on identical frames; caching validity is checked through session counts, parity/invariant checks, determinism unit tests, and the overhead baseline equaling the link12 baseline.
