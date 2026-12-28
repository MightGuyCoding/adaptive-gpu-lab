# Cost-aware predictive GPU scheduler

## Files

- `cost_aware.js` — causal cost controller wrapped around the frozen
  `hybrid.createHybrid({gate})` scheduler (`hybrid_gate.json`).
- `cost_weights.json` — frozen cost/risk/churn parameters. No final-test tuning.
- `run_cost.js` — single full benchmark over 2000 fresh unseen 60 s traces per rig
  configuration (4000 paired comparisons, 16000 independent sessions).
- `test_cost.js` — `node --test` checks: disabled parity, causality, memory
  safety, mandatory moves, accounting, churn first-tick reversal.
- `cost_results.json` — full machine-readable benchmark output (overall, by rig,
  by pattern, by rig x pattern, decision breakdown, checks, verification).

## Controller behavior

The base decision is always the frozen hybrid policy. The cost controller only
changes the returned action using current/past context and frozen forecasts:

1. **Cost model** mirrors `async_migration.createAsyncHook()` defaults
   (`setupMs=40`, `syncMs=10`, `contention=0.25`, overlap enabled). For a move
   it splits copy time into setup, link transfer (derived from move cost / GB
   transfer bytes), and sync, and estimates tokens lost during setup, contended
   old-placement transfer, and sync, plus target speed after completion.
2. **Mandatory (forced) moves are never suppressed.** When `ctx.forced`, the
   controller always returns a feasible replacement plan. It chooses among
   `ctx.available` using forecast headroom (`projCaps`), speed, copy cost, and
   churn risk to prefer destinations that avoid repeated forced moves.
3. **Voluntary hybrid moves** are accepted only if the estimated async token
   advantage over the engine horizon is positive under both current and previous
   load regimes, after transfer-byte and churn penalties. Unprofitable moves are
   vetoed.
4. **Proactive prefetch** uses the frozen telemetry pressure predictor
   (`telemetry_weights.json`, 6 s peak lost-layer forecast). It requires
   predicted pressure risk on the current plan, a safe per-slot memory union
   (`async_migration.unionFits`), a target that fits current caps and forecast
   `projCaps`, non-slow speed, cooldown/move-gap, and positive expected
   advantage: proactive async net tokens plus risk-weighted saved blocking
   forced-copy tokens minus churn/byte penalties.
5. **False-alarm calibration**: stored past predictions are scored against
   realized caps already present in causal history. Recent false-alarm outcomes
   lower reliability and risk probability, and can trigger a false-alarm guard.
   No future frame, generator, or seed information is used at inference.
6. **Churn proxy**: layer-ownership rapid reversal — a layer that changes slot
   and returns to the slot it occupied before its previous change within 5 s.
   Each tracker is initialized at second 0 from `rig.initial.layers`, so
   first-tick moves and first-tick returns are counted. Tracker `moves` is
   verified equal to `summary.async.movesStarted` on every run/configuration.

## Benchmark setup and verification

- Traces: `telemetry.generateTestEpisode` over `telemetry.TEST_PATTERNS`
  (`random`, `kv_reset`, `app_churn`, `cycle_burst`, `telemetry_mix`) x 400
  seeds `1200001..1200400`, 60 s, both `default` (3090/3060/3060) and `mixed`
  (3090/RX6800/A770) rigs.
- Four independent sessions with identical frames and async defaults:
  `base` = frozen async hybrid no prefetch, `old` = old prefetch
  (`learned_weights.json`), `ret` = retrained prefetch
  (`telemetry_weights.json`), `cost` = cost-aware.
- Verification: 2000 unique new hashes, 0 overlap with prior test
  `900001..900400`, 0 overlap with training (1200 unique) and old training
  (996 unique); `ok=true`.
- Checks: 4000 paired comparisons, 16000 independent sessions, 3485 cost
  prefetch attempts checked, 0 unsafe attempts, 0 union violations, 0
  suppressed/infeasible forced moves, 0 churn-moves mismatches, all
  token/time/rate/parity errors 0; `ok=true`.
- `node --test test_cost.js`: 6/6 passing.

## Results (single full run, after churn-tracker correction)

Throughput gain is from total `summary.async.tokens`; W/T/L are paired session
wins/ties/losses. Policy order in per-policy lists:
`base / old / ret / cost`.

### Overall

- Async rates: `8.8389 / 8.8424 / 8.8445 / 8.4191`
- Cost vs base: `-4.7500%` (965/5/3030)
- Cost vs old: `-4.7870%` (973/5/3022)
- Cost vs retrained: `-4.8102%` (928/0/3072)
- Moves started: `84049 / 85962 / 86812 / 59791`
- GB transferred: `273645.1 / 280721.8 / 283698.7 / 340067.4`
- Forced fallback moves: `66274 / 65427 / 64330 / 34871`
- Rapid-reversal moves: `28854 / 30251 / 30910 / 28709`
- Reversal layers: `92113 / 97310 / 98674 / 123914`
- Moved layers: `352431 / 361665 / 364836 / 423198`

### By rig

| Rig | Rates (b/o/r/c) | Cost vs base | Cost vs old | Cost vs ret | Moves (b/o/r/c) | GB (b/o/r/c) | Forced (b/o/r/c) | RevMoves (b/o/r/c) | RevLayers (b/o/r/c) |
|---|---|---|---|---|---|---|---|---|---|
| default | 8.7149/8.7094/8.7146/8.5789 | -1.5604% (787/0/1213) | -1.4980% (803/0/1197) | -1.5572% (765/0/1235) | 42934/43880/44152/31659 | 110028.7/113004.5/113479.7/120646.8 | 33856/33385/32879/18872 | 16617/17485/17683/15880 | 54236/57349/57636/67055 |
| mixed | 8.9630/8.9754/8.9744/8.2593 | -7.8513% (178/5/1817) | -7.9786% (170/5/1825) | -7.9689% (163/0/1837) | 41115/42082/42660/28132 | 163616.4/167717.3/170219.0/219420.5 | 32418/32042/31451/15999 | 12237/12766/13227/12829 | 37877/39961/41038/56859 |

### By pattern

| Pattern | Rates (b/o/r/c) | Cost vs base | Cost vs old | Cost vs ret | Moves (b/o/r/c) | GB (b/o/r/c) | Forced (b/o/r/c) | RevMoves (b/o/r/c) | RevLayers (b/o/r/c) |
|---|---|---|---|---|---|---|---|---|---|
| random | 12.4640/12.4584/12.4387/11.2233 | -9.9543% (11/5/784) | -9.9138% (11/5/784) | -9.7709% (20/0/780) | 5356/5519/6321/7500 | 50932.5/51887.2/55935.9/96469.0 | 2741/2734/2746/2753 | 1921/2024/2508/4108 | 18742/19338/21761/43612 |
| kv_reset | 9.3554/9.3490/9.3596/9.2164 | -1.4854% (162/0/638) | -1.4186% (173/0/627) | -1.5303% (150/0/650) | 10469/11076/10730/7675 | 24074.9/26084.6/24929.5/28167.7 | 8396/8136/7951/4409 | 2750/3179/2990/3239 | 8144/9773/8881/9251 |
| app_churn | 6.5334/6.5428/6.5423/6.3619 | -2.6242% (236/0/564) | -2.7649% (227/0/573) | -2.7569% (222/0/578) | 19621/19947/19915/13098 | 50058.3/50780.6/50627.6/54034.6 | 15392/15311/15014/8184 | 4775/4965/4985/5021 | 10365/10849/10837/13018 |
| cycle_burst | 8.8388/8.8621/8.8718/8.3904 | -5.0736% (282/0/518) | -5.3228% (282/0/518) | -5.4272% (280/0/520) | 30854/31217/31708/19483 | 97397.1/98438.4/99712.1/109456.1 | 25473/25203/24977/12194 | 14079/14346/14756/10875 | 38248/39117/39785/41698 |
| telemetry_mix | 7.0031/6.9995/7.0102/6.9034 | -1.4232% (274/0/526) | -1.3729% (280/0/520) | -1.5225% (256/0/544) | 17749/18203/18138/12035 | 51182.3/53531.1/52493.6/51940.0 | 14272/14043/13642/7331 | 5329/5737/5671/5466 | 16614/18233/17410/16335 |

`cost_results.json` also contains `byRigPattern` and per-policy fallback
pressure/staging/short breakdowns.

## Decision breakdown (cost policy, all 4000 trials)

- Ticks with a decision: 229293
- Hybrid voluntary moves accepted: 21435; vetoed: 19729
- Forced ticks: 34871; forced targets changed by controller: 31868
- Prefetch attempts: 3485 (`25972` layers, `22156.2` GB)
- Forecast risk ticks: 100748; risk ticks passing guards: 55540
- Prediction outcomes scored: 611869; false alarms: 109956; mean false-alarm rate: 0.16407
- Skips: noPredictedRisk 72239, weakRisk 15255, falseAlarmGuard 28485,
  cooldown 1468, noMoveGap 0, noSafeCandidate 16406, slowSplit 3397,
  unprofitable 32252, disabled 0, hybridActed 21435
- Union violations: 0

## Honest result and caveats

This is a negative throughput result on the final benchmark: cost-aware is
4.75–4.81% lower in total tokens than the three baselines, losing on most paired
sessions. It did cut forced fallback moves almost in half (66274 -> 34871) and
slightly lowered rapid-reversal moves (28854 -> 28709), but forced-target
overrides were very frequent (31868 of 34871) and the forecast-headroom choices,
combined with veto/prefetch behavior, transferred more bytes overall
(340067 GB vs 273645 GB) and lost substantially more tokens (especially random
and mixed rig). The churn proxy is a definitional proxy, not a direct measure of
unnecessary work; reversal layers increased even while reversal moves fell.

Extra compute caveat: the cost-aware controller adds CPU simulator work per
decision (forecast features, cost/churn calculations, outcome scoring). That
extra compute is not charged to simulated GPU decode time or token totals; the
reported gains/losses are algorithmic scheduling effects only.
