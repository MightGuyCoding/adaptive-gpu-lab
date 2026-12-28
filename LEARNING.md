# Learned GPU scheduler

Self-contained offline training and evaluation for an optional learned policy in
`live_engine.js`. Everything is plain Node.js with no dependencies, network, or
external files beyond this folder and `run_live.js`.

## Files

- `learning.js` — models, teacher data collection, training, policy inference,
  and held-out evaluation.
- `run_learning.js` — CLI: train 2000 deterministic training episodes, freeze
  weights to `learned_weights.json`, then evaluate on unseen seeds and write
  `learning_results.json`. Supports `--train-only` and `--eval-only`.
- `learned_weights.json` — frozen model weights and training metadata.
- `learning_results.json` — compact held-out evaluation results.
- `test_learning.js` — focused tests for freeze/causality/feasibility/accounting.
- `live_engine.js` — only optional `settings.learned` wiring was added; original
  `live` policy behavior and defaults are unchanged. Pass a function or
  `{decide(context, memory)}`; the callback receives strictly causal context and
  returns a plan/index or `null` to hold.
- `run_live.js` — existing exported simulation API (unchanged).

## Learned models

1. **Pressure forecast (30 causal features, ridge regression).** For each slot,
   predicts the maximum VRAM capacity loss over the next 6 seconds
   (`PRESSURE_H`). Features use only the causal history: current/previous loss,
   occupancy, run ages, recent churn counts, and neighboring-slot pressure.
   Predictions are clamped to `[0, baseCaps]`; safety projections use rounded
   expected pressure of at least one layer.
2. **Move advantage model (8 causal features, ridge regression).** Labels are
   realized committed token differences over `MOVE_W = 12` simulated ticks
   between moving and holding, computed from future frames only for labels.
   Features contain no future data: current/previous-load net gain (`netNow`,
   `netMin`), split by causal regime stability/volatility into persistent,
   transient, and burst components, plus projected risk/headroom deltas.
   Candidate shortlist comes only from causal current/previous-load speed and
   projected safety; policy only considers positive net-now-gain candidates and
   moves when predicted advantage exceeds the threshold (currently 0).
3. **Forced-move model (16 causal features, ridge regression).** When VRAM caps
   force a move, ranks feasible plans by committed tokens over the 12-second
   window.

Training data is collected by running the real engine on training traces with
logging teachers (greedy, payback-gain, and payback with random holding) so
candidate rows include states around both good and bad decisions. No statistics
from final test traces enter feature definitions, weights, or thresholds.

## Training and evaluation protocol

- Training: patterns `sustained`, `bursts`, `pressure`, `random`, `variable` x
  configs `default` (`3090/3060/3060`) and `mixed` (`3090/RX6800/A770`) x seeds
  1..200 = 2000 deterministic 90-second episodes.
- Validation during development used seeds 201..230 only.
- Final test: 6 patterns (`combined`, `steady`, `migration`, `cascade` held out
  from training, plus `random`, `variable` with unseen seeds) x 2 configs x 240
  seeds (1001..1240) = 2880 episodes, compared on identical traces against the
  unchanged original `live` scheduler. Seeds 1001..1240 were not used for
  training or model/threshold selection.

## Usage

```powershell
node run_learning.js                # train, freeze weights, evaluate
node run_learning.js --train-only   # only fit and save frozen weights
node run_learning.js --eval-only    # reuse frozen weights and evaluate
node test_learning.js               # focused learned-policy tests
node test_live.js                   # original engine tests
```

## Held-out results

The steady and combined presets ignore the seed, so each repeats the same trace
240 times per rig. Excluding them leaves 1,920 paired runs with varying workloads.
The learned controller won 1,385, lost 532 and tied 3, averaging 0.97% higher
throughput. The two new generators, migration and cascade, account for 960
of these runs. Both rigs replay the same input traces. These simulated results
do not measure actual GPU performance or CPU inference overhead.

Full aggregates are in `learning_results.json` (2880 episodes; 240 unseen seeds
1001..1240 x 2 configs x 6 patterns):

- Overall: **1865 wins / 1012 losses / 3 ties**, live 12.849 vs learned 12.945
  tok/s (**+0.74%**), moves per episode live 7.62 vs learned 6.83.
- By config: default +0.93%, mixed +0.56%.
- By pattern: combined +0.88%, migration +2.59%, random +0.92%, variable +1.04%,
  steady -0.00% (no moves), **cascade -0.52%** (loss reported as-is).
- Pressure forecast vs naive persistence (725,760 slot forecasts): RMSE
  2.6051 vs 2.7204 (**+4.24%** improvement), but **MAE 1.3394 vs 0.8173
  (-63.88%, worse)** — the learned forecaster over-predicts small-likelihood
  pressure events while modestly improving large-error tail calibration.
- Training took 31.5 s; final evaluation took 84.3 s.

The evaluation reports losses as-is, including cascade and the largest
per-episode losses recorded in `learning_results.json`.
