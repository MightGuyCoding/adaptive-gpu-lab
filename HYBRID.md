# Hybrid GPU scheduler

`hybrid.js` implements a causal per-tick gate that runs inside `liveRig`'s learned
callback with its own placement state. At each decision tick it evaluates both:

1. An exact replica of `live_engine.js`'s built-in `live` rule on the current hybrid
   placement and context.
2. The frozen statistical policy from `learning.createPolicy(learned_weights.json)` on
   the same context.

If both choose the same plan (or both hold), that action is used directly. When they
differ, a small linear gate scores 23 causal features (current load/occupancy, capacity
loss/pressure, trailing volatility, trailing load and pressure averages/trend, forced
flag, stability, horizon) and picks the learned action if the score exceeds the frozen
threshold, otherwise the live-rule action. Every plan change is returned to `liveRig`,
which charges all migration setup/link transfer costs and adds them to consumed decode
time. No future frame or oracle is read at inference.

## Training

`node run_hybrid.js` performs one training pass on 400 seeded episodes (both default and
mixed rigs, 5 training patterns, 40 seeds each, 90 s), using paired fixed-live and
fixed-learned trajectories on identical traces. Gate labels are the subsequent 8-second
relative token difference `(learned - live) / (learned + live)` at contested causal
states. Ridge regression (from `learning.js`) fits the gate once and freezes it to
`hybrid_gate.json`, including training loss metrics. The same run then evaluates and
writes `hybrid_results.json`.

## Evaluation and eval-only mode

`node run_hybrid.js --eval-only` loads the frozen `hybrid_gate.json` and skips training.
Evaluation uses 2000 distinct unseen 60 s traces (seeds 50001-50500 for each of
migration, cascade, random and variable) on both the default and mixed
3090/RX6800/A770 rigs. It verifies SHA-256 trace uniqueness and zero hash overlap with
training traces: training and evaluation hashes are compared on equal-length 60 s
prefixes, covering both gate training traces and all base learned-weights training
seeds 1-200. Hybrid, unchanged live, and unchanged learned run on identical frames.
`hybrid_results.json` reports paired throughput gains, win/loss/tie counts vs live and
vs learned, `winsAgainstBoth` (hybrid tokens strictly exceed max(live, learned) by
more than 1e-9), moves and migrated GB, gate usage, breakdowns by rig, pattern and
rig-pattern, worst paired losses, and the assumed decision overhead (the engine's
`decisionMs = 2 ms` per hybrid/learned decision tick; gate dot product assumed within
that budget).

Run `node --test test_hybrid.js` for the functional checks.
