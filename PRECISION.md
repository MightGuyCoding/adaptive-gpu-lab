# Dynamic mixed precision

**Fast mode cleared 2× in simulation on both rigs.** The two rigs averaged 2.32× and 2.30× the existing adaptive Q8 scheduler. The standard dynamic policy reached 1.80× on both. These are simulated decode rates for Qwen2.5 32B at 64 tokens of context. The [CPU answer test](PRECISION_QUALITY.md) uses a separate 0.5B checkpoint and cannot establish equivalent 32B quality.

## Throughput

Each entry is total tokens divided by 30,000 simulated seconds per rig. The first rig uses a 3090 and two 3060s. The mixed rig uses a 3090, RX 6800 and Arc A770. The same 500 workloads ran on each rig.

| Policy | NVIDIA tok/s | Mixed tok/s | NVIDIA vs existing Q8 | Mixed vs existing Q8 |
|---|---:|---:|---:|---:|
| Existing adaptive Q8 | 8.78 | 9.06 | 1.00× | 1.00× |
| Existing adaptive Q5 | 19.18 | 18.93 | 2.19× | 2.09× |
| Existing adaptive Q4 | 24.53 | 24.23 | 2.80× | 2.67× |
| New engine, Q8 with adaptive placement | 8.19 | 7.79 | 0.93× | 0.86× |
| Six-bit finalist, adaptive placement only | 12.56 | 13.46 | 1.43× | 1.49× |
| Dynamic, strict six-bit minimum average | 12.57 | 13.45 | 1.43× | 1.49× |
| Standard dynamic | 15.79 | 16.30 | 1.80× | 1.80× |
| Fast dynamic | 20.35 | 20.87 | 2.32× | 2.30× |

**How much did switching add?** The standard policy gained 25.7% and 21.2% over allowing the same six-bit finalist to move while holding its layer precisions fixed. The fast policy beat existing adaptive Q5 by 6.1% and 10.3%. Existing Q4 was faster than either dynamic policy. Lower weight traffic and fitting on the 3090 explain much of the potential gain. Q8 weights alone need 34.82 GB, compared with 23.26 GB for Q5 and 19.85 GB for Q4. The simulated first card has 24.52 GB after reserve.

| Policy | NVIDIA runs at least 2× Q8 | Mixed runs at least 2× Q8 | NVIDIA tokens near Q4 | Mixed tokens near Q4 |
|---|---:|---:|---:|---:|
| Standard dynamic | 191 / 500 | 165 / 500 | 50.7% | 42.3% |
| Fast dynamic | 415 / 500 | 407 / 500 | 75.6% | 77.9% |

Near Q4 means less than 4.1 nominal bits per layer on average. This is a description of the weights, not an accuracy score. Fast mode made 1,677 and 1,528 switches including placement changes. Copies blocked 6.4% and 7.1% of the respective simulation time.

## How it works

* Each of 64 layers can use Q4, Q5 or Q8. The first and last blocks include embedding and output weights. Prefix sums track sizes and decode times for contiguous layer assignments. Each card reserves 1.25 GB. A 12 GB/s link and extra mixed-backend hops affect moves.
* The standard policy starts at the selected six-bit-average layout. It compares expected tokens after reload costs using current and previous load, with a cooldown and a minimum gain. Voluntary changes require at least six bits on average. Memory pressure can override this and the policy can remain at lower precision after pressure ends.
* Fast mode starts on Q5 on the 3090. A forced move can select a mix of 63 Q4 layers and one Q5 layer. It targets Q5 again after five consecutive decision ticks with space on the first GPU and less than 25% external load there.
* The mixed-precision simulator assumes prebuilt weight variants are available. Changed layers pay a blocking reload, 40 ms setup per transition and the modeled transfer time. The simulator budgets cache bytes but does not model recomputation of an existing context, real kernel performance, format availability or driver compatibility. The legacy adaptive scheduler uses its original asynchronous transfer model. The same-engine controls help isolate that difference.

## Reproduce from the project directory

```powershell
node run_precision.js
node check_memory.js --precision-control
node precision_ablation.js
node --test test_precision.js
```

The [runner](run_precision.js) screens 5,200 unique mixed vectors on 1,800 training frames per rig. Four candidates in each of six bit ranges advance. The [shortlist](precision_shortlist.json) includes placements and the selected settings from a 12-combination hysteresis search. The [CPU candidate list](precision_candidates.json) is exported before evaluating the holdout.

An exploratory run used seeds 3000001–3000100. The final run uses 4000001–4000100 across five test patterns, 60 seconds per trace, separate from training seeds 1000001–1000030. The [primary results](precision_results.json) record hash checks, by-pattern timing and switches. The [independent control](precision_control.json) repeats the original scheduler at all three weight formats. The [additional comparisons](precision_ablation.json) include fast mode, strict six-bit mode, constrained placement pools and individual paired win counts. The Q8 row in that last file uses a restricted placement pool. The primary same-engine Q8 control in the table above searches all contiguous splits.
