# Calibration review

178 training rows and 282 evaluation rows. Training alone selects 1.25 GB per GPU (p100:4). Only feasible cases contribute to timing errors. Failed fits remain visible in the denominator.

| Evaluation | Fit / rows | Original median error | Refit median error | Refit P90 |
|---|---:|---:|---:|---:|
| holdout_backend | 14 / 14 | 23.71% | 17.95% | 32.32% |
| holdout_depth | 238 / 239 | 32.11% | 5.08% | 10.91% |
| holdout_external | 4 / 4 | 12.84% | 2.10% | 4.69% |
| holdout_hetero | 1 / 1 | 80.61% | 46.01% | 46.01% |
| holdout_model | 3 / 3 | 10.72% | 4.56% | 12.68% |
| holdout_multigpu | 12 / 12 | 36.78% | 3.11% | 9.05% |
| holdout_p100_dual | 7 / 7 | 96.56% | 15.14% | 26.63% |
| holdout_rental | 2 / 2 | 15.88% | 15.88% | 16.29% |

## Placement checks

The baseline uses 55% bandwidth. The refit uses per-card efficiency and overhead from training only. Both use capacity-proportional layers as a proxy for default layer splitting. The deployed column replays the current HTML planner using its own adaptive allocation and default reserve. All timings are decode tokens/s. Reported layer counts exclude output tensors.

| Row | Hardware | Measured | Baseline | Refit | Deployed | Refit placement | Deployed placement |
|---|---|---:|---:|---:|---:|---|---|
| lla-single:126 | 4060 | 34.39 | No fit | No fit | No fit |  |  |
| lla-multigpu:3 | 3090+3090 | 24.40 | 15.75 | 24.06 | 24.06 | 3090 x30 / 3090 x30 | 3090 x45 / 3090 x15 |
| lla-multigpu:4 | 3090+3090 | 23.57 | 15.23 | 23.30 | 23.30 | 3090 x30 / 3090 x30 | 3090 x43 / 3090 x17 |
| lla-multigpu:5 | 3090+3090 | 22.94 | 14.79 | 22.65 | 22.65 | 3090 x30 / 3090 x30 | 3090 x42 / 3090 x18 |
| lla-multigpu:6 | 3090+3090 | 18.98 | 12.10 | 18.66 | 18.66 | 3090 x40 / 3090 x40 | 3090 x46 / 3090 x34 |
| lla-multigpu:7 | 3090+3090 | 18.43 | 11.73 | 18.11 | 18.11 | 3090 x40 / 3090 x40 | 3090 x44 / 3090 x36 |
| lla-multigpu:8 | 3090+3090 | 17.03 | 10.75 | 16.63 | 16.63 | 3090 x40 / 3090 x40 | 3090 x40 / 3090 x40 |
| lla-multigpu:9 | 3090+3090 | 34.18 | 20.54 | 31.00 | 31.00 | 3090 x20 / 3090 x20 | 3090 x39 / 3090 x1 |
| lla-multigpu:10 | 3090+3090 | 33.24 | 20.00 | 30.23 | 30.23 | 3090 x20 / 3090 x20 | 3090 x38 / 3090 x2 |
| lla-multigpu:11 | 3090+3090 | 30.89 | 18.55 | 28.14 | 28.14 | 3090 x20 / 3090 x20 | 3090 x35 / 3090 x5 |
| lla-multigpu:15 | 3090+3090 | 28.45 | 18.00 | 27.35 | 27.35 | 3090 x32 / 3090 x32 | 3090 x54 / 3090 x10 |
| lla-multigpu:16 | 3090+3090 | 28.24 | 17.84 | 27.11 | 27.11 | 3090 x32 / 3090 x32 | 3090 x54 / 3090 x10 |
| lla-multigpu:17 | 3090+3090 | 27.53 | 17.35 | 26.40 | 26.40 | 3090 x32 / 3090 x32 | 3090 x52 / 3090 x12 |
| agile:1 | P40+P40 | 10.10 | 9.58 | 10.13 | 10.13 | P40 x32 / P40 x32 | P40 x64 |
| agile:2 | P40+P40 | 4.80 | 4.47 | 4.73 | 4.73 | P40 x40 / P40 x40 | P40 x46 / P40 x34 |
| agile:4 | V100-32+V100-32 | 30.70 | 24.91 | 31.54 | 31.55 | V100-32 x32 / V100-32 x32 | V100-32 x64 |
| agile:5 | V100-32+V100-32 | 16.00 | 11.63 | 15.25 | 15.25 | V100-32 x40 / V100-32 x40 | V100-32 x62 / V100-32 x18 |
| p100:6 | P100+P100 | 33.25 | 70.94 | 39.85 | 39.87 | P100 x16 / P100 x16 | P100 x32 |
| p100:7 | P100+P100 | 14.54 | 25.08 | 14.09 | 14.09 | P100 x32 / P100 x32 | P100 x63 / P100 x1 |
| p100:8 | P100+P100 | 11.30 | 23.95 | 13.46 | 13.46 | P100 x32 / P100 x32 | P100 x60 / P100 x4 |
| p100:9 | P100+P100 | 14.44 | 25.50 | 14.32 | 14.33 | P100 x32 / P100 x32 | P100 x64 |
| p100:10 | P100+P100 | 29.21 | 59.85 | 33.63 | 33.64 | P100 x24 / P100 x24 | P100 x48 |
| p100:11 | P100+P100 | 36.07 | 47.11 | 26.47 | 26.47 | P100 x16 / P100 x16 | P100 x32 |
| p100:12 | P100+P100 | 14.07 | 27.66 | 15.54 | 15.54 | P100 x20 / P100 x20 | P100 x40 |
| hetero:0 | 3060+A770 | 7.88 | 14.23 | 11.51 | 13.77 | 3060 x27 / A770 x37 | 3060 x42 / A770 x22 |

## Why the mixed-pair result changes

The [original test](https://github.com/ggml-org/llama.cpp/issues/27137) measured 7.88 tokens/s on tg128. The previous lab report froze the 55% baseline placement (5 RTX 3060 layers and 59 Arc A770 layers) when applying the overhead correction. This gives 9.27 tokens/s, or 17.7% error. The previous planner reorders the cards by calibrated speed and assigns 43 and 21 layers, yielding 13.95 tokens/s. The corrected proportional replay estimates 11.51 tokens/s. The new adaptive proposal estimates 13.77 tokens/s with the training-only reserve. None of these predictions tests a measured adaptive split.

## Budget check

Using the bundled 4,096-token assumptions with a $1,000 total cap and $350 platform allowance:

- Best | P40 + P40 | $984 | 4.59 tokens/s | 0 CPU layers
- Stretch | P100 + P100 + P100 | $1007 | 5.16 tokens/s | 0 CPU layers

The [P40 and V100 results](https://store.agilesoftware.pl/en/blog/multi-gpu-llm-split) are short tg128 measurements. The longer-context budget estimates and triple-P100 build remain unverified.

## Interpretation

The deployed reserve now uses only training examples. Fit checks on successful runs alone cannot validate out-of-memory prediction. The corpus has no matched failure controls. Cold start, CPU spill, concurrency and kernel tuning are outside this audit.

The mixed benchmark used Vulkan with the default split. The published buffer sizes come from a different build of the same issue. Neither allocation here is guaranteed to reproduce it. One observation cannot establish a scheduler advantage.

This reuses the existing evaluation partitions. It tests the fitting procedure, not an untouched external dataset. Multiple depths and builds on the same devices are correlated. See [sources](benchmarks/SOURCES.md) and [per-row results](audit_results.csv). Data includes Local LLM Advisor (CC BY 4.0) and gavinbrow P100 benchmarks (CC BY 4.0).
