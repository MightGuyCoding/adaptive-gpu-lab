# Local blind measurement: Llama 2 7B Q4_0 on laptop Arc 130V (Vulkan)

Date: 2026-12-19. Hardware: Intel Core Ultra 5 226V (Lunar Lake), integrated Intel Arc 130V
GPU (Xe2/Battlemage), 16 GB LPDDR5X shared with the CPU (Vulkan reports 9138 MiB), driver
32.0.101.9150, plugged in (AC power). Software: official llama.cpp b13523 win-vulkan-x64
(`llama-bench.exe`, Vulkan backend), TheBloke Llama 2 7B Q4_0 GGUF
(sha256 `78b8f9777dd620ad29cd2cffb6653b17fa8a5b1fddc1b8821180d60eedd24d48`).

One warm-up run was discarded, then the recorded command from the repo root was:

```sh
.local_bench\llama\llama-bench.exe -m .local_bench\llama-2-7b.Q4_0.gguf -ngl 99 -fa 0,1 -p 512 -n 128 -r 5 -o csv
```

Raw output is `local-2026-12-19-ARC130V.csv` (unmodified `-o csv`), imported with
`local-2026-12-19-ARC130V.json` as held-out rows in the `holdout_rental` split. Nothing in
`benchmarks/local/` is used for fitting.

## Measured results (mean +- std over 5 repetitions)

| Test | FA | Measured tok/s | Std dev tok/s |
| --- | --- | ---: | ---: |
| tg128 (decode) | off (0) | 23.24 | 0.06 |
| tg128 (decode) | on (1) | 23.02 | 0.08 |
| pp512 (prefill) | off (0) | 689.29 | 13.28 |
| pp512 (prefill) | on (1) | 439.13 | 2.42 |

The CSV values in full precision are tg128 23.241858 +- 0.058191 (FA off) and 23.017000 +-
0.077135 (FA on); pp512 689.285439 +- 13.277383 (FA off) and 439.127614 +- 2.422744 (FA on).
Flash attention changed decode by less than 1% here but slowed this pp512 measurement.

## Predicted vs measured

Predictions were committed first in `PREDICTION.md` (commit `29bc5d8`). The default simulator
number uses the unseen-device path: `calibrate.run_simulator` -> `calibrate_predict.js` ->
`planner.js` `workstation` at the planner default **55%** of nominal bandwidth, zero overhead,
and no fitted prefill parameters.

| Metric | Predicted (default 55%) | Measured | Error (pred vs measured) |
| --- | ---: | ---: | ---: |
| tg128, FA off | 19.45 | 23.24 | -16.3% |
| tg128, FA on | 19.45 | 23.02 | -15.5% |
| pp512, FA off | 240.10 | 689.29 | -65.2% |
| pp512, FA on | 240.10 | 439.13 | -45.3% |

The calibration report (`calibration.html`, `calibration.csv`) shows both ARC130V rows with
measured 23.2 / 23.0 tok/s against default/efficiency/overhead prediction 19.5 tok/s
(median absolute error 15.9% over the two rows; the split has only these 2 rows so far).

Effective decode bandwidth was about 65.7% (FA off) and 65.1% (FA on) of the 136.5 GB/s nominal
figure, so the 55% unseen-device assumption under-predicted decode by about 16%. The B580 alias
guess from `PREDICTION.md` (fitted B580 decode efficiency 0.6773 -> 23.95 tok/s) was much closer:
+3.1% against FA off and +4.1% against FA on. For prefill the alias guess using B580's fitted
23.074 TFLOPS predicts 1678.79 tok/s, far too high (+143.6% FA off, +282.3% FA on); the default
240.10 tok/s from the profile's 3.3 TFLOPS compute field was too low because the real run reached
about 9.47 / 6.04 effective TFLOPS at pp512. Prefill is therefore still poorly predicted for this
uncalibrated iGPU.

## Comparison to public Arc rows in this repo

Public Llama 2 7B Q4_0 llama-bench rows already in the repository:

- Arc A770 (Vulkan, FA on, discussion #10879): tg128 53.07 tok/s, pp512 1119.68 tok/s
  (`benchmarks/llamacpp_vulkan_rocm_scoreboard.csv`; A770's training rows are SYCL rows on other
  models from discussion #23313).
- Arc B580 (Vulkan, FA on, discussion #10879): tg128 72.00 tok/s, pp512 419.49 tok/s
  (`benchmarks/llamacpp_vulkan_rocm_scoreboard.csv`).
- Arc B580 (SYCL, FA on, discussion #23313): tg128 80.02 tok/s / pp512 2464.40 tok/s and
  88.13 tok/s / pp512 893.17 tok/s (`benchmarks/sycl_llamacpp_scoreboard.csv`).

The laptop Arc 130V reaches about 44% of the A770 Vulkan decode rate and about 32% of the B580
Vulkan decode rate, roughly in line with its much lower shared-memory bandwidth (136.5 GB/s
nominal versus the desktop Arc profiles' 560 / 456 GB/s). These are different hosts, commits and
backends, so they are context only, not paired measurements.

## Limits

- One laptop, one session, one model and quantisation (Llama 2 7B Q4_0). This is not a general
  estimate for every Arc 130V laptop or model.
- The iGPU shares 16 GB LPDDR5X with the CPU and display, and runs inside the laptop's power and
  thermal limits; sustained clocks, memory contention and fan state can shift results between
  machines and sessions.
- Only one discarded warm-up preceded the recorded `-r 5` run; the repeated measurements have small
  standard deviations within this session, but that does not capture cross-run thermal drift.
- The measurement uses one llama.cpp build (b13523) and driver (32.0.101.9150) on Vulkan. Other
  builds, drivers, backends or flash-attention settings (especially prefill) can differ
  substantially.
- The report's held-out split currently has only these two decode rows, so its aggregate error
  figures are not comparable to the larger public splits.
