# Local blind measurement: Qwen2.5 7B Instruct Q4_K_M on laptop Arc 130V (Vulkan)

Date: 2026-12-20. Hardware: Intel Core Ultra 5 226V (Lunar Lake), integrated Intel Arc 130V
GPU (Xe2/Battlemage), 16 GB LPDDR5X shared with the CPU (Vulkan reports 9138 MiB), plugged in
(AC power). Software: official llama.cpp b13523 win-vulkan-x64 (`llama-bench.exe`, Vulkan
backend, build commit `6e5718293`). Model: bartowski Qwen2.5-7B-Instruct-Q4_K_M.gguf,
4,683,074,240 bytes, sha256
`65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`. Draft model for a later
test: Qwen official qwen2.5-0.5b-instruct-q8_0.gguf, 675,710,816 bytes, sha256
`ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` (not used here).

Before the run, `tasklist` showed no llama-bench, blender or GPU python job running (only idle
desktop helper `python.exe` processes). The state of the local GPU plug-in could not be checked,
so it is unknown.

One warm-up run (`-fa 1 -p 64 -n 16 -r 1`) was discarded, then the recorded command from the
repo root was:

```sh
.local_bench\llama\llama-bench.exe -m .local_bench\models\Qwen2.5-7B-Instruct-Q4_K_M.gguf -ngl 99 -fa 0,1 -p 512 -n 128 -r 5 -o csv > benchmarks/local/local-2026-12-20-ARC130V-qwen7b.csv
```

Raw output is `local-2026-12-20-ARC130V-qwen7b.csv` (unmodified `-o csv`); stderr was written to
`.local_bench/qwen7b_bench.err`. Nothing in `benchmarks/local/` is used for fitting.

## Measured results (mean +- std over 5 repetitions)

| Test | FA | Measured tok/s | Std dev tok/s |
| --- | --- | ---: | ---: |
| tg128 (decode) | off (0) | 15.56 | 1.20 |
| tg128 (decode) | on (1) | 15.21 | 0.98 |
| pp512 (prefill) | off (0) | 535.66 | 31.30 |
| pp512 (prefill) | on (1) | 474.13 | 8.59 |

The CSV values in full precision are tg128 15.559857 +- 1.199640 (FA off) and 15.210285 +-
0.977424 (FA on); pp512 535.657919 +- 31.299816 (FA off) and 474.130325 +- 8.588161 (FA on).
Flash attention changed decode by about 2% here and slowed pp512 by about 11%.

## Predicted vs measured

Predictions were committed first in `PREDICTION_QWEN7B.md` (commit `e8d70d0`). The default
simulator number uses the unseen-device path: `calibrate.run_simulator` ->
`calibrate_predict.js` -> `planner.js` `workstation` at the planner default **55%** of nominal
bandwidth, zero overhead, 3.3 TFLOPS and no fitted prefill parameters. The anchored path reuses
the Llama 2 7B measured 65.7% decode bandwidth efficiency and 9.474 / 6.036 effective prefill
TFLOPS (FA off / on). Error is signed `(pred - meas) / meas`.

| Metric | FA | Predicted default | Predicted anchored | Measured | Default error | Anchored error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tg128 (decode) | off (0) | 16.02 | 19.13 | 15.56 | +3.0% | +22.9% |
| tg128 (decode) | on (1) | 16.02 | 19.13 | 15.21 | +5.3% | +25.8% |
| pp512 (prefill) | off (0) | 232.30 | 660.38 | 535.66 | -56.6% | +23.3% |
| pp512 (prefill) | on (1) | 232.30 | 420.71 | 474.13 | -51.0% | -11.3% |

The prediction text also noted an alternative FA-on decode anchor of 18.96 tok/s (65.1%
effective bandwidth); against measured 15.21 tok/s that error is +24.7%.

Effective decode bandwidth was 53.4% of the 136.5 GB/s nominal figure with FA off (72.93 GB/s)
and 52.2% with FA on (71.29 GB/s), using 4.686744256 GB of weights plus 64-token KV traffic
per token. Effective prefill throughput on the 7.3452 TFLOP pp512 workload was **7.69 TFLOPS**
with FA off and **6.80 TFLOPS** with FA on.

Default decode was within about 3-5% here, while the anchored decode over-predicted by 23-26%
because it deliberately skipped the Q4_K_M dequant haircut; measured decode landed at the low
end of the 15.3-17.2 tok/s range the prediction named if 10-20% Q4_K_M GEMV overhead carried over.

## Comparison with the Llama 2 7B Q4_0 run (same chip)

| Metric | Llama 2 7B Q4_0 | Qwen2.5 7B Q4_K_M | Qwen vs Llama |
| --- | ---: | ---: | ---: |
| tg128 FA off (tok/s) | 23.24 | 15.56 | -33.1% |
| tg128 FA on (tok/s) | 23.02 | 15.21 | -33.9% |
| pp512 FA off (tok/s) | 689.29 | 535.66 | -22.3% |
| pp512 FA on (tok/s) | 439.13 | 474.13 | +8.0% |
| Decode bandwidth use FA off / on | 65.7% / 65.1% | 53.4% / 52.2% | lower |
| Prefill TFLOPS FA off / on | 9.47 / 6.04 | 7.69 / 6.80 | lower off, higher on |

Qwen2.5 7B Q4_K_M decodes about one third slower than Llama 2 7B Q4_0 on the same GPU,
consistent with its heavier Q4_K_M dequant and larger 7.6B parameter set. Prefill is lower
with FA off but slightly higher with FA on.

## pp512: what we learned

The anchored prefill prediction fixed the extreme under-prediction: default 232.30 tok/s was
-56.6% (FA off) and -51.0% (FA on), while the anchored 660.38 / 420.71 tok/s landed at +23.3%
and -11.3%. So the diagnosis that llama.cpp prefill uses far more than the 3.3 TFLOPS plain
shader number was right, but carrying over Llama 2 7B's single-model effective TFLOPS was not
exact: Qwen2.5 7B Q4_K_M sustained 7.69 TFLOPS with FA off (19% below Llama's 9.47) and
6.80 TFLOPS with FA on (13% above Llama's 6.04).

A profile should use about **7.7 effective TFLOPS with FA off** and **6.8 effective TFLOPS
with FA on** as the measured effective prefill rates from this run, and as a provisional
single-number ARC130V prefill value that replaces the 3.3 shader figure use **7.7 TFLOPS**
(not the 9.5 Llama-only anchor, which over-predicted this Q4_K_M run by 23%). Treat these as
provisional until more models and quantisations are measured.

## Limits

- One laptop, one session, one model and quantisation (Qwen2.5 7B Q4_K_M). This is not a
  general estimate for every Arc 130V laptop or model.
- The iGPU shares 16 GB LPDDR5X with the CPU and display, and runs inside the laptop's power
  and thermal limits; sustained clocks, memory contention and fan state can shift results
  between machines and sessions. Decode standard deviations were about 6-8% of the mean here.
- Only one discarded warm-up preceded the recorded `-r 5` run; the repeated measurements have
  moderate standard deviations within this session (notably pp512 FA off +-31.30 tok/s), and
  that does not capture cross-run thermal drift.
- The measurement uses one llama.cpp build (b13523), commit `6e5718293`, on Vulkan. Other
  builds, drivers, backends or flash-attention settings (especially prefill) can differ
  substantially. The local GPU plug-in state was not checked and is unknown.
- The prediction was blind and rests on a held-out comparison against one Llama 2 7B Q4_0 run;
  no fitting or calibration file was updated by this result.

## Verification rerun (Claude, 2026-12-20, about 01:00)

Same command, same files, run by the verifying session with nothing else running; raw output
`local-2026-12-20-ARC130V-qwen7b-rerun.csv`. The laptop was on battery (36%, Balanced plan); the
power state of the first run is unknown.

| Test | FA | First run | Rerun | Rerun vs first |
| --- | --- | ---: | ---: | ---: |
| tg128 | off | 15.56 +- 1.20 | 19.96 +- 0.01 | +28% |
| tg128 | on | 15.21 +- 0.98 | 18.07 +- 1.11 | +19% |
| pp512 | off | 535.66 +- 31.30 | 669.67 +- 22.15 | +25% |
| pp512 | on | 474.13 +- 8.59 | 624.06 +- 13.84 | +32% |

The first run was slowed by something outside the test: its decode spread (+-1.2 tok/s) is 80x
the rerun's FA-off spread, and the speculative-decoding run in between showed the same slow,
noisy plain decode. Against the rerun, the predictions score:

| Metric | FA | Default | Anchored |
| --- | --- | ---: | ---: |
| tg128 | off | -19.7% | -4.2% |
| tg128 | on | -11.3% | +5.9% |
| pp512 | off | -65.3% | -1.4% |
| pp512 | on | -62.8% | -32.6% |

Rerun effective numbers: decode 93.5 GB/s FA off (68.5% of 136.5 nominal, at the ~94 GB/s
measured copy ceiling, same as Llama 2 7B); prefill 9.61 TFLOPS FA off, 8.95 FA on. So on a quiet
machine the anchored rule (Llama's effective bandwidth and ~9.5 TFLOPS) carried over to Qwen2.5 7B
within 5% except pp512 with flash attention, which was faster than the Llama anchor. The
"Q4_K_M is 10-20% slower" haircut and the 7.7 TFLOPS profile value above came from the slow run
and should not be used. Use **about 9.5 effective TFLOPS** for ARC130V prefill (FA off).
Next measurement should be plugged in, with two back-to-back runs, to pin down the slow state.
