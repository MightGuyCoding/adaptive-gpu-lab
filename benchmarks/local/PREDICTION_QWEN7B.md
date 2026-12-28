# Blind prediction: Qwen2.5 7B Instruct Q4_K_M on laptop Arc 130V (Vulkan)

Recorded **before** any Qwen2.5 7B measurement on this laptop (2026-12-20). Model:
`Qwen2.5-7B-Instruct-Q4_K_M.gguf` (bartowski GGUF), **4,683,074,240 bytes** (4.683074240 decimal GB).
Hardware/profile `ARC130V` is unchanged from the Llama 2 7B blind test: Intel Arc 130V iGPU
(Battlemage, 9 GB usable shared memory, 136.5 GB/s LPDDR5X-8533, 3.3 FP32 TFLOPS plain shader
number, Vulkan, price 0). It still has zero training rows because the local rows are held out in
`holdout_rental`, so the default simulator still takes the unseen-device **55%** bandwidth path and
has no fitted prefill parameters.

The later measurement command will be:

```sh
.local_bench\llama\llama-bench.exe -m .local_bench\models\Qwen2.5-7B-Instruct-Q4_K_M.gguf -ngl 99 -fa 0,1 -p 512 -n 128 -r 5 -o csv
```

Nothing for this model was run or measured to produce the numbers below.

## Default simulator prediction (unseen-device path)

Same code path as `PREDICTION.md`: `calibrate.run_simulator` -> `calibrate_predict.js` ->
`planner.js` `workstation` with `eff: 55`, `policy: "experimental"`, `offload: false`,
`reserve: 1.25` GB, strategy `capacity` (one card, all 28 layers on ARC130V). The row uses the
planner's Qwen2.5 7B record model key `'7'` (`layers: 28`, `hidden: 3584`, `kv: 4`, Q4 `gb: 4.68`),
with the real GGUF size passed as `weights_gb = 4.683074240` and `context = 64` from `tg_n/2 = 64`.
Because the planner record has no explicit `kvMb`, its KV term is the planner formula
`2 * 2 * 128 * 4 * 28 * 64 / 1e9 = 0.003670016` GB. Running that row read-only through
`calibrate.run_simulator` returns `rate = 16.01858260217389` tok/s and `time = 62.42749591741591` ms.

- **tg128 (decode), default 16.02 tok/s:** traffic `4.683074240 + 0.003670016 = 4.686744256` GB;
  effective bandwidth `136.5 * 0.55 = 75.075` GB/s; time
  `4.686744256 * 1000 / 75.075 = 62.4275` ms/token -> `1000 / 62.4275 = 16.0186` tok/s.
  Compute floor is far below the memory term: planner `flops = 2*7 + 4*28*3584*64/1e9 = 14.025690112`
  GFLOP/token; `14.025690112 / 3.3 = 4.2502` ms versus 62.4275 ms memory, so decode is memory-bound.
- **pp512 (prefill), default 232.30 tok/s:** with `P = 512`, `params = 7`, `layers = 28`,
  `hidden = 3584`, and the uncalibrated profile `tflops = 3.3` TFLOPS, planner FLOPs are
  `2*7*512 + 4*28*3584*512^2/1e9 = 7168 + 105.226698752 = 7273.226698752` GFLOP.
  Time `7273.226698752 / 3.3 = 2204.008` ms (TTFT 2.204 s) -> `512 * 1000 / 2204.008 = 232.304` tok/s.
  The simulator has one unqualified number, so this applies to both FA states.

## Anchored prediction using the Llama 2 7B measurement

This path reuses the two facts learned from `benchmarks/local/RESULT.md` for Llama 2 7B Q4_0 on
the same laptop and llama.cpp b13523 Vulkan build, applied to Qwen2.5 7B's own size and FLOPs.

### Decode (tg128)

`RESULT.md` measured 23.24 tok/s (FA off) / 23.02 tok/s (FA on), which is about **65.7%** of the
136.5 GB/s nominal bandwidth. Use `136.5 * 0.657 = 89.6805` GB/s effective.

Per decode token traffic = weights + KV cache at the same 64-token context proxy used by the
planner (`tg_n/2`):

- weights: `4,683,074,240` bytes
- KV: `2` (K and V) `* 2` bytes (f16) `* 128` head dim `* 4` KV heads `* 28` layers `* 64`
  tokens = `3,670,016` bytes
- total: `4,683,074,240 + 3,670,016 = 4,686,744,256` bytes = `4.686744256` GB per token

Time `4.686744256 / 89.6805 = 0.05226046` s = `52.2605` ms/token ->
`1000 / 52.2605 = 19.1349` tok/s, i.e. **19.13 tok/s** tg128. The same bandwidth anchor is used
for both FA rows; FA changed decode by less than 1% in the Llama run (65.1% effective with FA on
would give 18.96 tok/s, within that noise).

### Prefill (pp512)

The Llama measurement reached `7037.150953472` GFLOP at pp512:
`2*6.738*512 + 4*32*4096*512^2/1e9 = 6899.712 + 137.438953472`. At 689.285439 tok/s (FA off),
that is `512 / 689.285439 = 742.798` ms, so `7037.151 / 742.798 = 9.47384` effective TFLOPS.
At 439.127614 tok/s (FA on), `512 / 439.127614 = 1165.948` ms, so
`7037.151 / 1165.948 = 6.03556` effective TFLOPS. Use **9.47384 TFLOPS (FA off)** and
**6.03556 TFLOPS (FA on)**.

Qwen2.5 7B prefill FLOPs for `P = 512` tokens:

- Q projection dim `28 * 128 = 3584`, KV projection dim `4 * 128 = 512` (GQA).
- Per-layer attention projections: Q `3584*3584 = 12,845,056` + K `3584*512 = 1,835,008` +
  V `3584*512 = 1,835,008` + O `3584*3584 = 12,845,056` = `29,360,128` params.
- Per-layer FFN: gate + up + down = `3 * 3584 * 18944 = 203,685,888` params.
- Per layer `29,360,128 + 203,685,888 = 233,046,016`; 28 layers =
  `6,525,288,448` non-embedding transformer params (about 6.525B).
- Output projection (`3584 x 152064`): `3584 * 152064 = 544,997,376` params. The token embedding
  has the same number of parameters (total `6,525,288,448 + 2*544,997,376 = 7,615,283,200` =
  about 7.6B params) but a lookup adds no matmul FLOPs.
- Linear FLOPs for 512 tokens:
  `2 * (6,525,288,448 + 544,997,376) * 512 = 2 * 7,070,285,824 * 512 = 7,239,972,683,776` FLOP
  = `7239.973` GFLOP.
- Attention FLOPs: `4 * 28 * 3584 * 512^2 / 1e9 = 105.226698752` GFLOP for QK^T plus AV over
  512 tokens. GQA reduces K/V projection width to 512, but each of the 28 query heads still scores
  and mixes 128-dim values, so the quadratic term uses `28*128 = 3584`. This is the same
  full/non-causal convention as the repo's prefill formula that defined the 9.47 TFLOPS anchor; a
  causal lower-triangle halving (`52.61` GFLOP) is under 0.8% of total and would only move FA off
  to 665.14 tok/s and FA on to 423.75 tok/s.
- Total prefill FLOPs: `7239.972683776 + 105.226698752 = 7345.199382528` GFLOP = `7.3452` TFLOP.

Predictions (1 GFLOP / 1 TFLOPS = 1 ms):

- **FA off:** `7345.199382528 / 9.473839227 = 775.314` ms for 512 tokens ->
  `512 / 0.775314 = 660.3777` tok/s -> **660.38 tok/s** pp512 (TTFT 775.3 ms).
- **FA on:** `7345.199382528 / 6.035561148 = 1216.987` ms for 512 tokens ->
  `512 / 1.216987 = 420.7112` tok/s -> **420.71 tok/s** pp512 (TTFT 1217.0 ms).

## Why pp512 was under-predicted before

The `ARC130V` profile's `tflops = 3.3` is a plain FP32 shader throughput figure from the spec.
In `planner.js` that field is used directly as the device's prefill compute rate when no fitted
prefill parameters exist (`d.tflops`, overridden only by `cal_tflops` from calibration). But the
Llama 2 7B pp512 run really sustained **9.47 effective TFLOPS** with FA off (and 6.04 with FA on),
about **2.9x** the 3.3 FP32 number. A plain FP32 shader estimate cannot exceed 3.3 TFLOPS on that
part, so the measured rate only fits if llama.cpp's Vulkan prompt-processing path is using the
XMX matrix engines on Battlemage Xe2 (cooperative-matrix / fp16 / int8 dot-product paths) for the
large batched matrix-matrix work of prefill. Decode at batch 1 is bandwidth-bound (the planner's
compute floor is 4.25 ms against 62.43 ms of memory traffic), so the same compute field does not
hurt tg128; the error is specifically in prefill.

The profile/calibration should therefore hold an **effective prefill TFLOPS** for ARC130V instead
of the 3.3 FP32 shader number: about **9.5 TFLOPS effective with FA off** (9.474 measured-derived)
and about **6.0 TFLOPS effective with FA on** (6.036), or roughly 2.9x the current 3.3 field for
the default single-number FA-off case. This is a **profile/calibration fix, not a code change now**:
`planner.js` already consumes calibrated prefill TFLOPS (`cal_tflops` / `tflops_eff`), so the
input belongs in the profile/calibration data (e.g. `profiles.csv`'s `tflops` field and/or an
ARC130V prefill calibration entry with FA-off vs FA-on values). It is not edited in this blind
prediction, and it rests on a single model/quantisation/session, so calibrating it should stay
provisional until more held-out rows exist.

**Expected Q4_K_M versus Q4_0:** Q4_K_M should be a little slower per byte than Q4_0 on decode.
Each Q4_K block covers 256 weights as eight 32-weight sub-blocks with separate 6-bit scales and
mins, an fp16 `d`/`dmin` pair and a two-term affine dot (`d*sc*q - dmin*m`), whereas Q4_0 uses one
fp16 scale per 32 weights. Our own WGSL kernels in `KERNELS_LOCAL.md` measured **10-20% slower for
Q4_K_M GEMV than tuned Q4_0** on the same three shapes (0.1122 vs 0.0977 ms on 4096x4096,
0.3267 vs 0.2729 ms on 11008x4096, 0.2951 vs 0.2689 ms on 4096x11008). llama.cpp's Vulkan shader
is different, but the same heavier dequant makes Q4_K_M decode likely land below the bandwidth-only
anchor: if our 10-20% dequant cost carried over, 19.13 tok/s would become roughly **15.3-17.2
tok/s**. The anchored decode number above deliberately does not apply that haircut. For prefill
the large batched matrix path amortises dequant and uses the matrix engines, so Q4_K_M should stay
close to the anchored prefill (perhaps slightly below Q4_0 effective TFLOPS); Qwen's larger
7.6B-parameter weight set versus Llama's 6.74B is already accounted for in the FLOP and byte
arithmetic.

## Prediction summary

| Metric | FA | Default prediction (tok/s) | Anchored prediction (tok/s) |
| --- | --- | ---: | ---: |
| tg128 (decode) | off (0) | **16.02** | **19.13** |
| tg128 (decode) | on (1) | **16.02** | **19.13** |
| pp512 (prefill) | off (0) | **232.30** | **660.38** |
| pp512 (prefill) | on (1) | **232.30** | **420.71** |

Default values come from the unseen-device simulator (55%, 3.3 TFLOPS). Anchored values reuse
the Llama 2 7B measured 65.7% bandwidth efficiency and 9.47 / 6.04 effective TFLOPS (FA off / on)
on Qwen2.5 7B's weights, KV bytes and FLOPs. Both are blind: nothing was measured for this model.
