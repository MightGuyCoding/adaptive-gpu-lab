# Score of the blind TP prediction for 2 x RTX 2080 Ti 22 GB

Scores `benchmarks/tp_validation/PREDICTION_2080TI.md` and `prediction_2080ti.json` (both left unchanged) against the first-hand community blog measurement, 2026-08-22, https://ai-muninn.com/en/blog/qwen38-dual-2080ti-tensor-parallel: 2 x RTX 2080 Ti modded to 22 GB (Turing), one EPYC box, plain PCIe (gen/lanes not stated), CUDA, llama.cpp b10064, `-sm tensor`, flash attention on, f16 KV, Qwen3.8 27B plain Q4_K, short coding prompt, no MTP/draft, NCCL not used (`GGML_CUDA_ALLREDUCE=internal`, all-reduce through pinned host memory), **37.5449 tok/s decode**.

Raw row: `benchmarks/tp_validation/measured_community.csv`. Excluded numbers and why: `benchmarks/tp_validation/measured_community_excluded.md`. Signed error is `(predicted - measured) / measured * 100`.

## Prediction vs measurement

Prediction used planner quant index 0 (Q4, 17.545 GB; #28863's anchor quant was UD-Q4_K_XL, while the measured row is plain Q4_K, which is smaller and not separately modelled), context 256 tokens, and the calibrated `2080Ti` profile copied with only `vram_gb` changed 11 -> 22. Planner solo rate 23.9911 tok/s; planner layer-split rate 23.9911 tok/s (all 64 layers on one 22 GB card).

| Mode | Link | Predicted tg | Measured tg | Signed error % |
|---|---|---:|---:|---:|
| ideal (`shardEfficiency: 1`) | pcie3x16 | 42.53 | 37.5449 | **+13.29%** |
| anchored | pcie3x16 | 31.32 | 37.5449 | -16.58% |
| overhead (default) | pcie3x16 | 35.43 | 37.5449 | **-5.62%** |
| ideal (`shardEfficiency: 1`) | pcie4x16 | 43.59 | 37.5449 | +16.09% |
| anchored | pcie4x16 | 31.32 | 37.5449 | -16.58% |
| overhead (default) | pcie4x16 | 35.43 | 37.5449 | **-5.62%** |

## Closest mode

**`overhead` (current default) is closest on both links: -5.62%** (35.43 predicted vs 37.5449 measured, about 2.11 tok/s low). Anchored is -16.58% low on both links; ideal is +13.29% high on pcie3x16 and +16.09% high on pcie4x16. Anchored and overhead are link-independent here because the retention rate binds below the ideal link-limited rate on both links; only ideal changes with link. The unknown PCIe generation/lanes therefore do not affect the winning mode's score.

## What this means for the `overhead` rule

This is **one more held-out point**, on hardware and a backend the rule was not fitted on: NVIDIA CUDA, consumer Turing cards, no NCCL (host-pinned internal all-reduce), plain Q4_K quant, modded 22 GB VRAM. The ROCm-fitted overhead rule (fixed cost 7.379843 ms/token from 2 x RX 7900 XTX) **holds in the sense that it stays the closest of the three modes** and its error magnitude is again single-digit (-5.62%; the earlier held-out #28863 scenarios 2-3 were -1.7% and -9.9%). It is now slightly pessimistic (underpredicts by 5.6%) rather than optimistic. That is weak single-point support for applying the fixed per-token cost across vendors, not proof: the confounds below could each shift the measured rate.

## Caveats

- **No usable measured single-card control:** the blog's 1-card number has MTP n=4 on, so the measured two-card retention ratio cannot be checked directly against the planner's 23.99 solo rate. The score compares absolute predicted vs measured two-card rates only.
- **Profile rests on one calibration row** (`cal_rows = 1`, `cal_overhead_ms = 0`), and the 22 GB card is a hardware mod; only `vram_gb` was changed.
- **No NCCL / host-staged all-reduce** differs from the RCCL direct-P2P setup the constant was fitted on; tensor.js still models ring all-reduces over an assumed link. This did not make the overhead prediction badly low on this row, but it is unmodelled.
- **Quant mismatch:** plain Q4_K is smaller than the 17.545 GB UD-Q4_K_XL planner weight used, which would make the real rate higher than modelled and partly explains the -5.6% offset.
- One hardware pair, one build, n = 2, no refitting or tuning toward this number; all tensor.js constants and fitted values unchanged.
