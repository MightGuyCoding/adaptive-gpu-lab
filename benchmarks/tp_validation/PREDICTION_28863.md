# Blind TP prediction for llama.cpp issue #28863 (2 x RX 7900 XTX)

**BLIND, recorded 2026-12-19.** These predictions were produced before seeing the two-card `-sm tensor` or `-sm layer` measurements from issue #28863. I did not fetch or read the issue or search the web. The only issue data used is the single-card control file `benchmarks/llamacpp_issue_solo_rows.csv` (already calibration training rows): Qwen3.8 27B UD-Q4_K_XL tg512 **36.05** tok/s and Qwen2.5 7B Q8_0 tg512 **95.90** tok/s on one RX 7900 XTX. No constant was tuned to make a number look plausible; `tensor.js` was run with its calibrated planner inputs and a newly added `pcie4x8` link assumption.

Machine-readable results: `benchmarks/tp_validation/prediction_28863.json`.

## Setup

- Hardware: 2 x RX 7900 XTX 24 GiB (profile `RX7900XTX`: 960 GB/s nominal, calibrated `cal_r = 0.7337647278`, fixed overhead `0.1322384 ms`, from the existing `GPU Lab.html` calibration). Effective bandwidth = 960 * 0.7337647278 = **704.41 GB/s** per card.
- Backend: ROCm/HIP, llama.cpp build `f9f09f02c`, RCCL with direct P2P.
- Link: PCIe gen 4 x8 (~15.75 GB/s signalling). Existing presets had no x8 entry, so `pcie4x8` was added to `LINK_PRESETS` as an assumption: **12 GB/s, 8 us hop latency** (same style as the other presets).
- Flags: `-p 2048 -n 512 -d 0 -b 4096 -ub 512 -fa 1 -r 5`, batch 1 decode, default even split (no `-ts`).
- Context: **256 tokens** for the decode model, because generating 512 tokens from depth 0 averages 256 tokens of KV growth; this is the same `ctx = tg_n / 2` convention `calibrate.py` uses for the issue's single-card tg512 rows.
- Model data added as data (not new code paths):
  - `TP_MODELS['27']`: Qwen3.8 27B, 64 layers, hidden 5120, 4 KV heads, 27.78B params, planner `gb` `[17.545, 17.545, 29.034]` (Q4 / unused Q5 slot / Q8), `kvMb = 0.065536` MB/token from the public config in `benchmarks/configs/Qwen__Qwen3.8-27B.json` (16 full-attention layers of 64, head dim 256, 4 KV heads).
  - `MODEL_CONFIGS['27']`: Qwen3.8 27B query heads 24, KV heads 4, head dim 256, intermediate 17408.
  - Qwen2.5 7B uses the existing planner model `'7'` and `MODEL_CONFIGS['7']` (28 layers, hidden 3584, 4 KV heads, 8.1 GB for Q8 in the planner versus 8.096 GB input — a 0.05% difference).

## Prediction table

"Ratio vs measured control" uses the single-card control tg512 where one exists. For the two Q8 scenarios there is no single-card control (29.034 GB does not fit one 24 GiB card); the one-card reference there is derived with the same `tensor.js` per-card formula (`max(memory, compute)` per layer with full weights + KV, ignoring card capacity), giving **24.1702 tok/s**.

| # | Scenario | Split | tensor.js mode | Link | Predicted tg512 | Ratio vs measured one-card control | Derived tensor.js one-card tg512 | Ratio vs derived one-card |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | Qwen3.8 27B UD-Q4_K_XL, -sm tensor | tensor | ideal even TP | pcie4x8 | **67.77** | **1.880x** (36.05) | 39.899 | 1.699x |
| 2 | Qwen3.8 27B Q8_0, -sm tensor | tensor | ideal even TP | pcie4x8 | **43.65** | n/a (no control) | 24.170 | **1.806x** |
| 3 | Qwen2.5 7B Q8_0, -sm tensor | tensor | ideal even TP | pcie4x8 | **146.59** | **1.529x** (95.90) | 85.822 | 1.708x |
| 4 | Qwen3.8 27B UD-Q4_K_XL, -sm layer | layer | planner adaptive layer split | pcie4x8 (not used by planner layer time) | **39.90** | **1.107x** (36.05) | 39.899 | 1.000x |
| 5 | Qwen3.8 27B Q8_0, -sm layer | layer | planner adaptive layer split | pcie4x8 (not used by planner layer time) | **24.16** | n/a (no control) | 24.170 | **1.000x** |

Ratios against measured controls differ slightly from ratios against tensor.js's own one-card reference because the calibrated single-card model is not exact on the two control rows (it predicts 39.9 vs measured 36.05 for 27B Q4, and 85.8 vs measured 95.90 for 7B Q8). No calibration or scaling was applied.

## Scenario details from tensor.js

- **1. Qwen3.8 27B Q4_K_XL, -sm tensor (even TP):** assignment heads 2/2, MLP columns 8704/8704, 0.5 weight and KV share per card, 8.78 GB per card. Base layer time 0.194774 ms, 2 ring all-reduces per layer 0.033707 ms (10,240-byte fp16 message, 128 collectives), total 0.22848 ms/layer x 64 + 0.1322 ms overhead = **14.755 ms/token -> 67.7737 tok/s**. Uneven TP returns the same rate (identical cards, clean split).
- **2. Qwen3.8 27B Q8_0, -sm tensor (even TP):** same 2/2 heads and 8704/8704 columns, 14.53 GB per card (fits both cards; does not fit one). Base layer time 0.322196 ms, all-reduce 0.033707 ms/layer, total **22.910 ms/token -> 43.6491 tok/s**. Uneven TP equals even TP.
- **3. Qwen2.5 7B Q8_0, -sm tensor (even TP):** heads 2/2, MLP columns 9472/9472, 4.06 GB per card. Base layer time 0.205710 ms, 2 all-reduces 0.033195 ms/layer (7,168-byte message), total **6.8216 ms/token -> 146.5939 tok/s**. Uneven TP equals even TP.
- **4. Qwen3.8 27B Q4_K_XL, -sm layer:** planner adaptive places all 64 layers on card 0 (0 on card 1) because the model fits one card; sequential layer-split time equals one-card time. **25.0633 ms/token -> 39.8990 tok/s**. The link is not charged when only one card holds layers. In llama.cpp with two identical cards visible the layers would be split 32/32, but sequential per-token time is still the sum of both cards' layers, essentially the same one-card time.
- **5. Qwen3.8 27B Q8_0, -sm layer:** planner adaptive fits 54 layers on card 0 and 10 on card 1, 0 CPU layers; one activation boundary link term 0.0109 ms plus 0.1322 ms overhead. **41.3841 ms/token -> 24.1638 tok/s** (~1.00x the derived one-card reference).

## llama.cpp-style estimate

`tensor.js` has no separate llama.cpp-style `-sm tensor` mode beyond the ideal even TP (`evaluateTp` with `evenAssignment`, two ring all-reduces per layer). The only similar note in `TENSOR.md` is the prose heuristic for `-sm row` on 2 x T4 (~8 host-staged syncs per layer instead of 2, giving about 1.25x vs one-card layer split); it is not a `tensor.js` function or a `-sm tensor` measurement, so it is recorded as `null` in the JSON and was not used or tuned here. The ideal-TP predictions above assume the RCCL direct-P2P `-sm tensor` path behaves like two ring all-reduce collectives per layer.

## Assumptions

1. **Link:** all link presets are assumptions, not measurements. `pcie4x8` = 12 GB/s effective and 8 us hop latency, derived from PCIe gen 4 x8 ~15.75 GB/s signalling and consistent with the existing `pcie4x16` preset's 24 GB/s / 8 us. Real topology, lane negotiation, RCCL protocol overhead and PCIe contention are not modelled.
2. **Calibrated planner inputs:** `tensor.js` loads `GPU Lab.html` from the existing calibration; `profiles.csv` and calibration numbers are unchanged. Effective bandwidth uses `memory_gbps * cal_r` (704.41 GB/s for RX 7900 XTX) and per-token overhead is the calibrated `cal_overhead_ms` (0.1322 ms).
3. **Model data:** Qwen3.8 27B weights are the GGUF decimal GB values supplied for the issue (17.545 GB UD-Q4_K_XL, 29.034 GB Q8_0); architecture fields come from `benchmarks/configs/Qwen__Qwen3.8-27B.json` (64 layers, hidden 5120, 4 KV heads, head dim 256, 24 query heads, intermediate 17408, 16 full-attention layers; the KV estimate uses the config's full-attention layers, and the linear-attention state is ignored). The Q5 weight slot in `TP_MODELS['27']` is a placeholder and is never used. Qwen2.5 7B uses the existing planner 7B definition (8.1 GB Q8 vs 8.096 GB input).
4. **Context:** decode context is 256 tokens (average of 512 generated tokens at depth 0), matching the issue's single-card calibration convention. Prefill is not predicted.
5. **Per-layer timing:** card `i` reads its weight share plus KV-head share at its calibrated effective bandwidth; compute is weight share times layer FLOPs at nominal TFLOPS; card time per layer = `max(memory, compute)`. Weights and KV are spread uniformly over all layers (embeddings/output are not separate). Layer time = max over cards + 2 ring all-reduces. Communication is serialized, not overlapped.
6. **All-reduce cost:** one collective = `2*(n-1)/n * message_bytes / link_GBps + 2*(n-1) * hop_latency`, message = `hidden_size * 2` bytes (fp16: 10,240 bytes for Qwen 5120 hidden, 7,168 bytes for 3584 hidden), two collectives per layer (after attention and after MLP). This is an assumption; quantized/compressed collectives or fused all-reduce in RCCL could differ.
7. **Granularity and memory:** attention splits by whole KV heads, MLP by 64-column units; default even split is 2/2 heads and equal columns on two identical cards, so even and uneven TP coincide. Each card needs its weight share + KV for its heads + planner reserve 1.25 GB, against `24 GiB * 1.073741824 = 25.77 GB` decimal capacity. No CPU layers are used in these scenarios.
8. **Runtime:** `tensor.js` assumes a same-vendor runtime with the selected link behavior. For AMD/HIP it reports no cross-vendor block (`runtimeSupport` returns null). Actual llama.cpp kernel efficiency, quantized matmul differences, shard-size effects (the TODO notes `tensor.js` reuses whole-model `cal_r` for every shard, so near-2x TP speed-ups are an upper bound), RCCL launch overhead, power/clocks and host overhead are not modelled beyond the calibrated fixed overhead and assumed link latency.
9. **Q8 one-card reference:** no measured single-card Q8 control exists because 29.034 GB does not fit one card. The derived reference uses the same tensor.js per-card `max(memory, compute)` time with full weights + KV and ignores capacity, solely to express scenario 2's speed-up.

## Reproduce

```powershell
node run_tp_validation.js
node --test test_tensor.js
```

`node run_tp_validation.js` rebuilds the table from `tensor.js` and writes `benchmarks/tp_validation/prediction_28863.json`. `node run_tensor.js` regenerates `tensor_results.json` including the new `pcie4x8` link preset.
