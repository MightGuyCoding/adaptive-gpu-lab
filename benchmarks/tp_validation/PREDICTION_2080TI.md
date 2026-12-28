# Blind TP prediction: 2 x RTX 2080 Ti 22 GB (modded)

**BLIND, recorded 2026-12-19.** Produced by `node run_tp_community.js` before the measured two-card decode rate was written into the repository. No measured two-card number is read, imported or tuned against; `tensor.js` constants and the calibrated planner inputs are unchanged. Machine-readable results: `benchmarks/tp_validation/prediction_2080ti.json`.

## Setup

- Hardware: 2 x RTX 2080 Ti modded to 22 GB each (Turing). Profile `2080Ti` copied with **only `vram_gb` changed 11 -> 22**; calibrated `cal_r = 0.6839715777568831` (effective bandwidth 616 * 0.68397 = 421.3 GB/s per card), `cal_overhead_ms = 0`, `cal_rows = 1`.
- Model: Qwen3.8 27B, planner quant index **0 (Q4)**, planner weights **17.545 GB** (KV cache 0.016777 GB at context 256). The #28863 anchor quant was **UD-Q4_K_XL**; the community row is plain Q4_K, which is smaller than UD-Q4_K_XL and is not separately modelled.
- Context: 256 tokens (same short-context convention as `run_tp_validation.js` uses for #28863); batch 1 decode; prefill not predicted.
- Links: `pcie3x16` (12 GB/s, 10 us) and `pcie4x16` (24 GB/s, 8 us); the community box did not state PCIe generation or lanes. Both are assumptions, not measurements.
- Backend: CUDA llama.cpp, plain PCIe, NCCL not used (internal all-reduce through pinned host memory).
- Modes (all existing `tensor.js` rules, no refit): **ideal** = `shardEfficiency: 1`; **anchored** = `retentionMode: 'anchored'`; **overhead** = `retentionMode: 'overhead'` (current default).

## Prediction table (tg tok/s)

| Mode | Link | Predicted tg | Capped by |
|---|---|---:|---|
| ideal | pcie3x16 | 42.53 | ideal link-limited |
| anchored | pcie3x16 | 31.32 | anchored retention |
| overhead | pcie3x16 | 35.43 | overhead retention |
| ideal | pcie4x16 | 43.59 | ideal link-limited |
| anchored | pcie4x16 | 31.32 | anchored retention |
| overhead | pcie4x16 | 35.43 | overhead retention |

- **Planner 1-card solo rate, 2080Ti on this model:** **23.9911 tok/s** (41.6821 ms/token). Anchored/overhead TP rates are `min(retentionRate, linkLimitedRate)`; here the retention rate binds on both links.
- **Planner layer-split rate:** **23.9911 tok/s** (planner adaptive places all 64 layers on one 22 GB card, 0 CPU layers; identical to solo because the 17.545 GB Q4 model fits one card). Link is not charged when only one card holds layers.
- Even TP: 2/2 KV heads, 8704/8704 MLP columns, 8.7809 GB per card (capacity 22 GiB * 1.073741824 - 1.25 reserve).

## Assumptions and caveats

1. **Profile rests on one calibration row** (`cal_rows = 1`) and is a stock 11 GB 2080 Ti row; the 22 GB card is a hardware mod. Only `vram_gb` was changed, so memory fit reflects the mod while calibrated bandwidth/throughput are reused unchanged. `cal_overhead_ms = 0` for this profile.
2. **No NCCL in the measured setup**, unlike ROCm/RCCL direct P2P in #28863: tensor.js models two ring all-reduces per layer over the chosen link preset, not a host-pinned internal all-reduce. Host staging could be slower than the link preset assumes.
3. **Modded VRAM:** the model (17.545 GB + KV) fits one 22 GB card, so the planner's single-card/layer-split rate is unaffected by the second card and no CPU offload is used.
4. Quant mismatch: planner quant 0 uses 17.545 GB (the UD-Q4_K_XL anchor size); plain Q4_K is smaller, so the real per-card read is somewhat lighter than modelled. Not adjusted.
5. Context/mode assumptions are the same as the #28863 prediction; the retention constants (anchored 0.652704577, overhead fixed cost 7.379843 ms/token) were fitted on 2 x RX 7900 XTX ROCm and are applied unchanged to NVIDIA/CUDA gear. Prefill not predicted.
