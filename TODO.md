# Next tasks

## 0. Laptop queue (Arc 130V, agreed 2026-12-19, in this order)

Laptop tests switch from Llama 2 7B to Qwen2.5 7B Instruct (matches the simulator's Qwen data). Ask the owner before each download.
1. Q4_K_M GEMV kernels in `kernels/wgpu_gemv.py` (reuse kernel_evo's block_q4_K packing; same correctness/timing rules as Q4_0).
   **Done 2026-12-19:** 36 Q4_K_M WGSL variants × 3 shapes on Arc 130V/Vulkan, 108/108 correctness vs float64 (worst fp32 1.15e-6, f16 3.48e-3), best 4096×4096 0.1122 ms / 84.4 GB/s, 11008×4096 0.3267 ms / 77.8 GB/s, 4096×11008 0.2951 ms / 86.2 GB/s (75–83% of 103.3 GB/s copy ceiling; ~10–20% slower than tuned Q4_0), run-to-run ≤0.56%, results in `benchmarks/local/kernels/wgpu_gemv_q4_k.csv/.json` imported into `research.sqlite`, details in `KERNELS_LOCAL.md`.
2. Blind model tests: Qwen2.5 7B Q4_K_M (and more models later), prediction committed before measuring; focus on fixing pp512 prediction (default 240 vs measured 689 Vulkan / 1,135 OpenVINO).
   **Qwen2.5 7B Q4_K_M done 2026-12-20** (e8d70d0 prediction, ad8688a first run, rerun in RESULT_QWEN7B.md): quiet rerun
   tg128 19.96 / 18.07 (FA off/on), pp512 670 / 624. Anchored prediction (Llama's 68% bandwidth + 9.47 TFLOPS) -4.2% / +5.9%
   decode, -1.4% / -32.6% prefill; default 55% / 3.3 TFLOPS -20% / -65%. pp512 fix: ARC130V needs ~9.5 effective prefill
   TFLOPS (XMX matrix engines), not the 3.3 FP32 field; not yet put into the profile. First run was 19-32% slower with
   high spread (cause unknown, laptop on battery at rerun). Next: plugged-in back-to-back runs; put 9.5 TFLOPS in the profile.
3. Real mixed precision on 7B: speed and answer quality on the same chip (replaces the 0.5B CPU stand-in).
4. Speculative decoding: Qwen2.5 7B + 0.5B draft in llama.cpp; tokens/s and acceptance rate vs plain decode. Decode is at ~94% of the 94 GB/s copy ceiling, so kernels cannot add much more writing speed.
   **Done 2026-12-20** (ea61dc7 prediction, 95c5051 measured, rerun in SPECDEC.md; `benchmarks/local/run_specdec.py`):
   llama-server needs `--spec-type draft-simple` with `-md` in b13523. Quiet rerun, draft on GPU, 4 drafted tokens:
   1.48x average (code 1.54x, chat 1.14x, summarise 1.20x, JSON 2.03x), acceptance 0.41-0.87. First (noisy) run: n4 1.23x,
   n8 1.08x, n16 1.03x, draft on CPU 0.74x (slower except JSON). Output text not always identical to plain at temp 0
   (chat/summarise differ; likely batched-kernel numerics). Next: rerun n8/n16/CPU on a quiet plugged-in machine; try n-max 2-3
   and `--spec-draft-p-min`; ngram speculation (no draft model) for JSON/rewrite.
- **Done 2026-12-19:** uneven tensor parallel simulation (`tensor.js` / `run_tensor.js` / `test_tensor.js` / `tensor_results.json` / `TENSOR.md`, T4 profile added spec-only usd 0): 6 x P100 70B Q4 uneven TP 20.45 tok/s vs 5.16 layer split on PCIe3 x16 (16.13 vs 5.16 on x1), 6 x P100 70B Q8 13.75 vs 2.96, 2 x V100-32 26.18 vs 14.80, T4 x2 blind ideal TP 31.4–33.5 vs 17.97; all link presets/timing assumptions marked, nothing measured (no TP rows in `benchmarks/`), planner default unchanged; `node --test test_tensor.js` added to `check.ps1`.
5. Validate TP against real data before trusting it (review 2026-12-19): (a) llama.cpp issue #28863 has 2 x RX 7900 XTX
   tensor-split vs layer-split rows (ROCm) that SOURCES.md set aside; blind-predict them with `tensor.js` first, then score.
   (b) Add a per-shard efficiency term: shards are smaller matrices, and the laptop kernels showed shape alone moves
   bandwidth 68 -> 94 GB/s; tensor.js reuses whole-model cal_r for every shard, so speed-ups near n are an upper bound.
   (c) Kaggle 2 x T4 `-sm row` vs `-sm layer` (blind prediction ~1.25x in TENSOR.md) and 1 x P100 Session A, once the
   owner's phone is verified; adapt `rental/session_a.sh` / `session_b.sh` into notebook cells.
   **(a)+(b) done 2026-12-19** (`c2d8152`, `d537e3c`, `adeb0fd`): blind ideal TP was +20% to +44% too fast; layer split
   -2% to +17%. `shardEfficiency` 0.657 fitted on 27B Q4_K_XL alone overcorrects the held-out rows (-18% 27B Q8_0, -17%
   7B Q8_0): the fit also soaks up the planner's own 27B Q4_K_XL single-card error (layer split predicted 39.9 vs
   measured 34.0). So the truth sits between ideal and corrected, about +-20%. (d) Next: anchor retention to the
   planner's single-card prediction for the same model (TP rate ~= n x solo x retention, per the issue's ~0.64-0.65
   retention vs solo), refit on one row and recheck the other two; headline numbers until then are a range.
   With the current term, 3090+3060+3060 uneven TP (34.6) no longer beats layer split (36.8).
   **(d) done:** anchored retention default `0.6527045769764217 = 47.06 / (2 x 36.05)` fitted with measured rates only,
   rate = retention x sum(card solo rates) capped by ideal link-limited TP; `shardEfficiency:1` (ideal) and
   `retentionMode:'bandwidth'` (adeb0fd) kept as options. Held-out signed errors: scenario 1 +10.7% (carries planner
   solo error; 47.06 with measured control), scenario 2 -13.0%, scenario 3 -8.6% (was ideal +20.4%/+19.5%, adeb0fd
   -18.1%/-17.0%). 3090+3060+3060 anchored uneven TP 45.36 beats layer split 36.77; TENSOR.md and SCORE_28863.md updated.
   Caveat: retention 0.65 is from n=2 only; at n=6 shards are 3x smaller, so 6 x P100 ~20 tok/s is a best case.
6. Laptop shard-penalty test (owner chose 2026-12-19, first): issue #28863 blames TP's ~35% per-card loss on halved
   output rows per launch (occupancy). Reproduce on one GPU: time `kernels/wgpu_gemv.py` Q4_0/Q4_K at full, 1/2, 1/3,
   1/6 output rows (e.g. 4096x4096 -> 2048/1365/683 x 4096, and 11008/5120 shapes), GB/s per shape, then try split-K
   (more workgroups along K + reduction) for the small shards. Done = CSV + note in KERNELS_LOCAL.md answering:
   does bandwidth fall with fewer rows, and how much does split-K recover? Blind-state expected numbers first.
   **Done 2026-12-19** (c1f5dbf expectations, 05aa80a `--shards`, 37cc78d results; verified: 672/672 rows correct vs
   float64, GB/s recomputed from ms+bytes within 0.02%). Rows shrinking costs bandwidth, but less than #28863's 35%:
   best split-K-1 retention at 1/2 rows 0.85/0.92/0.95 (Q4_0 4096x4096/11008x4096/4096x11008), at 1/6 0.77/0.97/0.87;
   Q4_K_M 0.73-0.89 at 1/2, 0.80-1.04 at 1/6 (not monotonic: noise ~10%, Q4_K run 2 was 15% slower throughout).
   Split-K recovered 0%: split 1 won all 24 shapes, split 2-8 were 5-40% slower (worst at 683 rows). Loss looks like
   a fixed ~6-10 us per launch (4096x4096 Q4_0: 19 us full-speed vs 25 us measured at 683 rows). With L2 rotation the
   full shapes read 81-90 GB/s Q4_0, below the earlier unrotated 93-97 (earlier 4096x4096 partly hit the 8 MB L2).
   Caveat: 8 Xe cores, not a 96-CU 7900 XTX; occupancy there is untested. Next ideas: (a) fuse gate+up shards into
   one launch to amortise the fixed cost, (b) rerun with rotation on unsharded kernels to restate the ceiling,
   (c) planner: model TP retention as rate * bytes/(bytes + fixed_us*rate) instead of a flat 0.65.
   **Fused launch done 2026-12-19** (2e4e9e6 / a1400f2 / 76c4df0; verified 504/504 rows correct, GB/s recomputed):
   running all small pieces in one GPU launch wins back ~95-105% of the lost speed (fused = full kernel within 1%),
   while n separate launches cost ~4-19 us extra each (n=6 on 4096x4096 Q4_0: 63.7 vs 86.1 GB/s).
   **Follow-ups done 2026-12-19:** (b) kernels/wgpu_gemv.py split into gemv_pack/gemv_wgsl/gemv_grid/gemv_fused
   (68dfbb7; all 412 generated WGSL texts hash-identical before/after, 6 quick GPU smokes pass). (c) tensor.js
   'overhead' retention is the new default (5c247d5 / 7cf2b99 / 21316f9): fixed 0.1153 ms per layer per token,
   fitted on the same #28863 point. Held-out error 5.8% vs anchored 10.8% (s2 -13.0% -> -1.7%, s3 -8.6% -> -9.9%,
   s1 planner-solo +10.7% -> +6.7%). Surprise: slow-card/big-model rigs now predict HIGHER (3 x P100 70B Q4
   10.10 -> 13.54, 6 x P100 Q4 still link-capped 19.2/20.5) because a fixed cost is small next to a long token.
   Still from one data point; a second TP measurement on different cards is the real test. (a) fusing gate+up
   launches in a real engine is not ours to change; skipped.
7. Later, in order: self-tuner (measure each card, set `-ts` from measured speed, try 2-3 neighbours, print the command)
   plus a planner option "weak card runs the draft model" (`--device-draft`) vs splitting; publish prep (privacy check,
   paste-your-result loop, owner OK before anything public); Kaggle 2 x T4 (5c); MoE in the planner.
   **Self-tuner + draft option + MoE done 2026-12-20** (a9d8be9 rig tool; 8aee2f1 blind MoE prediction, cbfdc45 score;
   implemented by DeepSeek V4.1 Flash, verified by Claude: reran, hand-checked spec maths and one MoE row exactly).
   `node rig.js --cards 3090,3060,3060 --model 32 --quant 0 [--measured id=tok/s,...]` prints `-sm layer`/`-sm tensor`
   commands with `-ts`, `-ngl`, `--device`, draft-on-weak-card (`-md`, `--device-draft`, `--draft-max`; acceptance 0.65
   is an ASSUMPTION citing Leviathan et al. 2023), replicas, a prompt/write-split note and the self-tune recipe; the
   planner page shows the layer-split command under the top build. MoE: bytes read per token = shared + active experts
   (configs in benchmarks/moe_models.json), `cpuMoe` = `--n-cpu-moe N`. Scored blind on 94 local_llm_advisor rows:
   full-GPU median error 5.7% (28 rows; gpt-oss ~3%, but Gemma 4 ~+35% and Qwen3.6 ~+20% too fast), CPU-expert rows
   26.8% at the assumed 35 GB/s RAM (+22.6% too fast; rows imply ~26 GB/s median, host CPUs differ).
   Not validated yet: speculative speed (the laptop spec-decoding test in benchmarks/local/ can score it), `-sm row`,
   TP for MoE (rig.js says not modelled). Next: per-host RAM bandwidth input instead of one 35 GB/s; an MoE
   routing-overhead term for high-expert-count models, fitted on one model and checked on the others.
8. Ideas from a web search (2026-12-19), not started, none need hardware:
   (a) Score the new 'overhead' TP rule on public community results, blind: 2 x RTX 3090 llama.cpp b9455 `-sm tensor`
   Qwen 27B UQ8 67-81 t/s (dev.to/yiqinumber1, relayed Reddit post) and 2 x 2080 Ti 22 GB 59.6 vs 37.1 one card
   (ai-muninn.com qwen38-dual-2080ti, but MTP draft on, so confounded). Check single-card controls first.
   **Done 2026-12-19** (bfde023 blind prediction, 4ca77be score; I re-ran it, same output, and hand-checked the maths):
   only one usable number, 2 x 2080 Ti 22 GB `-sm tensor` without MTP or NCCL = 37.54 tok/s. Overhead rule 35.43
   (-5.6%), anchored 31.32 (-16.6%), ideal 42.5-43.6 (+13 to +16%). The rule fitted on AMD/ROCm held on NVIDIA
   without NCCL. All 3090 numbers had MTP on, so they are excluded (benchmarks/tp_validation/measured_community_excluded.md).
   (b) Backend term: llama.cpp docs say `-sm tensor` uses NCCL for reductions and is slower without it; #28863 was
   ROCm. The fixed cost may differ by vendor/library, so F should be per backend once (a) gives a second point.
   (c) Launch overhead shows on fast GPUs and hides on slow bandwidth-bound ones (arXiv 2605.30571: CUDA graphs
   1.26x on H100, 1.03x on L4). This independently supports the 'overhead' rule's P100 direction; cite in TENSOR.md.
   (d) Planner option "one copy of the model per card" (replicas) for several users when the model fits one card;
   the llama.cpp R vignette recommends it. tokens/s per user unchanged, total throughput x n.
   **(d) done 2026-12-20** in rig.js section 5 (a9d8be9).
   (e) Mixed rigs: strong card reads the prompt, other cards write (disaggregated prefill/decode, HexGen-2 style);
   cross-vendor TP is unsupported in vLLM, so this is a realistic way to use mixed cards.
   **(e) partly done 2026-12-20:** rig.js section 6 prints the prompt speed of the strongest card alone vs the split, as
   an estimate only: llama.cpp has no flag for a prompt/write split, so there is no command to give.

> **2026-12-18 update.** The earlier figures below are historical. [Corrected review](CALIBRATION_REVIEW.md) uses training-only capacity, 457/458 fits and separate replay and adaptive placements. The RTX 3060 + Arc A770 proxy error is 46.01%. [Additional mixed tests](mixed_experiment.html) are exploratory.

State after 2026-12-17 (latest calibration/kernel turn): all 458 public measurements pass the fit check (including one held-out heterogeneous pair row: RTX 3060 + Arc A770 Vulkan default split, issue #27137, median error 17.7% with the overhead model vs 113.7% baseline). Coverage: 13 measured profiles (ten RTX + P40 + P100 + V100-32), 44 fitted, 6 aliases, 1 uncalibrated (RX 7700 XT). Evidence classes: 13 measured, 31 sparse, 6 alias, 1 uncalibrated. Decode held-out median error: 5.1% deeper context (239 rows), 3.1% dual RTX 3090 (12 rows), 2.1% dual P40/V100 (4 rows), 4.6% other model/quantisation (3 rows), 18.8% other backend with the overhead model (14 rows; default 23.7%), 15.2% dual P100 layer split (7 rows; default 96.6%). Prefill: 9.75% on 43 Q8/Q6 pp512 rows (126 train rows, 44 GPUs; P100 size_beta 0.271, global length alpha 0.134 fitted on 3 Qwen3.8-27B P100 rows); P40 x2 70B predicts 105.0 vs 101.3; P40 Bielik long-prompt 2K-8K under-predicted -7.0% to -18.1% (median 13.1%); P100 2K holdout median 2.2% (-16.5% to +2.7%). Planner default ($2,500 cap, $4,000 ladder, 512 prompt): fastest V100-32 x2 $2,190 14.80 tok/s; cheapest 5 tok/s P100 x3 $1,007 5.16 tok/s (no CPU layers); value step V100 x3 $1,496 13.37 tok/s. Sensitivity: top/target unchanged under sparse-slower, weak-reset and adopted scenarios; when sparse cards are 15% faster, V100 x2 + RTX 3080 Ti x2 ($2,432, 16.27 tok/s) overtakes the top, target hit unchanged. Details: `README.md`, `calibration.html`, `benchmarks/SOURCES.md`, `ROADMAP.md`, `kernels/README.md`. Checks: `python calibrate.py`, `python build_lab.py`, `python research.py`, `python kernel_evo.py`, `python -m unittest`, `node --test test_lab.js`.

Done latest turn: offline polish — added `check.ps1` (single command rebuilds bundle -> calibrates -> rebuilds -> research sweep -> kernel loop/report -> Python and Node tests; passes), added a main-entry-points table to README, refreshed stale ROADMAP numbers (458 rows, 126 pp512 rows / 44 GPUs); calibration report now shows per-device train median error. No new speculative features until GPU measurements are available. Earlier: added batch/concurrency mode to the planner (`defaults.batch=1`, UI input "Concurrent sequences (batch)" 1–16): weights shared, KV cache memory/traffic and per-step FLOPs scale with batch, total throughput across streams reported (`rate = 1000*batch/time`, `perStream` exposed), prompt/TTFT shown for batch 1 only. Tested on 14B single 3090 batch 4 (KV 4x, >3x total throughput, lower per-stream rate, no TTFT). Earlier: added heterogeneous pair public validation row from llama.cpp issue #27137 (RTX 3060 + Arc A770 Vulkan, build c5a3bc39b/tag 9006, Qwen3.6-27B Q4_K_M 17.523 GB, default split, tg128 7.88/pp512 97.37) as `holdout_hetero` in `benchmarks/hetero_pair_rows.csv`; calibrated overhead model predicts +17.7% (baseline +113.7%), a real cross-vendor check (not the adaptive-split claim itself, since llama.cpp used default split). Also added Triton Q4_0 harness emission (`--emit-triton`, syntax-checked only, `kernels/generated/gemv_q4_0_triton.py`) and Session B comparison helper `rental/compare_pair.py` earlier this turn cycle. Previous: `kernel_evo.py` now checks Q4_K_M with the real ggml `block_q4_K` 256-weight/144-byte layout: affine quantisation packing fp16 d/dmin, 12 packed 6-bit scale/min bytes via `get_scale_min_k4`, 128 nibble bytes; ggml-formula dequantisation and tile/split-K GEMV vs float64. 144/144 Q4_K_M variants pass (max abs err 1.3e-5), alongside 144/144 Q4_0 (1.7e-5); `research.sqlite` `kernel_variants` has `q4_k_check_ok`/`q4_k_max_abs_err` columns; tests cover packing paths, constant blocks, dequant and tiled GEMV (7 kernel tests, 30 Python tests total). Generated CUDA harness still Q4_0 only. (b) Planner UI shows Compatibility notes for the selected build: CUDA 12.4/12.9 for Pascal/Volta, Arc SYCL runtime caveat, Vega 20 Legacy ROCm, MI210 isolation, Blackwell+older CUDA, mixed experimental backends, 8 GB cards at 8K+ context, reserve >1 GB and CPU-layer assumptions (not fit constraints). Previous turn: GTX 1660 SUPER issue #34640 row (r=0.560), RTX 2060 alias to it, only RX 7700 XT uncalibrated, 457 rows / 178 train / 44 fitted; RTX 3080 Ti comment fit; CUDA Q4_0 harness + `rental/session_c.sh` + measured-results importer; P100 prefill size/length terms; adjustable reserve + CPU-layer prefill; rental scripts + holdout_rental importer.

## 1. Remaining clean second rows for one-row cards

- Still one row only: RX 6600, RX 6600 XT, RX 6650 XT, RX 6700 XT, RX 6750 XT, RX 6800, RX 6800 XT, RX 6900 XT, RX 7600, MI210, MI50-32. Priority by planner value: RX 6800 XT / RX 6900 XT / RX 7600 (Vulkan label). (Arc A750, RTX 3070 and RTX 4080 got extra rows this turn.)
- V100-16 still has only 2 close-sized Bielik/PLLuM rows; a larger-model V100-16 row (with the 16GB variant stated, not generic "V100") would identify its slope. The Token Atlas V100 records (Qwen3 14B 64.9–67.0, Qwen3 32B 30.7–31.8, gemma3 12B 67.3–68.9) come from llama.cpp discussion #15013 comment-14472498 but do not state 16 vs 32 GB; Qwen3 32B needs the 32GB card, so they were not used for V100-16.
- RTX 4070 Super is still an alias of RTX 4070; SpecPicks rows for it conflict with clean RTX 4070 fits. B570's fit rests on one SYCL row (the held-out Vulkan row is 50.5 tok/s vs 76.7 from the SYCL fit). B580 has 3 SYCL/Ollama rows.
- Arc A770 other-host SYCL Llama 2 7B rows (64.49–73.66 from digitalScream/arthw/marfrit) are not used with the 1.7B–14B single-host rows; if a single-host SYCL table covers more models, prefer it.
- Token Atlas / RigBench datasets still contain more candidate rows not yet inspected cleanly (e.g. RX 6800 XT / RX 6900 XT / RX 7600 llama.cpp records, MI50/MI210). Only add rows with stated model, quant, backend and llama-bench method; do not mix Ollama/server end-to-end rows.

## 2. Larger-model / backend coverage and missing profiles

- Only RX 7700 XT has no row on any source. GTX 1660 SUPER (issue #34640) and RTX 3080 Ti (CUDA comment) now have one-row sparse fits; RTX 2060 aliases the 1660 SUPER fit. Remaining uncalibrated card is RX 7700 XT (quantized.uk lists it as estimated only; no clean measured row found yet).
- RTX 3060 Ti has only Vulkan/Ollama rows and no CUDA row; RX 6600 XT, B570, B580, A770, A750 and RTX 3070 Vulkan rows are `holdout_backend` rather than training; RX 9070 XT has 2 ROCm rows (Llama 2 7B 97.28, Llama 3.2 3B 178.56) plus 2 held-out Vulkan rows; RX 7900 XT has 2 rows (Llama 2 7B 112.3, Qwen3 14B 65.2) with +4.1 ms overhead and r clamped at 1.0.

## 3. Prefill, memory-model and rental-prep follow-ups

- Backend comparison on the laptop Arc 130V (Llama 2 7B Q4_0, llama.cpp b13523, one session): fastest writing is SYCL FA-on at 24.09 tok/s (+4.6% vs Vulkan FA-off 23.03), fastest prompt reading is OpenVINO GPU at 1134.47 tok/s (+62% vs Vulkan FA-off 700.09), NPU works but is very slow (0.87 / 56.47), CPU baseline 17.86 / 43.55 (Vulkan FA-off 1.29x / 16.1x CPU); end-of-session Vulkan FA-off drift +4.5% / +4.2%. Raw CSVs in `benchmarks/local/backends/`, details in `benchmarks/local/BACKENDS.md`; planner still models one fixed backend (Vulkan) per card.
- First local blind measurement on the laptop Intel Arc 130V iGPU (Vulkan, Llama 2 7B Q4_0, llama.cpp b13523): tg128 23.24 +- 0.06 tok/s (FA off) / 23.02 +- 0.08 (FA on), pp512 689.29 +- 13.28 / 439.13 +- 2.42; unseen-device default prediction 19.45 tg / 240.10 pp (-16.3% / -15.5% decode error, prefill far low), B580-efficiency alias guess 23.95 tg (+3.1% / +4.1%). Imported as held-out `benchmarks/local/` rows; details in `benchmarks/local/RESULT.md` and `PREDICTION.md`.
- Prefill size/length terms now bring both P100 2K rows (median 2.2%) and P40 long prompts (median 13.1%) into a tighter range, but both checks still rest on a few rows from one host each and use only 2,048-token P100 data; prompts shorter than 512 are clamped (no decay), and prompt-phase transfer/batching are not modelled. Next: if more long-prompt dense rows appear (e.g. 4K/8K on P100 or another architecture), test alpha there before trusting it; also compare the P100 size beta extrapolated to 70B (5.98 TFLOPS) with any future P100 large-model prefill measurement.
- CPU-layer prefill (0.5 TFLOPS term) and the adjustable reserve field are done; if better CPU prompt data appears (e.g. from a rental or public CPU-only table), replace the 0.5 TFLOPS assumption.
- Rental scripts + `holdout_rental` importer are written and tested offline (`rental/`, `benchmarks/rental/README.md`, `RENTAL_PLAN.md`), plus `rental/compare_pair.py` for Session B default-vs-adaptive gain analysis against planner predictions (tests in `test_rental_compare.py`). Not yet run on a live host: on a real Ubuntu CUDA 12.4 image verify `hf download` paths, `llama-bench` flags (`-p 0 -n 128 -d ...`, `-fa 1`, `--list-devices`), `copy_bench.cu` compile, and `-ts` behaviour when one weight is `0`; then import the CSV+manifest pairs and check the report. See getdeploying snapshot: V100-32 $0.40-$2.57 in stock, P100 ~$1.32 thin stock, RTX 3090 $0.10-$0.21, RTX 3060 $0.05-$0.09.
- When funds allow: rent the V100-32 block first (2 h), then RTX 3090 (2 h), P100 only if in stock; heterogenous pair later.

## 4. Model-family decision (Qwen vs DeepSeek, noted 2026-12-17)

- Keep Qwen2.5 7B/14B/32B and Llama for the calibrated dense benchmarks: DeepSeek-R1-Distill-Qwen-14B/32B and R1-Distill-Llama-8B use the same Qwen2.5 / Llama architectures (same layer counts and KV math), so they run at essentially the same tokens/s as those models; R1-style reasoning adds thinking tokens (latency/wall-clock cost, not decode-rate gain). DeepSeek-V2-Lite / V3 / R1 are mixture-of-experts (V3/R1 671B total, far beyond cheap old cards; V2-Lite 16B total / 2.4B active needs MoE-aware scheduling and CPU expert offload), and the simulator currently over-counts MoE weight traffic, so MoE rows were excluded. If DeepSeek is wanted for the planner later: add R1-Distill-Qwen 14B/32B as aliases of the existing Qwen profiles (no new calibration needed), and only add an MoE model type once MoE-aware FLOPs/memory and benchmark rows exist. `kernel_lab.py` currently times generic random matrix-vector shapes on CPU, not Qwen or DeepSeek layers.
- DeepSeek-V4.1-Flash (Dec 2026, open weights; the hosted model used for this assistant) is a multimodal MoE with ~552B backbone + ~196B Engram memory and ~8B active parameters per token. It is a frontier coding/agent model, not a cheap-GPU local target: at 4-bit the full weights are hundreds of GB and need a multi-GPU server with large RAM/CPU expert offload. It is not a drop-in replacement for the Qwen/Llama dense planner models; a MoE mode and cheap-VRAM offload model would be needed first.

## 5. Kernel evolution offline steps (noted 2026-12-17)

- **2026-12-19 real GPU run (laptop Arc 130V, Vulkan, wgpu 0.33):** `kernels/wgpu_gemv.py` generated and ran our own WGSL Q4_0 GEMV variants: 144 runnable variants timed over 3 Llama 2 7B shapes (144 subgroup variants skipped — installed Naga rejects `enable subgroups;`; 72 dp4a + 144 Q4_K_M skipped), 432/432 correctness checks vs float64 passed (max err 1.3e-3 f16 / 5.7e-7 fp32). Best: 4096×4096 0.1029 ms / 92.0 GB/s, 11008×4096 0.3756 ms / 67.7 GB/s, 4096×11008 0.2696 ms / 94.3 GB/s; copy ceiling 93.9 GB/s read+write; run-to-run diff ≤0.18%; roofline error -18.4% / +10.9% / -20.4% (55% unseen-device bandwidth). Split-K, large workgroups, rows/block 1 and f16 math were slower; subgroups untested due to Naga. Results imported into `research.sqlite`, report updated, details in `KERNELS_LOCAL.md`, CSV/JSON in `benchmarks/local/kernels/`; `test_wgpu_gemv.py` (main-python CPU checks; GPU quick run skipped without wgpu).
- **2026-12-19 tuned 11008×4096 Q4_0 GEMV on Arc 130V:** added `stage_x` (shared-memory activation-tile staging, bank-conflict-free transposed layout, 8/16 rows per group) to `kernels/wgpu_gemv.py`; 152 runnable variants × 3 shapes, 456/456 correctness checks passed, slow shape 0.3756 ms / 67.7 GB/s → 0.2729 ms / 93.2 GB/s (8 rows/128 threads staged, fp32; best other shapes 96.9 / 94.5 GB/s, no regression); whole sweep run twice (best-variant run-to-run +0.75% to +4.74%), results in `benchmarks/local/kernels/wgpu_gemv_q4_0_tuned.csv/.json`, imported into `research.sqlite`, details in `KERNELS_LOCAL.md`; smaller-row/serial-reduction/vec4-nibble/unroll/64-block-tile/f16 staged experiments were slower or neutral and removed.
- Downloaded llama.cpp commit `3e4dfa8f` reference kernels (MIT) into `kernels/reference/llamacpp-3e4dfa8f/`: `mmvq.cu/.cuh` (quantised matrix-vector decode), `mmq-config-pascal-dp4a.cuh`, `mmq-config-cdna.cuh`, `mmq-config-rdna2.cuh`, `common.cuh`, `vecdotq.cuh`, and `mul_mat_vec_q4_k.comp` (Vulkan). See `kernels/README.md` for provenance and the offline/online boundary.
- Offline (no GPU/compiler here): `kernel_evo.py` now generates 288 Q4_0/Q4_K_M matrix-vector schedule variants, checks both formats' tiled/split-K algorithms against float64 in NumPy (Q4_0 144/144, max error 1.7e-5; Q4_K_M 144/144 with real ggml block_q4_K 256-weight/144-byte layout, max error 1.3e-5) and stores calibrated roofline lower bounds in `research.sqlite` (`kernel_variants` incl. q4_k check columns, `kernel_roofline`; GEMV is memory-bound on every card, intensity 3.54 vs balance 49-178 FLOP/byte). `python kernel_evo.py --emit-cuda kernels/generated` writes both `gemv_q4_0.cu` and `gemv_q4_k.cu` (ggml Q4_0 18-byte and block_q4_K 144-byte layouts, 36 instantiated schedule variants each, host float64 reference check; not compiled here, nvcc on Session C host). `rental/session_c.sh` accepts a file or directory, compiles/runs both (optional `PROFILE=3090`) and saves combined `kernel_results.csv`. `python kernel_evo.py --import-results <csv>` joins measured rows (both formats) to roofline predictions and stores them in `research.sqlite` (`kernel_measured`); `--report` writes `kernel_report.html` (correctness summary, all-device roofline table, measured-vs-roofline section once imported). `--emit-triton kernels/generated` writes `gemv_q4_0_triton.py` (Triton Q4_0 GEMV, same CSV columns, syntax-checked with `ast` only; triton/torch not installed here). Tests in `test_kernel_evo.py` (9 tests; 35 Python total). Next offline: Vulkan shader template or more planner features.
- Blocked on GPU: compiling and timing real CUDA/Vulkan/ROCm kernels and storing measured configs (Session C on a modern card, ~3–4 h). Driver source (NVIDIA open kernel modules, Linux amdgpu, Mesa radv/anv, Intel IGC/Level Zero) can be read but not executed on this laptop.
