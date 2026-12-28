# Rented-GPU validation plan

Purpose: replace public-benchmark assumptions with first-party measurements from a short rental, test the one claim only real hardware can settle (speed-first adaptive layer split vs llama.cpp's default split on mismatched cards), and feed the result back into `calibration.py`. No hardware purchase.

Assumptions: CUDA 12.4 or 12.9 image for Pascal/Volta (CUDA 13 dropped `sm_60/61/70`); llama.cpp built from source or a pinned release; models cached on the host disk or downloaded during setup; timings measured at full power limit; stop the instance as soon as each session script finishes. Treat every figure as one unit on a cloud host, not a lab measurement.

## Session A — single-card validation (one card per host)

Per distinct GPU model: **1.0–1.5 h of useful test time**, rent a **2–3 h block** (provisioning, image pull, model download and one retry can eat more than the tests).

| Step | Time | What it produces |
| --- | ---: | --- |
| Provision + SSH + driver check (`nvidia-smi`), pull the right CUDA image, clone/build llama.cpp | 20–30 min | working `llama-bench` with the expected `ggml_cuda_init` device line |
| Download GGUF set (Qwen2.5 7B Q4_K_M 4.7 GB, 14B 9.0 GB, 32B 19.85 GB where it fits, Llama 3.1 8B 4.9 GB, Llama 2 7B Q4_0 3.8 GB) | 10–20 min on a fast host | local models |
| `llama-bench`: decode depth 0/4096/8192 and prompt pp512/2048/4096 on 2–3 model sizes (`-ngl 99 -fa 1 -r 3`) | 15–25 min | held-out rows for `calibrate.py` (depth, model size, prefill lengths) |
| Directional copy test (`cudaMemcpy` D2D, D2H, H2D at 1 MB–256 MB; `nvidia-smi topo -m`, PCIe gen/width under load) | 10 min | link rate/latency to replace the 12 GB/s + 10 us assumption |
| Near-capacity fit check (a model that only just fits, watch for OOM) | 5–10 min | real reserve headroom vs the learned 1.0 GB |
| Retry/slack | 20–30 min | |

Priority cards and what each one buys:

1. **V100-32 (1 card, ~2 h block)** — the planner's fastest build (V100-32 x2) and 7 of its rows come from other hosts; direct check of Qwen2.5 32B at depth 0/4k/8k plus prefill lengths, and a one-card fit check for the second V100-32 assumption.
2. **P100-16 (1 card, ~1.5–2 h block; add ~45 min if the host has 2×P100)** — validates the study we imported (8 rows) and, with two P100s, the 7-row held-out dual-P100 layer-split set. Pascal needs the CUDA 12.4 build; note a lone P100 throttles under sustained load, so log clocks/temperature.
3. **RTX 3060 12GB or RTX 3090 24GB (~1.5–2 h block)** — a modern CUDA anchor where Triton/kernels work; depth/prefill checks on Qwen2.5 14B/32B and one kernel test if Session C is funded.
4. Optional: one Radeon (RX 9070 XT / RX 7900 XTX) if a cheap Vulkan/ROCm host is available; 1.5–2 h; the largest remaining uncertainty is the 10–52% backend gap, not single-card decode.

## Session B — heterogeneous pair, adaptive vs default split (once, ~2–2.5 h)

Needs one host with two different GPUs visible together. Good candidates: V100-16 + RTX 3060 12GB (44 GB total, both CUDA 12.x), or a P100 + V100/P40 pair on a provider that offers mixed slots. Identical cards cannot test the claim (adaptive and proportional give the same split), though a 2×same-card run still validates the layer-split transfer cost.

- Bring-up and model download: 30–40 min.
- Baseline `llama-bench -sm layer` default split (capacity-proportional) on Qwen2.5 32B Q4_K_M and 14B Q4_K_M, depth 0/4096, pp512/2048: 20–30 min.
- Adaptive speed-first split: pass `-ts` weights matching the layer counts computed by `planner.js` (e.g. fill the faster card to its capacity, remainder on the slower); 3–5 candidate splits × 2 models × ~1 min, plus one repeated run: 20–30 min.
- Prefill on the pair (does the second card help prompt processing?) and `-sm tensor` if the build supports it: 15–20 min.
- Slack/retry: 30 min.
- The deliverable is a measured ratio adaptive/default for 14B and 32B cross-GPU on that PCIe topology, plus the transfer cost per layer, entered as a new held-out set in `calibration.py` (does the existing layer-split simulator predict the default split and the adaptive one?). Analysis helper ready: `python rental/compare_pair.py --default <default.csv> --adaptive <adaptive.csv> --planner-json <planner_split.json>` pairs the decode rows by model and depth, prints measured adaptive gains beside the planner's 4k-context predictions, and can write JSON; tests are in `test_rental_compare.py`.

### Planner predictions for candidate pairs (simulation, context 4096, Q4_K_M, `rental/planner_split.js`)

These are what the calibrated planner expects before renting; they are predictions for Session B
to test, not measurements. Adaptive is the speed-first `-ts` split; proportional is the
capacity-proportional split that approximates llama.cpp's default `-sm layer`.

| Pair (CARD0 + CARD1) | Model | Adaptive layers / rate | Proportional layers / rate | Adaptive gain |
| --- | --- | --- | --- | ---: |
| V100 + 3060 | Qwen2.5 14B | 48+0 / 59.9 tok/s | 28+20 / 41.5 tok/s | +44% |
| V100 + 3060 | Qwen2.5 32B | 49+15 / 22.8 tok/s | 37+27 / 20.8 tok/s | +10% |
| 3090 + 3060 | Qwen2.5 14B | 48+0 / 73.5 tok/s | 32+16 / 49.9 tok/s | +47% |
| 3090 + 3060 | Qwen2.5 32B | 64+0 / 36.8 tok/s | 43+21 / 25.5 tok/s | +44% |
| P100 + V100 | Qwen2.5 14B | 0+48 / 59.9 tok/s | 24+24 / 33.3 tok/s | +80% |
| P100 + V100 | Qwen2.5 32B | 15+49 / 20.4 tok/s | 32+32 / 15.6 tok/s | +31% |
| P40 + V100-32 | Qwen2.5 14B | 0+48 / 60.1 tok/s | 20+28 / 32.4 tok/s | +85% |
| P40 + V100-32 | Qwen2.5 32B | 0+64 / 30.1 tok/s | 27+37 / 15.6 tok/s | +92% |
| P100 + P100 (identical control) | 14B / 32B | 48+48 / 23.1; 15+15 / 10.8 tok/s | same | 0% |

The largest predicted gain is a slow+fast pair where the fast card can hold the whole model
(P40 + V100-32, 14B/32B); the V100 + 3060 pair is the cheapest good test because the 14B model
fits entirely on the V100 while the 32B model needs both cards (49+15 layers). A 2x P100 control
should show no difference and tests the transfer-overhead assumption.

## Session C — kernel / kernel-evolution validation (optional, ~3–4 h on a modern card)

Only after A/B: one RTX 3060 or 3090 session on a current CUDA image with Triton installed. 45–60 min environment build, then 2–3 h running `kernel_lab.py`-style generate → check vs float64 → time → store on a real matrix-vector / GEMM shape, recording which variant wins per card. This is the first real Phase 4 data and does not need a separate card if it shares Session A's modern GPU block (add ~2–3 h).

Script ready: generate locally with `python kernel_evo.py --emit-cuda kernels/generated` (writes `gemv_q4_0.cu` and `gemv_q4_k.cu`), copy the directory, then on the host `CUDA_SRC=.../kernels/generated PROFILE=3090 bash rental/session_c.sh` (defaults to `ARCH=sm_86`; override for other cards). It compiles both harnesses with nvcc and saves combined `kernel_results.csv` with real ms, GB/s and max error for 36 schedule variants each on 3584/5120/8192 square shapes for Q4_0 and Q4_K_M. Optional cross-backend probe: `python kernel_evo.py --emit-triton kernels/generated`, then on a host with PyTorch+Triton run `python gemv_q4_0_triton.py PROFILE > triton.csv` and import with `--import-results` (syntax-checked only here; not executed). Pass `PROFILE=<profiles.csv id>` (e.g. `PROFILE=3090`) so `python kernel_evo.py --import-results kernel_results.csv` can join the timings to the card's roofline fit and store them in `research.sqlite` (`kernel_measured`). The generated CUDA source passes local static/unit checks only; no nvcc or GPU was available to compile it before the rental.

## Budget summary

| Item | GPU-hours to rent | Notes |
| --- | ---: | --- |
| V100-32 single card | 2 | priority 1 |
| P100-16 single card (or 2×P100) | 1.5–2.5 | priority 2; +45 min if two cards for dual-P100 check |
| RTX 3060/3090 single card | 1.5–2 | priority 3; includes optional mini kernel check |
| Heterogeneous pair (V100-16 + RTX 3060, or P40 + V100) | 2–2.5 | the core blueprint claim; run once |
| **First useful trip (V100-32 + P100)** | **~3.5–4 h** | validates the fastest build and the weakest fitted card |
| **Full validation across A + B** | **~7–9 h** | excludes a separate 3–4 h kernel session |

Rules for the rental: minimum-billing blocks are usually 1 h+ and hosts queue, so book 2–3 h blocks even though the test scripts should take under an hour per card; download all GGUF files with `hf download` in parallel; run scripts in a fixed order and tee logs to disk; stop the instance immediately when the session script ends. Exact prices must be checked on the provider; no purchase decision should rely on one cloud host's PCIe topology or clocks.

## Marketplace snapshot (getdeploying.com/gpus, viewed 2026-12-17)

On-demand USD per GPU per hour, cheapest listing / median across providers on that site:

| GPU | Cheapest listed | Median | Availability notes on the site |
| --- | --- | --- | --- |
| Tesla V100 32GB | $0.14 (HyperAI, 2x, not verified in stock) | $1.04 | 23 providers; in-stock examples seen: Runcrate V100 NVL 32GB $0.40, Sesterce 1x V100 32GB $2.57; check SXM/NVL/PCIe form and CUDA 12 image |
| Tesla P100 16GB | ~$1.27 (Oracle Cloud, not verified in stock) | ~$1.32 | thin listing set, available on-demand listings scarce; no P40 on-demand listings |
| Tesla P40 24GB | none | none | not listed on getdeploying; would need a community marketplace (Vast.ai/Lium/Salad) or a host that lists it |
| RTX 3060 12GB | $0.05 (Theta EdgeCloud) | $0.09 | 3 providers |
| RTX 3060 Ti 8GB | $0.09 (Salad) | $0.10 | 4 providers |
| RTX 3070 8GB | $0.05 (Theta EdgeCloud) | $0.13 | 5 providers |
| RTX 3090 24GB | $0.10 (HyperAI) | $0.21 | 7 providers |
| RTX 4090 24GB | $0.19 (Packet.ai) | $0.44 | 17 providers |
| RTX 5080 16GB | $0.25 (Lium) | $0.33 | 3 providers |
| RTX A6000 48GB | $0.35 (Thunder Compute) | $0.67 | 17 providers |
| L40S 48GB | $0.42 (Lium) | $1.69 | 40 providers |

Reading of the list against this plan: prices are small enough that rental cost is not the constraint — provisioning, stock and the right card generation are. The cheapest listed rates are often promotional or 2x-only and not verified in stock. Priorities: (1) one V100 32GB in stock for a 2 h block, PCIe preferred (or NVL/SXM if the host is fully managed); (2) substitute the P100 block if it is out of stock, or pick it up on a marketplace later; (3) an RTX 3090 or RTX 3060 12GB block for a modern CUDA anchor (3090 if the same block is to include a kernel check); (4) the heterogeneous pair is not visible as a model listing — it needs a provider that lets one host carry two different cards (or a community marketplace host), otherwise fall back to 2x same-card layer-split validation.

## Scripts ready before renting (written 2026-12-17; not yet run on a rented host)

- `rental/common.sh`: shared helpers. Pins llama.cpp commit `3e4dfa8f39f904e681737d9f512a6e6338d848aa` (October 2026, supports CUDA 12.4 and Pascal/Volta), builds `llama-bench` with the card's `CMAKE_CUDA_ARCHITECTURES` (sm_60 for P100/P40 up to sm_90), downloads the GGUF set, logs `nvidia-smi` facts/topology/clocks, and compiles/runs `rental/copy_bench.cu` (H2D/D2H/D2D at 1–256 MB).
- `rental/session_a.sh` (single card, one card visible): `PROFILE=V100-32 bash rental/session_a.sh`. Always fetches Qwen2.5 7B Q4_K_M, Llama 3.1 8B Q4_K_M and Llama 2 7B Q4_0; adds Qwen2.5 14B Q4_K_M from 11.5 GiB VRAM and Qwen2.5 32B Q4_K_M from 23 GiB. Runs `llama-bench -ngl 99 -fa 1 -r 3 --delay 1` for prefill `pp512,2048,4096` at depth 0 and decode `tg128` at depth `0,4096,8192`, writes raw `llama-bench.csv`, and emits `rental-<date>-<profile>-sessionA.csv` + `.json` manifest. Overrides: `DATE`, `OUT_DIR`, `MODELS_DIR`, `LLAMA_DIR`, `LLAMA_COMMIT`, `REPEATS`.
- `rental/session_b.sh` (two different cards visible, `CUDA_VISIBLE_DEVICES` order = `CARD0`,`CARD1`): `CARD0=V100 CARD1=3060 bash rental/session_b.sh`. Needs ≥23 GiB total VRAM; downloads Qwen2.5 14B and 32B Q4_K_M. Runs the default `-sm layer` split (no `-ts`) and the planner's adaptive `-ts` split (`pp512,2048` at depth 0; `tg128` at depth `0,4096`), emitting `...-default.{csv,json}` and `...-adaptive.{csv,json}`. `-ts` weights come from `rental/planner_split.js` (`node rental/planner_split.js --env V100 3060 > split.env`, or pass `SPLIT_ENV=split.env` generated locally when the host has no Node). Example current weights for V100 + 3060: 14B `48,0` (adaptive) vs `28,20` (proportional), 32B `49,15` vs `37,27`. Optional `ENABLE_TENSOR=1` logs a `-sm tensor` probe for 14B (raw log only, not imported).
- `rental/planner_split.js`: loads the calibrated bundle (`GPU Lab.html`), runs `planner.workstation()` for the pair, and prints adaptive/proportional/equal layer counts and `-ts` strings. `--env` prints shell `TS_14=...`, `TS_32=...` lines.
- Import: copy the `rental-*.csv` + `rental-*.json` pairs into `benchmarks/rental/` (schema in `benchmarks/rental/README.md`). `calibrate.py` keeps every row in the `holdout_rental` split, attaches depth-0 `pp` rows to the prefill holdout, and reports decode and prefill errors against the fitted parameters without refitting them. With no manifests the split is empty. Check first with `bash -n`, a local `planner_split.js` run, and `python -m unittest`; no script has been executed on a GPU host yet (no funds for a rental now).
