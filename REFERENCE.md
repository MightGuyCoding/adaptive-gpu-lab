# GPU Lab technical reference

[Back to the quick start](README.md)

## Rig tool (llama.cpp commands)

`rig.js` turns the simulator into ready `llama-server` and `llama-bench` commands for a specific set of cards. Run it with the card profile ids in the order you want llama.cpp to number the devices:

```powershell
node rig.js --cards 3090,3060 --model 32 --quant 0
node rig.js --cards 3090,3060,3060 --model 32 --quant 0 --context 4096 --link pcie3x16 --measured 3090=31.5,3060=19
node --test test_rig.js
```

It prints seven sections: per-card solo decode tok/s (tensor.js `soloRate`, or your `--measured` values, labelled); the planner's adaptive layer split (`-sm layer`, `-ngl`, `-ts`) with `--measured` recomputing the time as `sum(n_i * 1000/(rate_i*L))`; the uneven tensor split (`-sm tensor`, `-ts` integer shares summing to ~100, which split is predicted faster and the ready command); speculative decoding on the slowest card (`-md` draft, `-ts` target layers, `--draft-max`); one full-model `llama-server` per card that can hold it (replicas, one port each); an info-only prompt/write split estimate; and a self-tune recipe using `llama-bench` with neighbouring `-ts` splits. Device names come from each profile's backend (`CUDA`, `ROCm`, `Vulkan`, `SYCL`) and should be checked with `llama-server --list-devices`; mixed backends warn.

Assumptions and limits:
- Tensor split uses tensor.js's default `'overhead'` retention rule, uneven assignment and the chosen link preset (all link values are assumptions). `-sm row` is mentioned as the older alternative with the same `-ts`; its speed is not separately validated.
- Speculative decoding uses acceptance `a = 0.65` by default, printed as an assumption. Leviathan et al. 2023, ["Fast Inference from Transformers via Speculative Decoding"](https://arxiv.org/abs/2211.17192), Table 3 report acceptance about 0.5-0.9 depending on model pair and task; measure yours.
- The speculative step assumes verifying `g+1` tokens costs one target decode step (true when decode is memory-bound at batch 1), with expected tokens per step `E = (1 - a^(g+1)) / (1 - a)`.
- Replicas (one copy per card) only help when several people or requests run at once; one user gets no speed-up.
- `rig.js` is simulation only; every predicted rate is an estimate unless you supply `--measured`. The planner UI also shows the layer-split `llama-server` command under the top build result.

## Mixture-of-experts (MoE)

`fetch_configs.py --moe` downloads only the four MoE `config.json` files (`Qwen/Qwen3-Coder-30B-A3B-Instruct`, `Qwen/Qwen3.6-35B-A3B`, `google/gemma-4-26B-A4B-it`, `openai/gpt-oss-20b`) into `benchmarks/configs/`. `benchmarks/moe_models.json` records their layers, hidden size, expert count/width, `activeFrac` and `expertFrac`, computed from the configs plus the llama-bench `params_b` column (no parameters fitted on MoE rows); Qwen3-Coder 30B-A3B gives 3.35 B active parameters.

In `planner.js`, MoE models carry `moe: {activeFrac, expertFrac}`. Memory stays the full file size, while bytes read per token are `weights * activeFrac + KV cache` and FLOPs use `activeParams`. The `cpuMoe` option models llama.cpp's `--n-cpu-moe N`: expert weights of `N` of the `L` layers stay in system RAM, GPU memory becomes `weights * (1 - expertFrac * N / L) + cache`, GPU reads drop by `weights * expertFrac * (k/E) * N / L`, and a serial CPU time `weights * expertFrac * (k/E) * (N / L) * 1000 / cpuBW` ms/token is added. `cpuBW` is the existing planner option (35 GB/s default) and is an **assumption**, not a measurement. Dense model numbers are unchanged.

`tensor.js` refuses MoE models (`tensor split for MoE models is not modelled`); `rig.js` catches that reason, lists the MoE models in its `--model` choices, and adds `--n-cpu-moe N` to its commands when `N > 0`, choosing the smallest `N` in `0..L` that lets the planner keep all layers on the cards.

`run_moe.js` blind-predicted 94 depth-0 `-ngl 99` MoE rows (91 single-card plus three 2 x 3090 layer-split rows; gpt-oss 20B rows were present with file sizes) into `benchmarks/moe_validation/predicted_moe.csv` before reading measured `tg_tps`. After the prediction commit, `node run_moe.js --score` scored them in `benchmarks/moe_validation/scored_moe.csv`: at cpuBW 35 GB/s the median absolute error is 5.7% for full-GPU rows (n=28), 26.8% for CPU-expert rows (n=66), and 5.9% for the three 2 x 3090 rows; at cpuBW 50 GB/s CPU-expert rows worsen to 50.2%. Full-GPU gpt-oss rows match within 2.6%, while Gemma 4 and Qwen3.6 full-GPU rows are predicted ~20-35% too fast; CPU-expert outliers (notably RTX 5060 Ti 16GB rows) and the median implied CPU bandwidth (~26 GB/s) indicate that the global 35 GB/s `cpuBW` assumption is a rough approximation and host-dependent. Details are in `benchmarks/moe_validation/PREDICTION.md` and `SCORE.md`.

## Dynamic mixed precision

The [32B speed experiment](PRECISION.md) compares two dynamic policies with the existing adaptive scheduler, and the [CPU answer test](PRECISION_QUALITY.md) checks precision sensitivity on a smaller Qwen model. Both are standalone experiments. The default GPU Lab scheduler is unchanged.

## Adaptive layer search

Open [Layer Search.html](Layer%20Search.html) or choose Layer search in GPU Lab. Select a preset or change up to four GPUs, context, model, quantization, runtime reserve and policy. The results compare a capacity-based default against the best all-active and idle-allowed splits. The offline page runs the search in a worker. The published comparison is a fixed reference for the original scenario only.

### Reproduce the retrospective test

1. Run `python build_lab.py` to assemble the current planner and single-card calibration.
2. Run `node run_layers.js` to search the cases in [layer_trials.json](layer_trials.json). The search reads no measured mixed throughput, published layer ratios or target gains. The VM receives just the catalog, reserve and cases. This writes [predictions](layer_predictions.json) and [feasible layer assignments](layer_distributions.csv).
3. Run `python score_layers.py` separately. It checks the CSV digest, reads the two community results and scores the saved predictions in [layer_comparison.json](layer_comparison.json). Run `python build_lab.py` once more to refresh the page and `node --test test_layers.js` to verify it.

The adaptive phase starts with proportional capacity. It moves groups of layers between pairs of slots, using each simulated timing to pick the next move, halving the step until single-layer transfers are tested. Exhaustive enumeration then checks every ordered whole-layer count vector with one contiguous block per slot. It rejects assignments exceeding per-device VRAM. Idle slots are evaluated separately. Rates within 1e-9 ms of each other tie. The tie-breaker minimizes squared layer counts and then favors earlier slots. It does not model a physical distinction between identical cards.

### Result and limits

The [community benchmark](https://www.reddit.com/r/LocalLLaMA/comments/1kdd2zj/) was already known to the developer. This is a retrospective algorithm check, not an independent blind hardware test. The search uses the catalog Qwen2.5 32B Q8_0 proxy at 64 context tokens (average tg128), a 1.25 GB per-card reserve, and RTX 3090 / 3060 / 3060 in that order. The assumed default is 33/16/15. Moving from 33 to 45 layers on the fastest card accounts for the predicted gain. The two 3060s have identical cost per layer, so 18 three-card placements tie. The selected 45/10/9 is one whole-layer approximation of the published 24/5/5 ratio. The actual layer counts were not reported. The idle-allowed 45/19/0 is a separate unmeasured proposal. A custom ratio with zero should be implemented by excluding that device, not assumed to work as a runtime flag.

The search predicts +16.50% against the proportional proxy versus +17.41% measured. The same hardware with 1.50 GB reserve gives +13.56%, and a 4096-token context gives +13.40% at the default reserve. The equal-cost model makes filling the faster GPU an expected result. The four-card mixed-vendor run exercises the search space and is unvalidated. No timing here establishes real speedup on a new host.

## Calibration update · 18 December 2026

[Calibration report](calibration.html) · [Independent replay audit](CALIBRATION_REVIEW.md) · [Mixed hardware experiment](mixed_experiment.html)

Run python build_lab.py, python calibrate.py, python build_lab.py again, python audit_calibration.py and python mixed_experiment.py. The audit checks both the benchmark replay and the bundled scheduler against the exported CSV. The separate mixed experiment estimates a per-rig throughput multiplier from one reference measurement and tests it on other measurements. Four test rows from two hosts cannot establish accuracy on new machines. Neither rig changes the catalog or the budget rankings. See [source notes](benchmarks/SOURCES.md).

Run from the repository root with Python 3.12. Install NumPy for the full test suite. The optional WebGPU test needs wgpu.

```powershell
python lab.py
Start-Process .\report.html
python -m unittest -v
python sweep.py | Set-Content sweep.csv -Encoding utf8
```

The HTML report is self-contained. Each run replaces the output file. To keep the original experiment, make a copy and edit its JSON before running it.

**Main entry points**

| What | Command | Output |
| --- | --- | --- |
| Original microbatch lab | `python lab.py` | `report.html` |
| Calibrated workstation planner | `python calibrate.py`, `python build_lab.py`, open `GPU Lab.html` | `calibration.json` / `calibration.csv` / `calibration.html`, `GPU Lab.html` |
| Planner sweep and replay | `python research.py` | `research.sqlite`, `research.csv` |
| Kernel evolution (offline) | `python kernel_evo.py`, `python kernel_evo.py --report` | `research.sqlite` tables, `kernel_report.html`; `--emit-cuda` / `--emit-triton` write harnesses to `kernels/generated/` |
| Rental validation | `rental/session_a.sh`, `session_b.sh`, `session_c.sh`; import into `benchmarks/rental/`; `rental/compare_pair.py` | held-out `holdout_rental` rows and Session B comparison |
| Full offline rebuild and checks | `.\check.ps1` | runs build → calibrate → build → research → kernel loop/report → Python and Node tests |

Calibration evidence, limits and the current planner numbers are in **Hardware calibration** below; blueprint phase status is in `ROADMAP.md`, the task queue in `TODO.md`, and rental timing/priorities in `RENTAL_PLAN.md`.

```powershell
Copy-Item experiment.json trial.json
python lab.py trial.json --output trial.html
```

## First experiment

The supplied 30 layers form a synthetic pipeline. The capacities and memory rates use the approximate figures from the project brief. All compute rates, link parameters, memory requirements and operation counts are illustrative. There are no real model or device measurements here.

For eight independent microbatches, the equal split takes 699.28 simulated ms. The fastest placement takes 484.37 ms, a 30.7% reduction. It assigns layers 1-13 to the V100, 14-24 to the P40 and 25-30 to the 3060. The final six layers have a higher compute cost. Moving them to the 3060 lets the P40 finish its stage in about the same time. With a single microbatch the optimum changes to 13/7/10. The pipeline can trade first-result latency for sustained throughput.

The report holds placement fixed for the one-slot comparison. The CSV sweep searches again for each slot count. Two slots allow overlap but consume more memory, reducing feasible placements from 586 to 576 here. The same activation bytes cross each boundary in both cases.

## Designing an experiment

- Give each device a unique id. Duplicate a device with a new id to model two identical cards. Remove overrides that mention absent devices. Device names are labels. Any vendor can be represented if every layer can run there.
- Use decimal GB and MB. Fields ending in gbps mean **gigabytes per second**. Set memory_gbps and tflops to effective rates for the chosen precision. Each directed connection inherits link unless replaced in overrides. Set the reverse direction separately.
- Groups expand in order into count identical layers. Per layer, weights_mb and cache_mb stay resident. Supply total cache for all active requests. Scratch space is reused across layers on one device. Each activation slot holds one activation_mb tensor, reused in place. Include extra temporary storage in scratch_mb.
- Each used GPU must fit reserve_gb plus resident data, maximum scratch and all activation slots. The report shows this reserved peak. No spilling occurs.
- For each layer and microbatch, time in ms is max(traffic_mb / memory_gbps, gflops / tflops). Supply total local traffic including weight reads. Each stage boundary adds activation_mb / gbps + latency_us / 1000 ms.
- Each GPU has one serial compute queue. Each directed link has an independent serial transfer queue. A slot stays occupied from incoming transfer through outgoing transfer. Batches use slots cyclically. A full destination stalls the sender. First input and final output are local. Busy is compute queue occupancy over the full run.
- The equal baseline uses listed device order and gives extra layers to the earliest devices. The search checks all feasible orders, subsets and contiguous partitions with at most one stage per GPU. It minimizes completion time for the whole batch set. Ties keep the first placement found.

## Limits and next experiments

Use small cases. Stage preparation can take quadratic space in layer count and search grows combinatorially. The default --limit 100000 caps completed feasible candidates, not time spent exploring infeasible branches. Exceeding it stops the run without writing a partial winner.

Independent microbatches do not model dependent tokens in one autoregressive stream. Try one microbatch for a serial pass. This version omits host staging, shared PCIe switch contention, runtime overhead, changing cache sizes, tensor parallelism and hardware compatibility checks. The original lab.py baseline double buffers activations only. The memory experiment below adds weight transfers. Neither simulator executes real kernels.

Next, vary link rates and cache size, then compare predictions with timed single-device layer runs and directional copy measurements when hardware is available. Fit rates on one workload and evaluate timing error and placement rankings on held-out workloads before using results for purchase decisions.


## Weight prefetch and GPU swaps

Run from the project folder. Each command writes HTML and CSV using the output prefix.

```powershell
python compare.py
python compare.py --budget 12 --out capped
python compare.py --gpus 3060 V100 3090 --out swap
python compare.py --gpus 3060 V100 P40 V100 --out expanded
python compare.py --gpus P40 P40 --out pair
```

Edit systems.json to save named systems, add profiles using the same fields as experiment.json or change host_link. Use --catalog and --config to supply different files. Profile IDs are case sensitive. Duplicate cards receive suffixes like V100#2. Overrides apply to exact device IDs only. New pairs use the default link. Host rates are independent of activation links. The added P100 and 3090 profiles use illustrative compute rates.

Read console columns as system, warm ms, demand ms, prefetch ms and percent cold time saved. The original scheduler chooses the fastest resident placement. Both cold policies replay it with empty weight storage. Demand loads each missing layer when execution reaches it. Prediction uses the known layer sequence and schedules host copies as soon as the device copy engine and destination storage are free, including before the first activation arrives. Devices can load concurrently. Both policies transfer identical bytes. No statistical training is involved.

If no resident placement fits, the simulator searches again using predicted elapsed time. That fallback reserves cache, scratch and activations, then one or two largest-layer slots per overflowing stage and retains the longest prefix that fits alongside them. Slots rotate across batches and cannot be overwritten until computation finishes. The demand comparison keeps the selected placement and retention policy fixed. A blank warm time means the previous scheduler could not run this case. The search does not jointly optimize retention or cold placement for resident systems.

On the included workload, the original system takes 484.37 ms warm. Starting empty takes 2959.67 ms on demand and 1503.38 ms with prediction. Dual 3060s stream 141 GB over eight batches, illustrating the cost of insufficient VRAM. Two 3090s win warm. Adding a V100 wins cold with independent links, but two 3090s win cold with a fixed 12 GB/s total budget. This budget is a static equal split across installed GPUs, even idle cards. Neither scenario models a dynamically shared PCIe bus or GPU memory bandwidth contention. Do not infer a hardware purchase recommendation from these estimates.

## Visual workbench

Double-click GPU Lab.html to run offline. Open it in a desktop browser with JavaScript and web workers enabled. No server is required. Use each card's model menu to swap GPUs. Add GPU duplicates a 3060 initially. Remove cards with the x. Hover over the execution timeline for batch timing.

The browser catalog in profiles.csv includes 30 NVIDIA, 18 AMD and 4 Intel models (Tesla T4 and Arc 130V are spec-only, not buyable, usd 0). The Python CLI retains its original reference fixtures. Run python build_lab.py after editing profiles.csv, engine.js or visual.html. Run node --test test_lab.js to check the bundle against comparison.csv and capped.csv plus budget and control logic. Controls are simulated in tests. Visual rendering is unverified.

### Search

The default experiment uses $900, four slots, eight microbatches and Experimental mode. Select a ranked row to load it. The search considers all installed card multisets with repeats within budget, independently of the workbench. Every installed card costs money even when idle. Require multiple active vendors restricts the placement itself. The warm goal excludes streaming. The prefetched goal uses the original warm-optimal split when available and otherwise optimizes streaming. It does not reoptimize resident splits for startup.

For warm runs, an optimistic aggregate memory bound first excludes impossible builds. Up to 500 remaining warm candidates or 80 cold candidates run in full. For larger searches the quick option selects 80 builds by estimated aggregate throughput, pipeline fill, transfer time and loading cost, adding the highest scoring candidate per card count and vendor set. This heuristic can miss winners. Exhaustive bypasses shortlisting. The screen shows up to 80 fastest results. Stop search terminates the worker. High-budget exhaustive runs can take hours.

### Compatibility assumptions

- Realistic requires a common backend and excludes the legacy MI50, mixed MI210/Radeon and Blackwell with Pascal/Volta. Older NVIDIA cards assume a compatible legacy software stack. This conservative filter cannot certify a particular OS, driver, chassis or library build.
- Experimental allows all models. Transfers across vendors or backends pay two sequential host copies limited by the slower of GPU and host links. Each pays host latency. No dynamic contention is modeled.
- Theoretical assumes all cards can exchange activations directly at modeled rates. Separate VRAM limits and compute costs still apply.

Backend references include [llama.cpp multi-GPU](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md), [Intel SYCL](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md) and [ROCm Linux requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html). Bandwidth and architecture describe representative variants. Effective TFLOPS are synthetic workload assumptions. Small timing gaps have no demonstrated predictive significance.

### Price snapshot

Edit prices to enter personal USD quotes. Changes are saved in browser storage when available. Restore snapshot prices and save to reset. Old five-card example overrides are not imported. The source links in Edit prices open online and can change over time. No shopping data is fetched on startup.

- PC uses December 2026 [PCPrice.Watch](https://www.pcprice.watch/gpu-prices) 30-day medians of daily sold averages across seven eBay markets, converted to USD. Model categories can pool VRAM variants.
- TESLA codes identify 90-day sold references for the [P40](https://www.pcprice.watch/search/TESLA_P40), [P100](https://www.pcprice.watch/search/TESLA_P100_16GB) and [V100 PCIe](https://www.pcprice.watch/search/TESLA_V100_16GB). Verify form factor before pricing a particular card.
- SC uses [Silicon Cents](https://www.siliconcents.com/gpus/) typical USD prices from November 21, 2026 for the 32 GB V100 PCIe, both MI50 variants and MI210. Sample sizes are small.

Prices exclude platform expenses. Verify local availability, shipping, tax, power and cooling separately.

## Workstation planner and research harness

Open GPU Lab.html and choose Workstation planner. The existing workbench simulates microbatch pipelines. The planner has independent assumptions for a full workstation, shares edited GPU prices and models one autoregressive stream. Set a total budget, platform allowance, RAM and physical slot limit. Run experiment and select a ranked build for a layer breakdown. Export CSV records up to 15 leaders. The browser retains up to 40 runs locally when storage is allowed. Prior winners for the same model run first, with current constraints and prices reapplied. Browser history is separate from the SQLite research database.

The planner defaults are an illustrative $350 platform, a **$2,500 budget cap**, 16 GB RAM with 6 GB unavailable for CPU layers, four slots, 5 tokens/s target, 512 prompt tokens, **batch = 1** (adjustable to 16 concurrent sequences; KV memory/traffic and per-step FLOPs scale with batch while weights are shared, total tokens/s across streams is reported, and prompt/TTFT is shown for batch 1 only), a **1.0 GB per-GPU reserve** (adjustable under Performance & energy; display-attached or compute-heavy hosts need more) and a **value ladder explored up to $4,000**. Each selected build also shows **Compatibility notes** that are not part of the speed fit: CUDA 12.4/12.9 for Pascal/Volta cards, Intel Arc SYCL runtime caveat, Vega 20 Legacy ROCm driver caveat, MI210 backend isolation, Blackwell with older CUDA cards, mixed-backend experimental transfers, 8 GB cards at 8K+ context, reserve above 1 GB and CPU-layer assumptions. Every budget-compatible GPU multiset in the selected mode is checked for the fastest build inside the cap. A separate search (the value ladder) enumerates compatible builds up to the explored cost and returns the cheapest build for each at least 5% gain in rate, plus the cheapest build anywhere in that range that reaches the target — so a small increase in spend that buys a large speed jump is visible instead of hidden behind the budget edge. The platform is a single allowance, not an assembled parts list. PCIe is a fixed effective hop rate, without lane negotiation, dynamic contention or topology discovery.

### Assumptions and references

Published decimal GGUF sizes come from the bartowski tables for [7B](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF), [14B](https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF), [32B](https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF) and [70B](https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF). Layer dimensions follow the [7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json), [14B](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/raw/main/config.json), [32B](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/raw/main/config.json) and [70B](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/blob/main/config.json) configurations.

- KV bytes = 2 tensors x 2 bytes x 128 dimensions x KV heads x layers x context. Weights and KV are spread uniformly across layers. Each GPU reserves 1.25 GB by default, the value learned from public benchmark footprints; the reserve is adjustable in the planner advanced fields (synthetic image/video jobs keep their workspace reserve). Vendor VRAM is read as binary GiB and converted to decimal GB (x 1.073741824) before testing a fit. The approximation ignores separate output tensors, temporary loading allocations and OS-specific limits.
- Decode reads weights and active KV once per token. Per-device time is the larger of memory time and estimated compute time, scaled by assigned layer fraction. GPU bandwidth starts at 55% of nominal; calibrated cards use their fitted effective fraction and a fixed per-token overhead added once per pass (see Hardware calibration). CPU bandwidth starts at 35 GB/s and compute at 0.5 effective TFLOPS. Work is approximated by twice nominal parameter count plus 4 x layers x hidden size x context operations. Precision-dependent kernel speeds are uncalibrated. CPU layers execute in RAM when GPU capacity runs out.
- Prompt processing for P prompt tokens is approximated as 2 x params x P + 4 x layers x hidden x P^2 FLOPs and divided by an effective TFLOPS per GPU (calibrated from pp512 rows where available, otherwise the synthetic TFLOPS in `profiles.csv`). Time to first token is reported for single-pass builds; CPU layers are included in the prompt estimate at the assumed 0.5 effective TFLOPS shared with the decode CPU compute assumption (not measured).
- One serial sequence sums stage times. Each transition transfers a two-byte hidden vector with 10 microseconds startup. Experimental staging doubles the transition for mismatched accelerators. Speed-first fills faster cards first. Equal attempts equal GPU layer counts. Proportional uses largest remainders by usable layer capacity. Device order is price order. Transfer ordering and CPU assignment are heuristic. No prompt processing, disk load, or real model execution is measured.
- Synthetic image and video jobs use 20 and 30 serial passes respectively. Inspect planner.js for invented operation counts, activations and workspace. These settings do not correspond to measured pipelines. Electricity estimates use constant platform and per-card watts for 30 days of active hours.
- None of the compatibility filters guarantees a supported driver, memory-mapping path, chassis, cooling arrangement or working server.

### Reproduction

Run python build_lab.py, node --test test_lab.js and python -m unittest. Run python research.py for 36 context-4096 cases, 36 held-out context-8192 cases, 24 sensitivity cases and two synthetic jobs. This runner requires Node.js and Python. It appends to research.sqlite and replaces research.csv with the latest sweep. Each trial stores a bundle hash, input configuration and results. Quantization codes 0, 1 and 2 represent Q4_K_M, Q5_K_M and Q8_0. Rates are tokens/s or synthetic jobs/s. Empty rates mean no fit. A zero first-hit index means no target hit.

The held-out replay retests earlier training winners of the same model, quantization and mode. Compare replayRate against rate and historyFirst against first. This is a case-based warm start, with an exhaustive check for regression. The research runner learns nothing from hardware measurements itself; the calibrated profile parameters it uses are fixed in the bundle by calibrate.py and build_lab.py. Modes share input data, so cases are correlated.

Run python kernel_lab.py with NumPy for a separate real CPU benchmark. Five implementations per shape are checked against float64, then valid candidates are timed in randomized order over 11 repetitions. The cpu_trials table contains maximum absolute error and median microseconds. A missing median means validation failed. Timings are local, noisy and never used as GPU calibration.

Run python kernel_evo.py for the offline kernel-evolution loop: it generates 288 Q4_0 / Q4_K_M matrix-vector schedule variants (rows per block, block size, split-K, vector load width, fp32/dp4a), checks the tiled/split-K algorithm against float64 in NumPy for both formats — Q4_0 144/144 variants (max abs error 1.7e-5 on 96x512) and Q4_K_M 144/144 with the real ggml block_q4_K 256-weight/144-byte layout (fp16 d/dmin, packed 6-bit scales via get_scale_min_k4, 128 nibble bytes; max abs error 1.3e-5) — and computes roofline lower bounds per variant and GPU from the calibrated bandwidth/TFLOPS fits. Results go to `research.sqlite` tables `kernel_variants` and `kernel_roofline`. Roofline bounds are simulations, not measured kernel times: GEMV is memory-bound on every catalog card (arithmetic intensity 3.54 FLOP/byte vs machine balance 49-178 FLOP/byte), and schedule variants share the same lower bound except for partial-output traffic. Reference llama.cpp kernel sources are in `kernels/reference/llamacpp-3e4dfa8f/`; `python kernel_evo.py --emit-cuda kernels/generated` also writes CUDA harnesses for Q4_0 (`gemv_q4_0.cu`) and Q4_K_M (`gemv_q4_k.cu`, real `block_q4_K` layout with `get_scale_min_k4`), 36 schedule variants each with a CPU-reference check and event timing, ready for `rental/session_c.sh` on a rented GPU. The generated CUDA code has not been compiled or timed here; real compilation/timing needs a GPU (Session C). `python kernel_evo.py --emit-triton kernels/generated` writes a Triton Q4_0 GEMV harness (`gemv_q4_0_triton.py`, syntax-checked only; needs PyTorch+Triton on a GPU host) with the same CSV columns for `--import-results`. `python kernel_evo.py --report` writes `kernel_report.html` (variant correctness summary, roofline table for all devices, and a measured-vs-roofline table once Session C rows are imported).

## Hardware calibration against public benchmarks

Run `python calibrate.py`, then `python build_lab.py` to embed the fitted values in `GPU Lab.html`. It needs only Node.js and Python, no GPU. `calibrate.py` runs the planner's own decode simulator (`calibrate_predict.js` loads the current bundle) on 458 real token-generation measurements from public sources. `benchmarks/SOURCES.md` lists every source, licence, URL and transcription note; raw downloads and model configs stay in `benchmarks/` so a run is offline and repeatable.

- Local LLM Advisor llama.cpp measurements (CC BY 4.0), dense models only: 341 single-GPU rows on eleven RTX cards (including the 4090, added 2026-12-17 after a missing hardware-id mapping had dropped its 57 dense rows), eight model architectures, Q4_K_M / Q6_K / Q8_0 and context depths 0 to 131,072; plus 12 dual-RTX-3090 dense rows. Mixture-of-experts rows are excluded because this dense simulator would over-count their weight traffic.
- Agile Software's published P40 / V100-32 table (October 2026): 6 rows for Qwen2.5-32B and Llama 3.3 70B, single and dual card layer split.
- Agile Software's Tesla model benchmarks (August 2026): 10 rows on P40, P100, V100-16 and V100-32 with Bielik 11B, PLLuM 12B and Llama 3.1 8B, same llama-bench build and settings as the October table. Seven rows train; P100 PLLuM 12B and the Bielik Q5_K_M rows are held out as other-model / other-quantisation checks. The same article's P40 prompt-length sweep (Bielik 11B at 2048, 4096 and 8192 prompt tokens) is held out separately for long-prompt prefill validation.
- The SpecPicks will-it-run matrix (CC BY 4.0): 7 aggregated community/Ollama medians for RTX 4080 (3), RTX 3060 Ti (3) and Arc B580 (1). Context and runtime details are not stated in the matrix, so these rows only close those coverage holes; the RTX 4080 went from uncalibrated to a 3-row fit.
- llama.cpp issue #28863 single-card controls on one RX 7900 XTX (ROCm 10.0, llama-bench build f9f09f02c, `-p 2048 -n 512 -d 0 -b 4096 -ub 512 -fa 1 -r 5`): 2 rows — Qwen3.8 27B UD-Q4_K_XL (17.545 GB) at 36.05 tg512, and Qwen2.5 7B Q8_0 (8.096 GB) at 95.90. The two-card tensor-split rows in the issue are not layer split and are not used. A second single-card issue source, llama.cpp issue #34640 (Windows Vulkan, build b11495 Oct 8 before the b12966/b13171 decode regression, `-ngl 99 -p 512 -n 128 -r 2 -fa off`), gives one GTX 1660 SUPER row for Llama 3.1 8B Q4_K_S: pp512 486.6, tg128 40.0 (GGUF 4.693 GB); the b10000 control (487.6 / 40.3) and the regression rows were not added. RX 7900 XTX now has 3 ROCm training rows.
- llama.cpp SYCL scoreboard in discussion #23313: 7 llama-bench rows matching the SYCL compatibility label — Arc A770 (4 rows from one host/commit: Qwen3 1.7B Q8_0 70.10, Qwen3 14B Q4_K_M 18.01, Qwen2.5-Coder 14B 16.19, R1-Distill-Qwen 14B 16.48 tok/s; single-card `A770x1`, fp16, FA on), B570 (Llama 2 7B Q4_0, 76.72 tok/s) and B580 (two reporters, Llama 2 7B Q4_0, 80.02 and 88.13 tok/s). The Vulkan scoreboard rows for A770/B570/B580 (53.07 / 50.49 / 72.00) are now held out as other-backend checks.
- gavinbrow/p100-llm-benchmarks (CC BY 4.0): 2x Tesla P100-PCIE-16GB, llama.cpp b10970 CUDA 12.4, 545 runs. Six one-card depth-0 rows train, spanning 5.7–15.8 GB models (Llama 3.1 8B Q8_0 33.90, Qwen3.5 9B Q4_K_M 31.07, Qwen3.5 9B Q8_0 30.57, Gemma 4 12B QAT 27.17, Mistral Small 3.2 24B UD-Q4_K_XL 11.86, Qwen3.6 27B Q4_0 12.17 tok/s); P100 now has 8 training rows and is measured. Seven two-card layer-split rows (Qwen3.5 9B, Qwen3.8 27B Q4_0/Q4_K_M, Qwen3.6 27B, Gemma 4 12B, Llama 3.1 8B, Mistral Small 24B) are held out as a dual-P100 check. Three single-card Qwen3.8-27B rows (Q4_0, UD-IQ4_XS, UD-Q3_K_XL; flash attention on/auto; 512 vs 2048 prompt tokens) are used only to fit the global prompt-length decay (`benchmarks/p100_prefill_fit.csv`); the six one-card rows at 2,048 tokens from the training models remain the long-prompt holdout. The earlier diunox Arc A770 SYCL server rows were removed: their client-side end-to-end tok/s includes prompt time and is not decode-equivalent with llama-bench (A770 SYCL Llama 2 7B is 73.7 tok/s; the server table had Mistral 7B at 25.6).
- V100 32GB buyers-guide llama-bench rows (PrismML fork 3ae4f51, CUDA 12.9, `-ngl 99 -fa on -p 512 -n 128 -d 0 -r 3`): Qwen3.5 4B Q8_0 107, Qwen2.5-Coder 7B Q4_K_M 123, Gemma 4 12B QAT Q4 70, Qwen3.8 27B Q8_0 24 tok/s. V100-32 now has 7 training rows and is measured.
- Community llama-bench rows: RX 7900 XT Qwen3 14B Q4_K_M (ROCm 10 / Vulkan, 65.2 / 66.1 tok/s, pp512 1706 / 1627; rocktboy1982 benchmark docs) and RX 9070 XT Llama 3.2 3B Q4_K_M (ROCm 7.1.1 / Vulkan, median of 3 runs 178.56 / 219.84 tok/s; llama.cpp ROCm discussion #15021 comment by cipputi, 2026-07-15). ROCm trains (profile backend HIP); Vulkan is held out.
- [RTX 3060 and Intel A770](https://github.com/ggml-org/llama.cpp/issues/27137) used Vulkan on tag 9006. Decode measured 7.88 tok/s. The capacity proxy predicts 11.51. The adaptive proposal of 13.77 is unmeasured. Buffer sizes from tag 10433 are not exact layer counts for tag 9006.
- The llama.cpp CUDA scoreboard in discussion #15013: the first-post scoreboard contributes 16 rows for Llama 2 7B Q4_0 on cards present in `profiles.csv`, plus one clean comment row (#15371721, @DoctorFranky, build b7574, `-fa 0,1`: FA=1 pp512 5928.37, tg128 169.94) for RTX 3080 Ti — 17 training rows in all. They extend coverage to P100, RTX 2060 Super, 2080 Ti, 3080, 4070 Ti Super and RTX 3080 Ti (which moves from uncalibrated to a one-row sparse fit, r=0.719).
- The llama.cpp Vulkan (#10879) and ROCm (#15021) scoreboards, also Llama 2 7B Q4_0: 29 rows covering 22 cards not previously measured: 14 AMD Radeon cards, Instinct MI210 and MI50-32, all four Intel Arc models and NVIDIA RTX 3060 Ti / 3070. Where a Radeon or Instinct card has rows on both backends (7 cards), the row matching the backend declared in `profiles.csv` trains and the other backend's row is held out. The A750 Vulkan row (43.96) and RTX 3070 Vulkan row (78.71) are held out against the Token Atlas rows below.
- Token Atlas community records (transcribed via <https://tokatlas.github.io/> records; each record links to the original llama.cpp discussion #10879 comment): Arc A750 SYCL, two Llama 2 7B Q4_0 llama-bench rows (pp512 1616.11 / tg128 36.64, January 2025, threads=99; pp512 1631.21 / tg128 36.20, November 2025, threads=100, config b00279) and RTX 3070 CUDA one row (pp512 2993.73 / tg128 84.62, May 2025, threads=100, config b05529). The FA flag is not stated in the records. All three train; A750 gets a 2-row efficiency-only fit and RTX 3070 a 1-row fit.
- RigBench local LLM speeds dataset (CC BY 4.0, snapshot 2026-10-22, <https://huggingface.co/datasets/rigbench-lab/rigbench-local-llm-speeds>): one RTX 4080 CUDA row, Llama 2 7B Q4_0, tg128 143.47, pp512 9205.93, FA on, llama.cpp commit 20638e4, contributor @Ristovski, originally from the llama.cpp CUDA scoreboard discussion #15013. It trains, giving RTX 4080 4 rows (3 SpecPicks medians + 1 CUDA llama-bench row). The same reporter's FA-off row (142.49) was not added.

**Learning.** Training uses the 178 short-context (depth 0), single-card rows: Local LLM Advisor depth-0 rows (102), the two single-card P40 and V100-32 rows from the October table, 7 Agile Tesla model rows, 7 SpecPicks matrix rows, 2 RX 7900 XTX rows from llama.cpp issue #28863, 6 one-card P100 rows, 4 V100-32 guide rows, 7 SYCL scoreboard rows (A770/B570/B580), 2 ROCm community rows (RX 7900 XT, RX 9070 XT), the 17 CUDA scoreboard rows (16 first-post + the RTX 3080 Ti comment row), 19 Vulkan/ROCm training rows, 3 Token Atlas rows (A750 SYCL ×2, 3070 CUDA ×1), 1 RigBench row (4080 CUDA) and 1 GTX 1660 SUPER Vulkan FA-off row from llama.cpp issue #34640 (Llama 3.1 8B Q4_K_S). Fitted on them only: one effective-bandwidth fraction per GPU (replacing the planner's assumed 55% of nominal) and a non-negative fixed overhead in milliseconds per token per request — the overhead term is only fitted when training rows span model sizes differing by at least 50% and more than two distinct sizes, otherwise the efficiency-only fit is used (V100's two close-sized Bielik/PLLuM rows therefore get overhead 0). A card with no rows inherits a fitted sibling with the same vendor, architecture and nominal bandwidth (`2060 <- 1660S`, `2070/2080 <- 2060S`, `4070S <- 4070`, `5060 <- 5060Ti`, `MI50 <- MI50-32`); only RX 7700 XT keeps 55%. Every deeper-context row, every dual-RTX-3090 row, every dual P40/V100 row, the 7 dual-P100 rows, the three held-out model/quantisation rows and every other-backend row (including the A770/B570/B580 Vulkan rows, the A750 and 3070 Vulkan rows and the Vulkan rows for RX 7900 XT and RX 9070 XT) is held out.

**Capacity.** Training-only headroom is 1.25 GB per GPU. One held-out RTX 4060 run is a false rejection. Speed scores exclude that row. Each replay uses the measured model size. Explicit layer shares take priority, otherwise capacity proportions approximate the default. Every listed card must be active in the scored replay. Adaptive simulations are exported separately and never substituted for missing measurements.

**Prefill (prompt processing).** Prompt-phase FLOPs are approximated as 2 x params x P + 4 x layers x hidden x P^2 for P prompt tokens and divided by an effective TFLOPS per GPU fitted on 126 depth-0 pp512 training rows (Q4_K_M Local LLM Advisor rows, scoreboard rows, the Agile Tesla rows, P100 and V100-32 rows, the SYCL scoreboard rows, the two ROCm community rows, the two A750 SYCL rows, the RTX 4080 RigBench row, the RTX 3080 Ti CUDA comment row and the GTX 1660 SUPER issue row; 44 GPUs fitted). Two extra terms are fitted without touching the long-prompt holdouts. First, a per-GPU size term scales effective TFLOPS as (params / 7B)^-size_beta; it is used only when a GPU has at least 5 pp512 rows spanning 4 or more model sizes and 2x range with a log-log decline of 0.10 or more, which only P100 qualifies for (size_beta 0.271, effective TFLOPS 11.16 at the 7B reference, 8.0 at 24B, 7.68 at 27.8B; other GPUs keep 0 and the flat median). Second, a global prompt-length decay scales effective TFLOPS as max(1, P/512)^-alpha with alpha = 0.134, fitted on three P100 Qwen3.8-27B rows comparing pp512 and pp2048 (`benchmarks/p100_prefill_fit.csv`). The held-out quantisation check is the 43 non-Q4_K_M (Q8_0 / Q6_K) pp512 rows: median absolute error 9.75%, mean 10.14%, worst 40.6% (a small Qwen3.5 4B row on the 5090). Agile's two-card P40 Llama 3.3 70B pp512 measurement (101.3 tok/s) was not used in the fit; the fitted P40 TFLOPS predicts 105.0 tok/s. The P40 long-prompt holdout — Bielik 11B at 2,048 / 4,096 / 8,192 prompt tokens, never used for the fit — is now under-predicted by −7.0%, −13.1% and −18.1% (median absolute error 13.1%, down from +12% to +19% over-prediction before the length term). The second-architecture long-prompt holdout (P100, six one-card rows at 2,048 prompt tokens from 9B to 27B models) drops from median absolute error 17.3% (range −2.3% to +58.5%) to 2.2% (range −16.5% for Qwen3.5 9B Q8_0 to +2.7% for Mistral Small 24B; the two 27B rows are within 2%). Small models on P100 are now under-predicted and large models near zero; both long-prompt checks rest on only three to six rows and one host each, so they remain the least certain part of the model. The planner shows the prefill rate and time to first token at the chosen prompt length, and uses the calibrated TFLOPS (with size and length terms) only for that prompt-phase estimate (the decode memory-bound formula is unchanged).

| Held-out set | Rows | Default 55% | Per-GPU efficiency | Efficiency + overhead |
| --- | ---: | ---: | ---: | ---: |
| Deeper context (same RTX cards) | 238 of 239 | 32.1% | 14.3% | 5.1% |
| Dual RTX 3090 | 12 | 36.8% | 2.0% | 3.1% |
| Dual P40 / dual V100-32, 32B and 70B | 4 | 12.8% | 1.6% | 2.1% |
| Other model or quantisation (Bielik, PLLuM) | 3 | 10.7% | 12.7% | 4.6% |
| Other backend for the same card (Vulkan / ROCm / SYCL) | 14 | 23.7% | 19.5% | 17.95% |
| Dual P100 layer split (2x P100-PCIE-16GB) | 7 | 96.6% | 15.2% | 15.1% |
| Heterogeneous pair (RTX 3060 + Arc A770, Vulkan default split) | 1 | 80.6% | 51.2% | 46.0% |

Values are median absolute error of predicted tokens/s against measured tokens/s. On the held-out dual P40 Llama 3.3 70B row the default predicts 4.47 tok/s and the fitted model 4.73 tok/s against 4.8 measured. On the held-out other-model rows the default misses P100 PLLuM by +101% (53.8 predicted, 26.8 measured) while the fitted model predicts 28.7 (+7.1%); P40 Bielik Q5_K_M is 25.4 predicted vs 24.3 measured and V100-32 Bielik Q5_K_M 70.4 vs 70.0.

**Adopted into the planner.** `calibration.json` feeds `build_lab.py`, which writes `cal_r`, `cal_overhead_ms`, `cal_tflops` and the evidence class into each fitted profile in the bundle (aliases copy them from the sibling). `planner.js` then uses the calibrated effective bandwidth, adds the fixed overhead once per pass (not per card), reads vendor VRAM as GiB, defaults the language-model reserve to 1.25 GB, estimates prefill at the calibrated TFLOPS and defaults to a $2,500 budget cap with a $4,000 value ladder. Workbench simulations (`engine.js`, `lab.py`, `compare.py`) are unchanged. Because the calibration is embedded in `GPU Lab.html`, `research.py` sweeps run the calibrated planner: the Q4_K_M 70B default is now two V100-32 cards at $2,190 and 14.80 tok/s (14.38 tok/s at 8192 context); the old $1,000 cap still returns two P40s at 4.59 tok/s. Re-run `python calibrate.py` and `python build_lab.py` after changing benchmark data.

**Unseen cards.** If a GPU had no training rows and fell back to the 55% default, its median absolute error on its own training measurements would be 28.7% across the 44 GPUs that do have rows (worst: P100 at 114.7% over its eight rows - the default assumes 55% of 732 GB/s while the fitted P100 moves about 31% with a dp4a-less kernel path; then A770 at 109.5% over its four SYCL rows, A750 at 100.4% over its two SYCL rows, and MI210 at 79.3%). The default is therefore a poor guide for most non-CUDA and older cards. RTX 4080 moved from uncalibrated to a 3-row SpecPicks fit and now has 4 rows with the RigBench CUDA row; RTX 3080 Ti has one CUDA scoreboard comment row (sparse, r=0.719); GTX 1660 SUPER now has one Vulkan FA-off Llama 3.1 8B Q4_K_S row from issue #34640 (sparse, r=0.560, prefill 7.95 TFLOPS) and RTX 2060 inherits that fit as an alias (same Turing 336 GB/s class); only RX 7700 XT has no benchmark row on any source and keeps the default.

**Evidence and decision sensitivity.** `calibration.json` gives every catalog profile an evidence class: 13 measured (5 or more training rows: the ten Local LLM Advisor RTX cards plus the P40, P100 and V100-32), 31 sparse (1 to 4 rows), 6 alias (inherit a sibling's fit) and 1 uncalibrated (55% default: RX 7700 XT). The planner shows a tag beside the winning build, every ranked row, and each card in the layer placement; a build's class is the weakest card it uses. The default value ladder for 70B Q4_K_M at 4096 context, $2,500 budget cap, explored to $4,000, reads:

| Cheapest build for each ≥5% gain | USD | Decode tok/s | Prompt tok/s (512) | TTFT |
| --- | ---: | ---: | ---: | ---: |
| P100 + P40 | $886 | 3.49 | 29 | 18.0 s |
| P40 + P40 | $984 | 4.59 | 105 | 4.9 s |
| P100 + P100 + P100 | $1,007 | 5.16 | 42 | 12.1 s |
| P100 + P100 + V100 | $1,170 | 6.63 | 62 | 8.3 s |
| P100 + V100 + V100 | $1,333 | 9.30 | 114 | 4.5 s |
| P100 + V100-32 | $1,489 | 10.03 | 119 | 4.3 s |
| V100 + V100 + V100 | $1,496 | 13.37 | 324 | 1.6 s |
| V100 + V100 + V100-32 | $1,652 | 14.31 | 304 | 1.7 s |
| V100 + V100 + RTX 3090 | $2,795 | 15.50 | 437 | 1.2 s |
| V100-32 + RTX 3090 | $2,951 | 16.44 | 416 | 1.2 s |
| RTX 3090 + RTX 3090 | $3,712 | 18.11 | 599 | 0.9 s |

The fastest build inside the $2,500 cap is V100-32 x2 at $2,190 and 14.80 tok/s (about 298 tok/s prompt, 1.7 s TTFT at 512 tokens). P100 prompt estimates are lower after the size and length terms: P100 x3 for 70B now shows 42 tok/s and 12.1 s TTFT (previously 70 tok/s and 7.3 s), which does not change the decode ranking or target hit. With eight P100 rows (including 24B/27B models) P100 efficiency rises from 29.4% to 30.9% and P100 x3 reaches 5.16 tok/s at $1,007, the cheapest target hit; V100 x3 at $1,496 (13.37 tok/s) remains the robust value step. Re-running the search and ladder under perturbations of the weak classes:

| Scenario | Fastest within $2,500 | Cheapest reaching 5 tok/s (≤ $4,000) |
| --- | --- | --- |
| Adopted fit | V100-32 x2, $2,190, 14.80 tok/s | P100 x3, $1,007, 5.16 tok/s |
| Sparse cards 15% slower | V100-32 x2, $2,190, 14.80 tok/s | P100 x3, $1,007, 5.16 tok/s |
| Sparse cards 15% faster | V100 x2 + RTX 3080 Ti x2, $2,432, 16.27 tok/s | P100 x3, $1,007, 5.16 tok/s |
| Sparse, alias and uncalibrated cards reset to 55% | V100-32 x2, $2,190, 14.80 tok/s | P100 x3, $1,007, 5.16 tok/s |

The top cards are now measured (V100-32 has 7 rows, P100 has 8), so a 15% slowdown of the remaining sparse cards leaves the fastest build and the cheapest target hit unchanged. When sparse cards get 15% faster, V100 (2 rows) and the new one-row RTX 3080 Ti fit both rise, and a four-card V100 x2 + RTX 3080 Ti x2 build at $2,432 reaches 16.27 tok/s, overtaking the measured V100-32 x2 top build; the P100 x3 target hit still does not move. Resetting weak cards to the 55% default also leaves both answers unchanged. The top decision still rests on measured V100-32 efficiency, while the cheapest target hit rests on measured P100 efficiency; a faster sparse-card tail is now the main alternative build the sensitivity run exposes.

**Rental validation hook (offline for now).** No GPU has been rented yet, so the `holdout_rental` split is empty. The scripts and importer are ready: `rental/session_a.sh` (single card, `llama-bench` prefill `pp512/2048/4096` and decode `tg128` at depth `0/4096/8192`, host facts, topology, copy test), `rental/session_b.sh` (heterogeneous pair, default `-sm layer` vs planner speed-first `-ts` weights from `rental/planner_split.js`), and `benchmarks/rental/` manifests (`benchmarks/rental/README.md`). `calibrate.py` keeps imported rows in `holdout_rental`, never fits them, and checks their decode and prefill rates against the fitted parameters (section `rental` in the prefill metrics). For a Session B pair, `python rental/compare_pair.py --default ... --adaptive ... --planner-json ...` pairs decode rows by model/depth and prints measured adaptive gains beside the planner predictions. `RENTAL_PLAN.md` has the session budget and per-card priorities; the scripts pass `bash -n` and the importer/planner-split helper pass unit tests, but neither has run on a GPU host.

Results are written to `calibration.csv` (row by row), `calibration.html` (summary report), `calibration.json` (learned parameters, evidence classes and bundle hash) and `research.sqlite` table `calibration_fits`. `planner.js` accepts optional `kvMb` (MB of growing KV cache per token) and `params` (billions) on a model entry so calibration models reuse the same `workload()`; existing planner models behave identically.

Limits: each measurement is one host with its own CPU, driver and thermal state; 31 of the 44 fitted profiles have one to four training rows, mostly from one or two small models (the Llama 2 7B Q4_0 scoreboards, the Agile Bielik/PLLuM rows, the SYCL scoreboard, the RX 7900 XTX issue rows and the single GTX 1660 SUPER issue #34640 row), so their overhead is zero or uncertain and their 7B-70B efficiency carries more uncertainty than the thirteen measured cards. RTX 3080 Ti rests on a single comment row from the CUDA scoreboard discussion (#15371721), so its 0.719 efficiency and 81.5 prefill TFLOPS are 7B-only estimates. GTX 1660 SUPER rests on one Vulkan flash-attention-off row for a 8B Q4_K_S model even though profile.csv labels it CUDA (RTX 2060 inherits that fit as an alias); both should be treated as rough estimates. P100 now has 8 rows (including 24B and 27B models) and V100-32 has 7; V100-16 still has only two close-sized Bielik/PLLuM rows, so its fit is efficiency-only. Arc A770's fit uses four SYCL llama-bench rows from one host (Qwen3 1.7B–14B) with a 2.7 ms per-token overhead; the earlier diunox Arc A770 SYCL server rows were deliberately removed because their client-side end-to-end tok/s includes prompt processing and is not comparable with llama-bench decode (the removed Qwen3-14B Q4_K_M server figure was 14.7 tok/s against 18.0 for the same model in llama-bench). B570 rests on a single SYCL row (Vulkan is 52% slower on the held-out row) and B580 on three SYCL/Ollama rows; A750 now has two SYCL llama-bench rows from Token Atlas (efficiency-only, Vulkan held out at −17.2%), RTX 3070 one CUDA row from Token Atlas (Vulkan held out +7.5%) and RTX 4080 four rows (three SpecPicks medians plus one RigBench CUDA row). The seven SpecPicks matrix rows for RTX 4080, RTX 3060 Ti and Arc B580 are aggregated community/Ollama medians with context and runtime settings not stated; three of the four RTX 4080 rows are from that matrix, so its fit is still weighted toward unclear settings, and the A750/3070 Token Atlas records do not state their FA flag. The RX 7900 XTX issue rows are single-card controls from a two-card tensor-split study on one machine; the two-card tensor-split results themselves are not layer split and were not used. Measured backends do not always match the compatibility label in `profiles.csv` (RTX 3060 Ti / 3070 were measured under Vulkan, not CUDA; RX 6600 XT and RTX 3070 use FA-off rows; MI50-32 uses ROCm though labelled Legacy), and switching backend on a measured Radeon or Arc card changes throughput by 10–52% in the held-out check. The dual-P100 holdout comes from one two-card machine where a lone P100 throttles and two cards share the heat, so single-card rows and dual-card rows differ by up to 27% for the same model. Agile's 10-row Tesla model table is from a vendor bench (the seller discloses it sells these cards) with one unit per card and standard deviations only for two rows. The prefill fit is checked on other quantisations at 512 prompt tokens (9.75% median), on one P40 long-prompt sweep (2K-8K, errors -7.0% to -18.1% after the length term) and on six P100 rows at 2,048 prompt tokens (median 2.2%, errors -16.5% for a 9B model to +2.7% for 24B: the size beta 0.271 and global length alpha 0.134 are fitted on P100 rows from the same study, Qwen3.8-27B at 512 vs 2048 tokens, and both long-prompt checks rest on only a few rows from one host each); the dense 4096-prompt rows in the Local LLM Advisor dataset are all mixture-of-experts and excluded, and builds with CPU layers add a synthetic 0.5 TFLOPS CPU prompt-processing term (about 29 tok/s and 18.0 s TTFT for the 70B P100 + P40 ladder row) that is an assumption, not a measurement. Mixture-of-experts models are not modelled; KV growth of models with mixed attention comes from their Hugging Face configs (full layers use global head dimensions where given, sliding layers stop at their window, Qwen linear-attention state is ignored) and the larger residuals sit at very long context; the 1.0 GB reserve is the most optimistic value the measurements allow, so treat it as a fit check rather than an out-of-memory guarantee. `test_calibrate.py` checks row and split hygiene, capacity learning, Gemma KV arithmetic, parameter bounds, aliases, the dual P40 row, unseen-device accounting, other-model, other-backend, dual-P100 and prefill holdouts, value-ladder sensitivity and that the fitted correction lowers held-out error.

## Live adaptive execution

Open [Live Execution](Live%20Execution.html) offline. Pick cards and a scenario, step through the run or play it, and adjust load and memory per GPU. Export JSON to keep the trace. To regenerate from the current profiles, run these commands in order.

```powershell
python build_lab.py
node run_live.js
python build_lab.py
node --test test_live.js
```

All four policies start with the same warm layer-search winner. Fixed waits whenever its placement cannot fit. Repair selects the fastest feasible split only when forced. Greedy follows the instantaneous fastest split. Live moves voluntarily only when copying pays back under both recent load samples, extending the forecast from 6 to 24 seconds as conditions persist. It can move immediately under memory pressure. No controller sees future samples.

The 405 runs in live_results.json cover five presets (second-by-second in live_trace.csv), 50 seeds at each of four link speeds and 100 matched variable-duration seeds per rig. With a 32B Q8 model and fixed 64-token context, live beat repair on 92/100 variable traces on the 3090 and two 3060s and 67/100 with the 3090, RX 6800 and A770. Mean throughput rose 10.28% and 5.60% respectively. Steady and one-second spike presets lost 0.20% to decision overhead.

These are simulated decode rates. Load scales compute and bandwidth together. Memory pressure is announced demand that can wait during copies or pauses. The model assumes no eviction, reload or state loss. Transfers serialize weights and KV with 40 ms setup, two hops across backends and a 2 ms planning charge per decision. Cross-vendor compatibility and costs need hardware validation.

## Learned scheduler

Open [Migration Lab](Migration%20Lab.html) offline to compare layer placements on a 60-second trace. The [stress study](STRESS.md) tests the effect of transfer speed, contention and extra decision time on the gain from adaptive sizing. Run `node run_stress.js` to repeat it.

Run `node check_memory.js` to reproduce the [weight format diagnostic](memory_diagnostic.json). It replays the same 500 stress traces per rig across Q8, Q5 and Q4 using adaptive sizing. In the replay page, keep the seed, GPU slots and workload unchanged, change the weight format, and compare **Tokens / second** and **No fit (s)** across runs. **Throughput change** compares schedulers within the selected format. The model estimates memory traffic and fit using one fixed 64-token context. It does not measure output quality or format-specific kernel performance.

The [fine-grained migration and ablation study](FINE.md) tests five layer limits and adaptive sizing against the asynchronous hybrid. It also switches three cost-aware decisions on and off independently. Run `node run_fine.js` to regenerate `fine_results.json` and `fine_traces.csv` or `node --test test_fine.js` for the focused checks.

The [cost-aware decision experiment](COST.md) compares four scheduling policies on 2,000 unseen traces across two rigs. Run `node run_cost.js` to regenerate `cost_results.json` or `node --test test_cost.js` to check the controller. The asynchronous hybrid remains available as the reference scheduler.

The [synthetic workload and telemetry experiment](TELEMETRY.md) compares no prefetch, the original predictor and a retrained predictor on the same GPU loads. Run `node run_telemetry.js --eval-only` to replay the frozen model or `node run_telemetry.js` to train and evaluate. The separate files `telemetry_weights.json` and `telemetry_results.json` preserve the original scheduler and weights.

The [predictive prefetch experiment](PREFETCH.md) tests whether moving layers before a predicted VRAM shortage reduces forced transfers. Run `node run_prefetch.js` to compare against the frozen asynchronous hybrid on 2,000 fresh workloads and two rigs. The results are saved in `prefetch_results.json`. This experiment leaves the default scheduler unchanged.

The [asynchronous migration experiment](ASYNC.md) compares the same frozen hybrid decisions with and without computation during layer transfers. Run `node run_async.js` for 4,000 paired simulations and `node --test test_async.js` for the migration checks. The results are saved in `async_results.json`.

The [hybrid scheduler](HYBRID.md) learns which policy to use when the adaptive and learned controllers disagree. Run `node run_hybrid.js --eval-only` to replay the frozen selector on 2,000 traces across two rigs. Run `node run_hybrid.js` to refit the selector and repeat the evaluation.

See [training and unseen workload results](LEARNING.md). Run `node run_learning.js --eval-only` to replay the frozen model or `node run_learning.js` to retrain and evaluate. The learned controller is optional and runs in the offline Node simulator. The dashboard retains the original adaptive scheduler.
