# Adaptive GPU Lab

**Will your model fit, and will a second GPU actually make it faster?**

GPU Lab helps you plan a local language model setup and measure how fast it runs. Pick a model, change the context length and compare how the same workload runs across different combinations of cards. The planner estimates performance before you buy hardware. The [automatic optimizer](optimize.py) benchmarks a local GGUF file and prints a launch command for the fastest configuration it confirmed.

[MIT license](LICENSE) · [Quick start](#quick-start) · [Extreme](#gpu-lab-extreme) · [Automatic optimizer](#automatic-optimizer) · [Laptop results](#intel-arc-130v-results) · [RunPod results](#what-the-lab-found) · [Share a benchmark](CONTRIBUTING.md) · [Technical reference](REFERENCE.md)

## Quick start

Download and extract the repository, then open **[GPU Lab.html](GPU%20Lab.html)** in a browser from the extracted folder. The simulator runs locally without a GPU, model download or server. GitHub displays the HTML source, so open the local file.

Try a 32B model on an RTX 3090 and a 3060. Increase the context length and watch how much memory remains for weights. Open [Layer Search](Layer%20Search.html) to see whether moving more layers onto the faster card helps.

## GPU Lab Extreme

**On an Intel Arc 130V laptop, Qwen2.5 0.5B Instruct went from 100.54 to 117.53 tokens/s on single server requests.** That 16.9% gain came from switching the weights from Q8_0 to Q5_K_M. Changing backends or CPU thread counts alone did not consistently beat the original Vulkan settings.

[Extreme](EXTREME.md) runs each finalist twice, reversing the order to check whether a speedup holds up. A new setting must beat the baseline by more than 3% in both rounds. The optional precision test also checks how well each model predicts a sample of text.

| Weights | File size | Decode speed | Perplexity change ↓ | Decision |
| --- | ---: | ---: | ---: | --- |
| Q8_0 | 675.7 MB | 120.19 tokens/s | Baseline | Original file |
| **Q5_K_M** | **522.2 MB** | **140.36 tokens/s** | **+0.6%** | Best repeatable gain within the cutoff |
| Q4_K_M | 491.4 MB | 138.05 tokens/s | +2.6% | Passed the cutoff |
| Q4_0 | 428.7 MB | 162.75 tokens/s | +15.3% | Fastest, exceeded the cutoff |

The table measures generation alone with llama-bench. The opening result includes prompt processing and request overhead. Lower perplexity is better. We allowed up to a 5% increase on one short technical passage. Both the original and selected models passed the same two of three answer checks, so broader quality remains an open question.

### Run Extreme locally

Use Python 3.12 and put a compatible llama.cpp build in `.local_bench/llama/`. Replace the model path below with your GGUF file. The optional server check opens a temporary loopback server and shuts it down after testing.

```sh
python extreme.py --model "models/my-model.gguf" --output profile.json --check-server
```

This command compares settings for the original file. Follow the [precision and verification steps](EXTREME.md#local-run) to test smaller copies independently.

[Backend measurements](benchmarks/local/extreme/profile.json) · [Precision trials](benchmarks/local/extreme/precision.json) · [Server checks](benchmarks/local/extreme/verification.json)

## Automatic optimizer

Already have a GGUF file? Run the local optimizer with Python 3.12 and a recent llama.cpp build. Replace the example path with your model. Omit `--bench` to use `.local_bench/llama/llama-bench` (with `.exe` on Windows) or a copy on PATH. Tested with build b13523.

```sh
python optimize.py --model "models/my-model.gguf" --bench "path/to/llama-bench" --output trial.json
```

The optimizer detects GPUs, times CPU and GPU configurations and compares layer and tensor splits when several devices are present. It uses measured single-card speeds to propose splits. The two fastest successful configurations get longer, independent reruns. The highest median on those reruns wins. The tool tests one model file at a time. On multi-GPU rigs, split candidates use all detected devices. Unsupported configurations and timeouts stay in the trial log.

- **Short check:** add `--tokens 32 --repeats 2 --limit 6`. The limit counts search trials. Finalist checks run separately.
- **Longer conversations:** add `--depth 4096` to simulate an existing context. Leave enough VRAM for that context. The suggested server command uses a single slot.
- **CPU offloading:** use `--threads 4` to set the CPU worker count. Each subprocess has a 120-second timeout by default. Increase `--timeout` for large models.

The tool prints a suggested `llama-server` command. It never starts a server, rents GPUs or downloads model weights. The optional JSON file contains local hardware details and timings. Choose a fresh filename for each run. Review results before sharing.

The comparison measures decode speed for the supplied file and workload. It does not compare answer quality, prompt processing or different quantizations. [Plan a rig without running a model](#get-commands-for-your-rig) if you only have hardware specifications.

### Intel Arc 130V results

The optimizer tested five configurations in **55 seconds** using Qwen2.5 0.5B Instruct Q8_0 on a laptop. Full Vulkan offload with flash attention reached **120.26 tokens/s** in the final check, **1.66×** the CPU baseline.

| Placement | Flash attention | Search median (tokens/s) | Recheck median (tokens/s) |
| --- | --- | ---: | ---: |
| CPU only | Off | 72.30 | — |
| 8 GPU layers | On | 77.90 | — |
| 16 GPU layers | On | 81.98 | — |
| Full GPU | Off | 119.04 | 110.22 |
| **Full GPU** | **On** | **119.19** | **120.26** |

The two full GPU settings were nearly tied in the first pass. The optimizer tested each again with five fresh samples. The CPU and partial offload rows had three samples each and did not advance. [Inspect the individual measurements](benchmarks/local/optimizer-arc130v.csv).

**Server check.** We launched the recommended settings with a 512-token context and one slot. The first 64-token request decoded at 30.11 tokens/s. The next two reached 111.77 and 109.78 tokens/s. For interactive use, measure both the first request and warmed-up performance.

To repeat the benchmark, use llama.cpp b13523 with Vulkan and the same Q8_0 file. This run used one integrated GPU. The RunPod comparisons below were separate experiments.

```sh
python optimize.py --model "models/qwen2.5-0.5b-instruct-q8_0.gguf" --threads 4 --tokens 64 --depth 0 --repeats 3 --output arc-trial.json
```

## Get commands for your rig

With Node.js installed, run this from the repository root.

```sh
node rig.js --cards 3090,3060 --model 32 --quant 0 --context 4096
```

This example selects Qwen2.5 32B in Q4_K_M. The report compares layer and tensor splits, checks whether a full copy fits on each device and prints commands for testing nearby splits. It does not launch a model. Before using those commands, replace `MODEL.gguf` and check the device order with `llama-server --list-devices`.

A card can contribute layers even when the entire model will not fit on it. Treat its estimated solo speed as a planning input. Use `--measured` for rates you have actually measured with matching settings. [See the CLI examples and assumptions](REFERENCE.md#rig-tool-llamacpp-commands).

## What the lab found

### RunPod measurements · 28 December 2026

[Experiment notes](benchmarks/runpod-2026-12-28/README.md) · [39 recorded attempts](benchmarks/runpod-2026-12-28/results.csv) · [Downloadable report](benchmarks/runpod-2026-12-28/report.html)

On two RTX A4000s, Qwen2.5 32B generated **29.42 tokens/s** with an even tensor split and **17.00 tokens/s** with an even layer split. Changing how the cards shared the work improved throughput by 73%.

| Qwen2.5 Instruct · Q4_K_M | One RTX A4000 | Two A4000s · layer split | Two A4000s · tensor split |
| --- | ---: | ---: | ---: |
| 14B | 36.29 | 37.42 | **59.46** |
| 32B | 5.00 | 17.00 | **29.42** |

Rates are generation tokens per second. The 14B model fit on one card. For 32B, the single card held 44 layers and the CPU handled the rest. Both two-card runs kept the full model on the GPUs. The 5.9× gain over one card therefore includes the benefit of eliminating CPU offload. The 14B layer run used the default split. The 32B layer run and both tensor runs used equal shares.

#### What fits when VRAM is tight?

We reserved memory on a 16 GB RTX 2000 Ada to vary the space available to llama.cpp. This tests memory pressure on one GPU. A physical 4, 6 or 8 GB card can have very different bandwidth and compute performance.

| Model | Available VRAM | Placement | Tokens/s |
| --- | ---: | --- | ---: |
| 7B Q4_K_M | 6 GiB | All layers on GPU | 45.57 |
| 7B Q4_K_M | 4 GiB | 16 GPU layers, remaining layers on CPU | 10.87 |
| 14B Q4_K_M | 8 GiB | 38 GPU layers, remaining layers on CPU | 9.19 |
| 14B Q3_K_M | 8 GiB | All layers on GPU | **26.54** |

At 8 GiB, switching 14B from Q4 to Q3 made the model small enough to stay on the GPU. It generated tokens **2.9× as fast** as the fastest Q4 configuration we tested at that limit. We did not measure the effect on answer quality.

<details>
<summary>Test settings, prefetching and failed checks</summary>

- We ran llama-bench b13523 on RunPod with CUDA 12.8, flash attention, FP16 KV cache and zero starting context depth for both tables. The A4000 comparisons shown here used 12 CPU threads. Full GPU runs and the A4000 offload baseline used three repetitions of 64 tokens. The Ada CPU offload runs used two repetitions of 24 tokens. These are short generation tests.
- On one A4000, overlapping transfers with eight synthetic FP16 matrix products reduced median time from 23.94 to 22.07 ms at batch 512. That is a 1.084× speedup in this microbenchmark. We did not measure an end-to-end generation gain from prefetching.
- The Q4_0 CUDA variants passed all 108 checks on each GPU type. After a local compilation fix, Q4_K_M passed 72 of 108 checks on the A4000. All 36 cases with 512 threads per block failed the numerical check. We excluded those timings. These experimental kernels were tested separately from llama-bench.
- Row splitting was unsupported on this build. We could not retrieve the 72B results before the temporary machines shut down, so we draw no conclusion about that model.

</details>

### Earlier experiments


| Question | Result | Evidence |
| --- | --- | --- |
| Does a small draft model help on integrated graphics? | On an Intel Arc 130V, average decode rose from **18.28 to 27.02 tokens/s** across four prompts on a quiet rerun. The first run showed a smaller gain. | [Qwen2.5 7B + 0.5B measurements](benchmarks/local/SPECDEC.md) |
| How well does the planner predict mixture-of-experts performance? | Median absolute error was **5.7%** for 28 full-GPU results and **26.8%** for 66 results with CPU experts. Host memory speed matters. | [Prediction scores](benchmarks/moe_validation/SCORE.md) |
| Can a better split help mismatched cards? | The simulator estimated a **16.5%** gain for a 3090 and two 3060s. A previously published test reported **17.4%**. This was a retrospective comparison. | [Layer search and limitations](REFERENCE.md#result-and-limits) |

These numbers describe particular configurations. The simulator estimates throughput from memory, compute and transfer costs. Drivers, thermal limits and other workloads can change the result on your machine.

## Explore the experiments

| Start here | What you can investigate |
| --- | --- |
| [Live Execution](Live%20Execution.html) | How changing memory pressure affects placement during decoding |
| [Migration Lab](Migration%20Lab.html) | When moving layers saves more time than the transfer costs |
| [GPU kernels](KERNELS_LOCAL.md) | How quantized matrix-vector kernels performed on an Arc laptop |
| [Calibration review](CALIBRATION_REVIEW.md) · [Data sources](benchmarks/SOURCES.md) | Where the measurements came from and how predictions were checked |
| [Technical reference](REFERENCE.md) | Experiment commands, formulas, assumptions and reproduction steps |

## Share a benchmark

Have a result from your own hardware? [Prepare a benchmark report](CONTRIBUTING.md) and select [Share a GPU benchmark](https://github.com/MightGuyCoding/adaptive-gpu-lab/issues/new?template=benchmark.yml) on GitHub. The local helper prints a numeric summary for review. It never uploads your data. Submissions are reviewed before inclusion.

## Development

The offline tests use Python 3.12, NumPy and Node.js (tested with Node 24). No npm install is needed. From a Python virtual environment, run the following in PowerShell.

```powershell
python -m pip install numpy
python -m unittest
node --test (Get-ChildItem test_*.js -Name)
```

The optional WebGPU smoke test needs `wgpu` and compatible hardware. For a complete rebuild and verification, run `./check.ps1` in PowerShell from a clean working copy. It rewrites reports and experiment data. Individual hardware and model experiments have additional requirements listed in their guides.

## License and attribution

The original GPU Lab code and documentation are available under the [MIT License](LICENSE).

The bundled llama.cpp reference files retain the [ggml authors’ MIT notice](kernels/reference/llamacpp-3e4dfa8f/LICENSE). Third-party measurements and model configurations retain their upstream terms. See [benchmark sources](benchmarks/SOURCES.md) for attribution, filtering and transformations, including datasets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
