# Adaptive GPU Lab

**Will your model fit, and will a second GPU actually make it faster?**

GPU Lab is an offline simulator for running language models on consumer hardware. Pick a model, change the context length and compare how the same workload runs across different combinations of cards. The command-line planner turns the estimates into llama.cpp commands you can test on your own machine.

[MIT license](LICENSE) · [Quick start](#quick-start) · [RunPod results](#what-the-lab-found) · [Share a benchmark](CONTRIBUTING.md) · [Technical reference](REFERENCE.md)

## Quick start

Download and extract the repository, then open **[GPU Lab.html](GPU%20Lab.html)** in a browser from the extracted folder. The simulator runs locally without a GPU, model download or server. GitHub displays the HTML source, so open the local file.

Try a 32B model on an RTX 3090 and a 3060. Increase the context length and watch how much memory remains for weights. Open [Layer Search](Layer%20Search.html) to see whether moving more layers onto the faster card helps.

### Get commands for your rig

With Node.js installed, run this from the repository root.

```sh
node rig.js --cards 3090,3060 --model 32 --quant 0 --context 4096
```

This example selects Qwen2.5 32B in Q4_K_M. The report compares layer and tensor splits, checks whether a full copy fits on each device and prints commands for testing nearby splits. It does not launch a model. Before using those commands, replace `MODEL.gguf` and check the device order with `llama-server --list-devices`.

A card can contribute layers even when the entire model will not fit on it. Treat its estimated solo speed as a planning input. Use `--measured` for rates you have actually measured with matching settings. [See the CLI examples and assumptions](REFERENCE.md#rig-tool-llamacpp-commands).

## What the lab found

### RunPod measurements · 28 December 2026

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

- We ran llama-bench b13523 on RunPod with CUDA 12.8, flash attention, FP16 KV cache and zero starting context depth for both tables. The A4000 runs used 12 CPU threads. Full GPU runs and the A4000 offload baseline used three repetitions of 64 tokens. The Ada CPU offload runs used two repetitions of 24 tokens. These are short generation tests.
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
