# Adaptive GPU Lab

**Will your model fit, and will a second GPU actually make it faster?**

GPU Lab is an offline simulator for running language models on consumer hardware. Pick a model, change the context length and compare how the same workload runs across different combinations of cards. The command-line planner turns the estimates into llama.cpp commands you can test on your own machine.

[MIT license](LICENSE) · [Quick start](#quick-start) · [Results](#what-the-lab-found) · [Share a benchmark](CONTRIBUTING.md) · [Technical reference](REFERENCE.md)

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
