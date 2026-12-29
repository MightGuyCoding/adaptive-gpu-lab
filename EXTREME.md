# GPU Lab Extreme

Extreme compares installed llama.cpp builds on this computer. It starts from a full-GPU baseline and keeps them unless a challenger wins by more than 3% twice. For initial device discovery, multi-GPU placement and CPU fallback, run the original optimizer first.

## Local run

Use Python 3.12 and a trusted local GGUF. Put the baseline llama.cpp binaries in `.local_bench/llama/`. Additional builds may go into `.local_bench/llama-sycl*/` and `.local_bench/llama-openvino*/`. Pass `--bin-dir` to use a different parent directory. All builds should have the same llama.cpp build number. This experiment used b13523.

```sh
python extreme.py --model model.gguf --output profile.json --check-server
python extreme_precision.py --model model.gguf --profile profile.json --text KERNELS_LOCAL.md --output precision.json
python extreme_verify.py --model model.gguf --profile profile.json --trial precision.json --save-model screened.gguf --output verification.json
```

Choose new output filenames for each run. The first command is enough for a same-model test. None of these commands rents hardware or downloads weights.

1. **Settings.** The first listed device in the default build is the baseline with four CPU threads, 99 requested GPU layers and flash attention enabled. The tool also tries other thread counts, disabling flash attention, CPU only, and available SYCL or OpenVINO GPU builds. The same physical adapter can appear in several backends. Each trial uses just one backend.
2. **Confirmation.** The tool screens using three samples, then compares the baseline and the two fastest challengers in forward and reverse order with five samples each. Each sample generates 64 tokens by default. The minimum of the two relative gains determines which eligible candidate wins. Use `--depth 4096` to change the initial benchmark context. The server probes and precision runs are separate short-context tests.
3. **Local requests.** With `--check-server`, a two-slot llama-server listens on a temporary loopback port and exits after testing. A warmup precedes three single requests and three pairs. Pair throughput counts all generated tokens divided by elapsed wall time, including prompt processing. Three fixed prompts test arithmetic, sequence completion and a capital city. These are smoke checks. They cannot establish general quality.
4. **Optional precision experiment.** This step requires `llama-quantize`, `llama-perplexity`, and a profile for the default backend. It creates temporary Q5_K_M, Q4_K_M and Q4_0 derivatives. Requantizing a quantized file can lose more information than starting with high-precision weights. Use an evaluation text long enough for six 128-token chunks. Perplexity measures how surprising the text is to the model. Lower is better. The experimental screen requires both speed wins and no more than a 5% rise in perplexity. That threshold is a heuristic, not a guarantee of answer quality.
5. **Verification.** If a smaller copy qualifies, the final command rebuilds it, checks its hash, saves it beside the original using a new filename, and compares both on the loopback server. Check the single-request and concurrent results separately. Keep the original model if performance or answers regress. If the profile retains the original precision, there is no derivative to rebuild.

For reproducibility, keep the laptop plugged in, close other heavy applications and rerun on your own prompts. The three JSON reports store measurements and settings without prompt outputs. They can contain device IDs and hashes of your input files. Review them before sharing.

Run the offline regression tests with `python -m unittest test_optimize test_extreme`.

## Laptop trial · Intel Arc 130V

We tested Qwen2.5 0.5B Instruct with a Q8_0 source file. The baseline used four CPU threads, full Vulkan offload and flash attention. It kept its place after nine settings were screened. One and two CPU threads each won a round by more than 3%, but neither cleared that threshold twice. The pool also included CPU, SYCL and OpenVINO GPU runs. These backends use the same physical machine.

### How much does reducing precision help?

| Weights | File size (MB) | Decode tokens/s | Perplexity | Change in perplexity |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 source | 675.7 | 120.19 | 53.27 | — |
| Q5_K_M | 522.2 | 140.36 | 53.60 | +0.6% |
| Q4_K_M | 491.4 | 138.05 | 54.65 | +2.6% |
| Q4_0 | 428.7 | 162.75 | 61.40 | +15.3% |

Rates are pooled medians from two confirmation rounds with five samples each, using 64 generated tokens and no starting context. Q4_0 was fastest but crossed the 5% perplexity limit. Q5_K_M had the best worst-round improvement among the remaining candidates. Text was the first six 128-token chunks of the local KERNELS_LOCAL.md file. This small technical passage is a narrow test. A different model, task or power state can change the ranking.

### Loopback verification

With a two-slot server and three requests per case, single-request median wall throughput moved from **100.54 to 117.53 tokens/s** (+16.9%). The paired median moved from 103.65 to 209.26 aggregate tokens/s, but pairs varied widely (19–208 and 72–221 tokens/s respectively). Repeat the paired test before drawing a scaling conclusion. Both models passed the same two of three exact-answer checks and missed the sequence prompt. These tests do not establish equivalent quality.

### Saved measurements

- [Backend and thread settings](benchmarks/local/extreme/profile.json)
- [Precision results and sample timings](benchmarks/local/extreme/precision.json)
- [Loopback verification and answer checks](benchmarks/local/extreme/verification.json)

The dataset includes timing samples and model hashes. Bring your own GGUF file and llama.cpp binaries. The verification command saves the selected model at the path you specify with `--save-model`.
