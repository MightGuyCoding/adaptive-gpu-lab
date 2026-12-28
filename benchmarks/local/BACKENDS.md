# llama.cpp backend comparison on the laptop Arc 130V (Llama 2 7B Q4_0)

Date: 2026-12-19 (one session, AC power). Hardware: Intel Core Ultra 5 226V (8 threads),
integrated Intel Arc 130V GPU, Intel AI Boost NPU 4000, 16 GB LPDDR5X shared between CPU and GPU.
Software: llama.cpp build b13523 (commit `6e5718293`) for every backend, OpenVINO 2026.5.1
plugin for the OpenVINO build, and the same model file, Llama 2 7B Q4_0
(sha256 `78b8f977...d24d48`, 3.83 GB weights).

Each backend ran the agreed command after one discarded warm-up, with `-p 512 -n 128 -r 5 -o csv`
and about 60 s of idle time between backends:

```sh
.local_bench\llama\llama-bench.exe -m .local_bench\llama-2-7b.Q4_0.gguf -p 512 -n 128 -r 5 -o csv -ngl 99 -fa 0,1
.local_bench\llama-sycl\llama-bench.exe -m .local_bench\llama-2-7b.Q4_0.gguf -p 512 -n 128 -r 5 -o csv -ngl 99 -fa 0,1
GGML_OPENVINO_DEVICE=GPU .local_bench\llama-openvino-2026.5.1\llama-bench.exe -m .local_bench\llama-2-7b.Q4_0.gguf -p 512 -n 128 -r 5 -o csv -ngl 99
GGML_OPENVINO_DEVICE=NPU .local_bench\llama-openvino-2026.5.1\llama-bench.exe -m .local_bench\llama-2-7b.Q4_0.gguf -p 512 -n 128 -r 5 -o csv -ngl 99
.local_bench\llama-cpu\llama-bench.exe -m .local_bench\llama-2-7b.Q4_0.gguf -p 512 -n 128 -r 5 -o csv -t 8
.local_bench\llama-cpu\llama-bench.exe -m .local_bench\llama-2-7b.Q4_0.gguf -p 512 -n 128 -r 5 -o csv
```

The raw unmodified CSV outputs are the files in `benchmarks/local/backends/`; stderr logs are in
`.local_bench/logs/` (not committed). `-fa` was not passed for OpenVINO or CPU, so their CSV
reports `flash_attn = -1` (tool default). "Speed vs Vulkan FA-off" is the measured speed divided
by the first row's speed for the same test.

## Measured results

| Backend | Device | FA | tg128 tok/s (write) | pp512 tok/s (read prompt) | Speed vs Vulkan FA-off (write / prompt) |
| --- | --- | --- | ---: | ---: | ---: |
| Vulkan (start) | Arc 130V GPU | off (0) | 23.03 ± 0.10 | 700.09 ± 2.70 | 1.00x / 1.00x |
| Vulkan (start) | Arc 130V GPU | on (1) | 22.82 ± 0.08 | 494.81 ± 1.13 | 0.99x / 0.71x |
| SYCL | Arc 130V GPU | off (0) | 23.57 ± 0.06 | 130.56 ± 0.04 | 1.02x / 0.19x |
| SYCL | Arc 130V GPU | on (1) | 24.09 ± 0.02 | 120.40 ± 0.25 | 1.05x / 0.17x |
| OpenVINO GPU | Arc 130V GPU (iGPU) | default (-1) | 19.98 ± 0.12 | 1134.47 ± 198.31 | 0.87x / 1.62x |
| OpenVINO NPU | Intel AI Boost (NPU 4000) | default (-1) | 0.87 ± 0.01 | 56.47 ± 1.14 | 0.04x / 0.08x |
| CPU `-t 8` | Core Ultra 5 226V (8 threads) | default (-1) | 17.16 ± 0.16 | 43.33 ± 0.45 | 0.74x / 0.06x |
| CPU default threads | Core Ultra 5 226V (8 threads) | default (-1) | 17.86 ± 0.14 | 43.55 ± 0.45 | 0.78x / 0.06x |

Mean ± standard deviation over the 5 repetitions reported by `llama-bench`.

## Fastest backends

- **Writing (tg128, token generation): SYCL with FA on** at 24.09 tok/s, 4.6% faster than
  Vulkan FA-off (23.03 tok/s). SYCL FA-off is also slightly ahead (23.57 tok/s, +2.3%). The
  spread between the best and worst GPU writing results is small, so this is a narrow win, not a
  different class of speed.
- **Reading a prompt (pp512, prefill): OpenVINO GPU** at 1134.47 tok/s, 62% faster than
  Vulkan FA-off (700.09 tok/s, 1.62x). Its repetition spread is large (±198 tok/s, about ±17%),
  but the gap to second place is far bigger than that spread. SYCL is the slowest GPU option for
  prompt reading (130.56 tok/s, only 0.19x Vulkan FA-off), and Vulkan FA-on is slower than
  Vulkan FA-off here (0.71x).
- **Start vs end Vulkan check (FA off, same command run once more at the end):** writing moved
  from 23.03 to 24.06 tok/s (**+4.5%**), prompt reading from 700.09 to 729.47 tok/s (**+4.2%**).
  The laptop did not slow down over the session; the final run was slightly faster.

## NPU result

The NPU run succeeded without an error: OpenVINO selected the Intel AI Boost NPU 4000 and
produced a normal CSV. It is simply very slow on this model: 0.87 tok/s writing (about 0.04x
Vulkan FA-off, and 20x slower than the CPU) and 56.47 tok/s prompt reading (0.08x Vulkan
FA-off, only about 1.3x the CPU). Each NPU run took about 15 minutes (the warm-up took about 18
minutes) versus about 1–2 minutes for the GPU backends.

## CPU-only baseline

The CPU build reported 8 threads by default, and `-t 8` also selected 8 threads; the small
difference between the two CPU rows (17.86 vs 17.16 tok/s) is run-to-run/order noise rather than
a different thread count. Against the faster CPU row (default, 17.86 tok/s / 43.55 tok/s):

- Vulkan FA-off is **1.29x faster at writing** (23.03 vs 17.86 tok/s) and **16.1x faster at
  reading a prompt** (700.09 vs 43.55 tok/s).
- The best GPU results are SYCL FA-on at 1.35x CPU for writing and OpenVINO GPU at 26x CPU for
  prompt reading.
- The NPU is slower than the CPU for writing (0.87 vs 17.86 tok/s) and only slightly faster for
  prompt reading (56.47 vs 43.55 tok/s).

## Limits

- One laptop, one session, one model and quantisation (Llama 2 7B Q4_0 on 16 GB shared memory).
  These numbers are a snapshot, not a guarantee for other Arc 130V laptops, models or prompts.
- The GPU and CPU share memory and power/thermal limits inside a thin laptop. The final Vulkan
  FA-off row drifted by about 4.5% (faster) over the session, and the final Vulkan FA-on prompt
  row in `vulkan-drift.csv` moved much more (494.81 to 808.87 tok/s) than the FA-off row; treat
  prefill/prefill-FA numbers as noisier than decode numbers. The long NPU runs also heated the
  machine between backends.
- All llama-bench tools are from the same release, b13523 (build number 13523, commit
  `6e5718293`), but each backend folder bundles its own runtime libraries: Vulkan shader
  compiler/codegen in `llama/`, the SYCL/oneAPI Level Zero runtime in `llama-sycl/` (SYCL driver
  version `1.17.39894+4`), the OpenVINO 2026.5.1 plugin in `llama-openvino-2026.5.1/`, and the
  CPU `ggml-cpu-alderlake.dll` build in `llama-cpu/`. Different builds, drivers or flash-attention
  behaviour can change results.
- OpenVINO and CPU were run with their default flash-attention setting (CSV value -1), while
  Vulkan and SYCL were explicitly run with FA off and on; the comparison is between the agreed
  commands for each backend, not a full tuning sweep.

## What this means for the simulator

The Arc 130V profile's `backend` field is Vulkan; another backend is clearly faster on one phase
(OpenVINO GPU is 62% faster at prompt reading, SYCL is 4.6% faster at writing), but the planner
models one fixed backend per card, so no code was changed here.
