# Kernel evolution: offline reference corpus and simulation plan

Phase 4 of the blueprint needs a loop of: generate a kernel variant, check its numbers against a
float64 reference, time it, and store the winning configuration per GPU. Real GPU timing needs a GPU
and a driver/toolchain; this folder holds open-source kernel code that can be studied and turned into
variants **offline**, plus the boundary between what can be simulated locally and what waits for a
rented GPU.

## WGSL GEMV harness modules (`kernels/`)

- `kernels/wgpu_gemv.py` — CLI entry point: base and `--shards` drivers; re-exports all names.
- `kernels/gemv_pack.py` — `pack_q4_0`/`unpack_q4_0` and `pack_q4_k`/`unpack_q4_k` weight plane repacking.
- `kernels/gemv_wgsl.py` — WGSL generators for Q4_0, Q4_K_M, split-K reduce and copy ceiling kernels.
- `kernels/gemv_grid.py` — shapes, variant grids, output paths, timing constants and grid helpers.
- `kernels/gemv_fused.py` — `--fused` driver comparing full, separate shard and fused launches.

## Reference sources downloaded (no GPU needed)

`reference/llamacpp-3e4dfa8f/` is pinned to llama.cpp commit
`3e4dfa8f39f904e681737d9f512a6e6338d848aa` (October 2026, MIT licence; `LICENSE` copied alongside)
from <https://github.com/ggml-org/llama.cpp>. These are the dense-decode kernels our calibrated
planner models as memory-bound matrix-vector work:

- `mmvq.cu`, `mmvq.cuh` — quantised matrix-vector multiply (`mul_mat_vec_q`) used for batch-size-1
  token generation (the decode path in `GPU Lab.html`).
- `mmq-config-pascal-dp4a.cuh`, `mmq-config-cdna.cuh`, `mmq-config-rdna2.cuh` — per-architecture
  tile/block configuration tables for quantised matrix-matrix multiply (`mmq`), showing exactly where
  optimisations differ between Pascal, AMD CDNA and RDNA2.
- `common.cuh`, `vecdotq.cuh` — shared device helpers, warp/block reductions, quantised dot
  products, type-punning loads and architecture feature guards (`__CUDA_ARCH__`, `dp4a`, MMA).
- `mul_mat_vec_q4_k.comp` — the Vulkan compute shader equivalent for Q4_K matrix-vector multiply
  (used for the Vulkan-labelled cards in `profiles.csv`).

Other open-source kernel families worth pulling the same way when needed: `ggml/src/ggml-cuda/mmq*.cuh`
(remaining architectures), `ggml/src/ggml-vulkan/vulkan-shaders/` (SPIR-V shaders), AMD ROCm/HIP
sources in `ROCm/ROCm`, and Triton (`triton-lang/triton`). Driver sources (NVIDIA open kernel modules
`NVIDIA/open-gpu-kernel-modules`, Linux `amdgpu`, Mesa RADV/ANV, Intel `intel-graphics-compiler`,
`oneAPI-src/level-zero`) are download-able too, but they are for understanding how kernels are
launched/scheduled, not needed to write a matrix-vector kernel; and none of them can execute without
a GPU.

## What can be done with this corpus on this laptop (no GPU)

1. **Static study / variant design.** Read the tile sizes, rows-per-thread, split-K, vector-load
   widths and architecture guards in the reference kernels; generate candidate CUDA / Vulkan /
   Triton kernel templates with different parameter combinations (e.g. rows per warp 1/2/4/8, block
   size 128/256, dp4a vs fp32 dequant, split-K 1/2/4). This is code understanding and generation,
   no compiler required.
2. **Correctness checks on CPU.** Validate generated quantised dequant+dot arithmetic and tiled
   reductions in Python/NumPy against float64 (`kernel_lab.py` already does this for plain
   matrix-vector variants; extend it to quantised block layouts).
3. **Roofline / cost simulation over the calibrated catalog.** Using `profiles.csv` and
   `calibration.json` (`r`, `overhead_ms`, `cal_tflops`) predict each variant's lower bound:
   bytes moved / fitted bandwidth vs FLOPs / fitted compute for each of the 51 cards. This can rank
   variants and flag memory-bound vs compute-bound regimes, but it is a hypothesis from the planner,
   not a kernel measurement.
4. **Triton interpreter (optional).** Triton can run simple kernels in CPU interpreter mode for
   correctness checks. Not installed here and no GPU performance; treat as a correctness harness
   only if we add Triton variants.

## Implemented offline loop: `kernel_evo.py`

`python kernel_evo.py` now runs the parts of the loop that do not need a GPU:

- Generates 288 matrix-vector schedule variants (`format` Q4_0 / Q4_K_M, `rows_per_block` 1/2/4/8,
  `block_size` 128/256/512, `split_k` 1/2/4, `load_bytes` 8/16, `vec_dot` fp32/dp4a) for the
  planner's 7B/32B/70B square projections (3584, 5120, 8192).
- Checks both quantised formats on CPU: Q4_0 uses the 32-weight/18-byte layout (144/144 variants
  pass, max abs error 1.7e-5 on a 96x512 test matrix) and Q4_K_M now uses the real ggml
  `block_q4_K` 256-weight/144-byte layout — fp16 `d`/`dmin`, 12 packed 6-bit scale/min bytes via
  `get_scale_min_k4`, 128 nibble bytes — with affine quantisation, ggml-formula dequantisation and
  the same tiled/split-K GEMV check (144/144 pass, max abs error 1.3e-5). This is the correctness
  half of the kernel loop on CPU; the generated CUDA harness still implements Q4_0 only.
- Computes roofline lower bounds from `profiles.csv` + `calibration.json` (fitted bandwidth and
  prefill TFLOPS): GEMV intensity is 3.54 FLOP/byte on Q4 formats while machine balance is
  49-178 FLOP/byte across the catalog, so every variant is memory-bound; variants differ only in
  partial-output traffic (split-K). Roofline bounds are predictions, not kernel timings.
- Stores variant definitions and roofline rows in `research.sqlite` (`kernel_variants`,
  `kernel_roofline`). `python kernel_evo.py --report` writes `kernel_report.html` with the
  correctness summary, the 7B roofline table for every device, and — after Session C import — the
  best measured variant per shape/format/device against the roofline.

### Generated CUDA timing harness (not compiled here)

`python kernel_evo.py --emit-cuda kernels/generated` writes two complete CUDA harnesses:
`kernels/generated/gemv_q4_0.cu` (ggml 18-byte `block_q4_0` layout, fp16 scale + 16 packed nibble
bytes) and `kernels/generated/gemv_q4_k.cu` (ggml 144-byte `block_q4_K` layout: fp16 `d`/`dmin`,
12 packed 6-bit scale/min bytes via `get_scale_min_k4`, 128 nibble bytes). Each has a warp-reduced
GEMV kernel templated on `ROWS_PER_BLOCK`, `BLOCK_SIZE` and `SPLIT_K` (all 36 combinations
instantiated), a host float64 reference check over the same blocks, and event timing over three
square shapes (3584, 5120, 8192). They print CSV:
`format,shape,rows_per_block,block_size,split_k,device,ms,gbps,max_abs_err,ok`.

Both have **not been compiled or run** (no nvcc/GPU here), so treat their syntax/performance as
untested until Session C. `rental/session_c.sh` compiles them (or a single file) with nvcc on a
rented CUDA GPU (`CUDA_SRC=.../kernels/generated PROFILE=3090 bash rental/session_c.sh`) and saves
the combined `kernel_results.csv` with both `Q4_0` and `Q4_K_M` rows.

`python kernel_evo.py --emit-triton kernels/generated` also writes `gemv_q4_0_triton.py`
(Triton Q4_0 GEMV, one program per row x K-chunk with atomic reduction, same CSV columns). It is
syntax-checked with Python `ast` only; it has not been executed because `triton`/PyTorch are not
installed on this laptop. On a GPU host with Triton run `python gemv_q4_0_triton.py > triton.csv`
and import with `--import-results` alongside the CUDA harness results.
`python kernel_evo.py --import-results <kernel_results.csv>` joins measured rows with the roofline
predictions (and stores them in `research.sqlite` table `kernel_measured`), printing the median and
maximum measured-vs-roofline gap. The device column must be a `profiles.csv` id (`PROFILE=...`).

## What cannot be done without a GPU

- No `nvcc`/`hipcc`/`clang` on this laptop (checked 2026-12-17: only Python and Node are installed),
  and no CUDA/ROCm/Vulkan device, so candidate kernels cannot be compiled into binaries or timed for
  real on CUDA, Vulkan or ROCm.
- No driver/kernel launch measurements, cache/occupancy counters, or per-instruction timings without
  a GPU host.

## First real run (when a rental is funded)

A short Session C on one modern card (RTX 3060 or 3090, ~3–4 h; see `RENTAL_PLAN.md`) can compile a
pinned CUDA/Triton kernel variant set, run the generator → float64 check → timing → store loop with
`TRITON_INTERPRET` replaced by real timing, and match the winning variants against the reference
`mmvq`/`mmq` configurations. Until then, Phase 4 stays a CPU-only correctness/simulation loop, and
this corpus is what its generator and cost model should be built against.
