# Running our own Q4_0 GEMV kernels on the laptop Arc 130V (Phase 4, first real GPU run)

Date: 2026-12-19. Hardware: laptop Intel Arc 130V integrated GPU (Arc 130V, 8 GB shared
LPDDR5X), Vulkan backend, wgpu 0.33.0 / wgpu-native, isolated Python
(`.local_bench\wgpu-env`, run with `-I`). Script: `kernels/wgpu_gemv.py`; raw results:
`benchmarks/local/kernels/wgpu_gemv_q4_0.csv` and `…_q4_0.json`. Nothing was downloaded.

## What ran

- `kernels/wgpu_gemv.py` imports `kernel_evo`'s Q4_0 quantise/dequantise code, float64 NumPy
  reference and variant grid, and generates WGSL compute shaders for the Q4_0 fp32-dot variants
  (rows per workgroup 1/2/4/8, workgroup size 128/256/512, split-K 1/2/4, 8/16-byte activation
  loads) crossed with f16-math on/off and subgroup-reduction on/off.
- **288 WGSL variants mapped, 144 ran, 144 skipped for subgroups**, plus 72 Q4_0 dp4a variants
  (no int8 dot product in WGSL) and 144 Q4_K_M variants (not implemented in this WGSL harness)
  skipped from the existing kernel_evo grid. The installed wgpu/Naga compiler rejects WGSL
  `enable subgroups;` ("the `subgroups` enable-extension is not yet supported"), so the 144
  subgroup-add variants could not be compiled or timed on this install.
- **Correctness: 432/432 checks passed** (144 runnable variants × 3 shapes) against
  `kernel_evo.dequant_q4_0` + float64 NumPy matmul. Worst max abs error was 1.3e-3 with f16
  math and 5.7e-7 with fp32 math (tolerance 2e-2); no variant failed.
- **Timing:** GPU timestamp queries around each dispatch (including the split-K second reduction
  pass where used), 20 warm-up + 100 timed dispatches per variant/shape; median and p10/p90 are
  stored in the CSV. The whole sweep ran twice; best-variant run-to-run differences were
  **+0.13% / +0.12% / +0.18%** on the three shapes.
- **Copy bandwidth ceiling:** a plain vectorised copy kernel on a 25.36 MB buffer (same size as
  the 11008×4096 Q4_0 weights) reads and writes that buffer; median **0.540 ms = 93.9 GB/s**
  read+write (p10 124 GB/s, p90 92 GB/s). The spread reflects shared-memory/clock state on the
  integrated laptop; treat ~94–124 GB/s as the practical copy ceiling measured here (one-way
  47 GB/s if only one side is counted).
- Note on timestamps: wgpu-native returned raw 19.2 MHz GPU ticks rather than the nanoseconds
  the WebGPU spec promises; converted with 52.0833 ns/tick, checked against wall time with a
  long compute loop. The shader layout is a **repacked** Q4_0 layout — f16 scales plane plus u32
  nibble-word plane, same 18 bytes per 32-weight block as ggml Q4_0 but not ggml's interleaved
  `block_q4_0` struct.

## Fastest variant per shape (median of 100 timed dispatches, run 1)

| Shape (rows×cols) | Best variant (rows/block, workgroup, split-K, load, f16) | Measured ms (p10–p90) | Effective GB/s | % of 136.5 GB/s nominal | % of 93.9 GB/s copy ceiling | Run 2 ms (diff) | Max abs error | Roofline ms (error) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096×4096 (attention) | 4, 128, 1, 8 B, fp32 | 0.1029 (0.1024–0.1078) | **92.0** | 67.4% | 98.0% | 0.1031 (+0.13%) | 3.3e-7 | 0.1261 (-18.4%) |
| 11008×4096 (FFN up/gate) | 4, 128, 1, 16 B, fp32 | 0.3756 (0.3749–0.3769) | **67.7** | 49.6% | 72.1% | 0.3760 (+0.12%) | 3.9e-7 | 0.3386 (+10.9%) |
| 4096×11008 (FFN down) | 4, 128, 1, 8 B, fp32 | 0.2696 (0.2687–0.2706) | **94.3** | 69.1% | 100.4% | 0.2701 (+0.18%) | 5.7e-7 | 0.3386 (-20.4%) |

For rough context only: llama.cpp's Vulkan build measured a whole-model Llama 2 7B Q4_0 decode
at about **65.7% of the same 136.5 GB/s nominal** (`benchmarks/local/RESULT.md`). Our best
4096×4096 and 4096×11008 kernels land at 67–69% of nominal, close to that whole-model figure
(and essentially at the copy ceiling here); the 11008×4096 kernel is lower at 50% of nominal.
The llama.cpp number includes every layer/operation, so it is a rough reference, not a paired
comparison.

## Which knobs mattered

- **Subgroups:** could not be measured — the 144 subgroup-reduction variants are listed as
  skipped because this wgpu/Naga rejects `enable subgroups;`. Reduction therefore always uses
  shared memory + workgroup barriers.
- **f16 math:** slightly slower and much less accurate than fp32 math. Best f16 times were
  0.1046 / 0.3908 / 0.2761 ms vs 0.1029 / 0.3756 / 0.2696 ms for fp32 (about 2–4% slower),
  with worst error ~1e-3 vs ~5e-7. f16 scale storage is still used in both (same byte layout).
- **Split-K:** hurt on every shape. Split-K = 1 was fastest; split-K = 4 was about 1.4–1.6×
  slower at its best (extra partial-output traffic plus a second reduction dispatch), and the
  median split-K = 4 variant was ~1.4× slower than split-K = 1.
- **Workgroup size:** 128 threads was clearly best (best and median times across all variants);
  256 was ~1.05× slower at best and ~1.5–1.8× slower in the median, 512 was worst. Large
  workgroups leave most warps idle when rows-per-workgroup is small and add barrier/reduction
  cost.
- **Rows per workgroup:** 4 was best on all three shapes; 8 was nearly as good at best and had
  the best median on 4096×11008 because it keeps more warps busy; 1 was worst (only one warp
  worked while the others sat idle in that mapping).
- **Load width:** 8 vs 16 bytes made essentially no difference (best times within 0.1–0.3%),
  so the vector-width knob did not matter here.

## How close the roofline prediction was

`kernel_evo` knows ARC130V in `profiles.csv` (136.5 GB/s nominal) but has no calibration row
for it, so it uses the existing unseen-device 55% bandwidth factor: **75.1 GB/s effective**
and 3.3 nominal TFLOPS. That predicts 0.1261 ms for 4096×4096 and 0.3386 ms for both FFN
shapes. The best measured kernels were **-18.4%**, **+10.9%** and **-20.4%** versus those
roofline numbers — within about 20%, with the two 4096-row shapes faster than predicted because
the 55% factor is a planner safety guess, not a physical lower bound (the ~94 GB/s copy ceiling
is already above 75.1 GB/s). Across all 432 variant rows the median |measured vs roofline| gap
is 104% and the maximum 1206%, because poor schedules (rows/block 1, workgroup 512, split-K 4)
are several times slower; only the winning range approaches the roofline.

## Limits

- WGSL has no dp4a/int8 dot product, so the 72 Q4_0 dp4a variants were skipped; the kernels do
  32 scalar nibble extractions/FMAs per block, not an int8 dot instruction.
- The 144 subgroup variants were skipped due to the installed Naga compiler limitation, and
  Q4_K_M was not part of that first WGSL run (it was added later; see the Q4_K_M section below).
- The weights are repacked (f16 scales plane + u32 nibble plane, same 18 bytes/block but not
  ggml's interleaved layout), so memory access patterns are not identical to llama.cpp's
  Vulkan shader and timings are not directly comparable instruction-for-instruction.
- One chip, one laptop session, one driver/wgpu build, batch size 1: the Arc 130V shares its
  16 GB LPDDR5X with the CPU/display, the copy ceiling itself varied between 94 and 124 GB/s
  across measurements, and results may shift with power/thermal/shared-memory state.
- Effective GB/s uses `kernel_evo`'s Q4_0 traffic accounting (weights + activation + partial
  output bytes); the copy ceiling uses read+write bytes.

## Tuning the 11008-row shape

Date: 2026-12-19 (same laptop Arc 130V, isolated interpreter, nothing downloaded).
Raw results: `benchmarks/local/kernels/wgpu_gemv_q4_0_tuned.csv` and `…_tuned.json`
(the original `wgpu_gemv_q4_0.csv` is untouched); 456 tuned rows imported into `research.sqlite`
with `python kernel_evo.py --import-results …_tuned.csv` and report regenerated.

### What was slow and why (numbers)

The FFN gate/up shape is 11008 output rows by 4096 inputs: 25.36 MB of Q4_0 weights, cut into
11008 short rows of 128 blocks (each block = 32 weights = 18 bytes). With the old best setting
(4 rows per workgroup, 128 threads = 4 warps, split-K 1, 16-byte activation loads, fp32 math):

- 2752 workgroups launched (one per 4 rows); each warp owns one row, so each of its 32 lanes
  processes only 4 Q4_0 blocks (128 weights) before the row is finished;
- each lane reads the whole 32-float slice of the activation vector for its block: every row
  re-reads the same 16 KB input vector through cache, i.e. 11008 × 16 KB ≈ 176 MB of activation
  requests for only 25.36 MB of weights;
- every row finishes with a shared-memory reduction tree that takes **5 workgroup barriers**
  (plus a trailing barrier in the old kernel), synchronizing all 128 threads even though each
  warp is reducing its own independent row. That fixed cost is tiny per weight for the down
  shape but paid 11008 times here.
- Compare `4096×11008`: same 25.36 MB of weights and same total nibble work, but only 1024
  workgroups, 344 blocks per row (each lane does ~11 blocks), and 4096 reductions. Old measured
  0.3756 ms / **67.7 GB/s** on 11008×4096 versus 0.2696 ms / **94.3 GB/s** on 4096×11008
  (copy ceiling 93.9 GB/s in the original run; 100.6 GB/s in the tuned sweep). So the slow shape
  was not short of arithmetic: it had 2.7× more row reductions and 2.7× more workgroups per unit
  of work, and its activation reads were served per row rather than shared.

### What changed

A new `stage_x` knob in `kernels/wgpu_gemv.py` (plus `rows_per_block = 16` support):

- the workgroup cooperatively loads one tile of 1024 activation floats (32 blocks × 32 weights,
  4 KB) into shared memory, transposed as `x_tile[pos * 32 + local_block]` so the 32 lanes read
  different banks with no conflicts; 128/256 threads each load a few `vec4<f32>`s and then one
  barrier makes the tile visible;
- all rows in the workgroup read that same shared tile, so 8–16 rows share each activation load
  instead of each row fetching it separately from global/cache;
- each warp can own several row slots (two rows per warp in the winning configs) and accumulates
  them over the same tile loop, then reduces each row once at the end with a single-barrier serial
  sum per 32-lane warp group;
- winning config: **8 rows per workgroup, 128 threads (4 warps, 2 rows/warp), split-K 1, 16-byte
  loads, fp32 math, `stage_x=True`**; it wins the 11008×4096 shape and the 4096×4096 shape in the
  same sweep. The 16-row/256-thread staged variant is essentially tied on the FFN shapes and wins
  run 2 on 4096×4096, so it stays in the grid too.

### Before / after (median of 100 timestamped dispatches, run 1; run 2 shown too)

| Shape | Before best (re-measured in this sweep) | After: 8rpb/128wg staged, 16 B, fp32 | After run 2 | Change (GB/s, run 1) | % of 100.6 GB/s copy ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096 (attention) | 0.1053 ms / 89.9 GB/s (4/128, 8 B) | **0.0977 ms / 96.9 GB/s** | 0.1024 ms / 92.5 | +7.8% | 96.3% |
| 11008×4096 (FFN gate/up) | 0.3755 ms / 67.7 GB/s (4/128, 16 B) | **0.2729 ms / 93.2 GB/s** | 0.2804 ms / 90.7 | **+37.6%** | 92.6% |
| 4096×11008 (FFN down) | 0.2714 ms / 93.7 GB/s (4/128, 8 B) | 0.2716 ms / 93.6 GB/s | 0.2729 ms / 93.2 | −0.1% | 93.0% |

The old best stored in the original CSV was 0.3756 ms / 67.7 GB/s for 11008×4096, so the slow
shape moves from 0.3756 ms / 67.7 GB/s to 0.2729 ms / **93.2 GB/s** (best staged variant on
4096×11008 is 8rpb/256wg at 0.2689 ms / 94.5 GB/s). No shape regressed: the largest change on the
other two shapes is a 0.5% slowdown on the 4096×11008 run-2 row (best config), well inside the 2%
limit; the best staged variants are actually faster on all three shapes. Correctness: all
456/456 checks (152 runnable variants × 3 shapes) passed against the float64 NumPy reference;
winning max abs error 5.0e-7 (11008×4096), 4.3e-7 (4096×4096), 7.4e-7 (4096×11008).

### What did not help (measured, then removed)

- **Staging with 64-block tiles** (8 KB shared instead of 4 KB): 0.305 → 0.357 ms on 11008×4096
  (~17% slower; likely lower occupancy from shared-memory use), removed.
- **Staged 4 rows/128 threads**: 0.3217 ms / 79.0 GB/s — better than old 67.7 but well short of
  8–16 rows because only 4 rows share each activation load; **staged 16 rows/512 threads**:
  0.311 ms; **staged 8 rows/256 threads**: ~0.305–0.312 ms. 8 rows/128 and 16 rows/256 were best.
- **f16 arithmetic in the staged kernel**: e.g. 8/128 staged f16 0.3035 ms vs fp32 0.2729 ms
  (~11% slower, and worse error), removed from winning config (existing grid keeps f16 variants
  for completeness).
- **One-barrier serial reduction instead of the 5-stage tree** (non-staged): 0.2831 vs 0.2809 ms
  in the same run (~0.8% slower) — not a winner, so not kept as a knob.
- **Workgroup sizes 32/64 (one/two warps, 1–2 rows)** in the old non-staged mapping:
  run-2 times 0.327 ms (1 row/32 threads) and 0.289 ms (2 rows/64) vs 0.284 ms for 4 rows/128;
  1-row/32 was ~15% slower.
- **Larger non-staged rows per workgroup 8/16/32** (workgroups 256/512): run-2 times
  0.299–0.308 ms vs 0.284 ms at 4 rows/128 — no gain; the benefit only appears when combined
  with `stage_x` (and rows 16/32 non-staged still no faster).
- **`vec4<u32>` nibble loads** (one 16-byte load per block instead of four u32 loads):
  0.28115 vs 0.28094 ms — identical within noise; staged variant also no measurable gain; removed.
- **Unrolling the block loop 2× or 4×** with independent accumulators: 0.28096 ms (2×) and
  0.28398 ms (4×) vs 0.28094 ms (1×) — no gain / slightly slower; removed.
- **Dispatch 2D grid:** not added — the 1D workgroup counts at play (2752 down to 688 with 16
  rows) are far below the Vulkan/WebGPU per-dimension grid limit (65535), so a 2D grid cannot
  relieve a launch limit; the grid-count effect was measured through rows per workgroup above.

### Run-to-run difference and caveats

The whole tuned sweep ran twice (152 runnable variants × 456 rows). Best-per-shape run-2 medians:
4096×4096 0.10237 ms (+4.74%), 11008×4096 0.28036 ms (+2.74%), 4096×11008 0.27094 ms (+0.75%);
for the chosen 8rpb/128wg staged config the run-to-run differences are +4.74% / +2.74% / +0.47%.
The copy ceiling in this sweep was 0.5042 ms = 100.6 GB/s read+write (the chip's shared-memory
clock/power state drifts; earlier sweeps measured 93.9–124 GB/s). As before, the 144 subgroup
variants were skipped because this wgpu/Naga build rejects `enable subgroups;`, and the weight
layout is our repacked aligned plane layout, not ggml's interleaved 18-byte block.

## Q4_K_M GEMV kernels on Arc 130V (same laptop, 2026-12-19)

Date: 2026-12-19. Script: `kernels/wgpu_gemv.py --format q4_k`; raw results:
`benchmarks/local/kernels/wgpu_gemv_q4_k.csv` and `…_q4_k.json` (the Q4_0 CSVs were not
changed). The same three shapes ran: 4096×4096, 11008×4096 and 4096×11008; all columns are
multiples of 256 (4096 = 16×256, 11008 = 43×256), so no shape had to be skipped.

### Layout and correctness

The kernel reuses `kernel_evo.quantize_q4_k` / `dequant_q4_k` and the real ggml `block_q4_K`
144-byte layout (fp16 d, fp16 dmin, 12 packed scale/min bytes decoded with `get_scale_min_k4`,
128 nibble bytes) rather than copying the quantiser. For the GPU, each block is repacked into
two 4-byte-aligned u32 planes, still 144 bytes per 256-weight block but **not** ggml's
interleaved struct:

- `qmeta`: 4 u32 per block — word 0 packs fp16 `d` in the low 16 bits and fp16 `dmin` in the
  high 16 bits; words 1–3 are the 12 scale/min bytes little-endian;
- `qs`: 32 u32 per block — the 128 nibble bytes little-endian (four groups of 32 bytes;
  low nibble = even 32-weight sub-block, high nibble = odd sub-block).

The WGSL decodes the 6-bit scales/mins from those 12 bytes with the exact `get_scale_min_k4`
bit layout from `kernel_evo`, and computes `d*sc*q - dmin*m` per sub-block (fp32 path via
`sum(q*x)` and `sum(x)`). The CPU round-trip test packs the block dict, unpacks it, and checks
`kernel_evo.dequant_q4_k` is bit-for-bit identical to the original (also checked in
`test_wgpu_gemv.py`). On the GPU every variant was checked against
`kernel_evo.dequant_q4_k` + float64 NumPy matmul: **108/108 checks passed** (36 runnable
variants × 3 shapes), no variant failed, with worst max abs error 1.15e-6 for fp32 variants
and 3.48e-3 for f16 variants (tolerance 2e-2).

### Variants, timing and copy ceiling

The grid starts from the tuned Q4_0 knobs: rows per workgroup 4/8/16, workgroup size 128/256,
`stage_x` on/off, fp32/f16 arithmetic, split-K 1/2, 16-byte x loads (`stage_x` keeps the
existing split-K 1 / 16-byte-load constraint, so 36 variants mapped, ≤ 48). Every variant was
timed with 20 warm-up + 100 timestamped dispatches (median, p10, p90), the whole sweep ran
twice, and a plain vec4 copy kernel measured the bandwidth ceiling in the same run on a
25.36 MB buffer (the 11008×4096 weight size): **0.4912 ms = 103.3 GB/s read+write**
(p10 0.402 ms, p90 0.551 ms). Effective GB/s uses Q4_K_M traffic from
`kernel_evo.bytes_and_flops` (144 bytes per 256 weights = 4.5 bits/weight + input + output).
The best-variant run-to-run differences were **−0.56% / −0.18% / −0.04%**; across all 108
rows the largest absolute difference was 1.39%.

### Best variant per shape (median of 100 timed dispatches, run 1)

| Shape (rows×cols) | Best variant (rows/workgroup, workgroup, split-K, load, math, stage_x) | Measured ms (p10–p90) | Effective GB/s | % of 103.3 GB/s copy ceiling | Tuned Q4_0 best ms / GB/s | Run 2 ms (diff) | Max abs error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096×4096 (attention) | 16, 256, 1, 16 B, fp32, on | 0.1122 (0.1110–0.1408) | **84.4** | 81.7% | 0.0977 / 96.9 | 0.1116 (−0.56%) | 7.7e-7 |
| 11008×4096 (FFN up/gate) | 16, 256, 1, 16 B, fp32, on | 0.3267 (0.3241–0.3306) | **77.8** | 75.3% | 0.2729 / 93.2 | 0.3261 (−0.18%) | 9.5e-7 |
| 4096×11008 (FFN down) | 4, 128, 1, 16 B, fp32, off | 0.2951 (0.2934–0.2992) | **86.2** | 83.4% | 0.2689 / 94.5 | 0.2949 (−0.04%) | 1.1e-6 |

So Q4_K_M is about **10–20% slower than the tuned Q4_0 kernels** on the same three shapes
(0.1122 vs 0.0977 ms, 0.3267 vs 0.2729 ms, 0.2951 vs 0.2689 ms), and lands at 75–83% of the
copy ceiling instead of Q4_0's 93–96% (the Q4_0 sweep measured a slightly lower copy ceiling,
100.6 vs 103.3 GB/s). Versus the planner roofline the best Q4_K_M rows are −11.0% / −3.5% /
−12.9% (still faster than the conservative unseen-device 55% bandwidth guess).

### Why Q4_K_M is harder and what helped

Q4_K_M is harder to run fast than Q4_0 because each 256-weight block is split into eight
32-weight sub-blocks, each with its own 6-bit scale and min. Per sub-block the shader has to
load/decode 4 metadata words (fp16 d/dmin plus 12 packed scale/min bytes), evaluate the
`get_scale_min_k4` branch-and-shift logic for its sub-block, and do an affine dot with two
terms (`d*sc*q - dmin*m`, i.e. `sum(q*x)` and `sum(x)`), versus Q4_0's single fp16 scale per
32 weights. In the current lane mapping one warp covers four 256-weight blocks at a time
(lane → block lane//8, sub-block lane%8); paired lanes read the same 32-byte nibble group and
each lane uses half its nibbles, and every sub-block re-reads the block metadata. That extra
load/decode/instruction work, not bandwidth, is the main gap to Q4_0.

Measured effects of the knobs:

- **`stage_x` (shared activation tile):** the big win on the short-row FFN gate/up shape.
  11008×4096 improves from the best non-staged 0.3776 ms / 67.3 GB/s (4/128) to 0.3267 ms /
  77.8 GB/s (16/256 staged), +15.6% GB/s; the 4-block (4 KB) shared tile lets all rows of the
  workgroup share each activation load. On 4096×4096 staged 16/256 is also the winner, just
  ahead of non-staged 4/128 (0.1122 vs 0.1137 ms). On the long-row 4096×11008 shape staging
  is slightly slower than non-staged (best staged 0.3107 ms vs non-staged 0.2951 ms), so the
  winner there stays 4 rows / 128 threads non-staged, as for Q4_0.
- **fp32 vs f16 math:** fp32 wins on every shape. Best f16 variants were e.g. 0.1211 ms on
  4096×4096, 0.3630 ms on 11008×4096 and 0.3202 ms on 4096×11008 (about 7–11% slower than
  fp32) and carry up to 3.5e-3 error instead of ~1e-6; one f16 staged config (4 rows / 256
  threads) was the slowest in the grid at 0.80 ms because only half the warps get row slots.
- **Split-K:** split-K 1 wins everywhere; split-K 2 adds partial-output traffic and a second
  reduction dispatch (e.g. 4096×11008 best split-K 2 is 0.3045 ms vs 0.2951 ms for split-K 1;
  on 11008×4096 non-staged split-K 2 is ~12% slower than split-K 1).
- **Rows/workgroup and workgroup size:** 16 rows / 256 threads with `stage_x` wins both
  4096-row shapes; 4 rows / 128 threads wins the 43-block-per-row 4096×11008 shape; 8 rows /
  128 threads staged is a close third on 11008×4096 (0.3310 ms). 4 rows / 256 threads wastes
  half the 8 warps in the staged mapping (only 4 row slots) and is among the worst configs.

## Shard penalty test (tensor-parallel row split)

Date: 2026-12-19 (same laptop Arc 130V, isolated interpreter, nothing downloaded). Script:
`kernels/wgpu_gemv.py --shards`; raw results:
`benchmarks/local/kernels/wgpu_gemv_shards_q4_0.csv/.json` and
`benchmarks/local/kernels/wgpu_gemv_shards_q4_k.csv/.json` (the non-shard CSVs were not changed).
Shapes: for each base (4096x4096, 11008x4096, 4096x11008), rows = full, ceil(rows/2),
ceil(rows/3), ceil(rows/6) with cols unchanged -> 12 shapes per format:
4096: 4096/2048/1366/683; 11008: 11008/5504/3670/1835. Grid per format (28 variants):
non-staged fp32, 16-byte loads, rows/workgroup {4,8,16}, workgroup {128,256}, split-K
{1,2,4,8}, plus `stage_x=True` at split-K 1 for rows/workgroup {8,16} x workgroup {128,256}.

**L2 trap and rotation:** every shard shape, including full, allocates `copies` copies of the
packed weight planes with `K * weight_bytes >= 64 MB` and `K >= 2` (e.g. 683x4096 Q4_0: 43
copies of 1.57 MB; 4096x4096: 8 copies of 9.44 MB; 11008x4096: 3 copies of 25.36 MB), a bind
group per copy, and rotates copies on successive warm-up and timed dispatches. Each dispatch
still reads one copy's weights, but repeated dispatches cannot hit the ~8 MB L2. Correctness was
checked on copy 0 and the last copy: **336/336 checks passed for Q4_0** (28 variants x 12
shapes, worst max abs error 1.2e-6) and **336/336 for Q4_K_M** (worst 1.8e-6), tolerance 2e-2.
No variants were skipped (`per_split_blocks_lt_1` = 0 for every variant/shape); all 28 compiled.
GB/s is `kernel_evo.bytes_and_flops(shape, fmt, split_k)["total_bytes"] / median seconds / 1e9`;
split-K timing includes the reduction pass. The copy ceiling measured in the same run was
**108.6 GB/s** (Q4_0 run) and **117.5 GB/s** (Q4_K_M run) read+write on the 25.36 MB buffer.
Run 2 was also timed: Q4_0 best-variant run-2 differences were -8.2% to +0.7%; Q4_K_M was
noisier, +14.2% to +22.7% (run 2 slower on every shape; see caveats).

### Q4_0 shard results (run 1 medians; variant = rows/workgroup, workgroup, split-K, stage_x)

| Base shape | Shard | Rows | Best split_k=1 GB/s | Retention vs full | Best overall variant | Best GB/s | Split-K recovery % | % of 108.6 GB/s copy ceiling |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 4096x4096 | 1 | 4096 | 81.5 | 1.000 | 8/128, sk1, sx0 | 81.5 | 0.0 | 75.0% |
| 4096x4096 | 2 | 2048 | 69.6 | 0.854 | 8/256, sk1, sx1 | 69.6 | 0.0 | 64.1% |
| 4096x4096 | 3 | 1366 | 64.2 | 0.788 | 8/256, sk1, sx1 | 64.2 | 0.0 | 59.1% |
| 4096x4096 | 6 | 683 | 63.1 | 0.774 | 8/256, sk1, sx0 | 63.1 | 0.0 | 58.1% |
| 11008x4096 | 1 | 11008 | 83.3 | 1.000 | 16/256, sk1, sx1 | 83.3 | 0.0 | 76.6% |
| 11008x4096 | 2 | 5504 | 76.9 | 0.924 | 8/128, sk1, sx1 | 76.9 | 0.0 | 70.8% |
| 11008x4096 | 3 | 3670 | 74.3 | 0.893 | 8/256, sk1, sx1 | 74.3 | 0.0 | 68.4% |
| 11008x4096 | 6 | 1835 | 81.1 | 0.975 | 4/128, sk1, sx0 | 81.1 | 0.0 | 74.7% |
| 4096x11008 | 1 | 4096 | 89.7 | 1.000 | 16/256, sk1, sx1 | 89.7 | 0.0 | 82.6% |
| 4096x11008 | 2 | 2048 | 84.8 | 0.945 | 8/256, sk1, sx1 | 84.8 | 0.0 | 78.1% |
| 4096x11008 | 3 | 1366 | 78.6 | 0.876 | 8/128, sk1, sx1 | 78.6 | 0.0 | 72.3% |
| 4096x11008 | 6 | 683 | 78.0 | 0.869 | 4/128, sk1, sx0 | 78.0 | 0.0 | 71.8% |

### Q4_K_M shard results (run 1 medians; variant = rows/workgroup, workgroup, split-K, stage_x)

| Base shape | Shard | Rows | Best split_k=1 GB/s | Retention vs full | Best overall variant | Best GB/s | Split-K recovery % | % of 117.5 GB/s copy ceiling |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 4096x4096 | 1 | 4096 | 75.9 | 1.000 | 8/128, sk1, sx0 | 75.9 | 0.0 | 64.6% |
| 4096x4096 | 2 | 2048 | 55.3 | 0.728 | 8/256, sk1, sx1 | 55.3 | 0.0 | 47.0% |
| 4096x4096 | 3 | 1366 | 55.6 | 0.732 | 8/128, sk1, sx0 | 55.6 | 0.0 | 47.3% |
| 4096x4096 | 6 | 683 | 60.7 | 0.799 | 4/128, sk1, sx0 | 60.7 | 0.0 | 51.6% |
| 11008x4096 | 1 | 11008 | 70.5 | 1.000 | 4/128, sk1, sx0 | 70.5 | 0.0 | 60.0% |
| 11008x4096 | 2 | 5504 | 62.4 | 0.886 | 16/256, sk1, sx1 | 62.4 | 0.0 | 53.1% |
| 11008x4096 | 3 | 3670 | 69.7 | 0.989 | 4/128, sk1, sx0 | 69.7 | 0.0 | 59.3% |
| 11008x4096 | 6 | 1835 | 72.9 | 1.035 | 4/128, sk1, sx0 | 72.9 | 0.0 | 62.1% |
| 4096x11008 | 1 | 4096 | 75.7 | 1.000 | 16/256, sk1, sx1 | 75.7 | 0.0 | 64.4% |
| 4096x11008 | 2 | 2048 | 65.1 | 0.861 | 16/256, sk1, sx1 | 65.1 | 0.0 | 55.4% |
| 4096x11008 | 3 | 1366 | 69.7 | 0.921 | 4/128, sk1, sx0 | 69.7 | 0.0 | 59.3% |
| 4096x11008 | 6 | 683 | 70.7 | 0.935 | 4/128, sk1, sx0 | 70.7 | 0.0 | 60.2% |

### Plain answers

1. **Does bandwidth fall as rows shrink?** Mostly yes, by roughly 10-27% at 1/6, but not
   monotonically and not on every base. For **Q4_0**, 4096x4096 falls from 81.5 to 63.1 GB/s at
   1/6 (retention 0.774), 4096x11008 falls from 89.7 to 78.0 (0.869), while 11008x4096 dips to
   74.3 at 1/3 and ends at 81.1 GB/s at 1/6 (0.975). For **Q4_K_M**, 4096x4096 falls from 75.9
   to 55-61 GB/s (retention 0.728-0.799, with 1/2 and 1/3 slightly lower than 1/6), 4096x11008
   falls from 75.7 to 65.1-70.7 (0.861-0.935), and 11008x4096 is noisy/flat (0.886-1.035). The
   penalty is real but smaller than the ~35% per-card loss in the 2-card RX 7900 XTX test, and
   it is not simply monotonic in rows: the 11008-row 1/6 shard (4.23 MB, 1835 rows) is already
   close to full-shape bandwidth, while the smallest 683-row shards lose the most. Note also
   that the full-shape baselines in this rotated sweep are 10-20% below the earlier unrotated
   tuned numbers (Q4_0 81.5/83.3/89.7 vs 96.9/93.2/93.6; Q4_K_M 75.9/70.5/75.7 vs
   84.4/77.8/86.2), so part of the "retention vs full" ratio is being measured against a lower
   denominator than the unrotated sweeps.
2. **How much does split-K recover?** **0% on every shape and both formats**: split_k=1 won
   all 12 shapes for Q4_0 and all 12 for Q4_K_M. The best split-K>1 variant was 10-40% slower
   than split_k=1; the 683-row shards lost the most at split-K 4/8 (e.g. 683x4096 Q4_0 best
   split-K>1 39.6 vs 63.1 GB/s split-1). On this 8-Xe-core iGPU the small-shard grid is not so
   workgroup-starved that extra K parallelism pays off, while the second reduction dispatch,
   partial-output writes, and `split_k`x activation reads add cost to every dispatch. So split-K
   does not explain or fix the shard penalty here.

### Blind expectations vs measured

Expected split_k=1 GB/s (from `benchmarks/local/kernels/SHARD_EXPECTED.md`, written before
measuring) vs measured (percent change in parentheses):

| Base shape | Format | Full | 1/2 | 1/3 | 1/6 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4096x4096 | Q4_0 | 94 → 81.5 (-13%) | 84 → 69.6 (-17%) | 75 → 64.2 (-14%) | 58 → 63.1 (+9%) |
| 11008x4096 | Q4_0 | 92 → 83.3 (-10%) | 89 → 76.9 (-14%) | 83 → 74.3 (-11%) | 72 → 81.1 (+13%) |
| 4096x11008 | Q4_0 | 93 → 89.7 (-4%) | 90 → 84.8 (-6%) | 84 → 78.6 (-6%) | 73 → 78.0 (+7%) |
| 4096x4096 | Q4_K_M | 84 → 75.9 (-10%) | 76 → 55.3 (-27%) | 69 → 55.6 (-19%) | 55 → 60.7 (+10%) |
| 11008x4096 | Q4_K_M | 78 → 70.5 (-10%) | 76 → 62.4 (-18%) | 72 → 69.7 (-3%) | 63 → 72.9 (+16%) |
| 4096x11008 | Q4_K_M | 85 → 75.7 (-11%) | 82 → 65.1 (-21%) | 77 → 69.7 (-10%) | 67 → 70.7 (+6%) |

Expected split-K recovery at 1/6: Q4_0 +25% / +8% / +12% and Q4_K_M +22% / +8% / +10% for
4096x4096 / 11008x4096 / 4096x11008; measured **0% / 0% / 0%** for both formats. The direction
of the shard penalty (bandwidth generally falls with rows, biggest on the small 683-row shapes)
was captured within roughly 10-17% for the full and 1/2 shards, but full-shape absolute GB/s
was overestimated, 1/6 retention was underestimated (our fixed-overhead model expected a
bigger loss than seen on the 11008-row 1/2-1/3 shards and the 683-row 1/6 shards), and split-K
recovery was overestimated: the expected gain assumed workgroup starvation that this 8 Xe-core
iGPU did not show once the shard was large enough to keep the cores busy.

### Caveats

- **Hardware mismatch:** this is a single laptop iGPU (Intel Arc 130V, 8 Xe cores, ~8 MB L2,
  shared LPDDR5X), not a 96-CU RX 7900 XTX. Its ~8 MB L2 and shared-memory path make both the
  shard penalty and split-K trade-off different from a discrete 96-CU card; the 2-card TP
  retention in issue #28863 (~0.65) may combine row-count occupancy, per-card link/command
  overhead, and other effects this one-GPU test cannot isolate.
- **L2 rotation used:** every shape rotates across `K` weight copies with `K * weight_bytes >=
  64 MB` (>= 2 copies), including full shapes. This prevents small shards from being served
  from L2 across dispatches and is also the likely reason the full-shape GB/s here is below the
  earlier unrotated numbers (the earlier runs kept one buffer and could get some cross-dispatch
  cache/clock benefit); compare within this rotated sweep when reading retentions.
- **Launch overhead and fixed costs:** one dispatch per timed point, with GPU timestamp
  queries around the dispatch (and the reduction pass for split-K). For 683-row shards a
  single dispatch is only ~25-55 us, so workgroup ramp/tail, row reduction, and launch overhead
  are a large fraction of the time; at full 11008x4096 the dispatch is ~300 us.
- **Session/run noise:** Q4_0 run-2 differences on the best rows were -8.2% to +0.7%, but
  Q4_K_M run 2 was 14-23% slower than run 1 on every shape (the GPU appears to have downclocked
  or drifted during the long sweep; copy ceilings were 108.6 GB/s Q4_0 and 117.5 GB/s Q4_K_M,
  above the earlier 100.6-103.3 GB/s). Read the Q4_K_M absolute numbers with that ~15-20%
  run-to-run uncertainty and compare shapes within run 1. Only one full sweep per format was
  run.
- **Same kernel caveats as earlier sections:** repacked non-ggml weight planes, no subgroup
  reduction (Naga rejects `enable subgroups;`), fp32 math, 16-byte loads, f16 scales, no
  8-byte loads, batch size 1, one driver/wgpu build, shared memory/thermal/power state on the
  laptop.

## Fused launch test (one dispatch for all shards)

Date: 2026-12-19 (same laptop Arc 130V, isolated interpreter, nothing downloaded). Script:
`kernels/wgpu_gemv.py --fused`; raw results:
`benchmarks/local/kernels/wgpu_gemv_fused_q4_0.csv/.json` and
`benchmarks/local/kernels/wgpu_gemv_fused_q4_k.csv/.json` (all earlier CSVs were not changed).
Blind expectations were written first in `benchmarks/local/kernels/FUSED_EXPECTED.md`.

For each base shape (4096x4096, 11008x4096, 4096x11008) and n in (2, 3, 6), shards are
contiguous row blocks of the base matrix: shard rows `r = ceil(rows/n)`, shard s starts at
row `s*r`, and the last shard has `rows - (n-1)*r` rows (4096/6: r=683, last=681;
11008/3: r=3670, last=3668). All three modes read the same base buffer and total bytes from
`kernel_evo.bytes_and_flops(base, fmt, 1)["total_bytes"]` with the same L2 rotation as
`--shards` (K copies with K * weight_bytes >= 64 MB and K >= 2, rotated on successive timed
spans, warm-up included; for `separate` all n dispatches of one span use the same copy):

- `full`: the existing kernel on the whole matrix, one dispatch (recorded once per base with n = 1).
- `separate`: n dispatches in one command encoder, dispatch s covering shard s only with its
  own params (row offset `s*r` and that shard's row count); one timestamp span beginning on
  the first pass and ending on the last pass. Per-dispatch time = span / n.
- `fused`: ONE dispatch with grid `(ceil(r/rows_per_block), n, 1)`; the shard index is
  `workgroup_id.y`, global row = `shard*r + local`, with guards `local < shard_rows` and
  `global row < rows`. `Params` gained `shard_rows` and `row_offset`; split_k is 1 in fused
  mode because `wid.y` is the shard axis.

Grid per format (12 variants): fp32 math, 16-byte loads, subgroups off, split_k 1,
rows/workgroup {4,8,16} x workgroup {128,256} x stage_x {False,True}. All 12 mapped, compiled
and ran for both formats; **nothing was skipped** (`generator_rejected` = 0,
`compile_failed` = 0). Correctness was checked against the float64 reference on copy 0 and
the last copy for every variant, base, n and mode: **252/252 checks passed for Q4_0 and
252/252 for Q4_K_M** (worst max abs error well under the 2e-2 tolerance; no failures). Timing
is 20 warm-up + 100 timed spans, median/p10/p90, two full sweeps; the copy ceiling measured
in the same runs was **119.2 GB/s** (Q4_0) and **95.9 GB/s** (Q4_K_M) read+write on the
25.36 MB buffer.

### Q4_0 fused results (run 1 best medians; per-dispatch ms = separate span / n)

| Base shape | n | Full GB/s | Separate GB/s | Per-dispatch ms | Fused GB/s | Fused vs separate % | Fused vs full % | Launch cost recovered % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096x4096 | 2 | 87.1 | 81.0 | 0.0584 | 87.3 | +7.7 | +0.3 | +103.5 |
| 4096x4096 | 3 | 87.1 | 78.9 | 0.0400 | 87.3 | +10.6 | +0.3 | +102.8 |
| 4096x4096 | 6 | 87.1 | 63.7 | 0.0248 | 86.1 | +35.1 | -1.1 | +96.9 |
| 11008x4096 | 2 | 89.5 | 81.8 | 0.1554 | 89.9 | +10.0 | +0.5 | +105.5 |
| 11008x4096 | 3 | 89.5 | 75.6 | 0.1120 | 88.9 | +17.6 | -0.6 | +96.6 |
| 11008x4096 | 6 | 89.5 | 68.4 | 0.0620 | 89.0 | +30.2 | -0.5 | +98.3 |
| 4096x11008 | 2 | 92.6 | 89.1 | 0.1426 | 92.4 | +3.7 | -0.2 | +94.4 |
| 4096x11008 | 3 | 92.6 | 85.8 | 0.0987 | 92.5 | +7.7 | -0.2 | +97.6 |
| 4096x11008 | 6 | 92.6 | 78.2 | 0.0542 | 91.9 | +17.4 | -0.8 | +95.4 |

### Q4_K_M fused results (run 1 best medians; per-dispatch ms = separate span / n)

| Base shape | n | Full GB/s | Separate GB/s | Per-dispatch ms | Fused GB/s | Fused vs separate % | Fused vs full % | Launch cost recovered % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096x4096 | 2 | 78.8 | 74.6 | 0.0635 | 79.2 | +6.1 | +0.5 | +108.5 |
| 4096x4096 | 3 | 78.8 | 70.6 | 0.0447 | 79.4 | +12.5 | +0.7 | +106.3 |
| 4096x4096 | 6 | 78.8 | 59.4 | 0.0266 | 79.5 | +33.8 | +0.9 | +102.6 |
| 11008x4096 | 2 | 75.6 | 69.0 | 0.1842 | 75.9 | +10.0 | +0.5 | +104.7 |
| 11008x4096 | 3 | 75.6 | 64.7 | 0.1310 | 75.7 | +17.0 | +0.1 | +100.7 |
| 11008x4096 | 6 | 75.6 | 57.6 | 0.0736 | 75.8 | +31.7 | +0.3 | +101.0 |
| 4096x11008 | 2 | 86.4 | 83.2 | 0.1529 | 86.4 | +3.9 | +0.0 | +100.7 |
| 4096x11008 | 3 | 86.4 | 80.6 | 0.1051 | 86.5 | +7.3 | +0.1 | +102.0 |
| 4096x11008 | 6 | 86.4 | 73.6 | 0.0576 | 86.3 | +17.3 | -0.1 | +99.2 |

### Plain answer

**How much of the per-launch cost does a single launch recover? Essentially all of it on
this chip.** Merging the n shard dispatches into one `wid.y`-indexed dispatch recovered
**+96.9% to +105.5% (Q4_0) and +99.2% to +108.5% (Q4_K_M)** of the time gap between
`separate` and `full` (formula `(sep_ms - fused_ms) / (sep_ms - full_ms) * 100` from best
medians; values can exceed 100% because run-1 noise made `fused` a hair faster than `full`
on a few shapes). Fused bandwidth sits within **-1.1% to +0.9% of full** on every base and n,
while separate loses up to **35%** of bandwidth at n=6 (4096x4096: 63.7 vs 86.1 GB/s Q4_0,
59.4 vs 79.5 GB/s Q4_K_M). Fused vs separate is +3.7% to +35.1% (Q4_0) and +3.9% to +33.8%
(Q4_K_M). The shard penalty from the `--shards` test is therefore a per-dispatch cost that
one launch removes: the same work submitted as one dispatch behaves like the full matrix, not
like n small jobs.

### Expected vs measured against FUSED_EXPECTED.md

Expected → measured best GB/s:

| Base shape | Format | Full | Sep n=2 | Sep n=3 | Sep n=6 | Fused (exp → meas n=2/3/6) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4096x4096 | Q4_0 | 81.5 → 87.1 | 70 → 81.0 | 65 → 78.9 | 63 → 63.7 | 79 → 87.3 / 87.3 / 86.1 |
| 11008x4096 | Q4_0 | 83.3 → 89.5 | 77 → 81.8 | 74 → 75.6 | 81 → 68.4 | 82 → 89.9 / 88.9 / 89.0 |
| 4096x11008 | Q4_0 | 89.7 → 92.6 | 85 → 89.1 | 79 → 85.8 | 78 → 78.2 | 88 → 92.4 / 92.5 / 91.9 |
| 4096x4096 | Q4_K_M | 75.9 → 78.8 | 56 → 74.6 | 56 → 70.6 | 61 → 59.4 | 74 → 79.2 / 79.4 / 79.5 |
| 11008x4096 | Q4_K_M | 70.5 → 75.6 | 63 → 69.0 | 68 → 64.7 | 69 → 57.6 | 70 → 75.9 / 75.7 / 75.8 |
| 4096x11008 | Q4_K_M | 75.7 → 86.4 | 65 → 83.2 | 70 → 80.6 | 71 → 73.6 | 75 → 86.4 / 86.5 / 86.3 |

Expected → measured launch-cost recovered % (run 1):

| Base shape | Format | n=2 | n=3 | n=6 |
| --- | --- | ---: | ---: | ---: |
| 4096x4096 | Q4_0 | 81 → 103.5 | 88 → 102.8 | 89 → 96.9 |
| 11008x4096 | Q4_0 | 81 → 105.5 | 87 → 96.6 | 44 → 98.3 |
| 4096x11008 | Q4_0 | 65 → 94.4 | 86 → 97.6 | 87 → 95.4 |
| 4096x4096 | Q4_K_M | 93 → 108.5 | 93 → 106.3 | 89 → 102.6 |
| 11008x4096 | Q4_K_M | 94 → 104.7 | 81 → 100.7 | 67 → 101.0 |
| 4096x11008 | Q4_K_M | 94 → 100.7 | 89 → 102.0 | 86 → 99.2 |

The main prediction was right: fused matches full and recovers nearly all of the separate
penalty, and the ordering (separate << fused ≈ full, worst at n=6 and 4096x4096) matched.
Absolute GB/s ran 3-14% above the expectations, which were anchored to the earlier rotated
`--shards` run (full 81-90 GB/s Q4_0, 70-76 GB/s Q4_K_M) while this run measured the same
full kernel at 87-93 GB/s Q4_0 and 76-86 GB/s Q4_K_M; separate at n=6 on the 11008x4096 base
also came out lower than expected (68.4 vs 81 Q4_0, 57.6 vs 69 Q4_K_M). The recovery
percentages were expected to be below 100% from the guard/tail overhead but measured right
at or slightly above 100%, so that overhead was below run noise (~1% or less). Where the
blind expectation was lowest (44% and 67% at 11008x4096 n=6), it was because the earlier
shard table had separate nearly equal to full; here separate was clearly slower than full,
so recovery was ~100%.

### Run-1 vs run-2 drift

Best-row drift differs by shape and format:

- **Q4_0:** 4096x4096 was **+7.4% to +10.5%** slower in run 2 across full/separate/fused;
  4096x11008 was **+12.3% to +13.6%** slower in run 2 across all modes; 11008x4096 was
  **-1.5% to +2.1%** for full and fused, but one separate row (n=6) drifted **+52.2%**
  (0.3718 → 0.5659 ms in run 2), an outlier span likely from a clock or scheduling stall
  during that task. Range over all best separate/fused rows: -5.8% to +52.2%; excluding that
  outlier, -5.8% to +13.6%.
- **Q4_K_M:** 4096x4096 was **+0.7% to +2.4%** slower in run 2 and 4096x11008 **+2.7% to
  +3.5%**; 11008x4096 was **+18.9% to +29.2%** slower in run 2 across every mode including
  full (+20.7%), matching the 15-20% Q4_K_M run-2 drift seen in the `--shards` sweep. Range
  over all best separate/fused rows: +0.7% to +29.2%.
- Because fused and separate/full drift together within a run, the within-run-1 comparisons
  above are the meaningful ones; run-2 absolute GB/s on the drifted shapes is 10-23% lower.

### Caveats

- **One 8-Xe-core iGPU, not a discrete multi-GPU TP system:** this is a single Intel Arc 130V
  with ~8 MB L2 and shared LPDDR5X, so the per-launch cost and the ~100% recovery are
  specific to that chip and launch path.
- **Why this emulates the real TP use only partly:** in real tensor parallel each card holds
  one shard of a matrix, so a card normally runs only one shard, not all n shards of the same
  matrix. The practical single-card use of this result is fusing *different* matrices that
  each have small pieces of work (e.g. Q/K/V or gate/up projections, or several rows of the
  same layer) into one dispatch with the shard/matrix index on `grid.y`; here the same-row-block
  layout of one matrix is used to measure the launch-cost effect cleanly.
- **Grid limits:** `fused` requires split_k = 1 because `wid.y` is the shard axis, and the
  grid disables subgroup reduction and uses fp32 math with 16-byte loads only; no f16-math or
  split-K variants were tried in this test (split-K already lost on every `--shards` shape).
- **Same measurement caveats as earlier sections:** repacked non-ggml weight planes, raw
  19.2 MHz GPU timestamp ticks converted with 52.0833 ns/tick, batch size 1, one driver/wgpu
  build, and 10-23% run-to-run drift on some shapes (run 2 was slower on most Q4_0 4096-row
  shapes and all Q4_K_M 11008x4096 rows). Only one full sweep per format was run.

## Reproduce

```powershell
# Full Q4_0 sweep (fresh CSV + JSON summary)
.local_bench\wgpu-env\Scripts\python.exe -I kernels\wgpu_gemv.py
# Q4_0 smoke test (2 variants, 1 shape; writes .local_bench/quick/wgpu_gemv_q4_0.csv + .json)
.local_bench\wgpu-env\Scripts\python.exe -I kernels\wgpu_gemv.py --quick
# Full Q4_K_M sweep (writes benchmarks/local/kernels/wgpu_gemv_q4_k.csv + .json)
.local_bench\wgpu-env\Scripts\python.exe -I kernels\wgpu_gemv.py --format q4_k
# Q4_K_M smoke test
.local_bench\wgpu-env\Scripts\python.exe -I kernels\wgpu_gemv.py --format q4_k --quick
# Shard-penalty sweeps (12 shapes, L2 rotation, split-K 1/2/4/8; shards CSVs + JSON)
.local_bench\wgpu-env\Scripts\python.exe -I kernels\wgpu_gemv.py --shards --format q4_0
.local_bench\wgpu-env\Scripts\python.exe -I kernels\wgpu_gemv.py --shards --format q4_k
# Fused vs separate shard-launch sweeps (full / n separate launches / one fused launch)
.local_bench\wgpu-env\Scripts\python.exe -I kernels\wgpu_gemv.py --fused --format q4_0
.local_bench\wgpu-env\Scripts\python.exe -I kernels\wgpu_gemv.py --fused --format q4_k
# Import and regenerate the report; test with the main python (no wgpu needed)
python kernel_evo.py --import-results benchmarks/local/kernels/wgpu_gemv_q4_0.csv
python kernel_evo.py --import-results benchmarks/local/kernels/wgpu_gemv_q4_k.csv
python kernel_evo.py --report
python -m unittest test_wgpu_gemv
```
